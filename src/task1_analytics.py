import json
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from google import genai
from pydantic import BaseModel

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

import os
model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

LABELS = Literal[
    "Delivery",
    "Product Defect",
    "Billing",
    "Order Fulfillment",
    "Positive Feedback",
]


class ReviewLabel(BaseModel):
    category: LABELS


def normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [c.strip().lower().replace(" ", "_") for c in out.columns]
    return out


def numeric_series(df: pd.DataFrame, candidates: list[str], default: float = 0.0) -> pd.Series:
    col = next((c for c in candidates if c in df.columns), None)
    if col is None:
        return pd.Series(default, index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce").fillna(default)


def find_data_root(base_dir: Path) -> Path:
    nested = base_dir / "data" / "Hackathon"
    return nested if nested.exists() else base_dir / "data"


def clean_orders(orders_df: pd.DataFrame, products_df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_cols(orders_df)
    prod = normalize_cols(products_df)

    # Deduplicate exact rows first, then order_id if present
    df = df.drop_duplicates()
    if "order_id" in df.columns:
        df = df.drop_duplicates(subset=["order_id"], keep="first")

    # Join product metadata if available
    if "product_id" in df.columns and "product_id" in prod.columns:
        keep_cols = [
            c
            for c in ["product_id", "product_name", "name", "category", "price_pkr", "price"]
            if c in prod.columns
        ]
        df = df.merge(prod[keep_cols].drop_duplicates("product_id"), on="product_id", how="left")

    # Parse dates & month
    date_col = next((c for c in ["order_date", "date", "created_at"] if c in df.columns), None)
    if date_col:
        parsed_dates = pd.to_datetime(df[date_col], errors="coerce")
        df["month"] = parsed_dates.dt.to_period("M").astype(str).replace("NaT", "unknown")
    else:
        df["month"] = "unknown"

    # Compute net revenue after discounts (defensive against column naming)
    qty = numeric_series(df, ["quantity", "qty"], default=1.0)
    unit_price = numeric_series(
        df, ["unit_price_pkr", "price_pkr", "unit_price", "price"], default=0.0
    )

    if "net_revenue_pkr" in df.columns:
        df["net_revenue"] = numeric_series(df, ["net_revenue_pkr"], default=0.0)
    elif "total_amount_pkr" in df.columns:
        discount = numeric_series(df, ["discount_pkr", "discount_amount", "discount"], default=0.0)
        df["net_revenue"] = numeric_series(df, ["total_amount_pkr"], default=0.0) - discount
    else:
        gross = qty * unit_price
        if "discount_pct" in df.columns:
            pct = numeric_series(df, ["discount_pct"], default=0.0).clip(0, 100)
            df["net_revenue"] = gross * (1 - pct / 100.0)
        else:
            disc = numeric_series(df, ["discount_pkr", "discount", "discount_amount"], default=0.0)
            df["net_revenue"] = (gross - disc).clip(lower=0)

    label_col = next(
        (c for c in ["product_name", "name", "product_id"] if c in df.columns), None
    )
    df["product_label"] = df[label_col].fillna("Unknown").astype(str) if label_col else "Unknown"
    return df


def classify_reviews(
    reviews_df: pd.DataFrame,
    cache_path: Path,
    examples_path: Path | None = None,
    products_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if cache_path.exists():
        return pd.read_csv(cache_path)

    df = normalize_cols(reviews_df)
    text_col = next(
        (c for c in ["review_text", "review", "comment", "text"] if c in df.columns),
        df.columns[-1],
    )

    if products_df is not None:
        prod = normalize_cols(products_df)
        if "product_id" in df.columns and "product_id" in prod.columns:
            name_col = next((c for c in ["product_name", "name"] if c in prod.columns), None)
            if name_col:
                df = df.merge(
                    prod[["product_id", name_col]].drop_duplicates("product_id"),
                    on="product_id",
                    how="left",
                )

    few_shot = ""
    if examples_path and examples_path.exists():
        ex = pd.read_csv(examples_path)
        few_shot = "\n".join(f"- {row.to_dict()}" for _, row in ex.head(10).iterrows())

    client = genai.Client()
    categories: list[str] = []

    for text in df[text_col].astype(str):
        prompt = (
            "Classify this customer review into strictly ONE category:\n"
            "Delivery, Product Defect, Billing, Order Fulfillment, Positive Feedback.\n\n"
            f"{f'Examples:{chr(10)}{few_shot}{chr(10)}' if few_shot else ''}"
            f"Review: {text}"
        )
        try:
            resp = client.models.generate_content(
                model_name ="gemini-3.5-flash-lite",
                contents=prompt,
                config={
                    "temperature": 0,
                    "response_mime_type": "application/json",
                    "response_schema": ReviewLabel,
                },
            )
            parsed = ReviewLabel.model_validate_json(resp.text)
            categories.append(parsed.category)
        except Exception:
            t = text.lower()
            if any(k in t for k in ["defective", "broken", "stopped working", "faulty", "noise"]):
                categories.append("Product Defect")
            elif any(k in t for k in ["late", "courier", "rider", "shipping", "delivery"]):
                categories.append("Delivery")
            elif any(k in t for k in ["charged", "refund", "invoice", "billing", "overcharge"]):
                categories.append("Billing")
            elif any(k in t for k in ["wrong item", "missing", "cancelled", "pack", "fulfill"]):
                categories.append("Order Fulfillment")
            else:
                categories.append("Positive Feedback")

    df["predicted_category"] = categories
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    return df


def save_charts(orders_clean: pd.DataFrame, reviews_cls: pd.DataFrame, charts_dir: Path) -> dict:
    charts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Top products by net revenue
    top_prod = (
        orders_clean.groupby("product_label")["net_revenue"]
        .sum()
        .sort_values(ascending=False)
    )
    plt.figure(figsize=(10, 5))
    top_prod.head(10).sort_values().plot(kind="barh")
    plt.title("Top Products by Net Revenue (PKR)")
    plt.xlabel("Net Revenue (PKR)")
    plt.tight_layout()
    plt.savefig(charts_dir / "top_products_revenue.png", dpi=150)
    plt.close()

    # 2. Monthly sales trend
    monthly = orders_clean.groupby("month")["net_revenue"].sum().sort_index()
    plt.figure(figsize=(10, 4.5))
    monthly.plot(kind="line", marker="o")
    plt.title("Monthly Net Revenue Trend (PKR)")
    plt.ylabel("Net Revenue (PKR)")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(charts_dir / "monthly_sales_trend.png", dpi=150)
    plt.close()

    # 3. Review category distribution
    rev_counts = reviews_cls["predicted_category"].value_counts()
    plt.figure(figsize=(8, 4.5))
    rev_counts.plot(kind="bar")
    plt.title("Customer Reviews by Category")
    plt.ylabel("Count")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(charts_dir / "review_categories.png", dpi=150)
    plt.close()

    # 4. Defect complaint rate by product
    prod_col = next(
        (c for c in ["product_name", "name", "product_id"] if c in reviews_cls.columns), None
    )
    defect_rates: dict = {}
    if prod_col:
        grp = reviews_cls.groupby(prod_col)["predicted_category"].agg(
            total="count",
            defects=lambda s: (s == "Product Defect").sum(),
        )
        grp["defect_rate_pct"] = (
            grp["defects"] / grp["total"].replace(0, np.nan) * 100
        ).fillna(0)
        grp = grp.sort_values(["defects", "defect_rate_pct"], ascending=False)
        defect_rates = {str(k): v for k, v in grp.to_dict(orient="index").items()}

        plt.figure(figsize=(10, 5))
        grp["defect_rate_pct"].head(10).sort_values().plot(kind="barh")
        plt.title("Defect Complaint Rate by Product (%)")
        plt.xlabel("Defect Rate (%)")
        plt.tight_layout()
        plt.savefig(charts_dir / "defect_rates.png", dpi=150)
        plt.close()

    return {
        "clean_orders": int(len(orders_clean)),
        "total_net_revenue_pkr": float(orders_clean["net_revenue"].sum()),
        "top_products_revenue_pkr": {str(k): float(v) for k, v in top_prod.items()},
        "monthly_revenue_pkr": {str(k): float(v) for k, v in monthly.items()},
        "review_category_counts": {str(k): int(v) for k, v in rev_counts.items()},
        "defect_rates_by_product": defect_rates,
    }


def run_task1(project_root: Path = Path(".")) -> dict:
    data_root = find_data_root(project_root)
    orders_df = pd.read_csv(data_root / "orders.csv")
    products_df = pd.read_csv(data_root / "products.csv")
    reviews_df = pd.read_csv(data_root / "reviews.csv")

    examples_path = data_root / "examples.csv"
    orders_clean = clean_orders(orders_df, products_df)
    reviews_cls = classify_reviews(
        reviews_df,
        cache_path=project_root / "outputs" / "classified_reviews.csv",
        examples_path=examples_path if examples_path.exists() else None,
        products_df=products_df,
    )

    metrics = save_charts(orders_clean, reviews_cls, project_root / "outputs" / "charts")
    metrics["raw_orders_before_dedup"] = int(len(orders_df))
    metrics["duplicates_removed"] = int(len(orders_df) - len(orders_clean))

    out_dir = project_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    m = run_task1()
    print(f"Done. Clean orders: {m['clean_orders']} | Net revenue: PKR {m['total_net_revenue_pkr']:,.0f}")