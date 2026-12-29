import json
import os
from pathlib import Path
from typing import Literal

import pandas as pd
from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel

from task2_rag import answer_with_rag

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

CHAT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


class RoutingPlan(BaseModel):
    use_data_analyst: bool
    use_classification: bool
    use_knowledge: bool
    use_recommendation: bool
    rationale: str


def _load_metrics(project_root: Path) -> dict:
    p = project_root / "outputs" / "metrics.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def _load_reviews(project_root: Path) -> pd.DataFrame:
    p = project_root / "outputs" / "classified_reviews.csv"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


def data_analyst_agent(query: str, project_root: Path = Path(".")) -> dict:
    metrics = _load_metrics(project_root)
    top_rev = metrics.get("top_products_revenue_pkr", {})
    monthly = metrics.get("monthly_revenue_pkr", {})
    highest_product = next(iter(top_rev.items()), ("Unknown", 0.0))

    return {
        "agent": "Data Analyst Agent",
        "clean_orders": metrics.get("clean_orders", 0),
        "duplicates_removed": metrics.get("duplicates_removed", 0),
        "total_net_revenue_pkr": metrics.get("total_net_revenue_pkr", 0.0),
        "highest_revenue_product": {
            "name": highest_product[0],
            "net_revenue_pkr": highest_product[1],
        },
        "top_5_products_pkr": dict(list(top_rev.items())[:5]),
        "monthly_revenue_pkr": monthly,
        "query": query,
    }


def classification_agent(query: str, project_root: Path = Path(".")) -> dict:
    metrics = _load_metrics(project_root)
    df = _load_reviews(project_root)
    defect_rates = metrics.get("defect_rates_by_product", {})

    top_defect_product = None
    if defect_rates:
        first_key, first_val = next(iter(defect_rates.items()))
        top_defect_product = {"product": first_key, **first_val}

    sample_defects: list[str] = []
    if not df.empty and "predicted_category" in df.columns:
        text_col = next(
            (c for c in ["review_text", "review", "comment", "text"] if c in df.columns),
            df.columns[0],
        )
        sample_defects = (
            df[df["predicted_category"] == "Product Defect"][text_col]
            .dropna()
            .astype(str)
            .head(5)
            .tolist()
        )

    return {
        "agent": "Classification Agent",
        "category_counts": metrics.get("review_category_counts", {}),
        "top_defect_product": top_defect_product,
        "top_defect_products_ranking": dict(list(defect_rates.items())[:5]),
        "sample_defect_reviews": sample_defects,
        "query": query,
    }


def knowledge_agent(query: str, project_root: Path = Path(".")) -> dict:
    rag = answer_with_rag(query, project_root=project_root)
    return {
        "agent": "Knowledge Agent",
        "citations": rag.get("citations", []),
        "grounded": rag.get("grounded", False),
        "answer": rag.get("answer", ""),
    }


def recommendation_agent(
    query: str,
    analyst_out: dict | None,
    class_out: dict | None,
    knowledge_out: dict | None,
) -> dict:
    evidence = {
        "data_analyst": analyst_out or {},
        "classification": class_out or {},
        "knowledge_rag": knowledge_out or {},
    }
    prompt = (
        "You are the Recommendation Agent for a Pakistani retail company.\n"
        "Synthesize ONLY the provided evidence into concise, actionable management recommendations.\n"
        "Preserve all policy citations like [Warranty_Policy.txt] and state exact PKR numbers.\n"
        "If policy evidence is missing for a claim, say so explicitly.\n\n"
        f"User Query: {query}\n"
        f"Evidence JSON:\n{json.dumps(evidence, indent=2)}"
    )
    client = genai.Client()
    resp = client.models.generate_content(
        model=CHAT_MODEL,
        contents=prompt,
        config={"temperature": 0.2},
    )
    return {
        "agent": "Recommendation Agent",
        "recommendation": (resp.text or "").strip(),
    }


def manager_agent(query: str, project_root: Path = Path(".")) -> dict:
    q_low = query.lower()
    client = genai.Client()
    route_prompt = (
        "Decide which specialist agents are needed for this retail query:\n"
        "- use_data_analyst: revenue, orders, monthly sales, top products\n"
        "- use_classification: reviews, complaints, defect rates, categories\n"
        "- use_knowledge: policies, refunds, warranty, replacement, catalog\n"
        "- use_recommendation: prioritize actions, investigate, improve operations\n\n"
        f"Query: {query}"
    )
    try:
        resp = client.models.generate_content(
            model=CHAT_MODEL,
            contents=route_prompt,
            config={
                "temperature": 0,
                "response_mime_type": "application/json",
                "response_schema": RoutingPlan,
            },
        )
        plan = RoutingPlan.model_validate_json(resp.text)
    except Exception:
        plan = RoutingPlan(
            use_data_analyst=any(k in q_low for k in ["revenue", "sales", "month", "order", "investigate"]),
            use_classification=any(k in q_low for k in ["defect", "complaint", "review", "investigate", "improve"]),
            use_knowledge=any(k in q_low for k in ["policy", "refund", "warranty", "replace", "earbuds", "catalog"]),
            use_recommendation=any(k in q_low for k in ["recommend", "investigate", "improve", "first"]),
            rationale="Keyword fallback routing.",
        )

    trace: list[str] = [f"Manager Agent -> {plan.rationale}"]
    analyst_out = classification_out = knowledge_out = rec_out = None

    if plan.use_data_analyst:
        trace.append("Delegating to Data Analyst Agent")
        analyst_out = data_analyst_agent(query, project_root)
    if plan.use_classification:
        trace.append("Delegating to Classification Agent")
        classification_out = classification_agent(query, project_root)
    if plan.use_knowledge:
        trace.append("Delegating to Knowledge Agent (RAG)")
        knowledge_out = knowledge_agent(query, project_root)
    if plan.use_recommendation or (analyst_out and classification_out):
        trace.append("Delegating to Recommendation Agent")
        rec_out = recommendation_agent(query, analyst_out, classification_out, knowledge_out)

    # Compose final response cleanly
    parts: list[str] = []
    if analyst_out and not rec_out:
        top_p = analyst_out["highest_revenue_product"]
        parts.append(
            f"Highest revenue product: **{top_p['name']}** (PKR {top_p['net_revenue_pkr']:,.0f}); "
            f"Total clean net revenue: **PKR {analyst_out['total_net_revenue_pkr']:,.0f}** across "
            f"{analyst_out['clean_orders']} orders."
        )
    if classification_out and not rec_out:
        top_d = classification_out.get("top_defect_product")
        if top_d:
            parts.append(
                f"Top defect complaint product: **{top_d['product']}** "
                f"({int(top_d['defects'])} defects, {top_d['defect_rate_pct']:.1f}% rate)."
            )
    if knowledge_out and not rec_out:
        parts.append(knowledge_out["answer"])
        if knowledge_out["citations"]:
            parts.append(f"Sources: {', '.join(knowledge_out['citations'])}")
    if rec_out:
        parts.append(rec_out["recommendation"])

    citations = sorted(set((knowledge_out or {}).get("citations", [])))
    return {
        "query": query,
        "trace": trace,
        "answer": "\n\n".join(parts).strip() or "No relevant evidence found.",
        "citations": citations,
        "agent_outputs": {
            "data_analyst": analyst_out,
            "classification": classification_out,
            "knowledge": knowledge_out,
            "recommendation": rec_out,
        },
    }


if __name__ == "__main__":
    queries = [
        "Which product generated the highest revenue?",
        "Which product received the most defect complaints?",
        "What is the company's refund policy?",
        "Which products should management investigate first?",
        "Can a customer replace defective earbuds after five days?",
        "Analyze customer complaints and recommend improvements based on company policies.",
    ]
    for q in queries:
        res = manager_agent(q)
        print("=" * 70)
        print("Q:", q)
        print("Trace:", " | ".join(res["trace"]))
        print(res["answer"])