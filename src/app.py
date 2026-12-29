import json
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from task1_analytics import run_task1
from task2_rag import answer_with_rag, build_or_load_vector_db
from task3_agents import manager_agent

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

st.set_page_config(page_title="PakRetail AI Intelligence", layout="wide")
st.html("""
<style>
  .block-container { padding-top: 2rem; max-width: 1200px; }
  div[data-testid="stMetric"] {
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 12px;
    padding: 0.75rem 1rem;
  }
</style>
""")
st.title("PakRetail AI Intelligence — Hackathon Demo")

metrics_path = ROOT / "outputs" / "metrics.json"
reviews_path = ROOT / "outputs" / "classified_reviews.csv"
charts_dir = ROOT / "outputs" / "charts"

with st.sidebar:
    st.header("Pipeline Controls")
    if st.button("Rebuild Vector DB (Task 2)"):
        with st.spinner("Indexing Knowledge Base..."):
            col = build_or_load_vector_db(ROOT, rebuild=True)
        st.success(f"Indexed {col.count()} chunks.")
    if st.button("Re-run Analytics (Task 1)"):
        with st.spinner("Running Task 1..."):
            run_task1(ROOT)
        st.success("Task 1 updated.")

tab1, tab2, tab3 = st.tabs(
    ["Task 1: Analytics & Reviews", "Task 2: Policy RAG", "Task 3: Multi-Agent Assistant"]
)

with tab1:
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        c1, c2, c3 = st.columns(3)
        c1.metric("Clean Orders", f"{metrics.get('clean_orders', 0):,}")
        c2.metric("Net Revenue (PKR)", f"{metrics.get('total_net_revenue_pkr', 0):,.0f}")
        c3.metric("Duplicates Removed", f"{metrics.get('duplicates_removed', 0)}")

        cols = st.columns(2)
        for idx, img_name in enumerate(
            [
                "top_products_revenue.png",
                "monthly_sales_trend.png",
                "review_categories.png",
                "defect_rates.png",
            ]
        ):
            img_path = charts_dir / img_name
            if img_path.exists():
                cols[idx % 2].image(str(img_path), use_container_width=True)

    if reviews_path.exists():
        st.subheader("Classified Reviews Sample")
        st.dataframe(pd.read_csv(reviews_path).head(50), use_container_width=True)

with tab2:
    q_rag = st.text_input("Ask a company policy question", "What is the company's refund policy?")
    if st.button("Query Knowledge Base"):
        out = answer_with_rag(q_rag, project_root=ROOT)
        st.write(out["answer"])
        st.caption(f"Citations: {', '.join(out['citations']) or 'None'}")

with tab3:
    examples = [
        "Which product generated the highest revenue?",
        "Which product received the most defect complaints?",
        "What is the company's refund policy?",
        "Which products should management investigate first?",
        "Can a customer replace defective earbuds after five days?",
        "Analyze customer complaints and recommend improvements based on company policies.",
    ]
    selected = st.selectbox("Example Hackathon Queries", examples)
    q_agent = st.text_input("Or type a custom query", value=selected)
    if st.button("Run Multi-Agent System"):
       with st.spinner("Routing across agents..."):
        st.session_state["agent_res"] = manager_agent(q_agent, project_root=ROOT)

res = st.session_state.get("agent_res")
if res:
    st.markdown("**Agent Routing Trace**")
    st.info(" -> ".join(res["trace"]))
    st.markdown("**Response**")
    st.write(res["answer"])
    if res.get("citations"):
        st.caption(f"Citations: {', '.join(res['citations'])}")