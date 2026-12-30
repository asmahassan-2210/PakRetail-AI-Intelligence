# PakRetail AI Intelligence

An end-to-end retail AI analytics, RAG, and multi-agent decision-support platform built for a Pakistani PKR-based e-commerce operation. It combines automated sales/review analytics, a grounded policy knowledge base using ChromaDB and Gemini, a 5-agent orchestrator, and a polished Streamlit dashboard.

## LIVE DEMO
https://pakretail-ai-intelligence-qgnoepyacypry8knhlbrow.streamlit.app/

## Key Results
- **Clean Orders:** 5,000 (15 duplicate records removed)
- **Net Revenue:** PKR 36,022,565
- **Top Revenue Product:** Cooler (PKR 8,975,825)
- **Knowledge Base:** 6 indexed policy & catalog chunks in persistent ChromaDB with inline `[Filename.txt]` citations and explicit abstention for out-of-scope queries.

---

## Project Architecture

```text
Final Hackathon/
├── .github/workflows/ci.yml   # GitHub Actions CI pipeline (lint, syntax, output checks, pytest)
├── .streamlit/config.toml     # Custom dark theme configuration
├── data/
│   ├── Knowledge_Base/        # Company policy & catalog .txt files
│   ├── examples.csv           # Few-shot review classification examples
│   ├── orders.csv             # Raw order records (5,015 rows)
│   ├── products.csv           # Product catalog
│   └── reviews.csv            # Customer review text
├── outputs/
│   ├── charts/                # Generated Matplotlib visualizations
│   ├── chroma_db/             # Persistent ChromaDB vector store
│   ├── classified_reviews.csv # Categorized review predictions
│   └── metrics.json           # Aggregated revenue, order, and defect metrics
├── src/
│   ├── app.py                 # Streamlit interactive dashboard
│   ├── task1_analytics.py     # Data cleaning, PKR revenue analytics, review classification
│   ├── task2_rag.py           # Document chunking, Gemini embeddings, ChromaDB RAG pipeline
│   └── task3_agents.py        # 5-agent orchestrator with visible routing traces
├── .env                       # Local API keys & model IDs (gitignored)
├── .gitignore
├── README.md
└── requirements.txt
└── requirements.txt
```

## App Screenshots

### Screenshot 1
![App Screenshot 1](screenshots/FinalHackathonpic1.png)

### Screenshot 2
![App Screenshot 2](screenshots/FinalHackathonpic2.png)

### Screenshot 3
![App Screenshot 3](screenshots/FinalHackathonpic3.png)

### Screenshot 4
![App Screenshot 4](screenshots/FinalHackathonpic4.png)

### Screenshot 5
![App Screenshot 5](screenshots/finalHackathonpic5.png)
Features
1. Data Analytics & Review Classification (src/task1_analytics.py)
Cleans and deduplicates orders.csv and calculates net revenue in PKR.

Classifies customer reviews into 5 operational categories: Delivery, Product Defect, Billing, Order Fulfillment, and Positive Feedback.

Generates outputs/metrics.json, outputs/classified_reviews.csv, and 4 PNG charts (top_products_revenue.png, monthly_sales_trend.png, review_categories.png, defect_rates.png).

2. Policy RAG Pipeline (src/task2_rag.py)
Chunks all Knowledge_Base/*.txt documents with paragraph-aware overlap.

Embeds chunks using gemini-embedding-001 into a persistent ChromaDB store (outputs/chroma_db).

Answers policy queries strictly from retrieved context with inline source citations (e.g., [Warranty_Policy.txt], [Billing_Policy.txt]).

Explicitly abstains with an "insufficient information" response when the knowledge base lacks relevant evidence.

3. Multi-Agent System (src/task3_agents.py)
A Manager Agent routes user queries dynamically to specialist agents and displays the full routing trace:

Data Analyst Agent: Revenue, orders, monthly sales, and top-performing products.

Classification Agent: Complaint counts, review categories, and defect rankings.

Knowledge Agent (RAG): Grounded policy lookups and citations.

Recommendation Agent: Synthesizes exact PKR figures, complaint data, and policy citations into actionable management recommendations.

4. Interactive Streamlit Dashboard (src/app.py)
Tab 1 — Analytics & Reviews: KPI cards, generated charts, and classified review table.

Tab 2 — Policy RAG: Interactive policy Q&A with citation display.

Tab 3 — Multi-Agent Assistant: Example hackathon query selector, custom query input, session-persisted responses, and visible agent routing traces.

Sidebar Controls: One-click buttons to rebuild the ChromaDB vector store or re-run Task 1 analytics.

Tech Stack
Language & Analytics: Python 3.12/3.13, Pandas, NumPy, Matplotlib, Pydantic

LLM & Embeddings: Google Gemini API (gemini-3.5-flash-lite & gemini-embedding-001) via google-genai

Vector Database: ChromaDB (persistent local cosine similarity store)

UI & Deployment: Streamlit, Streamlit Community Cloud

CI/CD & Config: GitHub Actions, pytest, ruff, python-dotenv

Local Setup & Usage
Clone the repository

Bash
git clone [https://github.com/asmahassan-2210/](https://github.com/asmahassan-2210/)<your-repo-name>.git
cd "<your-repo-name>"
Create and activate a virtual environment

PowerShell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Configure environment variables
Create a .env file in the project root:

Code snippet
GEMINI_API_KEY=your_actual_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
Run the pipeline

PowerShell
python src/task1_analytics.py
python src/task2_rag.py
python src/task3_agents.py
Launch the Streamlit app

PowerShell
streamlit run src/app.py
Example Queries Tested
"Which product generated the highest revenue?"

"Which product received the most defect complaints?"

"What is the company's refund policy?"

"Which products should management investigate first?"

"Can a customer replace defective earbuds after five days?"

"Analyze customer complaints and recommend improvements based on company policies."

CI/CD & Deployment
Continuous Integration: .github/workflows/ci.yml automatically runs syntax checks (py_compile), linting (ruff), output artifact verification, and pytest on every push or pull request to main.

Continuous Deployment: Connected to Streamlit Community Cloud (src/app.py) with secrets configured via TOML (GEMINI_API_KEY, GEMINI_MODEL, GEMINI_EMBEDDING_MODEL). Every push to main triggers an automatic redeploy.