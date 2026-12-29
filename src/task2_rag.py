import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

CHAT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
COLLECTION_NAME = "hackathon_knowledge_base"


def find_kb_dir(project_root: Path) -> Path:
    candidates = [
        project_root / "data" / "Knowledge_Base",
        project_root / "data" / "Hackathon" / "Knowledge_Base",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("Knowledge_Base directory not found under data/.")


def chunk_documents(kb_dir: Path, chunk_size: int = 450, overlap: int = 80) -> list[dict]:
    chunks: list[dict] = []
    for path in sorted(kb_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue

        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        current = ""
        idx = 0

        for para in paragraphs:
            candidate = f"{current}\n\n{para}".strip() if current else para
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(
                        {
                            "id": f"{path.stem}_{idx}",
                            "source": path.name,
                            "chunk_index": idx,
                            "text": current,
                        }
                    )
                    idx += 1
                tail = current[-overlap:] if current and overlap > 0 else ""
                current = f"{tail}\n\n{para}".strip() if tail else para

        if current:
            chunks.append(
                {
                    "id": f"{path.stem}_{idx}",
                    "source": path.name,
                    "chunk_index": idx,
                    "text": current,
                }
            )
    return chunks


def embed_texts(client: genai.Client, texts: list[str]) -> list[list[float]]:
    vectors: list[list[float]] = []
    batch_size = 32
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = client.models.embed_content(model=EMBED_MODEL, contents=batch)
        for emb in resp.embeddings:
            vectors.append(list(emb.values))
    return vectors


def build_or_load_vector_db(
    project_root: Path = Path("."), rebuild: bool = False
) -> chromadb.Collection:
    persist_dir = project_root / "outputs" / "chroma_db"
    persist_dir.mkdir(parents=True, exist_ok=True)

    chroma_client = chromadb.PersistentClient(path=str(persist_dir))
    if rebuild:
        try:
            chroma_client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    if collection.count() > 0 and not rebuild:
        return collection

    kb_dir = find_kb_dir(project_root)
    chunks = chunk_documents(kb_dir)
    if not chunks:
        raise ValueError(f"No chunks created from {kb_dir}")

    client = genai.Client()
    embeddings = embed_texts(client, [c["text"] for c in chunks])

    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=embeddings,
        metadatas=[{"source": c["source"], "chunk_index": c["chunk_index"]} for c in chunks],
    )
    return collection


def retrieve_context(
    question: str,
    project_root: Path = Path("."),
    top_k: int = 4,
    max_distance: float = 0.65,
) -> list[dict]:
    collection = build_or_load_vector_db(project_root=project_root, rebuild=False)
    client = genai.Client()
    q_emb = embed_texts(client, [question])[0]

    res = collection.query(
        query_embeddings=[q_emb],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    hits: list[dict] = []
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    for doc, meta, dist in zip(docs, metas, dists):
        if dist <= max_distance:
            hits.append(
                {
                    "source": meta.get("source", "unknown"),
                    "distance": float(dist),
                    "text": doc,
                }
            )
    return hits


def answer_with_rag(question: str, project_root: Path = Path(".")) -> dict:
    hits = retrieve_context(question=question, project_root=project_root)
    if not hits:
        return {
            "question": question,
            "answer": "Insufficient information in the company knowledge base to answer this question.",
            "citations": [],
            "grounded": False,
        }

    context_block = "\n\n".join(
        f"[{h['source']} | dist={h['distance']:.3f}]\n{h['text']}" for h in hits
    )
    prompt = (
        "Answer the user's question ONLY using the provided company documents.\n"
        "Cite sources inline as [Filename.txt].\n"
        "If the documents do not contain enough information to answer accurately, "
        "state clearly that there is insufficient information.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}"
    )

    client = genai.Client()
    resp = client.models.generate_content(
        model=CHAT_MODEL,
        contents=prompt,
        config={"temperature": 0.1},
    )
    citations = sorted({h["source"] for h in hits})
    return {
        "question": question,
        "answer": (resp.text or "").strip(),
        "citations": citations,
        "grounded": True,
        "retrieved": hits,
    }


if __name__ == "__main__":
    col = build_or_load_vector_db(rebuild=True)
    print(f"Indexed {col.count()} chunks into ChromaDB.")
    for q in [
        "What is the company's refund policy?",
        "Can a customer replace defective earbuds after five days?",
        "What is our tax treaty status with Mars?",
    ]:
        out = answer_with_rag(q)
        print("\nQ:", q)
        print("Citations:", out["citations"])
        print("A:", out["answer"])