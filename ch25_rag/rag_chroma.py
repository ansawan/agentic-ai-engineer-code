"""Chapter 25: the Chroma version of the RAG app shown in the book.
Needs: uv pip install chromadb sentence-transformers   Run: python ch25_rag/rag_chroma.py
Uses the shared helpers, so it also works in mock mode and with any backend."""
import re, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import chromadb
from rag import build_prompt
from common.llm import chat

CHUNKS = [("Employees get 20 days of paid leave per year.", "handbook.pdf p4"),
          ("Expense claims must be filed within 30 days.", "handbook.pdf p9"),
          ("Remote work is allowed up to 3 days a week.", "handbook.pdf p12"),
          ("The office canteen opens at 8 am.", "handbook.pdf p15")]      # a distractor


def collection(path=None, embedding_function=None):
    db = chromadb.PersistentClient(path=path) if path else chromadb.EphemeralClient()
    kw = {"embedding_function": embedding_function} if embedding_function else {}
    col = db.get_or_create_collection("handbook", **kw)
    col.upsert(documents=[c for c, _ in CHUNKS], metadatas=[{"source": s} for _, s in CHUNKS],
               ids=[s for _, s in CHUNKS])                                 # upsert: safe to run twice
    return col


def ask(col, question, k=2):
    r = col.query(query_texts=[question], n_results=k)
    hits = [{"text": d, "source": m["source"]} for d, m in zip(r["documents"][0], r["metadatas"][0])]
    answer = chat(build_prompt(question, hits))
    retrieved = {h["source"] for h in hits}
    cited = set(re.findall(r"handbook\.pdf p\d+", answer))
    return answer, hits, cited <= retrieved                               # every citation was retrieved


if __name__ == "__main__":
    try:
        from chromadb.utils import embedding_functions
        ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    except Exception:
        ef = None                                                          # Chroma's default embedder
    col = collection("rag_db", ef)
    for q in ("How many days can I work from home?", "What is the CEO's salary?"):
        answer, hits, ok = ask(col, q)
        print(q, "->", answer, "| citations match retrieval:", ok)
