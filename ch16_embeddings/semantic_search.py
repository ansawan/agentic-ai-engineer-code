"""Chapter 16: semantic search. Run: python ch16_embeddings/semantic_search.py
For real meaning-based search: pip install sentence-transformers (downloads a small model once)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np
from common.embed import embed

DOCS = ["Reset your password from the login page.",
        "Our office is open 9 to 5, Monday to Friday.",
        "Refunds are processed within 7 business days."]


def search(query: str, docs=DOCS, k: int = 1):
    d, q = embed(docs), embed([query])[0]
    scores = d @ q
    idx = np.argsort(-scores)[:k]
    return [(docs[i], float(scores[i])) for i in idx]


if __name__ == "__main__":
    for q in ["I forgot my login password", "when are refunds paid"]:
        print(q, "->", search(q))
