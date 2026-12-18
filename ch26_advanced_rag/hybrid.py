"""Chapter 26: hybrid search = BM25 keywords + vectors, merged with reciprocal rank fusion.
Run: python ch26_advanced_rag/hybrid.py "error E-4012"
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np
from rank_bm25 import BM25Okapi
from common.embed import embed

DOCS = ["Error E-4012 means the payment card was declined by the bank.",
        "If a payment fails, ask the customer to try another card.",
        "Our refund policy allows returns within 30 days.",
        "Error E-5001 appears when the server is under maintenance."]


def rrf(*ranked_lists, k=60):
    scores = {}
    for lst in ranked_lists:
        for rank, doc_id in enumerate(lst):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


def hybrid_search(query, docs=DOCS, k=3):
    bm25 = BM25Okapi([d.lower().split() for d in docs])
    bm25_ids = list(np.argsort(-bm25.get_scores(query.lower().split())))
    vector_ids = list(np.argsort(-(embed(docs) @ embed([query])[0])))
    return [docs[i] for i in rrf(bm25_ids, vector_ids)[:k]]


def rerank(query, candidates):
    """BASELINE reranker: plain word overlap, to show where reranking fits. It is not a real reranker:
    swap in a cross-encoder or a reranking API in production."""
    q = set(query.lower().split())
    return sorted(candidates, key=lambda c: -len(q & set(c.lower().split())))


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "what does error e-4012 mean"
    for d in rerank(q, hybrid_search(q)):
        print("-", d)
