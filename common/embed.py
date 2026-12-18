"""Embeddings with a no-download fallback.

If sentence-transformers is installed (pip install sentence-transformers) and can download
its model, real embeddings are used. Otherwise a simple hashing embedder is used so that
every example still runs offline. Hashing works on shared words, not meaning, so use real
embeddings to see true semantic search.
"""
from __future__ import annotations
import hashlib, re
import numpy as np

_model = None
DIM = 384


def _hash_embed(texts):
    vecs = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        words = re.findall(r"[a-z0-9]+", t.lower())
        grams = words + [a + "_" + b for a, b in zip(words, words[1:])]
        for g in grams:
            h = int(hashlib.md5(g.encode()).hexdigest(), 16)
            vecs[i, h % DIM] += 1.0 if (h >> 8) % 2 else -1.0
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.maximum(norms, 1e-9)


def embed(texts: list[str]) -> np.ndarray:
    """Returns normalised vectors (so dot product = cosine similarity)."""
    global _model
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer("all-MiniLM-L6-v2")
        except Exception:
            _model = False
    if _model:
        return np.asarray(_model.encode(texts, normalize_embeddings=True), dtype=np.float32)
    return _hash_embed(texts)
