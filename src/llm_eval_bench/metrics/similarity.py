"""Semantic similarity: sentence-transformers (MiniLM) if installed, else lexical Jaccard."""
from __future__ import annotations
from .exact_match import normalize

_model = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def semantic_similarity(prediction: str, reference: str) -> float:
    try:
        from sentence_transformers import util
        m = _get_model()
        emb = m.encode([prediction, reference])
        return float(util.cos_sim(emb[0], emb[1]).item())
    except Exception:
        a, b = set(normalize(prediction).split()), set(normalize(reference).split())
        return len(a & b) / len(a | b) if a and b else 0.0
