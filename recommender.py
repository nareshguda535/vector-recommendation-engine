"""Embedding-based recommender.

Embedding engines, best available wins and is reported:
  1. sentence-transformers (all-MiniLM-L6-v2) — real semantic embeddings
  2. TF-IDF fallback (scikit-learn) — still a genuine vector-space model

Nearest-neighbour search uses FAISS (IndexFlatIP over normalised vectors =
cosine similarity) when installed, else an equivalent numpy search.
Recommendations blend item-to-profile similarity with a tag-overlap hybrid
score, and exclude items already in the user's profile.
"""
from __future__ import annotations

import numpy as np


def embed_texts(texts: list[str]) -> tuple[np.ndarray, str]:
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("all-MiniLM-L6-v2")
        vecs = model.encode(texts, normalize_embeddings=True)
        return np.asarray(vecs, dtype="float32"), "sentence-transformers (all-MiniLM-L6-v2)"
    except Exception:
        from sklearn.feature_extraction.text import TfidfVectorizer

        vecs = TfidfVectorizer(stop_words="english").fit_transform(texts).toarray()
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (vecs / norms).astype("float32"), "TF-IDF fallback vectors"


class Recommender:
    def __init__(self, items: list[dict]) -> None:
        self.items = items
        self.vectors, self.embedding_engine = embed_texts([it["text"] for it in items])
        self.search_engine = "numpy cosine"
        self._index = None
        try:
            import faiss

            self._index = faiss.IndexFlatIP(self.vectors.shape[1])
            self._index.add(self.vectors)
            self.search_engine = "FAISS IndexFlatIP"
        except Exception:
            self._index = None

    def _similarities(self, profile_vec: np.ndarray) -> np.ndarray:
        if self._index is not None:
            # FAISS returns ranked results; rebuild a full similarity vector.
            sims, idx = self._index.search(
                profile_vec.reshape(1, -1).astype("float32"), len(self.items)
            )
            full = np.zeros(len(self.items), dtype="float32")
            for s, i in zip(sims[0], idx[0]):
                full[i] = s
            return full
        return self.vectors @ profile_vec

    def recommend(self, profile_ids: list[int], k: int = 5) -> list[tuple[dict, float]]:
        profile_vec = self.vectors[profile_ids].mean(axis=0)
        norm = np.linalg.norm(profile_vec)
        if norm:
            profile_vec = profile_vec / norm
        sims = self._similarities(profile_vec.astype("float32"))

        profile_tags = set()
        for pid in profile_ids:
            profile_tags.update(self.items[pid]["tags"])

        scored = []
        for item in self.items:
            if item["id"] in profile_ids:
                continue
            overlap = len(profile_tags & set(item["tags"])) / max(len(profile_tags), 1)
            hybrid = 0.8 * float(sims[item["id"]]) + 0.2 * overlap
            scored.append((item, hybrid))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:k]
