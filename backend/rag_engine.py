"""Hybrid RAG Engine: BM25 lexical search + TF-IDF/SVD Dense Vector Similarity + RRF Fusion."""
from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


class HybridRAGEngine:
    """In-memory hybrid index rebuilt cleanly from SQLite chunks."""

    def __init__(self) -> None:
        self.chunks: List[Dict[str, Any]] = []
        self.bm25: Optional[BM25Okapi] = None
        self.tfidf: Optional[TfidfVectorizer] = None
        self.svd: Optional[TruncatedSVD] = None
        self.dense_matrix: Optional[np.ndarray] = None
        self.sparse_matrix = None

    def build_index(self, chunks: List[Dict[str, Any]]) -> None:
        self.chunks = chunks
        if not chunks:
            self.bm25 = None
            self.tfidf = None
            self.svd = None
            self.dense_matrix = None
            self.sparse_matrix = None
            return

        corpus = [c["content"] for c in chunks]
        tokenized = [_tokenize(doc) or ["empty"] for doc in corpus]
        self.bm25 = BM25Okapi(tokenized)

        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=6000)
        self.sparse_matrix = self.tfidf.fit_transform(corpus)

        n_samples, n_features = self.sparse_matrix.shape
        n_comp = min(64, max(2, min(n_samples - 1, n_features - 1)))
        if n_samples >= 3 and n_features >= 3 and n_comp >= 2:
            self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
            self.dense_matrix = self.svd.fit_transform(self.sparse_matrix)
        else:
            self.svd = None
            self.dense_matrix = self.sparse_matrix.toarray()

    def search(
        self,
        query: str,
        top_k: int = 4,
        doc_id: Optional[int] = None,
        rrf_k: int = 60,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if not self.chunks or self.bm25 is None or self.tfidf is None:
            return {"results": [], "latency_ms": 0.0}

        q_tokens = _tokenize(query) or ["empty"]
        bm25_scores = np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float64)

        q_sparse = self.tfidf.transform([query])
        if self.svd is not None and self.dense_matrix is not None:
            q_dense = self.svd.transform(q_sparse)
            dense_scores = cosine_similarity(q_dense, self.dense_matrix)[0]
        else:
            dense_scores = cosine_similarity(q_sparse, self.sparse_matrix)[0]

        # Also blend sparse cosine with dense LSA so exact technical terms stay sharp
        sparse_scores = cosine_similarity(q_sparse, self.sparse_matrix)[0]
        vec_scores = 0.55 * dense_scores + 0.45 * sparse_scores

        valid_indices = [
            i for i, ch in enumerate(self.chunks) if doc_id is None or ch["doc_id"] == doc_id
        ]
        if not valid_indices:
            return {"results": [], "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3)}

        bm25_ranked = sorted(valid_indices, key=lambda i: bm25_scores[i], reverse=True)
        vec_ranked = sorted(valid_indices, key=lambda i: vec_scores[i], reverse=True)

        bm25_rank_map = {idx: rank + 1 for rank, idx in enumerate(bm25_ranked)}
        vec_rank_map = {idx: rank + 1 for rank, idx in enumerate(vec_ranked)}

        scored: List[tuple[int, float]] = []
        for idx in valid_indices:
            # Skip completely zero-signal chunks if anything matched
            rrf_score = (1.0 / (rrf_k + bm25_rank_map[idx])) + (1.0 / (rrf_k + vec_rank_map[idx]))
            signal = float(bm25_scores[idx]) + float(vec_scores[idx])
            scored.append((idx, rrf_score + 0.02 * signal))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        top_items = []
        for idx, fused_score in scored[:top_k]:
            ch = self.chunks[idx]
            top_items.append(
                {
                    "chunk_id": ch["id"],
                    "doc_id": ch["doc_id"],
                    "doc_title": ch["doc_title"],
                    "source_type": ch["source_type"],
                    "page_num": ch["page_num"],
                    "content": ch["content"],
                    "redacted_content": ch["redacted_content"],
                    "bm25_score": round(float(bm25_scores[idx]), 4),
                    "vector_score": round(float(vec_scores[idx]), 4),
                    "rrf_score": round(float(fused_score), 5),
                }
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {"results": top_items, "latency_ms": latency_ms}
