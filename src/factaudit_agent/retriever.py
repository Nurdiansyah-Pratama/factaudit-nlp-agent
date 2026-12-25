"""Two-Stage Hybrid Retrieval: BM25Okapi (lexical) + Dense Semantic Embeddings (Transformer or Cloud Subword Cosine) + RRF."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize

from .corpus import EvidenceChunk, KnowledgeBase
from .preprocessing import content_keywords, tokenize_bm25


CLOUD_LIGHTWEIGHT_EMBEDDER = "char-word-cosine"


@dataclass
class RetrievedEvidence:
    chunk: EvidenceChunk
    rank: int
    bm25_score: float
    dense_score: float
    rrf_score: float
    lexical_overlap: float
    mode: str


class HybridRetriever:
    """Retrieves ranked evidence passages via BM25, Dense/Subword Embeddings, or Hybrid RRF."""

    def __init__(
        self,
        kb: KnowledgeBase,
        embedding_model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        rrf_k: int = 60,
        bm25_weight: float = 0.45,
        dense_weight: float = 0.55,
    ) -> None:
        self.kb = kb
        self.embedding_model_name = embedding_model_name
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight

        self._embedder = None
        self._tfidf_union: Optional[FeatureUnion] = None
        self._tfidf_matrix = None
        self._bm25: Optional[BM25Okapi] = None
        self._chunk_embeddings: Optional[np.ndarray] = None
        self._chunk_keywords: List[set[str]] = []
        self.use_lightweight = embedding_model_name == CLOUD_LIGHTWEIGHT_EMBEDDER
        self.rebuild_index()

    def _ensure_embedder(self):
        if self.use_lightweight:
            return None
        if self._embedder is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._embedder = SentenceTransformer(self.embedding_model_name)
            except ImportError:
                self.use_lightweight = True
                return None
        return self._embedder

    def rebuild_index(self) -> None:
        """Build BM25 lexical index and Dense/Subword semantic matrix over current KB chunks."""
        texts = [f"{c.doc_title}. {c.section}. {c.text}" for c in self.kb.chunks]
        tokenized_corpus = [tokenize_bm25(t) for t in texts]
        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None
        self._chunk_keywords = [content_keywords(t) for t in texts]

        if not texts:
            self._chunk_embeddings = None
            self._tfidf_matrix = None
            return

        embedder = self._ensure_embedder()
        if self.use_lightweight or embedder is None:
            self._tfidf_union = FeatureUnion(
                [
                    ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                    ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
                ]
            )
            self._tfidf_matrix = normalize(self._tfidf_union.fit_transform(texts))
            self._chunk_embeddings = None
        else:
            embs = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            self._chunk_embeddings = np.asarray(embs, dtype=np.float32)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        mode: str = "hybrid",
    ) -> List[RetrievedEvidence]:
        if not self.kb.chunks:
            return []

        n = len(self.kb.chunks)
        q_tokens = tokenize_bm25(query)
        q_kw = content_keywords(query)

        # Stage 1: BM25 lexical scores
        if self._bm25 is not None and q_tokens:
            bm25_raw = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float32)
        else:
            bm25_raw = np.zeros(n, dtype=np.float32)

        # Stage 2: Dense semantic cosine similarity (Transformer or Cloud Subword Cosine)
        if self.use_lightweight or self._chunk_embeddings is None:
            if self._tfidf_union is not None and self._tfidf_matrix is not None:
                q_vec = normalize(self._tfidf_union.transform([query]))
                dense_raw = (self._tfidf_matrix @ q_vec.T).toarray().ravel().astype(np.float32)
            else:
                dense_raw = np.zeros(n, dtype=np.float32)
        else:
            embedder = self._ensure_embedder()
            q_emb = np.asarray(
                embedder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0],
                dtype=np.float32,
            )
            dense_raw = self._chunk_embeddings @ q_emb

        bm25_order = np.argsort(-bm25_raw)
        dense_order = np.argsort(-dense_raw)

        bm25_ranks: Dict[int, int] = {int(idx): r + 1 for r, idx in enumerate(bm25_order)}
        dense_ranks: Dict[int, int] = {int(idx): r + 1 for r, idx in enumerate(dense_order)}

        fused_scores = np.zeros(n, dtype=np.float32)
        for i in range(n):
            if mode == "bm25":
                fused_scores[i] = float(bm25_raw[i])
            elif mode == "dense":
                fused_scores[i] = float(dense_raw[i])
            else:
                rrf_b = self.bm25_weight / (self.rrf_k + bm25_ranks[i]) if bm25_raw[i] > 0 else 0.0
                rrf_d = self.dense_weight / (self.rrf_k + dense_ranks[i]) if dense_raw[i] > 0 else 0.0
                fused_scores[i] = rrf_b + rrf_d

        final_order = np.argsort(-fused_scores)[: min(top_k, n)]
        results: List[RetrievedEvidence] = []
        for rank_idx, idx in enumerate(final_order, start=1):
            i = int(idx)
            overlap = (len(q_kw & self._chunk_keywords[i]) / max(1, len(q_kw))) if q_kw else 0.0
            results.append(
                RetrievedEvidence(
                    chunk=self.kb.chunks[i],
                    rank=rank_idx,
                    bm25_score=round(float(bm25_raw[i]), 4),
                    dense_score=round(float(dense_raw[i]), 4),
                    rrf_score=round(float(fused_scores[i]), 6),
                    lexical_overlap=round(float(overlap), 4),
                    mode=mode,
                )
            )
        return results
