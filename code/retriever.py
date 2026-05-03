"""Hybrid retrieval (BM25 + dense embeddings via reciprocal rank fusion).

Why hybrid?
-----------
Sparse BM25 wins on rare keywords and exact phrase matches (product names,
error codes, "VISA", "LTI"). Dense embeddings win on semantic paraphrasing
("my conversation has private info" vs corpus title "delete or rename a
conversation"). Combining both via Reciprocal Rank Fusion (RRF) consistently
beats either method alone on heterogeneous FAQ-style corpora.

Per-company indexes prevent cross-domain leakage. Embeddings + BM25 state are
cached to `data/index/<company>/` so subsequent runs are instant.
"""
from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from rank_bm25 import BM25Okapi

from schemas import CorpusChunk

# Lazy import sentence_transformers — heavy and only needed at index build time.


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


@dataclass
class CompanyIndex:
    company: str
    chunks: List[CorpusChunk]
    bm25: BM25Okapi
    embeddings: np.ndarray  # shape (N, D)


class HybridRetriever:
    """Per-company hybrid retriever with disk caching."""

    def __init__(
        self,
        cache_dir: Path,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_model_name = embedding_model_name
        self._embedder = None  # lazily loaded
        self.indexes: Dict[str, CompanyIndex] = {}

    def _embedder_lazy(self):
        if self._embedder is None:
            import os

            # Force CPU: torch wheels ship with CUDA libs that may not match the
            # host GPU. Embedding 6k tiny chunks on CPU is < 1 minute anyway.
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(
                self.embedding_model_name, device="cpu"
            )
        return self._embedder

    def _cache_paths(self, company: str) -> tuple[Path, Path]:
        comp_dir = self.cache_dir / company.lower()
        comp_dir.mkdir(parents=True, exist_ok=True)
        return comp_dir / "chunks_bm25.pkl", comp_dir / "embeddings.npy"

    def build_or_load(self, shards: Dict[str, List[CorpusChunk]]) -> None:
        """Build indexes for each company shard, using cached files if present."""
        for company, chunks in shards.items():
            chunks_path, emb_path = self._cache_paths(company)
            if chunks_path.exists() and emb_path.exists():
                with open(chunks_path, "rb") as f:
                    cached_chunks, bm25 = pickle.load(f)
                # Cache invalidation: if chunk count changed, rebuild.
                if len(cached_chunks) == len(chunks):
                    embeddings = np.load(emb_path)
                    self.indexes[company] = CompanyIndex(
                        company=company,
                        chunks=cached_chunks,
                        bm25=bm25,
                        embeddings=embeddings,
                    )
                    continue
            # Build from scratch
            tokenized = [_tokenize(c.text) for c in chunks]
            bm25 = BM25Okapi(tokenized)
            embedder = self._embedder_lazy()
            texts = [c.text for c in chunks]
            embeddings = embedder.encode(
                texts,
                batch_size=64,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            ).astype(np.float32)
            with open(chunks_path, "wb") as f:
                pickle.dump((chunks, bm25), f)
            np.save(emb_path, embeddings)
            self.indexes[company] = CompanyIndex(
                company=company, chunks=chunks, bm25=bm25, embeddings=embeddings
            )

    def search(
        self,
        query: str,
        company: str,
        top_k: int = 5,
        candidate_k: int = 20,
        rrf_k: int = 60,
    ) -> List[CorpusChunk]:
        """Hybrid search within a single company's shard.

        RRF formula: score(d) = sum_over_rankers( 1 / (k + rank(d)) )
        with rank starting at 1. We take top candidate_k from each ranker and
        fuse, then return the top_k.
        """
        idx = self.indexes.get(company)
        if idx is None or not idx.chunks:
            return []

        # 1. BM25
        tokens = _tokenize(query)
        bm25_scores = idx.bm25.get_scores(tokens) if tokens else np.zeros(len(idx.chunks))
        bm25_top = np.argsort(-bm25_scores)[: candidate_k]

        # 2. Dense
        embedder = self._embedder_lazy()
        q_emb = embedder.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0].astype(np.float32)
        dense_scores = idx.embeddings @ q_emb  # cosine since both are normalized
        dense_top = np.argsort(-dense_scores)[: candidate_k]

        # 3. Reciprocal Rank Fusion
        fused: Dict[int, float] = {}
        for rank, docid in enumerate(bm25_top, start=1):
            fused[int(docid)] = fused.get(int(docid), 0.0) + 1.0 / (rrf_k + rank)
        for rank, docid in enumerate(dense_top, start=1):
            fused[int(docid)] = fused.get(int(docid), 0.0) + 1.0 / (rrf_k + rank)

        ordered = sorted(fused.items(), key=lambda kv: -kv[1])[:top_k]
        out: List[CorpusChunk] = []
        for docid, score in ordered:
            chunk = idx.chunks[docid].model_copy(update={"score": float(score)})
            out.append(chunk)
        return out


__all__ = ["HybridRetriever", "CompanyIndex"]
