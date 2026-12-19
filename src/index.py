"""Build and load the retrieval index: dense vectors (fastembed, local ONNX) and BM25.

Run as a module to build the index:  python -m src.index
Artifacts go to .index/ (git-ignored): chunks.json, embeddings.npy, meta.json.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from src.config import ROOT, load_config
from src.ingest import ingest_corpus

INDEX_DIR = ROOT / ".index"
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i if in is it its my of on or "
    "our so that the this to was what when where which who why will with you your me "
    "about any there their they have has not no yes get got".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase tokens. Keeps identifiers such as e-4021, nw-r200-eu and v2.3 whole."""
    return TOKEN_RE.findall(text.lower())


def content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1}


class Embedder:
    """Dense embeddings via fastembed (ONNX, CPU). Queries get the model's query prefix."""

    def __init__(self, model_name: str):
        from fastembed import TextEmbedding
        self.model_name = model_name
        self._model = TextEmbedding(model_name)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        vecs = np.array(list(self._model.embed(texts)), dtype=np.float32)
        return _normalize(vecs)

    def embed_query(self, text: str) -> np.ndarray:
        vecs = np.array(list(self._model.query_embed([text])), dtype=np.float32)
        return _normalize(vecs)[0]


class Reranker:
    """Cross-encoder relevance scores (fastembed, ONNX, CPU). Higher is more relevant."""

    def __init__(self, model_name: str):
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        self.model_name = model_name
        self._model = TextCrossEncoder(model_name)

    def score(self, query: str, docs: list[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, docs)]


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.clip(norms, 1e-12, None)


def passage_text(chunk: dict[str, Any]) -> str:
    return f"{chunk['title']}. {chunk['section_title']}. {chunk['chunk_text']}"


@lru_cache(maxsize=4)
def get_embedder(model_name: str) -> Embedder:
    return Embedder(model_name)


@lru_cache(maxsize=4)
def get_reranker(model_name: str) -> Reranker:
    return Reranker(model_name)


@dataclass
class Index:
    chunks: list[dict[str, Any]]
    embeddings: np.ndarray
    bm25: BM25Okapi
    embedding_model: str

    @classmethod
    def build(cls, cfg: dict, *, index_dir: Path = INDEX_DIR, chunks: list | None = None,
              embedder: Embedder | None = None) -> "Index":
        chunks = chunks if chunks is not None else ingest_corpus(cfg)
        model_name = cfg["embedding"]["dense_model"]
        embedder = embedder or get_embedder(model_name)
        embeddings = embedder.embed_passages([passage_text(c) for c in chunks])
        index_dir.mkdir(parents=True, exist_ok=True)
        (index_dir / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
        np.save(index_dir / "embeddings.npy", embeddings)
        (index_dir / "meta.json").write_text(json.dumps({
            "embedding_model": model_name,
            "chunks": len(chunks),
            "chunking": cfg["chunking"],
        }, indent=2), encoding="utf-8")
        return cls._from_parts(chunks, embeddings, model_name)

    @classmethod
    def load(cls, index_dir: Path = INDEX_DIR) -> "Index":
        meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
        chunks = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
        embeddings = np.load(index_dir / "embeddings.npy")
        return cls._from_parts(chunks, embeddings, meta["embedding_model"])

    @classmethod
    def _from_parts(cls, chunks, embeddings, model_name) -> "Index":
        bm25 = BM25Okapi([tokenize(passage_text(c)) for c in chunks])
        return cls(chunks=chunks, embeddings=embeddings, bm25=bm25, embedding_model=model_name)

    def tier_mask(self, allowed_tiers: set[str], product: str | None = None) -> np.ndarray:
        """Hard filter applied before any scoring: tier (and optional product)."""
        mask = np.array([c["access_tier"] in allowed_tiers for c in self.chunks], dtype=bool)
        if product:
            mask &= np.array([c["product"] == product for c in self.chunks], dtype=bool)
        return mask


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build the retrieval index")
    parser.add_argument("--config", default=str(ROOT / "config" / "versions.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config, allow_null=True)  # building does not need locked values
    idx = Index.build(cfg)
    print(f"Indexed {len(idx.chunks)} chunks with {idx.embedding_model} into {INDEX_DIR}")
