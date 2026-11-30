"""Persistent RAG store: Sentence-Transformers embeddings in ChromaDB.

Each record is tagged with run_id, paper_id, kind (abstract | chunk | figure),
section and page so retrieval can be scoped to a run and cited precisely.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

log = logging.getLogger(__name__)

EmbedFn = Callable[[Sequence[str]], list[list[float]]]


class Embedder:
    """Lazy-loading sentence-transformers wrapper (model loads on first use)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                log.info("Loading embedding model %s", self.model_name)
                self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = self._load().encode(list(texts), batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=float).tolist()


class VectorStore:
    COLLECTION = "scidiscovery"

    def __init__(self, persist_dir: str | Path, embed_fn: Optional[EmbedFn] = None) -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(persist_dir), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.col = self.client.get_or_create_collection(self.COLLECTION, metadata={"hnsw:space": "cosine"})
        self.embed = embed_fn or Embedder()

    def add(self, ids: list[str], texts: list[str], metadatas: list[dict]) -> int:
        if not ids:
            return 0
        clean_meta = [{k: (v if isinstance(v, (str, int, float, bool)) else str(v)) for k, v in m.items() if v is not None}
                      for m in metadatas]
        n = 0
        for i in range(0, len(ids), 64):
            sl = slice(i, i + 64)
            self.col.upsert(ids=ids[sl], documents=texts[sl], metadatas=clean_meta[sl], embeddings=self.embed(texts[sl]))
            n += len(ids[sl])
        return n

    def query(self, text: str, k: int = 8, run_id: str | None = None, kind: str | None = None,
              paper_id: str | None = None) -> list[dict]:
        conds = []
        if run_id:
            conds.append({"run_id": run_id})
        if kind:
            conds.append({"kind": kind})
        if paper_id:
            conds.append({"paper_id": paper_id})
        where = None if not conds else (conds[0] if len(conds) == 1 else {"$and": conds})
        if self.col.count() == 0:
            return []
        res = self.col.query(query_embeddings=self.embed([text]), n_results=k, where=where,
                             include=["documents", "metadatas", "distances"])
        out = []
        for i in range(len(res["ids"][0])):
            out.append({
                "id": res["ids"][0][i],
                "text": res["documents"][0][i],
                "metadata": res["metadatas"][0][i],
                "score": 1.0 - float(res["distances"][0][i]),
            })
        return out

    def similarity(self, a: str, b_texts: list[str]) -> list[float]:
        """Cosine similarity between a and each of b_texts (embeddings are normalised)."""
        if not b_texts:
            return []
        vecs = np.asarray(self.embed([a] + list(b_texts)))
        va, vb = vecs[0], vecs[1:]
        denom = np.linalg.norm(vb, axis=1) * (np.linalg.norm(va) or 1.0)
        return (vb @ va / np.where(denom == 0, 1, denom)).tolist()

    def count(self, run_id: str | None = None) -> int:
        if not run_id:
            return self.col.count()
        return len(self.col.get(where={"run_id": run_id}, include=[])["ids"])

    def delete_run(self, run_id: str) -> None:
        self.col.delete(where={"run_id": run_id})
