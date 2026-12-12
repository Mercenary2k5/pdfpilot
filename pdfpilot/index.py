"""Hybrid index: BM25 (sparse) + normalised dense embeddings (cosine via dot product)."""
from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .chunker import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Keeps identifiers whole ("cve-2024-3094") AND adds their parts ("cve", "2024", "3094")."""
    out: list[str] = []
    for m in _TOKEN_RE.findall(text.lower()):
        out.append(m)
        if re.search(r"[-_.]", m):
            out.extend(re.split(r"[-_.]", m))
    return out


class HybridIndex:
    def __init__(self, embed_model: str, query_prefix: str = ""):
        self.embed_model = embed_model
        self.query_prefix = query_prefix
        self._model = None
        self.chunks: list[Chunk] = []
        self.emb: np.ndarray | None = None
        self.bm25 = None

    # ---- models -------------------------------------------------------
    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # lazy: heavy import

            self._model = SentenceTransformer(self.embed_model)
        return self._model

    def _embed(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(
            texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vecs, dtype=np.float32)

    # ---- building -----------------------------------------------------
    def _rebuild_bm25(self) -> None:
        from rank_bm25 import BM25Okapi

        self.bm25 = (
            BM25Okapi([tokenize(c.index_text) for c in self.chunks]) if self.chunks else None
        )

    def add_chunks(self, chunks: list[Chunk]) -> None:
        new = self._embed([c.index_text for c in chunks])
        self.emb = new if self.emb is None else np.vstack([self.emb, new])
        self.chunks += chunks
        self._rebuild_bm25()

    def remove_doc(self, doc: str) -> None:
        keep = [i for i, c in enumerate(self.chunks) if c.doc != doc]
        self.chunks = [self.chunks[i] for i in keep]
        self.emb = self.emb[keep] if (keep and self.emb is not None) else None
        self._rebuild_bm25()

    def docs(self) -> list[str]:
        return sorted({c.doc for c in self.chunks})

    # ---- search -------------------------------------------------------
    def _top(self, scores: np.ndarray, k: int, allowed: set[str] | None, positive_only=False):
        if allowed is not None:
            mask = np.array([c.doc in allowed for c in self.chunks])
            scores = np.where(mask, scores, -np.inf)
        order = np.argsort(-scores)[:k]
        return [
            (int(i), float(scores[i]))
            for i in order
            if np.isfinite(scores[i]) and (not positive_only or scores[i] > 0)
        ]

    def bm25_search(self, query: str, k: int, allowed: set[str] | None = None):
        if self.bm25 is None:
            return []
        scores = np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float64)
        return self._top(scores, k, allowed, positive_only=True)  # no lexical match -> no hit

    def dense_search(self, query: str, k: int, allowed: set[str] | None = None):
        if self.emb is None:
            return []
        q = self._embed([self.query_prefix + query])[0]
        return self._top(self.emb @ q, k, allowed)

    # ---- persistence --------------------------------------------------
    def save(self, directory: Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        (d / "chunks.json").write_text(json.dumps([asdict(c) for c in self.chunks]))
        (d / "meta.json").write_text(json.dumps({"embed_model": self.embed_model}))
        if self.emb is not None:
            np.save(d / "embeddings.npy", self.emb)
        elif (d / "embeddings.npy").exists():
            (d / "embeddings.npy").unlink()

    def load(self, directory: Path) -> None:
        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text())
        if meta["embed_model"] != self.embed_model:
            raise RuntimeError(
                f"Index was built with '{meta['embed_model']}' but EMBED_MODEL is "
                f"'{self.embed_model}'. Delete {d} or switch the model back."
            )
        self.chunks = [Chunk(**c) for c in json.loads((d / "chunks.json").read_text())]
        emb_path = d / "embeddings.npy"
        self.emb = np.load(emb_path) if emb_path.exists() else None
        self._rebuild_bm25()
