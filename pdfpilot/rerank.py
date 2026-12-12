"""Cross-encoder re-ranking: scores (query, passage) jointly, far more precise than bi-encoders."""
from __future__ import annotations

import numpy as np

from .chunker import Chunk


class Reranker:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder  # lazy: heavy import

            self._model = CrossEncoder(self.model_name, max_length=512)
        return self._model

    def rerank(self, query: str, chunks: list[Chunk], top_k: int) -> list[tuple[int, float]]:
        """Returns [(position_in_input, score)] best-first."""
        if not chunks:
            return []
        scores = np.asarray(
            self.model.predict([(query, c.index_text) for c in chunks], batch_size=16)
        )
        order = np.argsort(-scores)[:top_k]
        return [(int(i), float(scores[i])) for i in order]
