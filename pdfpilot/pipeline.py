"""End-to-end pipeline: ingest -> (BM25 + dense) -> RRF -> cross-encoder rerank -> LLM answer."""
from __future__ import annotations

import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import pymupdf as fitz

from . import config as cfg
from .chunker import Chunk, chunk_blocks
from .fusion import rrf
from .index import HybridIndex
from .llm import generate_answer
from .parser import parse_pdf
from .rerank import Reranker

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


class PDFPilot:
    def __init__(self, data_dir: Path = cfg.DATA_DIR):
        self.pdf_dir = Path(data_dir) / "pdfs"
        self.index_dir = Path(data_dir) / "index"
        self.pdf_dir.mkdir(parents=True, exist_ok=True)
        self.index = HybridIndex(cfg.EMBED_MODEL, cfg.QUERY_PREFIX)
        if (self.index_dir / "chunks.json").exists():
            self.index.load(self.index_dir)
        self.reranker = Reranker(cfg.RERANK_MODEL)

    # ---- ingestion ----------------------------------------------------
    def ingest(self, pdf_path: str | Path, ocr: bool = True) -> int:
        src = Path(pdf_path)
        dest = self.pdf_dir / src.name
        if src.resolve() != dest.resolve():
            shutil.copy(src, dest)
        if src.name in self.index.docs():  # re-ingest = replace
            self.index.remove_doc(src.name)
        chunks = chunk_blocks(src.name, parse_pdf(str(dest), ocr=ocr))
        if chunks:
            self.index.add_chunks(chunks)
        self.index.save(self.index_dir)
        return len(chunks)

    def delete(self, doc: str) -> None:
        self.index.remove_doc(doc)
        self.index.save(self.index_dir)
        (self.pdf_dir / doc).unlink(missing_ok=True)

    # ---- retrieval ----------------------------------------------------
    def retrieve(self, query: str, mode: str = "hybrid_rerank", top_k: int = 6,
                 docs: list[str] | None = None) -> tuple[list[Hit], dict]:
        assert mode in MODES, f"mode must be one of {MODES}"
        idx = self.index
        t: dict = {}
        allowed = set(docs) if docs else None
        pool = cfg.CANDIDATES_PER_RETRIEVER
        t_all = time.perf_counter()

        if mode == "bm25":
            t0 = time.perf_counter()
            res = idx.bm25_search(query, top_k, allowed)
            t["bm25_ms"] = _ms(t0)
            hits = [Hit(idx.chunks[i], s, bm25_rank=r) for r, (i, s) in enumerate(res, 1)]
        elif mode == "dense":
            t0 = time.perf_counter()
            res = idx.dense_search(query, top_k, allowed)
            t["dense_ms"] = _ms(t0)
            hits = [Hit(idx.chunks[i], s, dense_rank=r) for r, (i, s) in enumerate(res, 1)]
        else:
            t0 = time.perf_counter()
            bm = idx.bm25_search(query, pool, allowed)
            t["bm25_ms"] = _ms(t0)
            t0 = time.perf_counter()
            de = idx.dense_search(query, pool, allowed)
            t["dense_ms"] = _ms(t0)

            t0 = time.perf_counter()
            fused = rrf([[i for i, _ in bm], [i for i, _ in de]], k=cfg.RRF_K)
            t["fusion_ms"] = _ms(t0)
            bm_rank = {i: r for r, (i, _) in enumerate(bm, 1)}
            de_rank = {i: r for r, (i, _) in enumerate(de, 1)}

            def make(i, score):
                return Hit(idx.chunks[i], score, bm_rank.get(i), de_rank.get(i))

            if mode == "hybrid":
                hits = [make(i, s) for i, s in fused[:top_k]]
            else:
                cand = fused[: cfg.RERANK_POOL]
                t0 = time.perf_counter()
                ranked = self.reranker.rerank(query, [idx.chunks[i] for i, _ in cand], top_k)
                t["rerank_ms"] = _ms(t0)
                hits = [make(cand[pos][0], score) for pos, score in ranked]

        t["retrieval_ms"] = _ms(t_all)
        return hits, t

    def answer(self, query: str, mode: str = "hybrid_rerank", top_k: int = 6,
               docs: list[str] | None = None) -> dict:
        hits, timings = self.retrieve(query, mode, top_k, docs)
        t0 = time.perf_counter()
        text = generate_answer(query, hits)
        timings["llm_ms"] = _ms(t0)
        return {"answer": text, "hits": hits, "timings": timings}

    # ---- UI helper ----------------------------------------------------
    def render_page(self, doc: str, page: int, spans: list[dict], dpi: int = 90) -> bytes:
        """PNG of a PDF page with the chunk's source region highlighted."""
        d = fitz.open(self.pdf_dir / doc)
        try:
            p = d[page - 1]
            for s in spans:
                if s["page"] == page:
                    p.draw_rect(fitz.Rect(s["bbox"]), color=(1, 0.7, 0), fill=(1, 1, 0),
                                fill_opacity=0.3, width=0.6)
            return p.get_pixmap(dpi=dpi).tobytes("png")
        finally:
            d.close()
