"""Structure-aware chunking: split on headings, keep tables intact, overlap inside sections."""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import MAX_WORDS, OVERLAP_WORDS
from .parser import Block


@dataclass
class Chunk:
    id: str
    doc: str
    pages: list[int]
    section: str
    text: str
    kind: str = "text"  # "text" | "table"
    spans: list[dict] = field(default_factory=list)  # [{"page": 3, "bbox": [x0, y0, x1, y1]}]

    @property
    def page(self) -> int:
        return self.pages[0]

    @property
    def index_text(self) -> str:
        """Text that gets indexed: section title gives each chunk context."""
        return f"{self.section}\n{self.text}" if self.section else self.text


def _split_long(text: str, max_words: int) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def _split_table(md: str, max_words: int) -> list[str]:
    """Split big markdown tables by rows, repeating the header in each part."""
    if len(md.split()) <= max_words:
        return [md]
    lines = md.splitlines()
    header, rows = lines[:2], lines[2:]
    parts, cur, count = [], [], 0
    for row in rows:
        n = len(row.split())
        if cur and count + n > max_words:
            parts.append("\n".join(header + cur))
            cur, count = [], 0
        cur.append(row)
        count += n
    if cur:
        parts.append("\n".join(header + cur))
    return parts


def chunk_blocks(
    doc: str, blocks: list[Block], max_words: int = MAX_WORDS, overlap_words: int = OVERLAP_WORDS
) -> list[Chunk]:
    chunks: list[Chunk] = []
    section = ""
    buf: list[str] = []
    spans: list[dict] = []
    words = 0

    def emit(text: str, kind: str, sp: list[dict]) -> None:
        pages = sorted({s["page"] for s in sp})
        chunks.append(Chunk(f"{doc}::{len(chunks)}", doc, pages, section, text, kind, list(sp)))

    def flush(carry: bool) -> None:
        nonlocal buf, spans, words
        text = " ".join(buf).strip()
        if text and spans:
            emit(text, "text", spans)
        tail = text.split()[-overlap_words:] if (carry and overlap_words and text) else []
        buf = [" ".join(tail)] if tail else []
        spans = []
        words = len(tail)

    for b in blocks:
        if b.kind == "heading":
            flush(carry=False)
            section = b.text
        elif b.kind == "table":
            flush(carry=False)
            for part in _split_table(b.text, max_words * 2):
                emit(part, "table", [{"page": b.page, "bbox": list(b.bbox)}])
        else:
            for piece in _split_long(b.text, max_words):
                n = len(piece.split())
                if words + n > max_words and spans:
                    flush(carry=True)
                buf.append(piece)
                words += n
                spans.append({"page": b.page, "bbox": list(b.bbox)})
    flush(carry=False)
    return chunks
