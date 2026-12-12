"""Layout-aware PDF parsing: headings, tables, OCR fallback, header/footer removal."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import pymupdf as fitz  # PyMuPDF

PAGE_NUM_RE = re.compile(r"^\s*(page\s*)?\d+(\s*(of|/)\s*\d+)?\s*$", re.I)
DIGITS_RE = re.compile(r"\d+")


@dataclass
class Block:
    page: int  # 1-based
    text: str
    bbox: tuple
    kind: str = "text"  # "text" | "heading" | "table"
    margin: bool = False  # sits in the top/bottom page margin (header/footer candidate)


def _norm(text: str) -> str:
    return DIGITS_RE.sub("#", re.sub(r"\s+", " ", text.strip().lower()))


def _join_lines(lines: list[str]) -> str:
    out = ""
    for ln in lines:
        if not ln:
            continue
        if out.endswith("-") and ln[:1].islower():  # de-hyphenate "infor-" + "mation"
            out = out[:-1] + ln
        else:
            out = f"{out} {ln}" if out else ln
    return re.sub(r"\s+", " ", out).strip()


def _body_font_size(doc: fitz.Document) -> float:
    sizes: Counter = Counter()
    for page in doc:
        for b in page.get_text("dict")["blocks"]:
            if b["type"] != 0:
                continue
            for line in b["lines"]:
                for s in line["spans"]:
                    n = len(s["text"].strip())
                    if n:
                        sizes[round(s["size"], 1)] += n
    return sizes.most_common(1)[0][0] if sizes else 10.0


def _extract_page(page: fitz.Page, body_size: float, use_ocr: bool) -> list[Block]:
    height = page.rect.height
    data = page.get_text("dict", sort=True)
    has_text = any(
        b["type"] == 0 and any(s["text"].strip() for l in b["lines"] for s in l["spans"])
        for b in data["blocks"]
    )
    if not has_text and use_ocr:  # scanned page -> OCR (needs Tesseract installed)
        try:
            tp = page.get_textpage_ocr(dpi=200, full=True)
            data = page.get_text("dict", sort=True, textpage=tp)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] OCR unavailable for page {page.number + 1}: {e}")

    blocks: list[Block] = []
    table_boxes: list[fitz.Rect] = []
    try:  # tables become their own blocks (markdown)
        for t in page.find_tables().tables:
            md = t.to_markdown()
            if md and md.strip():
                table_boxes.append(fitz.Rect(t.bbox))
                blocks.append(Block(page.number + 1, md.strip(), tuple(t.bbox), "table"))
    except Exception:  # noqa: BLE001
        pass

    for b in data["blocks"]:
        if b["type"] != 0:
            continue
        spans = [s for l in b["lines"] for s in l["spans"] if s["text"].strip()]
        if not spans:
            continue
        rect = fitz.Rect(b["bbox"])
        if rect.get_area() > 0 and any(
            (rect & tb).get_area() > 0.5 * rect.get_area() for tb in table_boxes
        ):
            continue  # already captured as part of a table
        line_texts = [
            " ".join(s["text"].strip() for s in l["spans"] if s["text"].strip())
            for l in b["lines"]
        ]
        text = _join_lines(line_texts)
        if not text:
            continue
        size = max(s["size"] for s in spans)
        bold = any((s["flags"] & 16) or "bold" in s["font"].lower() for s in spans)
        is_heading = (
            len(text) <= 120
            and not text.endswith((".", ",", ";"))
            and (size >= body_size * 1.15 or (bold and len(text) <= 80))
        )
        margin = rect.y1 < 0.07 * height or rect.y0 > 0.93 * height
        blocks.append(
            Block(page.number + 1, text, tuple(rect), "heading" if is_heading else "text", margin)
        )
    blocks.sort(key=lambda x: (x.bbox[1], x.bbox[0]))
    return blocks


def parse_pdf(path: str, ocr: bool = True) -> list[Block]:
    doc = fitz.open(path)
    try:
        body = _body_font_size(doc)
        blocks: list[Block] = []
        for page in doc:
            blocks.extend(_extract_page(page, body, ocr))
        n_pages = len(doc)
    finally:
        doc.close()

    # Drop repeated headers/footers and bare page numbers found in the margins
    counts = Counter(_norm(b.text) for b in blocks if b.margin)
    threshold = max(2, int(0.4 * n_pages))
    return [
        b
        for b in blocks
        if not (b.margin and (counts[_norm(b.text)] >= threshold or PAGE_NUM_RE.match(b.text)))
    ]
