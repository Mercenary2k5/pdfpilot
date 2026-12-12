import pymupdf as fitz

from pdfpilot.chunker import chunk_blocks
from pdfpilot.fusion import rrf
from pdfpilot.index import HybridIndex, tokenize
from pdfpilot.parser import parse_pdf


def make_pdf(path):
    doc = fitz.open()
    for i in range(4):
        p = doc.new_page()
        p.insert_text((72, 30), "ACME Confidential Report", fontsize=9)
        p.insert_text((72, 820), f"Page {i + 1}", fontsize=9)
        p.insert_text((72, 100), f"Section {i + 1} Overview", fontsize=18, fontname="hebo")
        body = (f"This paragraph discusses topic number {i + 1} in detail. " * 12)
        if i == 2:
            body += " The vulnerability CVE-2024-3094 affected the xz library. "
        p.insert_textbox(fitz.Rect(72, 130, 520, 500), body, fontsize=10)
    doc.save(path)


def test_rrf_prefers_docs_ranked_well_by_both():
    fused = rrf([[1, 2, 3], [3, 1, 4]], k=60)
    assert [i for i, _ in fused][:2] == [1, 3]


def test_tokenizer_keeps_identifiers_and_parts():
    toks = tokenize("See CVE-2024-3094 and T1110.003")
    assert "cve-2024-3094" in toks and "3094" in toks and "t1110.003" in toks


def test_parse_chunk_and_bm25(tmp_path):
    pdf = tmp_path / "sample.pdf"
    make_pdf(str(pdf))
    blocks = parse_pdf(str(pdf), ocr=False)
    texts = " ".join(b.text for b in blocks)
    assert "ACME Confidential" not in texts           # repeated header removed
    assert not any(b.text.startswith("Page ") for b in blocks)  # page numbers removed
    assert any(b.kind == "heading" for b in blocks)

    chunks = chunk_blocks("sample.pdf", blocks, max_words=60, overlap_words=10)
    assert len(chunks) >= 4 and all(c.section for c in chunks)

    idx = HybridIndex("unused")
    idx.chunks = chunks
    idx._rebuild_bm25()
    top = idx.bm25_search("CVE-2024-3094", 3)
    assert top and 3 in idx.chunks[top[0][0]].pages
    assert idx.bm25_search("CVE-2024-3094", 3, allowed={"other.pdf"}) == []
