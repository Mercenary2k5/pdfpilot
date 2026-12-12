# PDFPilot

Hybrid search and Q\&A over PDFs: **BM25 + dense embeddings → Reciprocal Rank Fusion → cross-encoder re-ranking → Claude answer with page citations.**

```
PDFs → parse (layout, tables, OCR, header/footer removal) → structure-aware chunks
     → BM25 index + embedding index

Query ─┬─ BM25 ────┐
       └─ Dense ───┴─ RRF (top 50 each) → Cross-encoder (top 40 → top k) → Claude → answer \[1]\[2]
```
## Setup

**macOS / Linux**
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell)**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
If activation is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

**Answer model (free, local by default)**
1. Install [Ollama](https://ollama.com).
2. Download a model: `ollama pull qwen2.5:3b`

**Optional: Claude API instead of Ollama** (needs paid API credits)
```bash
export LLM_PROVIDER=anthropic ANTHROPIC_API_KEY=your-key       # macOS / Linux
```
```powershell
$env:LLM_PROVIDER = "anthropic"; $env:ANTHROPIC_API_KEY = "your-key"   # Windows
```

**Optional: OCR for scanned PDFs**

Install Tesseract (`apt install tesseract-ocr`, `brew install tesseract`, or the Windows installer from UB Mannheim).

First run downloads the embedding model (~130 MB) and reranker (~1 GB) from Hugging Face.

## Run

```bash
python -m streamlit run app.py              # upload PDFs in the sidebar, then ask questions
python ingest.py path/to/pdfs/              # or index from the command line
python -m pytest -q                         # unit tests (no model downloads needed)
```

Then open http://localhost:8501 in your browser. Make sure Ollama is running first, or tick **Retrieval only** in the sidebar to test search without an answer model.

## Evaluate (the resume-worthy part)

```bash
python make\_eval\_set.py --n 60 --out eval/golden\_set.json   # LLM drafts questions from random chunks
# -> open the file, check every question, set "verified": true (fix/delete bad ones)
python evaluate.py eval/golden\_set.json --only-verified --out eval/results.json
```

Outputs a Recall@5 / MRR / nDCG@10 / latency table for BM25, Dense, Hybrid, Hybrid+Rerank.
Tips for honest numbers: write \~20 questions by hand (especially exact-term ones like section numbers,
error codes, names), rewrite generated questions so they don't copy the passage's wording, and use a
corpus of 10+ PDFs so retrieval isn't trivial.

## Project layout

|File|Role|
|-|-|
|`pdfpilot/parser.py`|PyMuPDF parsing: headings by font size, tables → markdown, OCR fallback, header/footer removal|
|`pdfpilot/chunker.py`|Heading-based chunks with overlap; tables kept as separate chunks; page + bbox metadata|
|`pdfpilot/index.py`|BM25 (identifier-aware tokenizer) + dense index, persistence, per-document filtering|
|`pdfpilot/fusion.py`|Reciprocal Rank Fusion|
|`pdfpilot/rerank.py`|Cross-encoder reranker|
|`pdfpilot/llm.py`|Citation-grounded generation with prompt-injection hardening|
|`pdfpilot/pipeline.py`|Orchestration + per-stage latency + highlighted page rendering|
|`app.py` / `evaluate.py` / `make\_eval\_set.py`|UI, ablation study, eval-set drafting|

## Configuration (environment variables)

`EMBED\_MODEL`, `RERANK\_MODEL`, `LLM\_MODEL`, `QUERY\_PREFIX`, `MAX\_WORDS`, `OVERLAP\_WORDS`,
`CANDIDATES\_PER\_RETRIEVER`, `RERANK\_POOL`, `RRF\_K`. Changing `EMBED\_MODEL` requires re-indexing.
For multilingual PDFs (e.g. Hindi), use `BAAI/bge-m3` with `QUERY\_PREFIX=""` and `BAAI/bge-reranker-v2-m3`.

## Known limitations (good "future work" and interview material)

* Reading order for multi-column layouts is approximate; swap `parser.py` for Docling/Marker to improve it.
* Heading detection uses font-size/bold heuristics; some PDFs will need tuning.
* Dense vectors are held in memory (NumPy). For >100k chunks, move to Qdrant/pgvector.
* Cross-encoder reranking on CPU adds \~1-3 s; consider caching or a smaller reranker.

## Ideas to extend

Query rewriting, a retrieval-confidence threshold with an explicit "not found" path, multi-document
comparison, and a `citation\_accuracy` metric (does each cited page really support the claim?).


## Results (preliminary)

Evaluated on 10 hand-written questions over 11 PDFs 1181 chunks). Recall@5 counts a question as hit if a correct page appears in the top 5. Models: `bge-small-en-v1.5` (embeddings), `bge-reranker-base` (reranker), top 40 fused candidates reranked, CPU only.

| Configuration | Recall@5 | MRR | nDCG@10 | Latency (ms) |
|---|---|---|---|---|
| BM25 | 0.900 | 0.578 | 0.240 | 11 |
| Dense | 0.600 | 0.531 | 0.213 | 79 |
| Hybrid (RRF) | 0.800 | 0.617 | 0.240 | 74 |
| Hybrid + Reranker | 0.900 | 0.746 | 0.308 | 30865 |

Takeaways: reranking gave the best ranking quality (MRR 0.746) at roughly 400x the latency of hybrid search; dense-only retrieval was weakest on exact-term questions. With only 10 questions, differences of one question move a score by 0.1, so this will be re-run on a larger set.

Reproduce: `python evaluate.py eval/golden_set.json --only-verified --out eval/results.json`
