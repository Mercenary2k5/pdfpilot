"""Draft an evaluation set with Claude. ALWAYS review the output by hand before trusting it.

Usage: python make_eval_set.py --n 60 --out eval/golden_set.json
Each item records the source doc/pages; set "verified": true after you check the question.
"""
import argparse
import json
import random
import re

from pdfpilot.llm import complete
from pdfpilot.pipeline import PDFPilot

PROMPT = """Write ONE realistic question a user might ask that is answered by the passage below.
Rules: paraphrase (do not copy phrases verbatim), be specific enough to have one clear answer,
and do not mention "the passage" or "the document". Return only JSON: {{"question": "..."}}

Passage:
{text}"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", default="eval/golden_set.json")
    args = ap.parse_args()

    pilot = PDFPilot()
    pool = [c for c in pilot.index.chunks if len(c.text.split()) >= 60]
    random.seed(0)
    sample = random.sample(pool, min(args.n, len(pool)))
    items = []
    for c in sample:
        raw = complete("", PROMPT.format(text=c.text[:2500]), max_tokens=200)
        try:
            q = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))["question"]
        except Exception:  # noqa: BLE001
            continue
        items.append({
            "question": q,
            "relevant": [{"doc": c.doc, "pages": c.pages}],
            "source_text": c.text[:400],
            "verified": False,
        })
    json.dump(items, open(args.out, "w"), indent=2, ensure_ascii=False)
    print(f"Wrote {len(items)} draft questions to {args.out} - review them!")
