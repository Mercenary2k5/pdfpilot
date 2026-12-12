"""Ablation: BM25 vs Dense vs Hybrid vs Hybrid+Rerank.

Golden set format (see eval/golden_set.example.json):
[{"question": "...", "relevant": [{"doc": "paper.pdf", "pages": [3, 4]}]}]

Usage: python evaluate.py eval/golden_set.json [--only-verified] [--out results.json]
A retrieved chunk counts as relevant if it comes from a listed doc and touches a listed page.
"""
import argparse
import json
import math

from pdfpilot.pipeline import MODES, PDFPilot


def is_rel(chunk, relevant) -> bool:
    return any(chunk.doc == r["doc"] and set(chunk.pages) & set(r["pages"]) for r in relevant)


def score_query(flags: list[bool], n_rel_in_corpus: int, k_recall=5, k_ndcg=10):
    recall = 1.0 if any(flags[:k_recall]) else 0.0
    mrr = next((1 / (i + 1) for i, f in enumerate(flags) if f), 0.0)
    dcg = sum(1 / math.log2(i + 2) for i, f in enumerate(flags[:k_ndcg]) if f)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(n_rel_in_corpus, k_ndcg)))
    return recall, mrr, (dcg / idcg if idcg else 0.0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("golden")
    ap.add_argument("--only-verified", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()

    items = json.load(open(args.golden))
    if args.only_verified:
        items = [x for x in items if x.get("verified")]
    pilot = PDFPilot()
    print(f"{len(items)} questions, {len(pilot.index.chunks)} chunks\n")

    for m in MODES:  # warm-up so model loading doesn't distort latency
        pilot.retrieve("warm up", m, 3)

    results = {}
    for mode in MODES:
        rec, mrr, ndcg, lat = [], [], [], []
        for it in items:
            hits, t = pilot.retrieve(it["question"], mode, top_k=10)
            flags = [is_rel(h.chunk, it["relevant"]) for h in hits]
            n_rel = sum(is_rel(c, it["relevant"]) for c in pilot.index.chunks)
            r, m_, n = score_query(flags, n_rel)
            rec.append(r); mrr.append(m_); ndcg.append(n); lat.append(t["retrieval_ms"])
        avg = lambda xs: sum(xs) / len(xs) if xs else 0.0
        results[mode] = {"recall@5": avg(rec), "mrr": avg(mrr), "ndcg@10": avg(ndcg),
                         "latency_ms": avg(lat)}

    print("| Configuration | Recall@5 | MRR | nDCG@10 | Latency (ms) |")
    print("|---|---|---|---|---|")
    for mode, r in results.items():
        print(f"| {mode} | {r['recall@5']:.3f} | {r['mrr']:.3f} | {r['ndcg@10']:.3f} | {r['latency_ms']:.0f} |")
    if args.out:
        json.dump(results, open(args.out, "w"), indent=2)
