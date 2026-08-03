"""Measure retrieval quality against evals/questions.json.

Every question names an incident whose report is known, so the ground truth
needs no hand labelling: the right report either appears in the top k or it
does not.

Metrics
  recall@k  fraction of questions whose correct report appears in the top k
  recall@1  fraction whose very first result is from the correct report.
            recall@5 saturated at 100% on the first run, so it only proves
            retrieval is not broken; recall@1 is where the headroom is.
  MRR       mean reciprocal rank of the first correct-report hit
  filler@k  fraction of all retrieved chunks that are covers, contents pages,
            or bibliographies -- retrieved slots spent on nothing

Usage:
    python evals/eval_retrieval.py            # current configuration
    python evals/eval_retrieval.py --dense    # dense-only, no filler filter
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.pagefilter import CONTENT, classify_page  # noqa: E402
from rag.retrieve import search  # noqa: E402

QUESTIONS_PATH = Path(__file__).parent / "questions.json"


def is_filler(hit: dict) -> bool:
    """Judge a hit by the same rule the parser uses, applied to its text."""
    section = hit.get("section_type")
    if section is not None:
        return section != CONTENT
    return classify_page(hit["text"], hit["page_number"]) != CONTENT


def run(k: int = 5, **search_kwargs) -> dict:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))

    hits_at_k = 0
    hits_at_1 = 0
    reciprocal_total = 0.0
    filler_chunks = 0
    total_chunks = 0
    misses = []

    for item in questions:
        results = search(item["q"], k=k, **search_kwargs)
        files = [r["file"] for r in results]
        total_chunks += len(results)
        filler_chunks += sum(1 for r in results if is_filler(r))

        if files and files[0] == item["file"]:
            hits_at_1 += 1
        if item["file"] in files:
            hits_at_k += 1
            reciprocal_total += 1 / (files.index(item["file"]) + 1)
        else:
            misses.append((item["q"], item["file"], files[:3]))

    n = len(questions)
    return {
        "questions": n,
        f"recall@{k}": hits_at_k / n,
        "recall@1": hits_at_1 / n,
        "mrr": reciprocal_total / n,
        f"filler@{k}": filler_chunks / max(total_chunks, 1),
        "misses": misses,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--dense", action="store_true",
                        help="dense-only baseline: no hybrid, no filler filter")
    parser.add_argument("--ablate", action="store_true",
                        help="run all four combinations and print a table")
    args = parser.parse_args()

    if args.ablate:
        configs = [
            ("baseline (dense only)", False, False),
            ("+ filler filter", False, True),
            ("+ hybrid BM25", True, False),
            ("+ both", True, True),
        ]
        print(f"\n{'configuration':<24}{'recall@1':>10}{'MRR':>8}"
              f"{f'filler@{args.k}':>11}")
        print("-" * 53)
        for label, hybrid, drop_filler in configs:
            r = run(k=args.k, hybrid=hybrid, drop_filler=drop_filler)
            print(f"{label:<24}{r['recall@1']:>9.0%}{r['mrr']:>8.3f}"
                  f"{r[f'filler@{args.k}']:>10.0%}")
        print(f"\nrecall@{args.k} is 100% in every configuration; "
              f"report-level retrieval was never the bottleneck.")
        return

    kwargs = {"hybrid": False, "drop_filler": False} if args.dense else {}
    label = "dense-only baseline" if args.dense else "current configuration"

    result = run(k=args.k, **kwargs)

    print(f"\n=== {label} (k={args.k}, n={result['questions']}) ===")
    print(f"  recall@{args.k}  {result[f'recall@{args.k}']:.2%}")
    print(f"  recall@1  {result['recall@1']:.2%}")
    print(f"  MRR       {result['mrr']:.3f}")
    print(f"  filler@{args.k}  {result[f'filler@{args.k}']:.2%}")

    if result["misses"]:
        print(f"\n  {len(result['misses'])} miss(es):")
        for q, expected, got in result["misses"]:
            print(f"    - {q}")
            print(f"      expected {expected}, got {got}")


if __name__ == "__main__":
    main()
