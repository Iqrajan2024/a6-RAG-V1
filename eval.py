import argparse
import json
from collections import defaultdict

from retrievers import RETRIEVERS

def load_golden (path="golden.json"):
    with open (path, encoding ="utf-8") as f:
        return json.load(f)

def recall_at_k(retrieve, golden, k=5, strict=False):
    rows = [g for g in golden if g["chunk_ids"]]
    hits, misses = 0, []
    by_type = defaultdict(lambda: [0,0])
    for g in rows:
        got = {c["id"] for c in retrieve(g["question"], k=k)}
        check = all if strict else any
        ok = check(cid in got for cid in g["chunk_ids"])
        hits += ok
        by_type[g["type"]][0] += ok
        by_type[g["type"]][1] +=1
        if not ok:
            misses.append((g["question"], g["chunk_ids"], sorted(got)))
    return hits/len(rows), misses, dict(by_type)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "-golden",
        "--golden",
        default="golden.json",
        help="Path to the golden question set (default: golden.json)",
    )
    ap.add_argument("--k", type=int, default=5, help="Number of chunks to retrieve")
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Count a question only when every expected chunk is retrieved",
    )
    args = ap.parse_args()

    if args.k < 1:
        ap.error("--k must be at least 1")

    golden = load_golden(args.golden)
    answerable_count = sum(bool(g["chunk_ids"]) for g in golden)
    refusal_count = len(golden) - answerable_count
    if answerable_count == 0:
        ap.error("Golden set has no answerable questions with expected chunks")

    print(
        f"Golden set: {args.golden} "
        f"({answerable_count} answerable, {refusal_count} must-refuse; "
        f"must-refuse questions are excluded from recall)"
    )
    for name, retrieve in RETRIEVERS.items():
        score, misses, by_type = recall_at_k(
            retrieve, golden, args.k, args.strict
        )
        print(f"\n{name}: recall@{args.k} = {score:.2f}")
        for t, (h,n) in by_type.items():
            print(f" {t:<12} {h}/{n}")
        for q, want, got in misses:
            print(f" MISS {q}\n wanted {want}\n got {got}")

if __name__ == "__main__":
    main()