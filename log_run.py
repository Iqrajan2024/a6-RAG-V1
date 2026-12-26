import argparse
import csv 
import datetime
import os

from eval import load_golden, recall_at_k
from retrievers import RETRIEVERS

LOG = "report.csv"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True, choices=list(RETRIEVERS))
    ap.add_argument("--change", required=True)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    score, _, _ = recall_at_k(RETRIEVERS[args.version], load_golden(), k=args.k)
    row = {
        "date": datetime.date.today().isoformat(),
        "run": args.version,
        "change": args.change,
        f"recall@{args.k}": f"{score:.2f}"
    }

    new_file = not os.path.exists(LOG)
    with open(LOG, "a", newline = "", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=row.keys())
        if new_file:
            w.writeheader()
        w.writerow(row)
    print("logged: ", row)

if __name__ == "__main__":
    main()

 