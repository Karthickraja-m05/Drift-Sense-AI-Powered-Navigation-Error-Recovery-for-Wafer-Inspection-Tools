"""recall.py -- Stage-2 recall@K, the gate PS2_MODEL_PLAN.md sec.2 specifies.

Question: when the classical argmax is WRONG, is the truth still somewhere in
the top-K candidate list? That is the only thing that decides whether a
re-ranker can help.
  recall@K high  + argmax wrong -> ranking problem  -> re-ranker has a job
  recall@K low                  -> candidate problem -> re-ranker cannot help
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import localizer  # noqa: E402


def main(data_dir, k, tol, limit, offset):
    rows = list(csv.DictReader(open(os.path.join(data_dir, "ground_truth.csv"))))
    rows = rows[offset:]
    if limit:
        rows = rows[:limit]
    rec = []
    for r in rows:
        ref = cv2.imread(os.path.join(data_dir, r["ref_path"]), cv2.IMREAD_GRAYSCALE)
        srch = cv2.imread(os.path.join(data_dir, r["search_path"]), cv2.IMREAD_GRAYSCALE)
        if ref is None or srch is None:
            continue
        (x, y), info = localizer.localize(ref, srch, topk=k, return_cands=True)
        tx, ty = float(r["true_x"]), float(r["true_y"])
        d = [np.hypot(cx - tx, cy - ty) for cx, cy in info["cands"]]
        rec.append(dict(
            pair_id=int(r["pair_id"]),
            argmax_ok=bool(np.hypot(x - tx, y - ty) <= tol),
            in_topk=bool(min(d) <= tol),
            rank=int(np.argmin(d)) if min(d) <= tol else -1,
            pure=int(r["pure_periodic"]), noise=float(r["noise_scale"]),
            hard=int(r.get("hard_band", 0)), dummy=float(r.get("dummy_frac", -1))))

    def blk(name, sel):
        if not sel:
            return
        a = np.mean([s["argmax_ok"] for s in sel]) * 100
        t = np.mean([s["in_topk"] for s in sel]) * 100
        miss = [s for s in sel if not s["argmax_ok"]]
        rescuable = np.mean([s["in_topk"] for s in miss]) * 100 if miss else float("nan")
        print(f"  {name:<20} n={len(sel):3d}  argmax {a:5.1f}%  recall@{k} {t:5.1f}%  "
              f"gap {t-a:5.1f}pp  argmax-misses rescuable {rescuable:5.1f}% ({len(miss)})")

    print(f"\n=== {os.path.basename(data_dir.rstrip('/'))}  K={k} tol={tol}px ===")
    blk("ALL", rec)
    sol = [s for s in rec if not s["pure"]]
    blk("solvable", sol)
    blk("  hi-noise >=2.5", [s for s in sol if s["noise"] >= 2.5])
    blk("  lo-noise <2.5", [s for s in sol if s["noise"] < 2.5])
    blk("pure_periodic", [s for s in rec if s["pure"]])
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("-k", type=int, default=20)
    ap.add_argument("--tol", type=float, default=5.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0)
    a = ap.parse_args()
    for d in a.data:
        main(d, a.k, a.tol, a.limit, a.offset)
