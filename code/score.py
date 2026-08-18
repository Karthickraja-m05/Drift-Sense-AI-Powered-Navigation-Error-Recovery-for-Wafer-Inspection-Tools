"""score.py -- run the stock localizer over a generated set and report split by
the strata that matter. Pooling hides regressions (the "83% trap", Session 4)."""
import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import localizer  # noqa: E402


def run(data_dir, limit=None, offset=0, **kw):
    rows = list(csv.DictReader(open(os.path.join(data_dir, "ground_truth.csv"))))
    rows = rows[offset:]
    if limit:
        rows = rows[:limit]
    out = []
    for r in rows:
        ref = cv2.imread(os.path.join(data_dir, r["ref_path"]), cv2.IMREAD_GRAYSCALE)
        srch = cv2.imread(os.path.join(data_dir, r["search_path"]), cv2.IMREAD_GRAYSCALE)
        if ref is None or srch is None:
            continue
        t0 = time.perf_counter()
        (x, y), info = localizer.localize(ref, srch, **kw)
        dt = time.perf_counter() - t0
        err = float(np.hypot(x - float(r["true_x"]), y - float(r["true_y"])))
        true_s = float(r["zoom_ratio"]) * float(r["scale_jitter"]) / 10.0 if "zoom_ratio" in r else float(r["scale"])
        theta_true = float(r["rotation_deg"]) if "rotation_deg" in r else float(r["rot_deg"])
        node = r.get("dram_node", r.get("style", "unknown"))
        out.append(dict(
            pair_id=int(r["pair_id"]), err=err, sec=dt,
            score=info["score"], theta_hat=info["theta"], scale_hat=info["scale"],
            theta_true=theta_true, scale_true=true_s,
            pure=int(r.get("pure_periodic", 0)),
            hard=int(r.get("hard_band", 0)),
            dummy=float(r.get("dummy_frac", -1)),
            noise=float(r.get("noise_scale", 1.0)), node=node))
    return out


def report(res, title):
    def blk(name, sel):
        if not sel:
            return
        e = np.array([r["err"] for r in sel])
        ds = np.abs([r["scale_hat"] - r["scale_true"] for r in sel])
        dt = np.abs([r["theta_hat"] - r["theta_true"] for r in sel])
        print(f"  {name:<22} n={len(sel):3d}  <=5px {100*np.mean(e<=5):5.1f}%  "
              f"med {np.median(e):8.2f}  mean {e.mean():8.2f}  p90 {np.percentile(e,90):8.2f}  "
              f"|dscale| {ds.mean():.4f}  |dtheta| {dt.mean():.3f}  "
              f"{np.mean([r['sec'] for r in sel]):.2f}s")

    print(f"\n=== {title} ===")
    blk("ALL", res)
    blk("solvable", [r for r in res if not r["pure"]])
    blk("  .. normal band", [r for r in res if not r["pure"] and not r["hard"]])
    blk("  .. HARD band", [r for r in res if not r["pure"] and r["hard"]])
    blk("pure_periodic", [r for r in res if r["pure"]])
    for ns in sorted({r["noise"] for r in res}):
        blk(f"noise {ns}x", [r for r in res if r["noise"] == ns and not r["pure"]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--geometry", default="sweep")
    ap.add_argument("--mode", default="grad")
    a = ap.parse_args()
    allr = []
    for d in a.data:
        r = run(d, a.limit, a.offset, geometry=a.geometry, mode=a.mode)
        report(r, os.path.basename(d.rstrip("/")))
        allr += r
    if len(a.data) > 1:
        report(allr, "POOLED")
