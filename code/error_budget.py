"""error_budget.py -- Stage-wise oracle decomposition (PS2 Addition #4).

Runs localizer.localize() four times per pair, each substituting one more
ground-truth value, to produce a stacked-bar decomposition of error:

    E0  full pipeline (geometry="sweep")             = measured end-to-end error
    E1  oracle theta + sweep scale                   = theta-estimation cost removed
    E2  oracle theta + oracle scale                  = scale-sweep cost removed
    E3  oracle theta + scale + oracle candidate pick = candidate-selection cost removed
                                                       residual = sub-pixel floor

Deltas:
    E0 - E1 = theta estimation cost
    E1 - E2 = scale sweep cost
    E2 - E3 = candidate selection / re-ranking cost
    E3       = irreducible interpolation floor

Supports both v1 CSV schema (rot_deg, scale) and v2 CSV schema
(rotation_deg, zoom_ratio, scale_jitter).

USAGE
    python error_budget.py --data ../data/_smoke                  # fast smoke test
    python error_budget.py --data ../data/val                     # full v1 val
    python error_budget.py --data ../data/val --out budget.json   # with JSON output
"""
import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import localizer as L  # noqa: E402
import metrics as M     # noqa: E402


# ---------------------------------------------------------------------------
# CSV schema helpers — v1 has rot_deg/scale; v2 has rotation_deg/zoom_ratio/scale_jitter
# ---------------------------------------------------------------------------
def _true_theta(row):
    """Extract the true rotation in degrees from either CSV schema."""
    if "rotation_deg" in row:
        return float(row["rotation_deg"])
    return float(row["rot_deg"])


def _true_scale(row):
    """Extract the true scale from either CSV schema.

    v1: 'scale' column is the scale directly.
    v2: scale = zoom_ratio * scale_jitter / 10.
    """
    if "zoom_ratio" in row:
        return float(row["zoom_ratio"]) * float(row["scale_jitter"]) / 10.0
    return float(row["scale"])


def _pair_style(row):
    """Style string, defaulting to 'dram' for v2 (DRAM-only)."""
    return row.get("style", "dram")


# ---------------------------------------------------------------------------
# Core: run one configuration across all pairs
# ---------------------------------------------------------------------------
def _load(data_dir, solvable_only=False):
    csv_path = os.path.join(data_dir, "ground_truth.csv")
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    if solvable_only:
        rows = [r for r in rows if int(r.get("pure_periodic", 0)) == 0]
    imgs = []
    for r in rows:
        ref = cv2.imread(os.path.join(data_dir, r["ref_path"]), cv2.IMREAD_GRAYSCALE)
        srch = cv2.imread(os.path.join(data_dir, r["search_path"]), cv2.IMREAD_GRAYSCALE)
        if ref is None or srch is None:
            raise FileNotFoundError(
                f"Cannot load images for pair {r.get('pair_id', '?')}: "
                f"{r['ref_path']}, {r['search_path']}")
        imgs.append((ref, srch))
    return rows, imgs


def run_e0(rows, imgs):
    """E0: full pipeline -- geometry='sweep', the production default."""
    results = []
    for i, (ref, srch) in enumerate(imgs):
        t0 = time.perf_counter()
        pitch = float(rows[i]["pitch"]) if "pitch" in rows[i] else None
        style = rows[i].get("style", "dram")
        (x, y), info = L.localize(ref, srch, geometry="sweep", mode="grad",
                                  topk=1, return_cands=False, pitch=pitch, style=style)
        dt = time.perf_counter() - t0
        tx, ty = float(rows[i]["true_x"]), float(rows[i]["true_y"])
        err = float(np.hypot(x - tx, y - ty))
        results.append(dict(pair_id=rows[i].get("pair_id", i),
                            pred_x=x, pred_y=y, err=err, sec=dt,
                            theta=info["theta"], scale=info["scale"],
                            score=info["score"]))
    return results


def run_e1(rows, imgs):
    """E1: oracle theta + sweep scale."""
    results = []
    for i, (ref, srch) in enumerate(imgs):
        t0 = time.perf_counter()
        th_true = _true_theta(rows[i])
        pitch = float(rows[i]["pitch"]) if "pitch" in rows[i] else None
        style = rows[i].get("style", "dram")
        sc_swept, _ = L.sweep_scale(ref, srch, theta=th_true, mode="grad")
        (x, y), info = L.localize(ref, srch, geometry=(th_true, sc_swept),
                                  mode="grad", topk=1, return_cands=False, pitch=pitch, style=style)
        dt = time.perf_counter() - t0
        tx, ty = float(rows[i]["true_x"]), float(rows[i]["true_y"])
        err = float(np.hypot(x - tx, y - ty))
        results.append(dict(pair_id=rows[i].get("pair_id", i),
                            pred_x=x, pred_y=y, err=err, sec=dt,
                            theta=th_true, scale=sc_swept,
                            score=info["score"]))
    return results


def run_e2(rows, imgs):
    """E2: oracle theta + oracle scale."""
    results = []
    for i, (ref, srch) in enumerate(imgs):
        t0 = time.perf_counter()
        th_true = _true_theta(rows[i])
        sc_true = _true_scale(rows[i])
        pitch = float(rows[i]["pitch"]) if "pitch" in rows[i] else None
        style = rows[i].get("style", "dram")
        (x, y), info = L.localize(ref, srch, geometry=(th_true, sc_true),
                                  mode="grad", topk=1, return_cands=False, pitch=pitch, style=style)
        dt = time.perf_counter() - t0
        tx, ty = float(rows[i]["true_x"]), float(rows[i]["true_y"])
        err = float(np.hypot(x - tx, y - ty))
        results.append(dict(pair_id=rows[i].get("pair_id", i),
                            pred_x=x, pred_y=y, err=err, sec=dt,
                            theta=th_true, scale=sc_true,
                            score=info["score"]))
    return results


def run_e3(rows, imgs, topk=20):
    """E3: oracle theta + scale + oracle candidate pick from top-K."""
    results = []
    for i, (ref, srch) in enumerate(imgs):
        t0 = time.perf_counter()
        th_true = _true_theta(rows[i])
        sc_true = _true_scale(rows[i])
        pitch = float(rows[i]["pitch"]) if "pitch" in rows[i] else None
        style = rows[i].get("style", "dram")
        (x, y), info = L.localize(ref, srch, geometry=(th_true, sc_true),
                                  mode="grad", topk=topk, return_cands=True, pitch=pitch, style=style)
        dt = time.perf_counter() - t0
        tx, ty = float(rows[i]["true_x"]), float(rows[i]["true_y"])

        cands = np.array(info["cands"], float)
        dists = np.hypot(cands[:, 0] - tx, cands[:, 1] - ty)
        best_idx = int(np.argmin(dists))
        bx, by = float(cands[best_idx, 0]), float(cands[best_idx, 1])
        err = float(dists[best_idx])

        results.append(dict(pair_id=rows[i].get("pair_id", i),
                            pred_x=bx, pred_y=by, err=err, sec=dt,
                            theta=th_true, scale=sc_true,
                            score=info["score"],
                            oracle_rank=best_idx + 1,
                            n_cands=len(cands)))
    return results


# ---------------------------------------------------------------------------
# Summary + stacked-bar decomposition
# ---------------------------------------------------------------------------
def _stats(results, label):
    """Compute summary statistics for one run."""
    errs = np.array([r["err"] for r in results])
    secs = np.array([r["sec"] for r in results])
    return dict(
        label=label,
        n=len(errs),
        mean=float(errs.mean()),
        median=float(np.median(errs)),
        p90=float(np.percentile(errs, 90)),
        succ5=float(np.mean(errs <= 5)),
        succ10=float(np.mean(errs <= 10)),
        catastrophic=float(np.mean(errs > 100)),
        sec_per_pair=float(secs.mean()),
    )


def print_summary(stats_list, deltas):
    """Print a formatted summary table + stacked-bar deltas."""
    print()
    hdr = (f"{'Run':<36} {'n':>4}  {'mean':>8}  {'median':>8}  {'P90':>8}  "
           f"{'<=5px':>7}  {'<=10px':>7}  {'>100px':>7}  {'s/pair':>7}")
    print(hdr)
    print("-" * len(hdr))
    for s in stats_list:
        print(f"{s['label']:<36} {s['n']:>4}  {s['mean']:>8.2f}  "
              f"{s['median']:>8.2f}  {s['p90']:>8.2f}  "
              f"{s['succ5']:>7.1%}  {s['succ10']:>7.1%}  "
              f"{s['catastrophic']:>7.1%}  {s['sec_per_pair']:>7.2f}")

    print()
    print("STACKED-BAR DECOMPOSITION (median error, px)")
    print("-" * 65)
    for d in deltas:
        bar_len = max(1, int(abs(d["delta_median"]) * 20))
        print(f"  {d['label']:<40} {d['delta_median']:>+8.3f} px  "
              f"{'|' * bar_len}")
    print(f"  {'E3 (irreducible interpolation floor)':<40} "
          f"{stats_list[3]['median']:>+8.3f} px  "
          f"{'|' * max(1, int(stats_list[3]['median'] * 20))}")


def main():
    ap = argparse.ArgumentParser(
        description="Stage-wise error budget: oracle decomposition of pipeline error.")
    ap.add_argument("--data", required=True,
                    help="Path to a data split directory with ground_truth.csv + images/")
    ap.add_argument("--limit", type=int, default=None,
                    help="Limit to first N pairs (for fast iteration)")
    ap.add_argument("--solvable-only", action="store_true", default=True,
                    help="Filter to solvable pairs only (default True)")
    ap.add_argument("--topk", type=int, default=20,
                    help="Top-K for E3 oracle candidate pick (default 20)")
    ap.add_argument("--out", default=None,
                    help="Optional JSON output file")
    a = ap.parse_args()

    print(f"Loading {a.data} ...")
    rows, imgs = _load(a.data, solvable_only=a.solvable_only)
    if a.limit:
        rows, imgs = rows[:a.limit], imgs[:a.limit]
    print(f"  {len(rows)} pairs loaded (solvable_only={a.solvable_only})\n")

    # --- run all four configurations ---
    print("E0: full pipeline (geometry='sweep') ...")
    e0 = run_e0(rows, imgs)
    s0 = _stats(e0, "E0  Full Pipeline (Production)")
    print(f"     done -- median {s0['median']:.2f} px, mean {s0['mean']:.2f} px, "
          f"<=5px {s0['succ5']:.1%}  [{s0['sec_per_pair']:.2f} s/pair]")

    print("E1: oracle theta + sweep scale ...")
    e1 = run_e1(rows, imgs)
    s1 = _stats(e1, "E1  Oracle Theta + Swept Scale")
    print(f"     done -- median {s1['median']:.2f} px, mean {s1['mean']:.2f} px, "
          f"<=5px {s1['succ5']:.1%}  [{s1['sec_per_pair']:.2f} s/pair]")

    print("E2: oracle theta + oracle scale ...")
    e2 = run_e2(rows, imgs)
    s2 = _stats(e2, "E2  Oracle Theta + Oracle Scale")
    print(f"     done -- median {s2['median']:.2f} px, mean {s2['mean']:.2f} px, "
          f"<=5px {s2['succ5']:.1%}  [{s2['sec_per_pair']:.2f} s/pair]")

    print(f"E3: oracle theta + scale + oracle top-{a.topk} pick ...")
    e3 = run_e3(rows, imgs, topk=a.topk)
    s3 = _stats(e3, f"E3  Oracle Geometry + Top-{a.topk} Pick")
    ranks = [r["oracle_rank"] for r in e3]
    print(f"     done -- median {s3['median']:.2f} px, mean {s3['mean']:.2f} px, "
          f"<=5px {s3['succ5']:.1%}  [{s3['sec_per_pair']:.2f} s/pair]")

    stats_list = [s0, s1, s2, s3]
    deltas = [
        dict(label="E0-E1: Theta estimation cost",
             delta_mean=s0["mean"] - s1["mean"],
             delta_median=s0["median"] - s1["median"],
             delta_p90=s0["p90"] - s1["p90"]),
        dict(label="E1-E2: Scale sweep cost",
             delta_mean=s1["mean"] - s2["mean"],
             delta_median=s1["median"] - s2["median"],
             delta_p90=s1["p90"] - s2["p90"]),
        dict(label="E2-E3: Candidate selection cost",
             delta_mean=s2["mean"] - s3["mean"],
             delta_median=s2["median"] - s3["median"],
             delta_p90=s2["p90"] - s3["p90"]),
    ]

    print_summary(stats_list, deltas)

    # --- JSON output ---
    if a.out:
        out = dict(
            data=a.data,
            n_pairs=len(rows),
            topk=a.topk,
            runs=stats_list,
            deltas=deltas,
            per_pair={
                "E0": [{k: v for k, v in r.items()} for r in e0],
                "E1": [{k: v for k, v in r.items()} for r in e1],
                "E2": [{k: v for k, v in r.items()} for r in e2],
                "E3": [{k: v for k, v in r.items()} for r in e3],
            },
        )
        with open(a.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nResults written to {a.out}")


if __name__ == "__main__":
    main()

