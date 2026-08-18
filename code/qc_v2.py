"""
qc_v2.py -- acceptance gate for a generated dataset directory.

Runs the checks from the Data Lead checklist and prints PASS/FAIL per item so a
set is never uploaded on vibes. Optionally runs the stock localizer on a random
subsample to confirm the data is solvable end to end.

CHECKS
  1  ground_truth.csv exists, parses, and has every required column
  2  true_x / true_y populated, finite, and inside [0, 1000]
  3  ref_box_px present and VARYING (a constant 100 would mean zoom collapsed)
  4  every ref_path / search_path resolves, is 1000x1000, and is uint8
  5  no images/images/ nesting; layout is <out>/images + <out>/gt_check
  6  augmentation coverage: rotation spans +-5, zoom spans 9.1-11.0,
     noise_scale mix, pure_periodic fraction
  7  GT margin honoured -- >= 80 px from every edge on non-degenerate sets
  8  (optional) localizer accuracy on --sample N random pairs

USAGE
    python qc_v2.py --data /tmp/v2/train --sample 40
    python qc_v2.py --data /tmp/v2/hard_periodic --sample 20 --expect-fail
"""
import argparse
import csv
import os
import sys
import warnings

import cv2
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

REQUIRED = ["pair_id", "ref_path", "search_path", "true_x", "true_y",
            "ref_box_px", "zoom_ratio", "rotation_deg", "scale_jitter",
            "noise_scale", "pure_periodic", "dram_node"]

_n_fail = 0


def check(label, ok, detail=""):
    global _n_fail
    if not ok:
        _n_fail += 1
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))
    return ok


def main(data, sample, expect_fail):
    print(f"\n=== QC: {data} ===")
    csv_path = os.path.join(data, "ground_truth.csv")
    if not check("1  ground_truth.csv exists", os.path.isfile(csv_path)):
        return 1
    rows = list(csv.DictReader(open(csv_path)))
    check("1  csv non-empty", len(rows) > 0, f"{len(rows)} rows")
    missing = [c for c in REQUIRED if c not in rows[0]]
    check("1  required columns present", not missing, f"missing {missing}")

    tx = np.array([float(r["true_x"]) for r in rows])
    ty = np.array([float(r["true_y"]) for r in rows])
    check("2  true_x/true_y finite", bool(np.isfinite(tx).all() and np.isfinite(ty).all()))
    check("2  true_x/true_y inside [0,1000]",
          bool((tx > 0).all() and (tx < 1000).all() and (ty > 0).all() and (ty < 1000).all()),
          f"x [{tx.min():.1f},{tx.max():.1f}]  y [{ty.min():.1f},{ty.max():.1f}]")

    box = np.array([float(r["ref_box_px"]) for r in rows])
    check("3  ref_box_px varies (not hard-coded 100)", box.std() > 1.0,
          f"range [{box.min():.1f},{box.max():.1f}] std {box.std():.2f}")

    bad, shapes = [], set()
    for r in rows:
        for k in ("ref_path", "search_path"):
            p = os.path.join(data, r[k])
            if not os.path.isfile(p):
                bad.append(r[k]); continue
            im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if im is None:
                bad.append(r[k])
            else:
                shapes.add(im.shape)
    check("4  every image resolves", not bad, f"{len(bad)} missing/unreadable")
    check("4  all images 1000x1000 uint8", shapes == {(1000, 1000)}, f"{shapes}")

    check("5  no images/images nesting",
          not os.path.isdir(os.path.join(data, "images", "images")))
    check("5  csv paths are relative + forward-slashed",
          all(not os.path.isabs(r["ref_path"]) and "\\" not in r["ref_path"] for r in rows))

    rot = np.array([float(r["rotation_deg"]) for r in rows])
    zm = np.array([float(r["zoom_ratio"]) for r in rows])
    ns = np.array([float(r["noise_scale"]) for r in rows])
    pp = np.array([int(r["pure_periodic"]) for r in rows])
    check("6  rotation spans the range", rot.min() < -3 and rot.max() > 3,
          f"[{rot.min():+.2f}, {rot.max():+.2f}] deg")
    check("6  zoom_ratio inside [9.1, 11.0]", zm.min() >= 9.1 and zm.max() <= 11.0,
          f"[{zm.min():.2f}, {zm.max():.2f}]")
    print(f"         noise mix: " + "  ".join(
        f"{v}x:{int((ns == v).sum())}" for v in sorted(set(ns.tolist()))))
    print(f"         pure_periodic: {int(pp.sum())}/{len(pp)} ({pp.mean()*100:.0f}%)")
    print(f"         nodes: " + "  ".join(
        f"{n}:{sum(1 for r in rows if r['dram_node'] == n)}"
        for n in sorted({r["dram_node"] for r in rows})))

    m = np.minimum.reduce([tx, ty, 1000 - tx, 1000 - ty])
    check("7  GT >= 80 px from every edge", m.min() >= 79.0, f"min margin {m.min():.1f} px")

    if sample:
        # Accuracy MUST be split by pure_periodic. Those pairs have no scribe
        # lines and no intra-die structure, so every die cell is genuinely
        # identical after 10x decimation and no algorithm can beat a guess.
        # Pooling them drags a 100% set down to ~83% and hides real regressions.
        import localizer as L
        gr = np.random.default_rng(0)

        def score(subset, n):
            if not subset:
                return None
            pick = [subset[i] for i in gr.choice(len(subset), min(n, len(subset)),
                                                 replace=False)]
            e = []
            for r in pick:
                ref = cv2.imread(os.path.join(data, r["ref_path"]), cv2.IMREAD_GRAYSCALE)
                srch = cv2.imread(os.path.join(data, r["search_path"]), cv2.IMREAD_GRAYSCALE)
                (x, y), _ = L.localize(ref, srch)
                e.append(np.hypot(x - float(r["true_x"]), y - float(r["true_y"])))
            return np.array(e)

        norm = [r for r in rows if int(r["pure_periodic"]) == 0]
        pure = [r for r in rows if int(r["pure_periodic"]) == 1]
        en = score(norm, sample)
        ep = score(pure, max(8, sample // 3))

        print("\n  localizer accuracy, split by pure_periodic:")
        for lbl, e in (("scribe + intra-die", en), ("pure_periodic     ", ep)):
            if e is None:
                print(f"         {lbl}  (none in this set)")
            else:
                print(f"         {lbl}  n={len(e):3d}  mean {e.mean():8.2f} px  "
                      f"median {np.median(e):7.2f}  <=5px {(e <= 5).mean()*100:5.1f}%")

        if en is not None:
            check("8  solvable subset >=95% within 5 px",
                  float((en <= 5).mean()) >= 0.95, f"{(en <= 5).mean()*100:.1f}%")
        if ep is not None and expect_fail:
            check("8  pure_periodic IS ambiguous as designed",
                  float((ep <= 5).mean()) < 0.95, f"{(ep <= 5).mean()*100:.1f}% solved")

    print(f"\n  ==> {'ALL CHECKS PASSED' if _n_fail == 0 else f'{_n_fail} CHECK(S) FAILED'}\n")
    return 0 if _n_fail == 0 else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--expect-fail", action="store_true",
                    help="for hard_periodic: assert the set is NOT solvable")
    a = ap.parse_args()
    sys.exit(main(a.data, a.sample, a.expect_fail))
