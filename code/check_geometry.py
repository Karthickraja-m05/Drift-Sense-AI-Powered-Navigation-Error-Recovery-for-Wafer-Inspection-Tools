"""
check_geometry.py -- ORACLE SANITY CHECK. Run this before trusting any number.

Feeds the localizer the TRUE rotation and scale straight from ground_truth.csv.
If the closed-form template construction and centre-offset arithmetic in
localizer.build_template are correct, the oracle error must be ~1 px. If it is
not, every downstream number is meaningless and the bug is in the geometry, not
in the matcher.

This also gives us the ORACLE CEILING: the best any correlation-based method
could do on this data given perfect knowledge of theta and s.
"""
import csv
import os
import sys

import cv2
import numpy as np

import localizer as L
import metrics as M

HERE = os.path.dirname(os.path.abspath(__file__))


def main(split="val", limit=40, mode="grad"):
    d = os.path.join(HERE, "..", "data", split)
    rows = list(csv.DictReader(open(os.path.join(d, "ground_truth.csv"))))[:limit]

    for tag, use_oracle in (("ORACLE geom (true theta,s)", True),
                            ("NO geom (theta=0,s=1)", False)):
        preds, thetas_err = [], []
        for r in rows:
            ref = cv2.imread(os.path.join(d, r["ref_path"]), 0)
            srch = cv2.imread(os.path.join(d, r["search_path"]), 0)
            th = float(r["rot_deg"]) if use_oracle else 0.0
            sc = float(r["scale"]) if use_oracle else 1.0
            tpl_u8, off = L.build_template(ref, th, sc, crop=0.80)
            cmap = L.ncc_map(L.to_structure(srch, mode), L.to_structure(tpl_u8, mode))
            _, _, _, (px, py) = cv2.minMaxLoc(cmap)
            sx, sy = L.subpixel_peak(cmap, px, py)
            preds.append((sx + off, sy + off))
        true = np.array([[float(r["true_x"]), float(r["true_y"])] for r in rows])
        err = M.errors(preds, true)
        print(f"{tag:32s} median={np.median(err):7.2f}px  "
              f"p90={np.percentile(err,90):8.2f}px  "
              f"s@5={np.mean(err<=5):5.1%}  s@10={np.mean(err<=10):5.1%}  "
              f"cat>100={np.mean(err>100):5.1%}")

    # Stage-1 estimator accuracy against the logged truth
    print("\nStage-1 Fourier-Mellin vs logged ground truth:")
    et, es, nok = [], [], 0
    for r in rows:
        ref = cv2.imread(os.path.join(d, r["ref_path"]), 0)
        srch = cv2.imread(os.path.join(d, r["search_path"]), 0)
        th, sc, ok = L.estimate_geometry(ref, srch)
        nok += ok
        et.append(th - float(r["rot_deg"]))
        es.append(sc - float(r["scale"]))
    et, es = np.abs(et), np.abs(es)
    print(f"  clamp-accepted   : {nok}/{len(rows)}")
    print(f"  |theta err| med={np.median(et):.3f} deg  p90={np.percentile(et,90):.3f} deg")
    print(f"  |scale err| med={np.median(es):.4f}      p90={np.percentile(es,90):.4f}")


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["val"]),
         limit=int(sys.argv[2]) if len(sys.argv) > 2 else 40)
