"""
ladder_dram.py -- PS2_MODEL_PLAN.md sec.5 build ladder, DRAM ONLY.

Each rung differs from the one above by exactly one change, so every delta is
attributable to a single decision. Run a subset of rungs with --rungs to stay
inside a wall-clock budget; results are appended to --out as JSON lines.
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np

import localizer as L
import metrics as M

HERE = os.path.dirname(os.path.abspath(__file__))
KS = (1, 5, 20, 100)

RUNGS = [
    # key   label                            geometry       mode  crop  psf
    ("1",  "1  raw NCC argmax, no geometry", "none",        "raw",  1.00, 0.0),
    ("1b", "1b raw + centre crop",           "none",        "raw",  0.80, 0.0),
    ("2a", "2a + Fourier-Mellin (plan)",     "fm",          "raw",  0.80, 0.0),
    ("2b", "2b + Stage1 theta only",         "theta",       "raw",  0.80, 0.0),
    ("2c", "2c + Stage1 theta+scale",        "theta_scale", "raw",  0.80, 0.0),
    ("2d", "2d ORACLE geometry",             "oracle",      "raw",  0.80, 0.0),
    ("3",  "3  + structure domain (grad)",   "theta_scale", "grad", 0.80, 0.0),
    ("3b", "3b + full crop + PSF equalize",  "theta_scale", "grad", 1.00, 1.0),
    ("3c", "3c ORACLE geom + structure",     "oracle",      "grad", 1.00, 1.0),
]


def load(splits, style="dram", limit=None):
    rows = []
    for sp in splits:
        d = os.path.join(HERE, "..", "data", sp)
        for r in csv.DictReader(open(os.path.join(d, "ground_truth.csv"))):
            if style in ("all", r["style"]):
                r["_dir"], r["_split"] = d, sp
                rows.append(r)
    return rows[:limit] if limit else rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="val,style_dram")
    ap.add_argument("--style", default="dram")
    ap.add_argument("--rungs", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tol", type=float, default=10.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    rows = load(a.splits.split(","), a.style, a.limit)
    rungs = ([r for r in RUNGS if r[0] in a.rungs.split(",")]
             if a.rungs else RUNGS)
    print(f"# {a.style} pairs: {len(rows)} from {a.splits}", flush=True)

    IM = [(cv2.imread(os.path.join(r["_dir"], r["ref_path"]), 0),
           cv2.imread(os.path.join(r["_dir"], r["search_path"]), 0))
          for r in rows]
    true = np.array([[float(r["true_x"]), float(r["true_y"])] for r in rows])
    PER = [float(r["pitch"]) / L.ZOOM /
           (2 if r["style"] == "finfet" else 1) for r in rows]

    cache = {}
    out = []
    for key, label, geom, mode, crop, psf in rungs:
        if mode not in cache:
            cache[mode] = [L.to_structure(b, mode) for _, b in IM]
        cl, gt = [], []
        for i, (ref, srch) in enumerate(IM):
            r = rows[i]
            if geom == "oracle":
                th, sc = float(r["rot_deg"]), float(r["scale"])
            elif geom == "none":
                th, sc = 0.0, 1.0
            elif geom == "fm":
                th, sc, _ = L.estimate_geometry_fm(ref, srch)
            else:
                th, sc, _ = L.estimate_geometry(
                    ref, srch, with_scale=(geom == "theta_scale"))
            tpl, off = L.build_template(ref, th, sc, crop)
            if psf > 0:
                tpl = cv2.GaussianBlur(tpl, (0, 0), psf)
            cm = L.ncc_map(cache[mode][i],
                           L.to_structure(np.ascontiguousarray(tpl), mode))
            cl.append(np.array([(p[0] + off, p[1] + off)
                                for p in L.topk_peaks(cm, max(KS),
                                                      max(2, 0.6 * PER[i]))]))
            tx, ty = int(round(true[i, 0] - off)), int(round(true[i, 1] - off))
            gt.append(cm[ty, tx] if 0 <= ty < cm.shape[0]
                      and 0 <= tx < cm.shape[1] else np.nan)

        rr = M.recall_at_k(cl, true, a.tol, KS)
        e = M.errors([c[0] for c in cl], true)
        res = M.summarize(e, None, rr)
        res["rung"], res["label"] = key, label
        res["gt_ncc_mean"] = float(np.nanmean(gt))
        out.append(res)
        print(f'{label:32s} med={res["median_px"]:6.1f} p90={res["p90_px"]:6.1f} '
              f's@5={res["succ@5"]:5.1%} s@10={res["succ@10"]:5.1%} '
              f's@25={res["succ@25"]:5.1%} cat={res["catastrophic>100px"]:5.1%} '
              f'gtNCC={res["gt_ncc_mean"]:.3f} | '
              + " ".join(f'R@{k}={rr[f"recall@{k}"]:5.1%}' for k in KS),
              flush=True)

    if a.out:
        with open(a.out, "a") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
