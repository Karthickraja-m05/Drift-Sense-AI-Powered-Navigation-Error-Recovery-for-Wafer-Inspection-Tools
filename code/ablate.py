"""
ablate.py -- Steps 1-4 of PS2_MODEL_PLAN.md sec.5, measured on one split.

Each configuration differs from the previous one by exactly ONE change, so the
delta is attributable. Images are loaded once and reused across configurations
so the comparison is on identical data with identical noise.

Reports for every configuration:
    argmax error (median / p90 / success rates / catastrophic rate)
    recall@{1,5,10,20}   <- the number that gates Stage 3b
    rank of the true location among the top-20 peaks
    NCC score at the true location (how much the geometry stage sharpens it)
    CPU seconds per pair
"""
import argparse
import csv
import json
import os
import time

import cv2
import numpy as np

import localizer as L
import metrics as M

HERE = os.path.dirname(os.path.abspath(__file__))

CONFIGS = [
    # name                    geometry        mode        crop
    ("1_B0_raw_argmax",       "none",         "raw",      1.00),
    ("1b_B0_raw_crop",        "none",         "raw",      0.80),
    ("2a_FM_raw",             "fm",           "raw",      0.80),
    ("2b_theta_raw",          "theta",        "raw",      0.80),
    ("2c_theta_scale_raw",    "theta_scale",  "raw",      0.80),
    ("2d_ORACLE_geom_raw",    "oracle",       "raw",      0.80),
    ("3a_theta_scale_grad",   "theta_scale",  "grad",     0.80),
    ("3b_theta_scale_lcn",    "theta_scale",  "lcn",      0.80),
    ("3c_theta_scale_lcngrad","theta_scale",  "lcn_grad", 0.80),
    ("3d_ORACLE_geom_grad",   "oracle",       "grad",     0.80),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--tol", type=float, default=10.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--configs", default=None,
                    help="comma-separated config-name prefixes to run")
    a = ap.parse_args()

    global CONFIGS
    if a.configs:
        pre = tuple(a.configs.split(","))
        CONFIGS = [c for c in CONFIGS if c[0].startswith(pre)]

    d = os.path.join(HERE, "..", "data", a.split)
    rows = list(csv.DictReader(open(os.path.join(d, "ground_truth.csv"))))
    if a.limit:
        rows = rows[:a.limit]
    imgs = [(cv2.imread(os.path.join(d, r["ref_path"]), 0),
             cv2.imread(os.path.join(d, r["search_path"]), 0)) for r in rows]
    true = np.array([[float(r["true_x"]), float(r["true_y"])] for r in rows])
    styles = [r["style"] for r in rows]
    pitches = [float(r["pitch"]) for r in rows]
    modulo = a.split == "hard_periodic"

    results = []
    for name, geom, mode, crop in CONFIGS:
        preds, cands, secs, gtncc, ranks, thetas = [], [], [], [], [], []
        for i, (ref, srch) in enumerate(imgs):
            r = rows[i]
            g = ((float(r["rot_deg"]), float(r["scale"])) if geom == "oracle"
                 else geom)
            period = pitches[i] / L.ZOOM
            if styles[i] == "finfet":
                period /= 2.0
            t0 = time.perf_counter()
            (x, y), info = L.localize(ref, srch, geometry=g, mode=mode,
                                      crop=crop, topk=a.topk,
                                      nms_period=period, return_cands=True)
            secs.append(time.perf_counter() - t0)
            preds.append((x, y))
            cands.append(info["cands"])
            thetas.append(info["theta"])
            # where does the truth sit in the shortlist?
            cc = np.asarray(info["cands"], float)
            dd = np.hypot(cc[:, 0] - true[i, 0], cc[:, 1] - true[i, 1])
            hit = np.where(dd <= a.tol)[0]
            ranks.append(int(hit[0]) + 1 if len(hit) else -1)
            # NCC at the true location, for the same template
            tpl_u8, off = L.build_template(
                ref, info["theta"], info["scale"], crop)
            cmap = L.ncc_map(L.to_structure(srch, mode),
                             L.to_structure(tpl_u8, mode))
            tx, ty = int(round(true[i, 0] - off)), int(round(true[i, 1] - off))
            gtncc.append(float(cmap[ty, tx])
                         if 0 <= ty < cmap.shape[0] and 0 <= tx < cmap.shape[1]
                         else np.nan)

        err = M.errors(preds, true, styles, pitches, modulo=modulo)
        res = M.summarize(err, secs,
                          M.recall_at_k(cands, true, a.tol, (1, 5, 10, 20)))
        res["name"] = name
        res["geometry"], res["mode"], res["crop"] = geom, mode, crop
        res["gt_ncc_mean"] = float(np.nanmean(gtncc))
        rk = np.array(ranks)
        res["true_in_top20"] = float(np.mean(rk > 0))
        res["median_rank_of_truth"] = (float(np.median(rk[rk > 0]))
                                       if (rk > 0).any() else None)
        if geom in ("fm", "theta", "theta_scale"):
            gtr = np.array([float(r["rot_deg"]) for r in rows])
            res["theta_mae_deg"] = float(np.mean(np.abs(np.array(thetas) - gtr)))
        results.append(res)
        print(f"{name:26s} med={res['median_px']:7.1f} p90={res['p90_px']:7.1f} "
              f"s@5={res['succ@5']:5.1%} s@10={res['succ@10']:5.1%} "
              f"s@25={res['succ@25']:5.1%} cat={res['catastrophic>100px']:5.1%} "
              f"| R@1={res['recall@1']:5.1%} R@5={res['recall@5']:5.1%} "
              f"R@10={res['recall@10']:5.1%} R@20={res['recall@20']:5.1%} "
              f"| gtNCC={res['gt_ncc_mean']:.3f} {res['sec_per_pair']:.2f}s",
              flush=True)

    if a.out:
        json.dump(results, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
