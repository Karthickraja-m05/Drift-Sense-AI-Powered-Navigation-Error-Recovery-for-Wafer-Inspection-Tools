"""
run_eval.py -- evaluate a localizer configuration on a dataset split.

    python run_eval.py --split val --method S1_raw_argmax
    python run_eval.py --split val --method all --limit 40

Every configuration is declared in METHODS below, so the exact settings behind
any reported number are recoverable from the results file.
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
DATA = os.path.join(HERE, "..", "data")

METHODS = {
    # --- Step 1: the naive method the problem statement says fails ---
    "B0_raw_argmax":       dict(geometry=False, mode="raw", crop=1.00, topk=1),
    # control: isolates "central crop removed the border junk" from
    # "Fourier-Mellin fixed the rotation" -- without this the Step1->Step2
    # delta conflates two different claims
    "B0c_raw_argmax_crop": dict(geometry=False, mode="raw", crop=0.80, topk=1),

    # --- Step 2: + Stage 1 geometry ---
    "S1_geom_raw":         dict(geometry=True,  mode="raw", crop=0.80, topk=1),

    # --- Step 3: + structure domain ---
    "S2_geom_grad":        dict(geometry=True,  mode="grad",     crop=0.80, topk=1),
    "S2_geom_lcn":         dict(geometry=True,  mode="lcn",      crop=0.80, topk=1),
    "S2_geom_lcngrad":     dict(geometry=True,  mode="lcn_grad", crop=0.80, topk=1),

    # --- Step 4: top-K + NMS + sub-pixel + Stage 3a ---
    "S3_topk":             dict(geometry=True,  mode="BEST", crop=0.80, topk=20),
    "S3a_rerank":          dict(geometry=True,  mode="BEST", crop=0.80, topk=20,
                                rerank_lam=0.5),
    "S3a_rerank_centre":   dict(geometry=True,  mode="BEST", crop=0.80, topk=20,
                                rerank_lam=0.5, centre_prior=0.15),
}


def load_split(split, limit=None):
    d = os.path.join(DATA, split)
    with open(os.path.join(d, "ground_truth.csv")) as f:
        rows = list(csv.DictReader(f))
    if limit:
        rows = rows[:limit]
    return d, rows


def run(split, name, cfg, limit=None, best_mode="grad", tol=10.0):
    d, rows = load_split(split, limit)
    cfg = dict(cfg)
    if cfg.get("mode") == "BEST":
        cfg["mode"] = best_mode
    want_cands = cfg.get("topk", 1) > 1

    preds, secs, cands, thetas = [], [], [], []
    for r in rows:
        ref = cv2.imread(os.path.join(d, r["ref_path"]), 0)
        srch = cv2.imread(os.path.join(d, r["search_path"]), 0)
        period = float(r["pitch"]) / L.ZOOM
        if r["style"] == "finfet":
            period = period / 2.0
        (x, y), info = L.localize(ref, srch, nms_period=period,
                                  return_cands=want_cands, **cfg)
        preds.append((x, y))
        secs.append(info["sec"])
        thetas.append(info["theta"])
        if want_cands:
            cands.append(info["cands"])

    true = np.array([[float(r["true_x"]), float(r["true_y"])] for r in rows])
    styles = [r["style"] for r in rows]
    pitches = [float(r["pitch"]) for r in rows]
    modulo = split == "hard_periodic"
    err = M.errors(preds, true, styles, pitches, modulo=modulo)
    extra = {}
    if want_cands:
        extra.update(M.recall_at_k(cands, true, tol=tol))
    res = M.summarize(err, secs, extra)
    res["split"] = split
    res["method"] = name
    res["modulo_scored"] = modulo
    res["cfg"] = {k: v for k, v in cfg.items()}
    # Stage-1 diagnostic: how close is the estimated rotation to the truth?
    if cfg.get("geometry"):
        gt_rot = np.array([float(r["rot_deg"]) for r in rows])
        res["theta_mae_deg"] = float(np.mean(np.abs(np.array(thetas) - gt_rot)))
    return res, err, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--method", default="all")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--best-mode", default="grad")
    ap.add_argument("--tol", type=float, default=10.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    names = list(METHODS) if a.method == "all" else a.method.split(",")
    results = []
    for n in names:
        t0 = time.time()
        res, _, _ = run(a.split, n, METHODS[n], a.limit, a.best_mode, a.tol)
        results.append(res)
        print(f"[{n}] n={res['n']} med={res['median_px']:.2f} "
              f"p90={res['p90_px']:.2f} s@5={res['succ@5']:.1%} "
              f"s@10={res['succ@10']:.1%} s@25={res['succ@25']:.1%} "
              f"cat={res['catastrophic>100px']:.1%} "
              f"{res['sec_per_pair']:.3f}s/pair  ({time.time()-t0:.0f}s)",
              flush=True)
        for k in res:
            if k.startswith("recall@"):
                print(f"      {k} = {res[k]:.1%}", flush=True)
        if "theta_mae_deg" in res:
            print(f"      theta MAE = {res['theta_mae_deg']:.3f} deg", flush=True)

    if a.out:
        with open(a.out, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
