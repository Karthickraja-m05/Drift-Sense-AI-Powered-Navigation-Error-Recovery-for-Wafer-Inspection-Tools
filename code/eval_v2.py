"""
eval_v2.py -- baseline localizer scoring on the v2 DRAM dataset.

Runs localizer.localize() over a ground_truth.csv under several configurations
so the dataset's difficulty and the model's deficit can be separated.

CONFIG NOTE -- how the CSV maps onto localizer's parameters
-----------------------------------------------------------
localizer.build_template does  R = round(OUT / (ZOOM * scale))  with ZOOM
hard-coded to 10. The true template side is ref_box_px = 1000/(zoom*scale_j).
Equating the two:

    scale_oracle = zoom_ratio * scale_jitter / 10

theta_oracle = rotation_deg (build_template rotates by -theta, the generator
rotated the reference by +rotation_deg).

The "oracle" row therefore isolates the search/rank stages by handing the model
perfect geometry. The gap between oracle and estimated is Stage-1's deficit;
the gap between oracle and zero error is Stage-2/3's deficit.

USAGE
    python eval_v2.py --data ../data/dram5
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
import localizer as L  # noqa: E402

CONFIGS = [
    ("A no-geom raw",        dict(geometry=False, mode="raw",  topk=1)),
    ("B theta only",         dict(geometry="theta", mode="raw", topk=1)),
    ("C theta+scale",        dict(geometry="theta_scale", mode="raw", topk=1)),
    ("D theta+scale grad",   dict(geometry="theta_scale", mode="grad", topk=1)),
    ("E +rerank topk20",     dict(geometry="theta_scale", mode="grad", topk=20,
                                  rerank_lam=0.5)),
    ("F SWEEP scale",        dict(sweep=True, mode="grad")),
    ("G ORACLE geom",        dict(geometry="ORACLE", mode="grad", topk=1)),
    ("H ORACLE +rerank",     dict(geometry="ORACLE", mode="grad", topk=20,
                                  rerank_lam=0.5)),
]


# ===========================================================================
# COARSE-TO-FINE SCALE SWEEP
# ===========================================================================
# localizer.estimate_scale() locks the lattice harmonic inside a +-9% window
# (tol=1.09) and clamps the result to [0.90, 1.10]. With zoom_ratio drawn from
# [9.1, 11.0] the true scale is zoom*scale_jitter/10 in [0.88, 1.13] -- so the
# extremes sit ON the clamp and the harmonic lock fails. Measured scale MAE is
# 0.0406, which is a 40.6 px template-side error and destroys the match.
#
# The sweep sidesteps the estimator entirely: build the template at each
# candidate scale, correlate, keep whichever scale produces the highest NCC
# peak. Correlation score IS the objective, so no proxy can beat it.
def localize_sweep(ref, search, theta=None, coarse=None, fine_step=0.002,
                   mode="grad", **kw):
    if theta is None:
        theta, _, _ = L.estimate_geometry(ref, search, with_scale=False)
    if coarse is None:
        coarse = np.arange(0.88, 1.131, 0.01)

    srch = L.to_structure(search, mode)

    def best_at(scales):
        out = None
        for s in scales:
            tpl_u8, off = L.build_template(ref, theta, float(s), kw.get("crop", 1.0))
            cmap = L.ncc_map(srch, L.to_structure(tpl_u8, mode))
            _, mx, _, (px, py) = cv2.minMaxLoc(cmap)
            if out is None or mx > out[0]:
                out = (float(mx), float(s), cmap, px, py, off)
        return out

    mx, s_hat, _, _, _, _ = best_at(coarse)
    mx, s_hat, cmap, px, py, off = best_at(
        np.arange(s_hat - 0.012, s_hat + 0.0121, fine_step))

    sx, sy = L.subpixel_peak(cmap, px, py)
    return (sx + off, sy + off), dict(theta=theta, scale=s_hat, score=mx)


def load(data_dir):
    with open(os.path.join(data_dir, "ground_truth.csv")) as f:
        return list(csv.DictReader(f))


def run(data_dir, rows, name, kw, verbose=False):
    errs, scores, thetas, scales = [], [], [], []
    for r in rows:
        ref = cv2.imread(os.path.join(data_dir, r["ref_path"]), cv2.IMREAD_GRAYSCALE)
        search = cv2.imread(os.path.join(data_dir, r["search_path"]), cv2.IMREAD_GRAYSCALE)
        k = dict(kw)
        if k.get("geometry") == "ORACLE":
            k["geometry"] = (float(r["rotation_deg"]),
                             float(r["zoom_ratio"]) * float(r["scale_jitter"]) / 10.0)
        if k.pop("sweep", False):
            (px, py), info = localize_sweep(ref, search, **k)
        else:
            (px, py), info = L.localize(ref, search, **k)
        e = float(np.hypot(px - float(r["true_x"]), py - float(r["true_y"])))
        errs.append(e); scores.append(info["score"])
        thetas.append(info["theta"]); scales.append(info["scale"])
        if verbose:
            print(f"      pair {r['pair_id']} {r['dram_node']:<13} "
                  f"zoom {float(r['zoom_ratio']):5.2f} rot {float(r['rotation_deg']):+5.2f} | "
                  f"th_hat {info['theta']:+6.2f} sc_hat {info['scale']:.4f} "
                  f"(sc_true {float(r['zoom_ratio'])*float(r['scale_jitter'])/10:.4f}) "
                  f"| ncc {info['score']:.3f} err {e:8.2f}")
    e = np.array(errs)
    return dict(name=name, mean=e.mean(), median=float(np.median(e)),
                p5=int((e <= 5).sum()), p25=int((e <= 25).sum()), n=len(e),
                ncc=float(np.mean(scores)), errs=e,
                theta=np.array(thetas), scale=np.array(scales))


def main(data_dir, verbose):
    rows = load(data_dir)
    print(f"dataset: {data_dir}   pairs: {len(rows)}\n")
    print(f"{'config':<20} {'meanNCC':>8} {'meanErr':>9} {'medErr':>9} "
          f"{'<=5px':>7} {'<=25px':>7}")
    print("-" * 66)
    out = []
    for name, kw in CONFIGS:
        if verbose:
            print(f"  [{name}]")
        res = run(data_dir, rows, name, kw, verbose)
        out.append(res)
        print(f"{res['name']:<20} {res['ncc']:8.3f} {res['mean']:9.2f} "
              f"{res['median']:9.2f} {res['p5']:>4}/{res['n']:<2} "
              f"{res['p25']:>4}/{res['n']:<2}")

    print("\n--- geometry estimation error (Stage 1) ---")
    tt = np.array([float(r["rotation_deg"]) for r in rows])
    st = np.array([float(r["zoom_ratio"]) * float(r["scale_jitter"]) / 10.0 for r in rows])
    for res in out:
        if "ORACLE" in res["name"] or res["name"].startswith("A"):
            continue
        print(f"{res['name']:<20} theta MAE {np.abs(res['theta']-tt).mean():6.3f} deg"
              f"   scale MAE {np.abs(res['scale']-st).mean():.4f}"
              f"  ({np.abs(res['scale']-st).mean()*1000:.1f} px on a 1000px ref)")

    print("\n--- per-pair error, best estimated vs oracle ---")
    best_est = min([o for o in out if "ORACLE" not in o["name"]],
                   key=lambda o: o["median"])
    best_orc = min([o for o in out if "ORACLE" in o["name"]], key=lambda o: o["median"])
    print(f"{'pair':>4} {'node':<13} {'zoom':>5} {best_est['name']:>18} "
          f"{best_orc['name']:>18}")
    for i, r in enumerate(rows):
        print(f"{r['pair_id']:>4} {r['dram_node']:<13} {float(r['zoom_ratio']):5.2f} "
              f"{best_est['errs'][i]:18.2f} {best_orc['errs'][i]:18.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/dram5")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    main(a.data, a.verbose)
