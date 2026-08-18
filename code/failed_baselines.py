"""
failed_baselines.py -- the methods a reviewer will ask "why not just use X?".

A documented failure is a result. Each baseline here is the standard textbook
answer to some part of the problem; each one breaks for a specific, nameable
reason, and that reason is the slide.

  1. SIFT + ratio test + RANSAC       Lowe 2004 / Fischler & Bolles 1981
  2. ORB  + ratio test + RANSAC       Rublee et al. 2011
  3. Phase correlation alone          Kuglin & Hines 1975

Predicted failure modes (recorded BEFORE running, so the result is a test and
not a post-hoc story):
  * SIFT/ORB: a periodic lattice makes every keypoint's descriptor near-identical
    to its counterparts at every other lattice site. Lowe's ratio test compares
    the best match to the second-best; when the second-best is a lattice twin,
    the ratio approaches 1 and the test rejects nearly every correspondence.
    Whatever survives is geometrically inconsistent, so RANSAC either finds no
    consensus or locks onto a wrong-but-consistent lattice offset.
  * Phase correlation: assumes the two images differ by a pure TRANSLATION of
    the whole frame. Here the reference covers 1% of the search image's area and
    is 10x finer, so the model is simply false; the correlation surface has no
    dominant peak.

Each baseline reports the same metrics as the main pipeline, plus its own
diagnostic (inlier count / match count) so the failure is explained, not just
recorded.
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


def _kp_match(ref, search, detector, ratio=0.75, min_inliers=4):
    """Detect on the reference downsampled to search sampling (giving the
    method the 10x scale gap for free -- i.e. the most generous possible
    version of this baseline) and on the search image, match, RANSAC."""
    ref_small = cv2.resize(ref, (L.OUT // L.ZOOM, L.OUT // L.ZOOM),
                           interpolation=cv2.INTER_AREA)
    k1, d1 = detector.detectAndCompute(ref_small, None)
    k2, d2 = detector.detectAndCompute(search, None)
    diag = dict(kp_ref=len(k1) if k1 else 0, kp_search=len(k2) if k2 else 0,
                raw_matches=0, ratio_passed=0, inliers=0)
    if d1 is None or d2 is None or len(k1) < 2 or len(k2) < 2:
        return None, diag

    norm = (cv2.NORM_HAMMING if d1.dtype == np.uint8 else cv2.NORM_L2)
    bf = cv2.BFMatcher(norm)
    knn = bf.knnMatch(d1, d2, k=2)
    diag["raw_matches"] = len(knn)
    good = [m for m, n in (p for p in knn if len(p) == 2)
            if m.distance < ratio * n.distance]
    diag["ratio_passed"] = len(good)
    if len(good) < min_inliers:
        return None, diag

    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    Mx, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                           ransacReprojThreshold=3.0)
    if Mx is None:
        return None, diag
    diag["inliers"] = int(mask.sum()) if mask is not None else 0
    if diag["inliers"] < min_inliers:
        return None, diag
    c = np.array([[[ref_small.shape[1] / 2.0, ref_small.shape[0] / 2.0]]],
                 np.float32)
    p = cv2.transform(c, Mx)[0, 0]
    return (float(p[0]), float(p[1])), diag


def _phase_corr(ref, search):
    """Phase correlation between the whole search image and the reference
    resized to the same 1000x1000 canvas. This is the honest form of the
    baseline: phase correlation is a global-translation estimator and has no
    mechanism for 'the template occupies 1% of the frame'."""
    ref_small = cv2.resize(ref, (L.OUT // L.ZOOM, L.OUT // L.ZOOM),
                           interpolation=cv2.INTER_AREA)
    pad = np.zeros_like(search, np.float32)
    h, w = ref_small.shape
    pad[:h, :w] = ref_small.astype(np.float32) / 255.0
    a = np.ascontiguousarray(pad, np.float64)
    b = np.ascontiguousarray(search.astype(np.float32) / 255.0, np.float64)
    win = cv2.createHanningWindow((search.shape[1], search.shape[0]), cv2.CV_64F)
    (dx, dy), _ = cv2.phaseCorrelate(a, b, win)
    # the reference patch sits at the top-left of the padded canvas, centred at
    # (w/2, h/2); the recovered shift moves it to its location in `search`
    return (w / 2.0 + dx, h / 2.0 + dy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    d = os.path.join(HERE, "..", "data", a.split)
    rows = list(csv.DictReader(open(os.path.join(d, "ground_truth.csv"))))
    if a.limit:
        rows = rows[:a.limit]
    true = np.array([[float(r["true_x"]), float(r["true_y"])] for r in rows])
    styles = [r["style"] for r in rows]
    pitches = [float(r["pitch"]) for r in rows]
    modulo = a.split == "hard_periodic"

    methods = {
        "SIFT+ratio+RANSAC": lambda r, s: _kp_match(r, s, cv2.SIFT_create()),
        "ORB+ratio+RANSAC": lambda r, s: _kp_match(
            r, s, cv2.ORB_create(nfeatures=4000)),
        "PhaseCorrelation": lambda r, s: (_phase_corr(r, s), {}),
    }

    results = []
    for name, fn in methods.items():
        preds, secs, nfail, diags = [], [], 0, []
        for r in rows:
            ref = cv2.imread(os.path.join(d, r["ref_path"]), 0)
            srch = cv2.imread(os.path.join(d, r["search_path"]), 0)
            t0 = time.perf_counter()
            p, diag = fn(ref, srch)
            secs.append(time.perf_counter() - t0)
            diags.append(diag)
            if p is None:
                nfail += 1
                # a method that refuses to answer still has to be scored; the
                # tool must go somewhere, so we credit it the centre of the
                # search image (the tool's own prior belief)
                p = (L.OUT / 2.0, L.OUT / 2.0)
            preds.append(p)
        err = M.errors(preds, true, styles, pitches, modulo=modulo)
        res = M.summarize(err, secs)
        res["name"] = name
        res["no_solution_rate"] = nfail / len(rows)
        if diags and diags[0]:
            for k in diags[0]:
                res[f"mean_{k}"] = float(np.mean([x.get(k, 0) for x in diags]))
        results.append(res)
        print(f"{name:20s} med={res['median_px']:7.1f} p90={res['p90_px']:7.1f} "
              f"s@5={res['succ@5']:5.1%} s@10={res['succ@10']:5.1%} "
              f"s@25={res['succ@25']:5.1%} cat={res['catastrophic>100px']:5.1%} "
              f"nosol={res['no_solution_rate']:5.1%} "
              f"{res['sec_per_pair']:.2f}s", flush=True)
        for k in res:
            if k.startswith("mean_"):
                print(f"     {k} = {res[k]:.1f}", flush=True)

    if a.out:
        json.dump(results, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
