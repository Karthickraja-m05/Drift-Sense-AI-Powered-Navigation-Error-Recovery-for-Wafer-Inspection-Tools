"""
verify_v2.py -- ground-truth sanity check for the dram5 dataset.

Two independent tests per pair:

 A) NCC-at-GT       Rescale the reference to its true footprint (ref_box_px,
                    read from the CSV -- NOT hard-coded to 100), de-rotate it
                    by -rotation_deg, crop the search image at (true_x,true_y),
                    zero-mean both, correlate. A correct GT gives a clearly
                    positive peak.

 B) PEAK-IS-AT-GT   Slide that same rescaled reference over the WHOLE search
                    image and find the global NCC argmax. If the dataset is
                    honest, argmax should land on the GT. The distance between
                    argmax and GT is the real, non-trivial score -- unlike a
                    self-check where prediction == GT by construction.

Test B also reports the ambiguity ratio: best score divided by the best score
found OUTSIDE a 30 px exclusion disc around the winner. Ratio near 1.0 means
the array is degenerate (perfectly periodic) and no matcher can win; a ratio
comfortably above 1.0 means the metrology fingerprint is doing its job.

USAGE
    python verify_v2.py --data ../data/dram5
"""
import argparse
import csv
import os

import cv2
import numpy as np


def prep_reference(ref, box_px, rot_deg):
    """Undo the reference's relative geometry and bring it to search scale."""
    h = ref.shape[0]
    Mrot = cv2.getRotationMatrix2D((h / 2.0, h / 2.0), -rot_deg, 1.0)
    dero = cv2.warpAffine(ref, Mrot, (h, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT101)
    # rotation eats the corners -> keep the inscribed square, then rescale
    keep = int(h / np.sqrt(2)) // 2 * 2
    o = (h - keep) // 2
    dero = dero[o:o + keep, o:o + keep]
    side = max(8, int(round(box_px * keep / h)))
    return cv2.resize(dero, (side, side), interpolation=cv2.INTER_AREA)


def ncc_at(search, tmpl, cx, cy):
    s = tmpl.shape[0]
    x0, y0 = int(round(cx - s / 2.0)), int(round(cy - s / 2.0))
    x0 = int(np.clip(x0, 0, search.shape[1] - s))
    y0 = int(np.clip(y0, 0, search.shape[0] - s))
    win = search[y0:y0 + s, x0:x0 + s].astype(np.float64)
    t = tmpl.astype(np.float64)
    win -= win.mean(); t -= t.mean()
    d = np.sqrt((win ** 2).sum() * (t ** 2).sum())
    return 0.0 if d < 1e-9 else float((win * t).sum() / d)


def main(data_dir):
    with open(os.path.join(data_dir, "ground_truth.csv")) as f:
        rows = list(csv.DictReader(f))

    print(f"{'id':>3} {'node':<13} {'zoom':>5} {'box':>6} "
          f"{'ncc@GT':>7} {'peak':>7} {'peak_err':>9} {'ambig':>6}  verdict")
    print("-" * 78)

    errs, nccs, ambigs = [], [], []
    for r in rows:
        ref = cv2.imread(os.path.join(data_dir, r["ref_path"]), cv2.IMREAD_GRAYSCALE)
        search = cv2.imread(os.path.join(data_dir, r["search_path"]), cv2.IMREAD_GRAYSCALE)
        gx, gy = float(r["true_x"]), float(r["true_y"])
        box = float(r["ref_box_px"])
        tmpl = prep_reference(ref, box, float(r["rotation_deg"]))

        # --- A ---
        n_gt = ncc_at(search, tmpl, gx, gy)

        # --- B ---
        resp = cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED)
        _, peak, _, loc = cv2.minMaxLoc(resp)
        s = tmpl.shape[0]
        px, py = loc[0] + s / 2.0, loc[1] + s / 2.0
        err = float(np.hypot(px - gx, py - gy))

        masked = resp.copy()
        cv2.circle(masked, loc, 30, -1.0, -1)
        runner = float(masked.max())
        ambig = peak / runner if runner > 1e-6 else float("inf")

        v = "OK" if err <= 5 else ("NEAR" if err <= 25 else "FAIL")
        print(f"{r['pair_id']:>3} {r['dram_node']:<13} {float(r['zoom_ratio']):5.2f} "
              f"{box:6.1f} {n_gt:7.3f} {peak:7.3f} {err:9.2f} {ambig:6.2f}  {v}")
        errs.append(err); nccs.append(n_gt); ambigs.append(ambig)

    errs = np.array(errs)
    print("-" * 78)
    print(f"pairs            : {len(errs)}")
    print(f"mean NCC @ GT    : {np.mean(nccs):.3f}   (>0.30 healthy)")
    print(f"mean peak error  : {np.mean(errs):.2f} px")
    print(f"median peak error: {np.median(errs):.2f} px")
    print(f"<= 5 px          : {int((errs <= 5).sum())}/{len(errs)}")
    print(f"<=25 px          : {int((errs <= 25).sum())}/{len(errs)}")
    print(f"mean ambiguity   : {np.mean(ambigs):.2f}x  (>1.05 = fingerprint works,"
          f" ~1.00 = degenerate periodic)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/dram5")
    main(ap.parse_args().data)
