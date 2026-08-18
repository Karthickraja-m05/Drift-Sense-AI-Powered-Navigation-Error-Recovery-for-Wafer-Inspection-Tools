"""build_tensors.py -- pack the generated pairs into compact arrays for the
two-head CNN, with labels taken from ground truth and from the measured
classical outcome.

INPUT REPRESENTATION (3 channels, S x S uint8)
----------------------------------------------
  ch0  ref, resized 1000 -> S
  ch1  search, resized 1000 -> S
  ch2  search, CENTRE CROP S x S at native resolution

Why three and not two. The two heads want incompatible views of the search
image, so we give them both rather than compromising on one:

  * The GEOMETRY head needs the lattice. The search image has a ~7 px pitch, so
    resizing 1000 -> 256 aliases it into oblivion; a native centre crop keeps
    ~36 periods intact (ch2). Any crop will do -- lattice orientation and pitch
    are global properties of the image, so this does NOT need to overlap the
    ground-truth window.
  * The AMBIGUITY head needs the opposite: whole-image context, to judge whether
    the reference window's content occurs once or a thousand times in the search
    field. That is a global-structure question, and the resized views (ch0/ch1)
    carry exactly that while discarding the lattice detail that would distract.

Rotation lives in the reference (the generator rotates the ref crop and leaves
the search axis-aligned), so ch0 alone determines theta; scale is a ratio of
pitches and needs ch0 together with ch2.

LABELS
------
  theta      rotation_deg                       (degrees, ~U(-5, 5))
  log_scale  log(zoom_ratio * scale_jitter / 10)  -- the quantity
             localizer.build_template actually consumes, so the head predicts
             the thing that gets used rather than a proxy of it.
  fail       1 if the measured classical error > TOL px.

`fail` is deliberately the OBSERVED outcome of the classical pipeline, not a
hand-made proxy such as `pure_periodic` or a dummy_frac threshold. Session-5
measurement showed those proxies are poor predictors: hard-band pairs still
succeed 95.6% of the time at low noise and fail mainly when high noise is ALSO
present. Training on the proxy would teach the net a rule we already know and
that is already wrong; training on the outcome lets it learn the interaction.
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np

TOL = 5.0


def pack(data_root, sets, outcomes, size, out_path):
    X, Y, meta = [], [], []
    for sname in sets:
        d = os.path.join(data_root, sname)
        rows = {int(r["pair_id"]): r
                for r in csv.DictReader(open(os.path.join(d, "ground_truth.csv")))}
        by_id = {o["pair_id"]: o for o in outcomes.get(sname, [])}
        for pid in sorted(rows):
            r = rows[pid]
            o = by_id.get(pid)
            if o is None:
                continue
            ref = cv2.imread(os.path.join(d, r["ref_path"]), cv2.IMREAD_GRAYSCALE)
            srch = cv2.imread(os.path.join(d, r["search_path"]), cv2.IMREAD_GRAYSCALE)
            if ref is None or srch is None:
                continue
            h, w = srch.shape
            a0, b0 = (h - size) // 2, (w - size) // 2
            x = np.stack([
                cv2.resize(ref, (size, size), interpolation=cv2.INTER_AREA),
                cv2.resize(srch, (size, size), interpolation=cv2.INTER_AREA),
                srch[a0:a0 + size, b0:b0 + size],
            ], 0)
            theta = float(r["rotation_deg"])
            log_s = float(np.log(float(r["zoom_ratio"]) * float(r["scale_jitter"]) / 10.0))
            X.append(x)
            Y.append([theta, log_s, 1.0 if o["err"] > TOL else 0.0])
            meta.append(dict(set=sname, pair_id=pid, err=o["err"],
                             pure=int(r["pure_periodic"]),
                             hard=int(r.get("hard_band", 0)),
                             noise=float(r["noise_scale"]),
                             dummy=float(r.get("dummy_frac", -1)),
                             node=r["dram_node"],
                             theta_cls=o["theta_hat"], scale_cls=o["scale_hat"],
                             scale_true=o["scale_true"]))
    X = np.stack(X).astype(np.uint8)
    Y = np.asarray(Y, np.float32)
    np.savez_compressed(out_path, X=X, Y=Y, meta=json.dumps(meta))
    mb = os.path.getsize(out_path) / 1e6
    print(f"{out_path}  X={X.shape} {X.dtype}  Y={Y.shape}  "
          f"fail={int(Y[:, 2].sum())}/{len(Y)} ({100*Y[:,2].mean():.1f}%)  {mb:.0f} MB")
    return X, Y, meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/home/claude/ps2/data")
    ap.add_argument("--outcomes", default="/home/claude/ps2/classical_outcomes.json")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--out-dir", default="/home/claude/ps2/tensors")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    oc = json.load(open(a.outcomes))
    pack(a.data_root, ["train_wide", "train_ns3", "train_hard", "pure_extra"],
         oc, a.size, os.path.join(a.out_dir, "train.npz"))
    pack(a.data_root, ["val_wide"], oc, a.size,
         os.path.join(a.out_dir, "val.npz"))
