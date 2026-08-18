"""
generator_v0.py -- PS2 Drift-Sense: minimal one-pair sanity generator.

Produces ONE example pair for the wafer-inspection navigation-error problem:

  reference.png : 1000x1000 grayscale, DRAM-style die region at FULL resolution
  search.png    : 1000x1000 grayscale, SAME die but 10x the physical field of
                  view (built at 10000x10000 then INTER_AREA-downsampled to
                  1000x1000, so the reference region occupies ~100x100 px)

Realism (grounded in SEM imaging physics -- see PS2_SESSION_LOG.md refs):
  * secondary-electron edge brightening (bright halo along feature edges)
  * beam PSF blur
  * Poisson shot noise (dominant SEM noise source)
  * additive Gaussian readout noise
  * gain/offset drift between the two captures
  * noise drawn INDEPENDENTLY for each image -- they are two separate captures

Usage:
    python generator_v0.py --out ../data/demo --seed 7
"""
import argparse
import os

import cv2
import numpy as np


# ----------------------------------------------------------------------------
# 1. Clean DRAM-style layout
# ----------------------------------------------------------------------------
def make_dram_master(size, pitch, line_w, via_r, phase_x=0, phase_y=0):
    """Periodic DRAM array: horizontal word lines x vertical bit lines,
    with a contact/via dot at every intersection.

    Built by rendering ONE unit cell and np.tile-ing it -- fast, low peak
    memory, and guarantees the pattern is genuinely continuous/periodic the
    way a real die array is.
    """
    # --- one unit cell of side `pitch` ---
    cell = np.full((pitch, pitch), 0.22, dtype=np.float32)   # dark dielectric
    cell[:line_w, :] = 0.52                                  # word line  (horiz)
    cell[:, :line_w] = 0.58                                  # bit line   (vert)
    c = line_w // 2
    cv2.circle(cell, (c, c), via_r, 0.88, -1)                # contact / via

    reps = int(np.ceil(size / pitch)) + 1
    master = np.tile(cell, (reps, reps))
    # phase shift so the array origin is not pinned to (0,0)
    master = np.roll(master, (phase_y, phase_x), axis=(0, 1))
    return np.ascontiguousarray(master[:size, :size])


def add_periphery(img, rng):
    """Break perfect periodicity: a blank scribe/route strip and a dummy
    peripheral-circuitry block. Real dies are not infinite grids, and these
    aperiodic cues are what a localizer can actually lock onto."""
    s = img.shape[0]
    w = int(rng.integers(s // 40, s // 18))                  # vertical strip
    x0 = int(rng.integers(s // 6, s - w - s // 6))
    img[:, x0:x0 + w] = 0.34
    h = int(rng.integers(s // 40, s // 18))                  # horizontal strip
    y0 = int(rng.integers(s // 6, s - h - s // 6))
    img[y0:y0 + h, :] = 0.34
    b = int(rng.integers(s // 14, s // 8))                   # dummy block
    by = int(rng.integers(0, s - b))
    bx = int(rng.integers(0, s - b))
    img[by:by + b, bx:bx + b] = 0.66
    return img


# ----------------------------------------------------------------------------
# 2. SEM capture simulation  (call ONCE PER IMAGE -- never share the noise)
# ----------------------------------------------------------------------------
def sem_capture(clean, rng, dose=140.0, blur=1.0, edge_gain=0.35, read_sigma=0.02):
    img = clean.astype(np.float32, copy=True)

    # secondary-electron edge brightening
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    edges = cv2.magnitude(gx, gy)
    edges /= (edges.max() + 1e-8)
    img += edge_gain * edges

    # electron-beam point-spread function
    img = cv2.GaussianBlur(img, (0, 0), sigmaX=blur, sigmaY=blur)

    # Poisson shot noise (dominant SEM noise term); lower dose = grainier
    img = rng.poisson(np.clip(img, 0, None) * dose).astype(np.float32) / dose

    # detector / amplifier readout noise
    img += rng.normal(0, read_sigma, img.shape).astype(np.float32)

    # per-capture brightness & contrast drift
    img = img * rng.uniform(0.90, 1.10) + rng.uniform(-0.05, 0.05)
    return img


def to_png(img):
    """Robust percentile stretch to 8-bit (mimics the tool's auto-contrast)."""
    lo, hi = np.percentile(img, 0.5), np.percentile(img, 99.5)
    return np.clip((img - lo) / (hi - lo + 1e-8) * 255.0, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------
# 3. One pair
# ----------------------------------------------------------------------------
def generate_pair(out_dir, seed=7):
    rng = np.random.default_rng(seed)
    OUT, ZOOM = 1000, 10
    MASTER = OUT * ZOOM                       # 10000 x 10000 = the wide FOV

    pitch = int(rng.integers(45, 85))         # master-scale array pitch (px)
    line_w = max(6, pitch // int(rng.integers(4, 7)))
    via_r = max(4, line_w // 2)

    master = make_dram_master(
        MASTER, pitch, line_w, via_r,
        phase_x=int(rng.integers(0, pitch)), phase_y=int(rng.integers(0, pitch)),
    )
    master = add_periphery(master, rng)

    # --- true location of the reference region inside the wide FOV ---
    m = OUT // 2 + 100
    tx = int(rng.integers(m, MASTER - m))
    ty = int(rng.integers(m, MASTER - m))

    # REFERENCE: full-resolution 1000x1000 crop
    ref_clean = master[ty - OUT // 2: ty + OUT // 2,
                       tx - OUT // 2: tx + OUT // 2].copy()

    # SEARCH: whole 10x FOV, optically downsampled to the same 1000x1000 sensor
    search_clean = cv2.resize(master, (OUT, OUT), interpolation=cv2.INTER_AREA)
    del master

    gt_x, gt_y = tx / ZOOM, ty / ZOOM         # ground truth in search coords

    # two INDEPENDENT captures: search is lower dose / noisier (coarser scan)
    ref_img = sem_capture(ref_clean, rng, dose=rng.uniform(150, 320),
                          blur=rng.uniform(0.7, 1.4), read_sigma=0.02)
    search_img = sem_capture(search_clean, rng, dose=rng.uniform(60, 140),
                             blur=rng.uniform(0.8, 1.6), read_sigma=0.035)

    os.makedirs(out_dir, exist_ok=True)
    ref_p = os.path.join(out_dir, "reference.png")
    sea_p = os.path.join(out_dir, "search.png")
    cv2.imwrite(ref_p, to_png(ref_img))
    cv2.imwrite(sea_p, to_png(search_img))

    # --- visual proof: search image with the GT box + a zoomed inset ---
    vis = cv2.cvtColor(to_png(search_img), cv2.COLOR_GRAY2BGR)
    half = OUT // (2 * ZOOM)                                   # = 50 px
    cv2.rectangle(vis, (int(gt_x) - half, int(gt_y) - half),
                  (int(gt_x) + half, int(gt_y) + half), (0, 0, 255), 2)
    patch = vis[max(0, int(gt_y) - half):int(gt_y) + half,
                max(0, int(gt_x) - half):int(gt_x) + half]
    inset = cv2.resize(patch, (300, 300), interpolation=cv2.INTER_NEAREST)
    vis[10:310, 10:310] = inset
    cv2.rectangle(vis, (10, 10), (310, 310), (0, 255, 255), 2)
    vis_p = os.path.join(out_dir, "search_gt_overlay.png")
    cv2.imwrite(vis_p, vis)

    print(f"pitch={pitch}px  line_w={line_w}px  via_r={via_r}px  (master scale)")
    print(f"reference.png          {cv2.imread(ref_p, 0).shape}  -> {ref_p}")
    print(f"search.png             {cv2.imread(sea_p, 0).shape}  -> {sea_p}")
    print(f"search_gt_overlay.png  {cv2.imread(vis_p, 0).shape}  -> {vis_p}")
    print(f"master FOV             {MASTER}x{MASTER} px  ({ZOOM}x the reference)")
    print(f"ground truth center    ({gt_x:.2f}, {gt_y:.2f}) in search coords")
    print(f"reference occupies     ~{OUT // ZOOM}x{OUT // ZOOM} px of the search image")
    return ref_p, sea_p, gt_x, gt_y


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../data/demo")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    generate_pair(a.out, a.seed)
