"""
generator_v2.py -- DRAM-ONLY dataset generator for PS2 (Drift-Sense localization).

WHY v2 EXISTS
-------------
generator.py built the 10000x10000 master with np.tile() of a single unit cell.
That makes the master MATHEMATICALLY PERFECTLY PERIODIC: every die cell is a
bit-for-bit clone of every other. NCC is then identical at ~10,000 candidate
positions, the localizer flags AMBIGUOUS, falls back to the "closest to centre"
tiebreak, and every prediction collapses toward (500,500). That is the entire
cause of the 386 px mean error -- not "logic patterns", not "low NCC".

v2 never tiles. It renders ONE continuous master canvas of size (1000 * zoom)
with per-line position jitter, per-line width jitter, and per-contact radius
jitter applied independently across the WHOLE canvas. Every region therefore
carries a unique metrology fingerprint -- which is exactly what real wafer
alignment locks onto. The array still LOOKS periodic; it is not.

PER-PAIR RECIPE (as specified)
------------------------------
  1. Pick DRAM node       -> random from 5 nodes
  2. Pick rotation        -> uniform(-5, +5) deg
  3. Pick zoom ratio      -> uniform(9.1, 11.0)
  4. Pick noise scale     -> 70% 1.0, 22% 1.5, 8% 2.0
  5. Pure periodic?       -> 10% Yes (no scribe, hardest), 90% No (scribe lines)
  6. GT position          -> random, >= 80 search-px from any edge or scribe line

  STEP 1  Render DRAM master canvas, size M = round(1000 * zoom), at 1 nm/px
  STEP 2  Add scribe lines at 33% and 67% (both axes) unless pure_periodic
  STEP 3  Pick GT (tx, ty) = top-left of the 1000x1000 reference window
  STEP 4  Crop reference window from master
  STEP 5  Apply rotation + scale jitter to REFERENCE (stage tilt / mag drift)
  STEP 6  REF   = sem_capture(warped crop)      -- cleaner, high dose
  STEP 7  SEARCH = downsample(master, zoom) -> 1000x1000, then sem_capture()
                   -- noisier, vignette + barrel + shear (wide-FOV optics)
  STEP 8  Save ref.png, search.png, gt overlay, append to ground_truth.csv

GROUND TRUTH
------------
  true_x = (tx + 500) / zoom
  true_y = (ty + 500) / zoom
Rotation and scale jitter are applied ABOUT THE CROP CENTRE, so the centre
coordinate is invariant under them. GT stays exact.

The reference footprint inside the search image is 1000/zoom px per side
(90.9 px at zoom=11.0, 109.9 px at zoom=9.1). It is NOT always 100 px --
any verifier that hard-codes a 100x100 crop is wrong; use ref_box_px.

USAGE
-----
    python generator_v2.py --num 5 --out ../data/dram5 --seed 7
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "official"))
from src.presets import get_preset                       # noqa: E402
from src.patterns.dram import generate_dram_canvas       # noqa: E402
from src import sem_imaging as si                        # noqa: E402

REF_SIZE = 1000
PX_NM = 1.0                     # reference sampling: 1 nm / px

# --- knob 1: the 5 DRAM nodes -------------------------------------------------
DRAM_NODES = ["dram_1x", "dram_dense", "dram_loose", "dram_wide", "dram_compact"]

# --- knob 2..6: sampling distributions ---------------------------------------
ROT_DEG_RANGE      = (-5.0, 5.0)
ZOOM_RANGE         = (9.1, 11.0)
SCALE_JITTER_RANGE = (0.97, 1.03)      # magnification drift between captures
NOISE_SCALES       = ([1.0, 1.5, 2.0], [0.70, 0.22, 0.08])

# Extended ladder, selected by --noise-profile wide.
# WHY: the official PS2 test set is specified to be "MORE noisy than the
# training examples". A model whose training distribution STOPS at 2.0x must
# extrapolate on the test set; one trained to 3.0x interpolates. Extrapolation
# is where learned components fail silently, so the training range has to
# CONTAIN the test range rather than sit below it. The original v2 profile is
# kept verbatim as the default so the certified 700 pairs remain byte-for-byte
# reproducible -- changing the default would silently invalidate them.
NOISE_SCALES_WIDE  = ([1.0, 1.5, 2.0, 2.5, 3.0], [0.40, 0.25, 0.18, 0.11, 0.06])
PURE_PERIODIC_P    = 0.10
EDGE_MARGIN_SPX    = 80.0              # search-pixels clear of edge AND scribe

# --- scribe lane geometry -----------------------------------------------------
SCRIBE_FRACS   = (0.33, 0.67)
SCRIBE_W_SPX   = 22.0                  # scribe width in SEARCH px
SCRIBE_VAL     = 26                    # near-black dielectric lane

# --- intra-die aperiodic structure -------------------------------------------
# WHY THIS EXISTS: the DRAM canvas carries per-line position jitter of ~1.5 nm.
# At 1 nm/px that is 1.5 ref-px -- but the search image is decimated 10x, so the
# jitter becomes 0.15 search-px and is annihilated by area averaging. Sub-pixel
# jitter CANNOT disambiguate a periodic array at low magnification. The only
# features that survive 10x decimation are those larger than ~10 ref-px. Real
# DRAM has exactly such features: MAT/sub-array boundaries carrying sense-amp
# and word-line-driver strips, redundancy rows, and dummy fill blocks. Their
# spacing is irregular, so every neighbourhood gets a unique signature.
MAT_PITCH_SPX  = (55.0, 115.0)         # sub-array block size, search px
MAT_W_SPX      = (5.0, 11.0)           # sense-amp strip width, search px
MAT_VAL        = (95, 165)             # strip greyscale range
N_DUMMY_BLOCKS = (10, 20)              # redundancy / fill blocks per master

# A reference window is only GLOBALLY unique if it contains content that occurs
# once in the whole search image. Strips alone are not enough -- there are ~100
# strip crossings, all similar. So every non-pure-periodic pair is required to
# straddle at least one dummy/redundancy block, whose size, shape and position
# are drawn independently. mark values: 1 = MAT strip, 2 = dummy block.
MIN_DUMMY_FRAC = 0.04

# --hard band: hard-BUT-SOLVABLE pairs.
# The >=4% dummy requirement above is precisely what guarantees solvability, and
# it is why the classical localizer scores 100% on the solvable subset -- every
# reference window is handed a strong, globally unique cue. That leaves a
# learned re-ranker nothing to improve. Restricting the dummy fraction to a
# narrow LOW band instead yields windows where the aperiodic cue is present but
# weak: the answer is still determinable, but correlation alone starts to miss
# it. That band is the only regime in which a learned Stage 3 can earn its
# place, and it is also the closest analogue to the test set's "highly periodic
# array region where correct localization is genuinely difficult".
HARD_DUMMY_BAND = (0.008, 0.030)


# =============================================================================
# STEP 2  --  scribe lanes
# =============================================================================
def add_scribe_lines(master, zoom, rng):
    """Dark inter-die lanes at 33% and 67% on both axes. Returns (canvas, bands)
    where bands = list of (axis, lo_master_px, hi_master_px)."""
    M = master.shape[0]
    w = SCRIBE_W_SPX * zoom
    bands = []
    for frac in SCRIBE_FRACS:
        c = frac * M + rng.normal(0, 0.004 * M)          # lanes are not exact
        lo, hi = int(round(c - w / 2)), int(round(c + w / 2))
        lo, hi = max(lo, 0), min(hi, M)
        master[lo:hi, :] = SCRIBE_VAL                    # horizontal lane
        master[:, lo:hi] = SCRIBE_VAL                    # vertical lane
        # faint alignment-mark speckle so the lane is not a pure flat field
        for _ in range(rng.integers(2, 5)):
            cx = int(rng.integers(0, M)); cy = (lo + hi) // 2
            cv2.rectangle(master, (cx, cy - int(w * .18)),
                          (cx + int(w * .5), cy + int(w * .18)), 120, -1)
            cv2.rectangle(master, (cy - int(w * .18), cx),
                          (cy + int(w * .18), cx + int(w * .5)), 120, -1)
        bands.append((lo, hi))
    return master, bands


# =============================================================================
# STEP 2b  --  intra-die aperiodic structure (the actual disambiguator)
# =============================================================================
def add_intra_die_structure(master, zoom, rng):
    """MAT boundary strips at IRREGULAR spacing + dummy/redundancy fill blocks.
    Returns a uint8 mask marking every aperiodic pixel, used later to guarantee
    that each reference window contains at least one such feature."""
    M = master.shape[0]
    mark = np.zeros((M, M), np.uint8)

    for axis in (0, 1):
        pos = rng.uniform(0.3, 1.0) * rng.uniform(*MAT_PITCH_SPX) * zoom
        while pos < M:
            w = int(round(rng.uniform(*MAT_W_SPX) * zoom))
            lo, hi = int(pos), min(int(pos) + w, M)
            if hi > lo:
                val = int(rng.integers(*MAT_VAL))
                # strip is a solid driver/sense-amp band with a faint sub-texture
                band = np.full((hi - lo, M), val, np.uint8)
                step = max(4, int(round(rng.uniform(14, 26) * zoom / 10)))
                band[:, ::step] = np.clip(val + 45, 0, 255)
                if axis == 0:
                    master[lo:hi, :] = band
                    mark[lo:hi, :] = 1
                else:
                    master[:, lo:hi] = band.T
                    mark[:, lo:hi] = 1
            pos += rng.uniform(*MAT_PITCH_SPX) * zoom * rng.uniform(0.78, 1.22)

    for _ in range(int(rng.integers(*N_DUMMY_BLOCKS))):
        bw = int(rng.uniform(28, 70) * zoom)
        bh = int(rng.uniform(28, 70) * zoom)
        if bw >= M or bh >= M:
            continue
        x0 = int(rng.integers(0, M - bw)); y0 = int(rng.integers(0, M - bh))
        kind = rng.random()
        if kind < 0.45:                       # dense dummy fill
            blk = np.full((bh, bw), 58, np.uint8)
            s = max(3, int(round(rng.uniform(9, 16) * zoom / 10)))
            blk[::s, :] = 175; blk[:, ::s] = 160
        elif kind < 0.8:                      # blank keep-out / capacitor plate
            blk = np.full((bh, bw), int(rng.integers(70, 110)), np.uint8)
        else:                                 # coarse redundancy array
            blk = np.full((bh, bw), 48, np.uint8)
            s = max(6, int(round(rng.uniform(22, 38) * zoom / 10)))
            blk[::s, :] = 150; blk[:, ::s] = 168
            blk[::s, ::s] = 230
        master[y0:y0 + bh, x0:x0 + bw] = blk
        mark[y0:y0 + bh, x0:x0 + bw] = 2

    return master, mark


# =============================================================================
# STEP 2c  --  SE edge brightening (secondary-electron halo)
# =============================================================================
# NOT provided by official/src/sem_imaging.py. That module has 11 effects --
# PSF blur, vignette, gamma, barrel, charging streaks, area decimation, raster
# drift, shot noise, detector noise, speckle, salt-and-pepper -- and no edge
# term of any kind. Without it the images are missing the single most
# recognisable SEM signature.
#
# Physics: secondary electrons escape far more easily from a sloped or convex
# surface than from a flat one, because the escape depth is reached over a
# larger solid angle. Sidewalls, corners and contact rims therefore read much
# brighter than the plateau they belong to.
#
# WHY IT IS APPLIED TO THE MASTER, NOT TO EACH CAPTURE:
# the halo is a property of the specimen-beam interaction, so its width is
# fixed in NANOMETRES. Applying it once at 1 nm/px means the reference sees a
# ~5 px rim while the 10x-decimated search sees the SAME rim at ~0.5 px, where
# area averaging smears it into a soft bloom. That cross-magnification
# appearance gap is real and is exactly what the localizer must survive.
# Applying the halo separately to each image at its own pixel scale would
# fabricate a matched rim that no real tool produces.
def add_edge_brightening(master, halo_nm, gain):
    """Morphological-gradient rim, blurred and added. Kept entirely in uint8 --
    a float32 Sobel on an 11000x11000 canvas would need ~1.5 GB of temporaries."""
    if gain <= 0:
        return master
    r = max(1, int(round(halo_nm)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    rim = cv2.morphologyEx(master, cv2.MORPH_GRADIENT, ker)
    rim = cv2.GaussianBlur(rim, (0, 0), halo_nm * 0.6)
    return cv2.addWeighted(master, 1.0, rim, gain, 0.0)


# =============================================================================
# STEP 3  --  legal ground-truth placement
# =============================================================================
def pick_gt(M, zoom, bands, mark, rng, tries=6000,
            min_dummy=None, max_dummy=1.0):
    """Top-left (tx,ty) of the 1000x1000 ref window such that:
      - the window is >= EDGE_MARGIN_SPX (search px) from every image edge,
      - the window is >= EDGE_MARGIN_SPX from every scribe band,
      - the window's dummy-block coverage lies in [min_dummy, max_dummy].

    With the defaults (min_dummy=MIN_DUMMY_FRAC, max_dummy=1.0) this is the
    original v2 behaviour: accept any window with >=4% dummy coverage, so the
    pair is solvable rather than a coin flip between 10,000 clones. Passing the
    HARD_DUMMY_BAND instead selects the weak-cue regime -- see that constant.

    The default is applied inside the body rather than in the signature so that
    the module-level constant stays the single source of truth.
    Returns None if no legal spot found."""
    if min_dummy is None:
        min_dummy = MIN_DUMMY_FRAC
    margin = EDGE_MARGIN_SPX * zoom
    lo, hi = margin, M - REF_SIZE - margin
    if hi <= lo:
        return None
    best = None
    for _ in range(tries):
        tx = float(rng.uniform(lo, hi))
        ty = float(rng.uniform(lo, hi))
        ok = True
        for (blo, bhi) in bands:
            for a in (tx, ty):                            # both axes have lanes
                if not (a + REF_SIZE + margin < blo or a - margin > bhi):
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue
        if mark is None:
            return tx, ty
        ix, iy = int(tx), int(ty)
        win = mark[iy:iy + REF_SIZE, ix:ix + REF_SIZE]
        dummy = float((win == 2).mean())
        strip = float((win == 1).mean())
        if min_dummy <= dummy <= max_dummy and strip > 0.0:
            return tx, ty
        # Fallback ranking when no window satisfies the band within `tries`.
        # In the default (max_dummy=1.0) case "more dummy is better", which is
        # the original behaviour. In the hard band that is backwards -- we want
        # the window CLOSEST to the band, from either side -- so rank by
        # negative distance to the band instead of by raw coverage.
        if max_dummy >= 1.0:
            score = dummy + 0.1 * strip
        else:
            dist = max(min_dummy - dummy, dummy - max_dummy, 0.0)
            score = -dist + 0.01 * strip
        if best is None or score > best[0]:
            best = (score, tx, ty)
    return None if best is None else (best[1], best[2])


# =============================================================================
# forward geometry:  where does a master point end up in the FINAL search image?
# =============================================================================
def _fwd_barrel(x, y, k, size):
    """apply_barrel_distortion is an INVERSE map (output samples input at
    n*f). A feature at input n_i therefore appears at output n_o solving
    n_i = n_o * (1 + k|n_o|^2). Fixed-point iteration converges fast for
    |k| < 0.05."""
    if k == 0.0:
        return x, y
    c = (size - 1) / 2.0
    nx, ny = (x - c) / c, (y - c) / c
    ox, oy = nx, ny
    for _ in range(24):
        f = 1.0 + k * (ox * ox + oy * oy)
        ox, oy = nx / f, ny / f
    return ox * c + c, oy * c + c


def _fwd_shear(x, y, shear_amp, jitter, size):
    """apply_raster_drift shifts row y by row_shift[y] via an inverse map, so a
    feature at input x lands at output x - row_shift[y]."""
    r = int(np.clip(round(y), 0, size - 1))
    return x - float(shear_amp * (r / max(size - 1, 1)) + jitter[r]), y


# =============================================================================
# STEP 5  --  relative stage geometry applied to the REFERENCE only
# =============================================================================
def warp_reference(master, tx, ty, rot_deg, scale):
    """Crop an oversized window, rotate+scale about its centre, then take the
    central REF_SIZE box. Oversizing keeps rotated corners filled with real
    silicon instead of replicated border pixels."""
    pad = int(REF_SIZE * 0.45)
    big = REF_SIZE + 2 * pad
    cx, cy = tx + REF_SIZE / 2.0, ty + REF_SIZE / 2.0
    x0, y0 = int(round(cx - big / 2.0)), int(round(cy - big / 2.0))
    M = master.shape[0]
    x0 = int(np.clip(x0, 0, M - big)); y0 = int(np.clip(y0, 0, M - big))
    win = master[y0:y0 + big, x0:x0 + big]

    # rotation centre must be the TRUE gt centre inside this window
    rcx, rcy = cx - x0, cy - y0
    Mrot = cv2.getRotationMatrix2D((rcx, rcy), rot_deg, scale)
    # translate so gt centre lands at the centre of the output box
    Mrot[0, 2] += REF_SIZE / 2.0 - rcx
    Mrot[1, 2] += REF_SIZE / 2.0 - rcy
    return cv2.warpAffine(win, Mrot, (REF_SIZE, REF_SIZE),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)


# =============================================================================
# STEPS 6 & 7  --  SEM capture
# =============================================================================
def capture_reference(crop, ns, rng):
    """High-mag capture: short FOV, high dose, minimal optical aberration."""
    return si.image_reference(
        crop, pixel_size_nm=PX_NM,
        spot_size_nm=float(rng.uniform(2.4, 3.6)),
        dose=float(rng.uniform(320, 520) / ns),
        rng=rng,
        detector_noise_sigma=2.2 * ns,
        drift_jitter_px=0.25 * ns,
        astigmatism_ratio=float(rng.uniform(0.96, 1.05)),
        vignette_strength=float(rng.uniform(0.02, 0.10)),
        gamma=float(rng.uniform(0.92, 1.08)),
        barrel_distortion_k=float(rng.uniform(-0.006, 0.006)),
        charging_streak_prob=0.25 * ns,
        charging_streak_intensity=0.35 * ns,
        speckle_sigma=0.035 * ns,   # multiplicative: scales with local brightness
        salt_pepper_prob=0.00015 * ns,
    )


def capture_search(master, zoom, ns, rng, gt_xy):
    """Wide-FOV capture: PSF blur at the FINE scale first (physically what the
    column does), THEN area-average decimation to 1000x1000, then the wide-FOV
    aberrations -- vignette, barrel, raster shear -- which are much stronger
    at low magnification.

    CRITICAL: raster shear and barrel distortion MOVE image content by up to
    ~15 px. If the ground truth is left at the ideal (tx+500)/zoom the label is
    off by 2+ array pitches and NCC at "GT" goes negative. So the same forward
    geometry is applied to the GT coordinate and the corrected value is what
    gets written to the CSV.
    """
    blurred = si.gaussian_psf_blur(master, float(rng.uniform(2.4, 3.6)), PX_NM,
                                   float(rng.uniform(0.96, 1.05)))
    img = cv2.resize(blurred, (REF_SIZE, REF_SIZE), interpolation=cv2.INTER_AREA)

    shear = float(rng.uniform(-1.8, 1.8))
    jitter = rng.normal(0, 0.5 * ns, size=REF_SIZE)
    k = float(rng.uniform(-0.016, 0.016))   # >|0.02| warps local scale ~3% and
                                            # degrades rigid template match at the periphery

    h, w = img.shape
    rows = np.arange(h)
    row_shift = (shear * (rows / max(h - 1, 1)) + jitter).astype(np.float32)
    map_x = np.arange(w, dtype=np.float32)[None, :] + row_shift[:, None]
    map_y = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w))
    img = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    img = si.apply_barrel_distortion(img, k)

    gx, gy = _fwd_shear(gt_xy[0], gt_xy[1], shear, jitter, REF_SIZE)
    gx, gy = _fwd_barrel(gx, gy, k, REF_SIZE)

    img = si.add_shot_noise(img, float(rng.uniform(110, 200) / ns), rng)
    img = si.add_detector_noise(img, 4.5 * ns, rng)
    img = si.add_speckle_noise(img, 0.095 * ns, rng)   # search is the low-dose scan
    img = si.add_salt_and_pepper_noise(img, 0.0004 * ns, rng)
    img = si.apply_vignette(img, float(rng.uniform(0.18, 0.34)))
    img = si.apply_gamma(img, float(rng.uniform(0.88, 1.12)))
    img = si.add_charging_streaks(img, 0.5 * ns, 0.5 * ns, rng)
    return img, float(gx), float(gy)


# =============================================================================
# STEP 8  --  overlay for eyeball verification
# =============================================================================
def save_overlay(path, search, ref, gx, gy, box, pair_id, meta):
    s = cv2.cvtColor(search, cv2.COLOR_GRAY2BGR)
    h = box / 2.0
    cv2.rectangle(s, (int(round(gx - h)), int(round(gy - h))),
                  (int(round(gx + h)), int(round(gy + h))), (0, 255, 255), 2)
    cv2.drawMarker(s, (int(round(gx)), int(round(gy))), (0, 0, 255),
                   cv2.MARKER_CROSS, 22, 2)
    r = cv2.cvtColor(cv2.resize(ref, (REF_SIZE, REF_SIZE)), cv2.COLOR_GRAY2BGR)
    cv2.rectangle(r, (2, 2), (REF_SIZE - 3, REF_SIZE - 3), (0, 255, 255), 3)
    pad = np.full((REF_SIZE, 14, 3), 60, np.uint8)
    out = np.hstack([r, pad, s])
    cv2.putText(out, f"REF  pair {pair_id:03d}  {meta['node']}", (14, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
    cv2.putText(out, f"SEARCH  zoom {meta['zoom']:.2f}x  rot {meta['rot']:+.2f}deg"
                     f"  noise {meta['ns']:.1f}x  scribe={not meta['pure']}",
                (REF_SIZE + 28, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2)
    cv2.putText(out, f"GT ({gx:.1f}, {gy:.1f})  box {box:.1f}px",
                (REF_SIZE + 28, REF_SIZE - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2)
    cv2.imwrite(path, out)


# =============================================================================
def generate(num, out_dir, seed, force_noise=None, force_pure=False,
             nodes=None, overlays=None, start=0, hard=False,
             noise_profile="v2"):
    """Generate pair ids [start, start+num).

    Every pair draws from its OWN generator seeded by (seed, pair_id), not from
    one shared stream. Two consequences that matter:

      * CHUNKABLE. `--num 500` and `--num 250` + `--num 250 --start 250`
        produce byte-identical output. Needed because a 500-pair run exceeds
        the wall-clock budget of a single session here.
      * REPRODUCIBLE PER PAIR. Pair 317 can be regenerated on its own to debug
        it, without replaying the 316 pairs before it.
    """
    img_dir = os.path.join(out_dir, "images")
    gt_dir = os.path.join(out_dir, "gt_check")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)
    node_pool = nodes or DRAM_NODES

    # Stratify the rare flags for small batches. Drawing pure_periodic i.i.d. at
    # p=0.10 gave 2-of-5 on seed 7, which is a 7% outcome but still an
    # unrepresentative demo set. For num <= 20 the counts are fixed instead.
    rng = np.random.default_rng(seed)
    if force_pure or force_noise is not None or start > 0:
        pure_idx, ns_plan, node_plan = None, None, None
    elif num <= 20:
        n_pure = int(round(num * PURE_PERIODIC_P))
        pure_idx = set(rng.choice(num, size=n_pure, replace=False).tolist())
        ns_plan = ([1.0] * num)
        for i, v in zip(rng.choice(num, size=min(num, max(1, round(num * 0.22))),
                                   replace=False), [1.5] * num):
            ns_plan[int(i)] = v
        ns_plan[int(rng.integers(0, num))] = 2.0
        node_plan = [DRAM_NODES[i % len(DRAM_NODES)]
                     for i in rng.permutation(num) % len(DRAM_NODES)]
    else:
        pure_idx, ns_plan, node_plan = None, None, None

    # CSV is written and flushed PER PAIR, not buffered to the end. A long run
    # that is interrupted then still leaves a valid, consistent CSV covering
    # every image actually on disk -- and --start lets it resume.
    csv_path = os.path.join(out_dir, "ground_truth.csv")
    append = start > 0 and os.path.isfile(csv_path)
    csv_f = open(csv_path, "a" if append else "w", newline="")
    writer = None

    rows = []
    pair_id = start
    end = start + num
    pair_try = 0        # retries for THIS pair, reset on success. Must NOT be a
                        # global counter: the seed below would then depend on how
                        # many pairs preceded it, breaking chunk-invariance.
    while pair_id < end and pair_try < 40:
        # per-pair stream: chunk-invariant and independently reproducible
        rng = np.random.default_rng([seed, pair_id, pair_try])

        # ---- knobs -------------------------------------------------------
        node = (node_plan[pair_id - start] if node_plan
                else node_pool[int(rng.integers(0, len(node_pool)))])
        preset = get_preset(node)
        rot = float(rng.uniform(*ROT_DEG_RANGE))
        zoom = float(rng.uniform(*ZOOM_RANGE))
        scale_j = float(rng.uniform(*SCALE_JITTER_RANGE))
        if force_noise is not None:
            ns = float(force_noise)
        else:
            _lad = NOISE_SCALES_WIDE if noise_profile == "wide" else NOISE_SCALES
            ns = (ns_plan[pair_id - start] if ns_plan
                  else float(rng.choice(_lad[0], p=_lad[1])))
        if force_pure:
            pure = True
        else:
            pure = ((pair_id - start) in pure_idx) if pure_idx is not None \
                else bool(rng.random() < PURE_PERIODIC_P)

        # ---- STEP 1: one continuous master, NO np.tile -------------------
        M = int(round(REF_SIZE * zoom))
        master = generate_dram_canvas(
            M, preset,
            collapse_threshold_nm=float(rng.uniform(3.0, 7.0)),
            rng=rng,
            linewidth_bias_nm=float(rng.uniform(-1.5, 1.5)),
            corner_rounding_px=float(rng.uniform(0.0, 1.6)),
        )

        # ---- STEP 2: scribe lanes + intra-die structure -------------------
        bands, mark = [], None
        if not pure:
            master, bands = add_scribe_lines(master, zoom, rng)
            master, mark = add_intra_die_structure(master, zoom, rng)

        # ---- STEP 2c: SE halo, once, at the fine scale --------------------
        halo_nm = float(rng.uniform(2.5, 6.0))
        halo_gain = float(rng.uniform(0.22, 0.48))
        master = add_edge_brightening(master, halo_nm, halo_gain)

        # ---- STEP 3: legal GT --------------------------------------------
        got = pick_gt(M, zoom, bands, mark, rng,
                      min_dummy=HARD_DUMMY_BAND[0] if hard else None,
                      max_dummy=HARD_DUMMY_BAND[1] if hard else 1.0)
        if got is None:
            pair_try += 1
            continue
        tx, ty = got
        if mark is None:
            aper_frac, dummy_frac = 0.0, 0.0
        else:
            _win = mark[int(ty):int(ty) + REF_SIZE, int(tx):int(tx) + REF_SIZE]
            aper_frac = float((_win > 0).mean())
            # Recorded separately because it, not aper_frac, is what actually
            # drives solvability. aper_frac pools MAT strips (mark==1) with
            # dummy blocks (mark==2), but there are ~100 near-identical strip
            # crossings per master, so strips are only weakly disambiguating.
            # The dummy blocks are the globally unique content. Stratifying or
            # thresholding on aper_frac therefore measures the wrong quantity;
            # --hard bands on THIS number.
            dummy_frac = float((_win == 2).mean())
            del _win
        del mark
        ideal_x = (tx + REF_SIZE / 2.0) / zoom
        ideal_y = (ty + REF_SIZE / 2.0) / zoom
        ref_box = REF_SIZE / (zoom * scale_j)

        # ---- STEPS 4-5: crop + relative geometry -------------------------
        crop = warp_reference(master, tx, ty, rot, scale_j)

        # ---- STEPS 6-7: capture (GT is carried through search optics) -----
        ref_img = capture_reference(crop, ns, rng)
        search_img, true_x, true_y = capture_search(master, zoom, ns, rng,
                                                    (ideal_x, ideal_y))
        del master

        # ---- STEP 8: save ------------------------------------------------
        rp = os.path.join(img_dir, f"{pair_id:05d}_ref.png")
        sp = os.path.join(img_dir, f"{pair_id:05d}_search.png")
        cv2.imwrite(rp, ref_img)
        cv2.imwrite(sp, search_img)
        # gt_check overlays are 2000x1000 and are only ever eyeballed, so on
        # large runs write a sample rather than one per pair. On a network-
        # mounted output dir a PNG write costs ~436 ms vs ~16 ms local, and the
        # overlays are the biggest of the three files per pair.
        if overlays is None or pair_id < overlays:
            save_overlay(os.path.join(gt_dir, f"{pair_id:05d}_gt.png"),
                         search_img, ref_img, true_x, true_y, ref_box, pair_id,
                         {"node": node, "zoom": zoom, "rot": rot, "ns": ns,
                          "pure": pure})

        row = {
            "pair_id": pair_id,
            "ref_path": os.path.relpath(rp, out_dir).replace("\\", "/"),
            "search_path": os.path.relpath(sp, out_dir).replace("\\", "/"),
            "true_x": round(true_x, 3),
            "true_y": round(true_y, 3),
            "ref_box_px": round(ref_box, 3),
            "aperiodic_frac": round(aper_frac, 4),
            "dummy_frac": round(dummy_frac, 4),
            "ideal_x": round(ideal_x, 3),
            "ideal_y": round(ideal_y, 3),
            "zoom_ratio": round(zoom, 4),
            "rotation_deg": round(rot, 4),
            "scale_jitter": round(scale_j, 4),
            "noise_scale": ns,
            "halo_nm": round(halo_nm, 2),
            "halo_gain": round(halo_gain, 3),
            "pure_periodic": int(pure),
            "hard_band": int(hard),
            "pattern_style": "dram",
            "dram_node": node,
            "master_px": M,
            "tx_master": round(tx, 2),
            "ty_master": round(ty, 2),
        }
        if writer is None:
            writer = csv.DictWriter(csv_f, fieldnames=list(row.keys()))
            if not append:
                writer.writeheader()
        writer.writerow(row)
        csv_f.flush()
        rows.append(row)
        print(f"  pair {pair_id:03d}  {node:<13} zoom {zoom:5.2f}  rot {rot:+6.2f}  "
              f"noise {ns:.1f}  scribe {'no ' if pure else 'yes'}  "
              f"aper {aper_frac * 100:4.1f}%  "
              f"GT ({true_x:7.2f},{true_y:7.2f})  box {ref_box:6.2f}")
        pair_id += 1
        pair_try = 0

    csv_f.close()
    print(f"\n{len(rows)} pairs -> {out_dir}\n  csv: {csv_path}")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="DRAM-only PS2 dataset generator. Rotation, zoom-ratio and "
                    "scale jitter are ALWAYS applied and cannot be disabled.")
    ap.add_argument("--num", type=int, default=5)
    ap.add_argument("--out", default="../data/dram5")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--noise-scale", type=float, default=None,
                    help="force every pair to this noise scale (e.g. 2.0). "
                         "Default: sample 70%% 1.0 / 22%% 1.5 / 8%% 2.0.")
    ap.add_argument("--pure-periodic", action="store_true",
                    help="force every pair to have NO scribe lines and NO "
                         "intra-die structure. Produces a genuinely ambiguous "
                         "set -- see the warning printed at startup.")
    ap.add_argument("--start", type=int, default=0,
                    help="first pair id. Chunk a big run: --num 250 then "
                         "--num 250 --start 250 (output is identical).")
    ap.add_argument("--overlays", type=int, default=None,
                    help="write gt_check overlays for only the first N pairs "
                         "(default: all). Use --overlays 12 on large runs.")
    ap.add_argument("--nodes", nargs="+", default=None, choices=DRAM_NODES,
                    help="restrict the DRAM node pool (default: all 5).")
    ap.add_argument("--hard", action="store_true",
                    help="hard-but-solvable band: place the GT window so its "
                         f"dummy-block coverage lands in {HARD_DUMMY_BAND} "
                         "instead of >= %.2f. The aperiodic cue is present but "
                         "weak, so the pair stays solvable while correlation "
                         "alone starts to miss it." % MIN_DUMMY_FRAC)
    ap.add_argument("--noise-profile", choices=["v2", "wide"], default="v2",
                    help="v2 (default) = 1.0/1.5/2.0 at 70/22/8, the exact "
                         "ladder the certified 700 pairs used. wide = "
                         "1.0..3.0 at 40/25/18/11/6, for training that has to "
                         "cover a test set specified as noisier than training.")
    a = ap.parse_args()

    if a.pure_periodic:
        print("WARNING --pure-periodic: no scribe lines, no MAT strips, no "
              "dummy blocks.\n"
              "  Every die cell is then indistinguishable from every other at "
              "10x decimation.\n"
              "  These pairs are NOT solvable by image matching. Score them in "
              "a separate\n"
              "  bucket -- folding them into a headline accuracy number "
              "penalises the model\n"
              "  for a coin flip.\n")

    if a.hard and a.pure_periodic:
        ap.error("--hard and --pure-periodic are mutually exclusive: "
                 "--pure-periodic removes the dummy blocks entirely, so there "
                 "is no coverage band left to place the window in.")

    generate(a.num, a.out, a.seed,
             force_noise=a.noise_scale, force_pure=a.pure_periodic,
             nodes=a.nodes, overlays=a.overlays, start=a.start,
             hard=a.hard, noise_profile=a.noise_profile)
