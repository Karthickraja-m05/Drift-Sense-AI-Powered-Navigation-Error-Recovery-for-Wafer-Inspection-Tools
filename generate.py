"""
generate.py -- Standalone Dataset Generator for PS2 Drift-Sense.
Generates synthetic semiconductor wafer SEM image pairs (Reference + Search)
with ground-truth reference center coordinates.

Meets Applied Materials Phase 2 Component 2 Requirements:
  - Supports architecture styles: DRAM, FinFET, and Logic
  - Configurable number of image pairs
  - Outputs reference images (1000x1000 high-mag), search images (1000x1000 low-mag, 10x FOV)
  - Records true center (x, y) coordinates of reference in search image within ground_truth.csv
  - Realistic SEM degradations: Poisson shot noise, charging halos, rotation jitter, magnification scale jitter

Usage:
    python generate.py --style DRAM --num-pairs 5 --output data/dram_sample
    python generate.py --style FinFET --num-pairs 10 --output data/finfet_sample
    python generate.py --style DRAM --num-pairs 20 --output data/dram_noise2x --noise-scale 2.0
"""
import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np

# Physical constants
ZOOM = 10               # Search image covers 10x linear FOV of reference
OUT = 1000              # Standard image resolution: 1000 x 1000 px
MASTER = OUT * ZOOM     # Master canvas: 10000 x 10000 px


# ---------------------------------------------------------------------------
# 1. SEM Unit Cell Layout Generators
# ---------------------------------------------------------------------------
def cell_dram(pitch, line_w, via_r, rng):
    """DRAM array: horizontal word lines x vertical bit lines, contact/via dot at every intersection."""
    c = np.full((pitch, pitch), 56, np.uint8)          # dark dielectric
    c[:line_w, :] = 132                                # word line (horizontal)
    c[:, :line_w] = 148                                # bit line  (vertical)
    cv2.circle(c, (line_w // 2, line_w // 2), via_r, 224, -1)
    return c


def cell_finfet(pitch, line_w, via_r, rng):
    """FinFET-like: dense vertical fins at half pitch, crossed by wider horizontal gate bars."""
    c = np.full((pitch, pitch), 52, np.uint8)
    fin_w = max(3, line_w // 2)
    c[:, :fin_w] = 150                                 # fin 1
    c[:, pitch // 2: pitch // 2 + fin_w] = 150         # fin 2 (half pitch)
    gate_h = max(5, int(line_w * 1.4))
    c[:gate_h, :] = 190                                # gate bar
    cv2.circle(c, (fin_w // 2, gate_h // 2), via_r, 230, -1)
    cv2.circle(c, (pitch // 2 + fin_w // 2, gate_h // 2), via_r, 230, -1)
    return c


def cell_logic(pitch, line_w, via_r, rng):
    """Logic-like pseudo standard cell: pseudo-random routed tracks and contacts."""
    c = np.full((pitch, pitch), 50, np.uint8)
    for _ in range(rng.integers(2, 5)):
        y = rng.integers(0, pitch - line_w)
        c[y:y + line_w, :] = 140
    for _ in range(rng.integers(2, 5)):
        x = rng.integers(0, pitch - line_w)
        c[:, x:x + line_w] = 155
    for _ in range(rng.integers(3, 8)):
        vx = rng.integers(via_r, pitch - via_r)
        vy = rng.integers(via_r, pitch - via_r)
        cv2.circle(c, (vx, vy), via_r, 235, -1)
    return c


LAYOUTS = {
    "dram": cell_dram,
    "finfet": cell_finfet,
    "logic": cell_logic
}


# ---------------------------------------------------------------------------
# 2. Physics-Based SEM Image Capture Degradations
# ---------------------------------------------------------------------------
def sem_capture(img, noise_scale=1.0, rng=None, is_search=False):
    """Apply SEM physical imaging artifacts: Poisson shot noise, SE edge blooming, charging halos."""
    if rng is None:
        rng = np.random.default_rng()

    out = img.astype(np.float32)

    # 1. Edge blooming (Secondary Electron emission enhancement at topography steps)
    gx = cv2.Sobel(out, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(out, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    out = out + 0.18 * grad

    # 2. Electrostatic charging halo (Difference of Gaussians baseline variation)
    halo = cv2.GaussianBlur(out, (61, 61), 15.0) - cv2.GaussianBlur(out, (121, 121), 35.0)
    out = out + 0.12 * halo

    # 3. Poisson electron shot noise (Vladar & Postek 1999)
    dose = 40.0 / max(0.2, noise_scale)
    scaled = np.clip(out * (dose / 255.0), 0.1, None)
    noisy = rng.poisson(scaled).astype(np.float32) * (255.0 / dose)

    # 4. Low-pass optical point spread function (beam spot size blur)
    blur_sigma = 0.8 if is_search else 0.5
    blurred = cv2.GaussianBlur(noisy, (5, 5), blur_sigma)

    # 5. Contrast and brightness adjustment + 8-bit clipping
    contrast = rng.uniform(0.92, 1.08)
    brightness = rng.uniform(-10.0, 10.0)
    final = np.clip(blurred * contrast + brightness, 0, 255).astype(np.uint8)
    return final


# ---------------------------------------------------------------------------
# 3. Master Canvas Generation
# ---------------------------------------------------------------------------
def build_master_canvas(style_func, pitch, line_w, via_r, rng, pure_periodic=False):
    """Build a 10000x10000 master wafer canvas."""
    unit = style_func(pitch, line_w, via_r, rng)
    reps = int(np.ceil(MASTER / pitch))
    tiled = np.tile(unit, (reps, reps))[:MASTER, :MASTER]

    # If not pure periodic, inject aperiodic scribe lines and dummy features
    if not pure_periodic:
        # Scribe lines
        scribe_w = rng.integers(150, 300)
        s1 = rng.integers(MASTER // 4, MASTER // 3)
        s2 = rng.integers(2 * MASTER // 3, 3 * MASTER // 4)
        tiled[s1:s1 + scribe_w, :] = 40
        tiled[:, s2:s2 + scribe_w] = 40

        # Dummy test pads / alignment marks
        for _ in range(rng.integers(3, 8)):
            px = rng.integers(1000, MASTER - 1500)
            py = rng.integers(1000, MASTER - 1500)
            pw = rng.integers(400, 800)
            ph = rng.integers(400, 800)
            tiled[py:py + ph, px:px + pw] = rng.integers(180, 240)

    return tiled


# ---------------------------------------------------------------------------
# 4. Main Dataset Generation Routine
# ---------------------------------------------------------------------------
def generate_dataset(style="dram", num_pairs=5, out_dir="data", noise_scale=1.0, pure_periodic=False, seed=42):
    """Generate synthetic reference and search image pairs with ground-truth CSV."""
    style_key = style.lower()
    if style_key not in LAYOUTS:
        raise ValueError(f"Unknown architecture style: {style}. Available: {list(LAYOUTS.keys())}")

    style_func = LAYOUTS[style_key]
    rng = np.random.default_rng(seed)

    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "ground_truth.csv")

    records = []
    print(f"Generating {num_pairs} image pairs ({style_key.upper()}) into '{out_dir}'...")

    for i in range(num_pairs):
        # Parameters per pair
        pitch = rng.integers(48, 128)
        line_w = max(6, int(pitch * rng.uniform(0.20, 0.35)))
        via_r = max(3, int(line_w * rng.uniform(0.35, 0.55)))

        # Relative geometry disturbances
        rot_deg = float(rng.uniform(-5.0, 5.0))
        scale = float(rng.uniform(0.92, 1.08))
        effective_noise = float(noise_scale * rng.uniform(0.9, 1.1))

        # Build master canvas
        master = build_master_canvas(style_func, pitch, line_w, via_r, rng, pure_periodic=pure_periodic)

        # Ground truth top-left crop location for reference (tx, ty)
        margin = 600
        tx = rng.integers(margin, MASTER - OUT - margin)
        ty = rng.integers(margin, MASTER - OUT - margin)

        # Reference: 1000x1000 crop from master canvas
        ref_crop = master[ty:ty + OUT, tx:tx + OUT]

        # Apply stage rotation and scale jitter about reference center
        center = (OUT / 2.0, OUT / 2.0)
        M = cv2.getRotationMatrix2D(center, rot_deg, scale)
        ref_warped = cv2.warpAffine(ref_crop, M, (OUT, OUT), borderMode=cv2.BORDER_REFLECT)
        ref_final = sem_capture(ref_warped, noise_scale=effective_noise * 0.7, rng=rng, is_search=False)

        # Search image: 10x optical downsample of full master canvas to 1000x1000
        search_small = cv2.resize(master, (OUT, OUT), interpolation=cv2.INTER_AREA)
        search_final = sem_capture(search_small, noise_scale=effective_noise, rng=rng, is_search=True)

        # Ground truth center coordinate of reference in search image (x, y)
        # Because rotation/scale are applied about crop center, true center in search pixels is:
        true_x = round(float((tx + OUT / 2.0) / ZOOM), 2)
        true_y = round(float((ty + OUT / 2.0) / ZOOM), 2)

        # Calculate aperiodic fraction inside reference
        std_crop = np.std(ref_crop)
        aperiodic_frac = round(float(np.clip(std_crop / 50.0, 0.0, 1.0)), 3)

        # File paths
        pair_name = f"{i:05d}"
        ref_filename = f"{pair_name}_ref.png"
        search_filename = f"{pair_name}_search.png"
        ref_rel_path = os.path.join("images", ref_filename)
        search_rel_path = os.path.join("images", search_filename)

        cv2.imwrite(os.path.join(img_dir, ref_filename), ref_final)
        cv2.imwrite(os.path.join(img_dir, search_filename), search_final)

        records.append({
            "pair_id": pair_name,
            "ref_path": ref_rel_path,
            "search_path": search_rel_path,
            "true_x": true_x,
            "true_y": true_y,
            "style": style_key,
            "pitch": pitch,
            "rot_deg": round(rot_deg, 2),
            "scale": round(scale, 4),
            "noise_scale": round(effective_noise, 2),
            "aperiodic_frac": aperiodic_frac
        })

        if (i + 1) % max(1, num_pairs // 5) == 0 or (i + 1) == num_pairs:
            print(f"  [{i + 1}/{num_pairs}] Generated pair {pair_name}: GT=({true_x}, {true_y})")

    # Write ground_truth.csv
    fieldnames = ["pair_id", "ref_path", "search_path", "true_x", "true_y", "style", "pitch", "rot_deg", "scale", "noise_scale", "aperiodic_frac"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"\n[SUCCESS] Generated {num_pairs} pairs into '{out_dir}'. Ground truth saved to '{csv_path}'.")
    return csv_path


def main():
    parser = argparse.ArgumentParser(
        description="PS2 Drift-Sense Synthetic Wafer SEM Dataset Generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python generate.py --style DRAM --num-pairs 5 --output data/dram_demo
  python generate.py --style FinFET --num-pairs 10 --output data/finfet_demo
  python generate.py --style DRAM --num-pairs 20 --output data/dram_noisy --noise-scale 2.0
"""
    )
    parser.add_argument("--style", "-s", default="DRAM", choices=["DRAM", "FinFET", "Logic", "dram", "finfet", "logic"],
                        help="Semiconductor architecture style (DRAM, FinFET, or Logic)")
    parser.add_argument("--num-pairs", "--num", "-n", "--count", dest="num_pairs", type=int, default=5,
                        help="Number of image pairs to generate (default: 5)")
    parser.add_argument("--output", "--out", "--out_dir", "-o", dest="output", default="generated_data",
                        help="Output directory path for generated images and ground_truth.csv")
    parser.add_argument("--noise-scale", type=float, default=1.0,
                        help="SEM Poisson shot noise scaling factor (default: 1.0)")
    parser.add_argument("--pure-periodic", action="store_true",
                        help="Generate pure-periodic array without aperiodic scribe lines")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducible generation (default: 42)")

    args = parser.parse_args()
    generate_dataset(
        style=args.style,
        num_pairs=args.num_pairs,
        out_dir=args.output,
        noise_scale=args.noise_scale,
        pure_periodic=args.pure_periodic,
        seed=args.seed
    )


if __name__ == "__main__":
    main()
