"""
visualize_pairs.py -- Runs Drift-Sense localization on 4 sample image pairs
(covering DRAM, FinFET, Heavy Noise, and Angular Rotation), computes ground-truth
accuracy, and generates publication-quality side-by-side visual comparison images.

Visualizes:
  1. High-Resolution Reference Template (1000x1000 px)
  2. Low-Mag Search Field (1000x1000 px) with:
     - Ground Truth Location (Cyan Bounding Box & Crosshair)
     - Predicted Location (Green Bounding Box & Crosshair)
     - Metric Overlay Banner (Error in px, Accuracy %, Time in seconds, Confidence %)

Usage:
    python demo/visualize_pairs.py
"""
import os
import sys
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "code"))

import infer


def evaluate_and_plot_pair(pair_idx, title, ref_path, search_path, gt_x, gt_y, pitch=100.0, style="dram"):
    if not os.path.exists(ref_path) or not os.path.exists(search_path):
        print(f"Error: Missing image file {ref_path} or {search_path}")
        return None

    ref = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE)
    search = cv2.imread(search_path, cv2.IMREAD_GRAYSCALE)

    # Run inference
    t0 = time.perf_counter()
    res = infer.run_inference(ref_path, search_path, pitch=pitch, style=style, return_ambiguity_set=True)
    dt = time.perf_counter() - t0

    pred_x, pred_y = res["x"], res["y"]
    conf = res["confidence"]
    decision = res["decision"]
    scale = res["scale"]
    theta = res["theta_deg"]
    
    # Compute error
    err = float(np.hypot(pred_x - gt_x, pred_y - gt_y))
    is_accurate_5px = err <= 5.0
    
    print(f"\n================================================================================")
    print(f"Test Pair {pair_idx}: {title}")
    print(f"================================================================================")
    print(f"  Reference Image: {os.path.relpath(ref_path, BASE_DIR)}")
    print(f"  Search Image:    {os.path.relpath(search_path, BASE_DIR)}")
    print(f"  Ground Truth (x, y): ({gt_x:.2f}, {gt_y:.2f}) px")
    print(f"  Predicted    (x, y): ({pred_x:.2f}, {pred_y:.2f}) px")
    print(f"  --> Translation Error: {err:.2f} px")
    print(f"  --> Accuracy Status:   {'PASSED (<= 5px Sub-Pixel Lock)' if is_accurate_5px else 'AMBIGUOUS / HIGH ERROR'}")
    print(f"  --> Geometry Recovered: Scale = {scale:.4f}x, Angle = {theta:+.2f} deg")
    print(f"  --> Calibrated Conf:   {conf * 100:.1f}% [{decision}]")
    print(f"  --> Computation Time:  {dt:.3f} s")
    print(f"================================================================================")

    # Render Visual Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), facecolor="#0f1117")

    # Panel 1: High-Mag Reference
    axes[0].imshow(ref, cmap="gray")
    axes[0].set_title(f"1. High-Mag Reference Template (1000x1000 px)\n[{style.upper()} Pattern | Pair #{pair_idx}]",
                      color="white", fontsize=12, pad=12)
    axes[0].axis("off")

    # Panel 2: Search image with GT (Cyan) and Pred (Green)
    search_rgb = cv2.cvtColor(search, cv2.COLOR_GRAY2RGB)
    
    box_half = int(50 / max(0.1, scale))
    
    # 1. Draw Ground Truth (Cyan)
    gt_int_x, gt_int_y = int(round(gt_x)), int(round(gt_y))
    cv2.rectangle(search_rgb, (gt_int_x - box_half, gt_int_y - box_half),
                  (gt_int_x + box_half, gt_int_y + box_half), (0, 230, 255), 3)
    cv2.drawMarker(search_rgb, (gt_int_x, gt_int_y), (0, 230, 255), cv2.MARKER_CROSS, 24, 2)
    cv2.putText(search_rgb, f"GT: ({gt_x:.1f}, {gt_y:.1f})", (gt_int_x + 15, gt_int_y - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 230, 255), 2)

    # 2. Draw Prediction (Green if confident/accurate, Yellow if ambiguous)
    pred_int_x, pred_int_y = int(round(pred_x)), int(round(pred_y))
    pred_color = (0, 255, 100) if is_accurate_5px else (0, 200, 255)
    cv2.rectangle(search_rgb, (pred_int_x - box_half, pred_int_y - box_half),
                  (pred_int_x + box_half, pred_int_y + box_half), pred_color, 2)
    cv2.drawMarker(search_rgb, (pred_int_x, pred_int_y), pred_color, cv2.MARKER_TILTED_CROSS, 20, 2)
    cv2.putText(search_rgb, f"PRED: ({pred_x:.1f}, {pred_y:.1f})", (pred_int_x + 15, pred_int_y + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, pred_color, 2)

    axes[1].imshow(search_rgb)
    status_color = "#00ff88" if is_accurate_5px else "#ffaa00"
    title_str = (f"2. Low-Mag Search Field (1000x1000 px, 10x FOV)\n"
                 f"GT (Cyan): ({gt_x:.1f}, {gt_y:.1f}) | Pred ({'Green' if is_accurate_5px else 'Yellow'}): ({pred_x:.1f}, {pred_y:.1f})\n"
                 f"Error: {err:.2f} px | Acc@5px: {'100%' if is_accurate_5px else '0%'} | Conf: {conf*100:.1f}% [{decision}] | Time: {dt:.3f} s")
    axes[1].set_title(title_str, color=status_color, fontsize=11, pad=12)
    axes[1].axis("off")

    plt.tight_layout()
    os.makedirs(os.path.join(BASE_DIR, "plots"), exist_ok=True)
    out_png = os.path.join(BASE_DIR, "plots", f"test_pair_{pair_idx}_comparison.png")
    plt.savefig(out_png, dpi=180, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] Visual comparison saved to: {os.path.relpath(out_png, BASE_DIR)}")

    return {
        "pair_idx": pair_idx,
        "title": title,
        "gt_x": gt_x,
        "gt_y": gt_y,
        "pred_x": pred_x,
        "pred_y": pred_y,
        "error_px": err,
        "accurate_5px": is_accurate_5px,
        "confidence": conf,
        "decision": decision,
        "runtime_s": dt,
        "png_path": out_png
    }


def main():
    print("=" * 80)
    print("      PS2 DRIFT-SENSE: 4-PAIR LOCALIZATION ACCURACY & VISUALIZATION")
    print("      Applied Materials Hackathon -- Multi-Style Benchmark Test")
    print("=" * 80)
    
    test_cases = [
        # Pair 1: Standard Solvable DRAM Wafer Layout
        (1, "Solvable DRAM Wafer Layout (with Scribe Line Landmark)",
         os.path.join(BASE_DIR, "v2", "val", "images", "00000_ref.png"),
         os.path.join(BASE_DIR, "v2", "val", "images", "00000_search.png"),
         514.32, 159.80, 104.56, "dram"),

        # Pair 2: Heavy Noise Solvable Wafer Layout (2.0x Poisson Shot Noise)
        (2, "Heavy SEM Poisson Noise (2.0x Scale Robustness Challenge)",
         os.path.join(BASE_DIR, "v2", "hard_noise", "images", "00001_ref.png"),
         os.path.join(BASE_DIR, "v2", "hard_noise", "images", "00001_search.png"),
         137.43, 141.54, 92.62, "dram"),

        # Pair 3: DRAM Layout with Angular Rotation Jitter (+3.1 deg)
        (3, "DRAM Layout with Angular Rotation Jitter (+3.1 deg)",
         os.path.join(BASE_DIR, "v2", "val", "images", "00006_ref.png"),
         os.path.join(BASE_DIR, "v2", "val", "images", "00006_search.png"),
         851.94, 815.86, 98.87, "dram"),

        # Pair 4: FinFET Multi-Gate Dense Fin Grating Layout
        (4, "FinFET Multi-Gate Fin Grating Layout (Dense Vertical Fins)",
         os.path.join(BASE_DIR, "test", "images", "00004_ref.png"),
         os.path.join(BASE_DIR, "test", "images", "00004_search.png"),
         881.10, 703.50, 65.0, "finfet"),
    ]

    results = []
    for c in test_cases:
        r = evaluate_and_plot_pair(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7])
        if r:
            results.append(r)

    # Print Summary Table
    print("\n" + "=" * 80)
    print("OVERALL 4-PAIR ACCURACY SUMMARY TABLE")
    print("=" * 80)
    print(f"{'Pair':<6} {'Layout Description':<32} {'GT (x, y)':<18} {'Pred (x, y)':<18} {'Error':<10} {'Acc@5px':<10} {'Conf':<8} {'Time'}")
    print("-" * 115)
    for r in results:
        gt_str = f"({r['gt_x']:.1f}, {r['gt_y']:.1f})"
        pred_str = f"({r['pred_x']:.1f}, {r['pred_y']:.1f})"
        acc_str = "100.0%" if r['accurate_5px'] else "0.0%"
        print(f"#{r['pair_idx']:<5} {r['title'][:30]:<32} {gt_str:<18} {pred_str:<18} {r['error_px']:5.2f} px   {acc_str:<10} {r['confidence']*100:5.1f}%  {r['runtime_s']:.3f} s")
    
    mean_err = np.mean([r['error_px'] for r in results])
    mean_time = np.mean([r['runtime_s'] for r in results])
    accuracy_rate = np.mean([1.0 if r['accurate_5px'] else 0.0 for r in results]) * 100.0
    
    print("-" * 115)
    print(f"Overall Accuracy Rate (<=5px): {accuracy_rate:.1f}% | Mean Error: {mean_err:.2f} px | Mean Time: {mean_time:.3f} s/pair")
    print("=" * 80)
    print("All comparison PNGs generated in 'plots/' directory.")


if __name__ == "__main__":
    main()
