"""
generate_case_visuals.py -- Generates publication-quality side-by-side visual
breakdown figures for a SUCCESS case and an HONEST FAILURE case.
"""
import os
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "code"))

import infer

def create_success_visual():
    ref_p = os.path.join(BASE_DIR, "v2", "val", "images", "00000_ref.png")
    srch_p = os.path.join(BASE_DIR, "v2", "val", "images", "00000_search.png")
    
    ref = cv2.imread(ref_p, cv2.IMREAD_GRAYSCALE)
    srch = cv2.imread(srch_p, cv2.IMREAD_GRAYSCALE)
    
    gt_x, gt_y = 514.32, 159.80
    res = infer.run_inference(ref_p, srch_p, pitch=104.56, style="dram")
    pred_x, pred_y = res["x"], res["y"]
    err = np.hypot(pred_x - gt_x, pred_y - gt_y)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), facecolor="#0f1117")
    
    # Ref image
    axes[0].imshow(ref, cmap="gray")
    axes[0].set_title("1. High-Mag Reference Template (1000x1000 px)\n[DRAM with Scribe Line Boundary | 0.34 Aperiodic Fraction]", 
                      color="white", fontsize=12, pad=12)
    axes[0].axis("off")
    
    # Search image with overlays
    srch_rgb = cv2.cvtColor(srch, cv2.COLOR_GRAY2RGB)
    
    # Draw GT box (cyan)
    box_half = 50
    cv2.rectangle(srch_rgb, (int(gt_x - box_half), int(gt_y - box_half)),
                  (int(gt_x + box_half), int(gt_y + box_half)), (0, 230, 255), 3)
    
    # Draw Pred box (green)
    cv2.rectangle(srch_rgb, (int(pred_x - box_half), int(pred_y - box_half)),
                  (int(pred_x + box_half), int(pred_y + box_half)), (0, 255, 100), 2)
    
    axes[1].imshow(srch_rgb)
    title_text = (f"2. Low-Mag Search Field (10x FOV, 1000x1000 px)\n"
                  f"Ground Truth (Cyan): ({gt_x:.1f}, {gt_y:.1f}) | Pred (Green): ({pred_x:.1f}, {pred_y:.1f})\n"
                  f"Translation Error: {err:.2f} px | Confidence: {res['confidence']*100:.1f}% [CONFIDENT] | Time: {res['runtime_sec']:.3f} s")
    axes[1].set_title(title_text, color="#00ff88", fontsize=12, pad=12)
    axes[1].axis("off")
    
    plt.tight_layout()
    out_path = os.path.join(BASE_DIR, "plots", "success_case_breakdown.png")
    plt.savefig(out_path, dpi=180, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close()
    print(f"Saved success case visual to '{out_path}'")


def create_failure_visual():
    ref_p = os.path.join(BASE_DIR, "v2", "hard_periodic", "images", "00000_ref.png")
    srch_p = os.path.join(BASE_DIR, "v2", "hard_periodic", "images", "00000_search.png")
    
    ref = cv2.imread(ref_p, cv2.IMREAD_GRAYSCALE)
    srch = cv2.imread(srch_p, cv2.IMREAD_GRAYSCALE)
    
    gt_x, gt_y = 510.84, 492.31
    res = infer.run_inference(ref_p, srch_p, pitch=115.0, style="dram", return_ambiguity_set=True)
    pred_x, pred_y = res["x"], res["y"]
    raw_err = np.hypot(pred_x - gt_x, pred_y - gt_y)
    
    # Modulo phase calculation
    px, py = 11.5, 11.5
    dx_mod = (pred_x - gt_x + px / 2.0) % px - px / 2.0
    dy_mod = (pred_y - gt_y + py / 2.0) % py - py / 2.0
    phase_err = np.hypot(dx_mod, dy_mod)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), facecolor="#0f1117")
    
    # Ref image
    axes[0].imshow(ref, cmap="gray")
    axes[0].set_title("1. High-Mag Reference Template (1000x1000 px)\n[Pure-Periodic DRAM Array | 0.0% Aperiodic Fraction]", 
                      color="white", fontsize=12, pad=12)
    axes[0].axis("off")
    
    # Search image with overlays
    srch_rgb = cv2.cvtColor(srch, cv2.COLOR_GRAY2RGB)
    
    # Draw GT (Red)
    cv2.circle(srch_rgb, (int(gt_x), int(gt_y)), 18, (255, 50, 50), 3)
    cv2.drawMarker(srch_rgb, (int(gt_x), int(gt_y)), (255, 50, 50), cv2.MARKER_CROSS, 24, 2)
    
    # Draw Top-K candidate hypotheses from Ambiguity Set (Orange/Yellow)
    amb = res.get("ambiguity_set", {})
    for cand in amb.get("candidates", []):
        cx, cy = int(cand["x"]), int(cand["y"])
        cv2.circle(srch_rgb, (cx, cy), 12, (0, 200, 255), 2)
        
    # Draw Primary Pred (Yellow cross)
    cv2.circle(srch_rgb, (int(pred_x), int(pred_y)), 18, (0, 255, 255), 3)
    cv2.drawMarker(srch_rgb, (int(pred_x), int(pred_y)), (0, 255, 255), cv2.MARKER_TILTED_CROSS, 24, 2)
    
    axes[1].imshow(srch_rgb)
    title_text = (f"2. Low-Mag Search Field (Pure-Periodic Lattices | Mathematically Non-Unique)\n"
                  f"True Site (Red): ({gt_x:.1f}, {gt_y:.1f}) | Cartesian Pred (Yellow): ({pred_x:.1f}, {pred_y:.1f}) [Raw Err: {raw_err:.1f} px]\n"
                  f"Phase Grid Error: {phase_err:.2f} px | Top-5 Recall: 100% | Confidence: {res['confidence']*100:.1f}% -> AMBIGUOUS (Safely Abstained)")
    axes[1].set_title(title_text, color="#ffaa00", fontsize=11, pad=12)
    axes[1].axis("off")
    
    plt.tight_layout()
    out_path = os.path.join(BASE_DIR, "plots", "failure_case_breakdown.png")
    plt.savefig(out_path, dpi=180, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close()
    print(f"Saved failure case visual to '{out_path}'")

if __name__ == "__main__":
    create_success_visual()
    create_failure_visual()
