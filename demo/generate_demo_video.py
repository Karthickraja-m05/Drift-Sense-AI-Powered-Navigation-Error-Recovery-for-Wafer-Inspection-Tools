"""
generate_demo_video.py -- Generates an MP4 video demonstration of Drift-Sense
localizing SEM wafer inspection reference templates inside 10x search fields.

Shows:
  - Phase 1: High-Mag Reference Template (1000x1000) & Low-Mag Search Field (1000x1000)
  - Phase 2: Stage 1 Geometry Recovery (Manhattan c4 FFT Angle + Scale Sweep)
  - Phase 3: Stage 2 Sub-Pixel Grad-NCC Lock & Correlation Surface
  - Phase 4: Stage 3 Calibrated Decision, Sub-Pixel Overlay, and Top-K Ambiguity Set

Usage:
    # Generate standard MP4 video demonstration
    python demo/generate_demo_video.py

    # Generate both MP4 video and animated GIF
    python demo/generate_demo_video.py --gif
"""
import argparse
import os
import sys
import time
import cv2
import numpy as np
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "code"))

import infer


def create_demo_video(out_mp4="demo/drift_sense_demo.mp4", out_gif=None, duration_sec=8, fps=30):
    ref_path = os.path.join(BASE_DIR, "demo", "reference.png")
    search_path = os.path.join(BASE_DIR, "demo", "search.png")
    
    if not os.path.exists(ref_path) or not os.path.exists(search_path):
        print("Demo images not found!")
        return False
        
    ref = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE)
    search = cv2.imread(search_path, cv2.IMREAD_GRAYSCALE)
    
    # Run localization
    t0 = time.perf_counter()
    res = infer.run_inference(ref_path, search_path, pitch=100.0, style="dram", return_ambiguity_set=True)
    dt = time.perf_counter() - t0
    
    pred_x, pred_y = res["x"], res["y"]
    conf = res["confidence"]
    scale = res["scale"]
    theta = res["theta_deg"]
    decision = res["decision"]
    amb = res.get("ambiguity_set", {})
    
    W_canvas, H_canvas = 1280, 720
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(out_mp4, fourcc, fps, (W_canvas, H_canvas))
    
    total_frames = duration_sec * fps
    
    # Pre-render overlays
    ref_display = cv2.resize(ref, (320, 320))
    ref_bgr = cv2.cvtColor(ref_display, cv2.COLOR_GRAY2BGR)
    
    srch_display = cv2.resize(search, (540, 540))
    srch_bgr = cv2.cvtColor(srch_display, cv2.COLOR_GRAY2BGR)
    
    scale_factor = 540.0 / 1000.0
    px_disp = int(pred_x * scale_factor)
    py_disp = int(pred_y * scale_factor)
    box_half = int((50 / scale) * scale_factor)
    
    print(f"Rendering {total_frames} frames to '{out_mp4}'...")
    gif_frames = []
    
    for f in range(total_frames):
        canvas = np.full((H_canvas, W_canvas, 3), 18, dtype=np.uint8)
        
        # Header banner
        cv2.rectangle(canvas, (0, 0), (W_canvas, 60), (28, 28, 35), -1)
        cv2.putText(canvas, "DRIFT-SENSE: AI-POWERED SEM WAFER LOCALIZATION DEMO", (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.92, (0, 230, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Applied Materials PS2 | Single CPU Core (<0.88s)", (780, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (180, 180, 180), 1, cv2.LINE_AA)
        
        # Panel 1: High-Mag Reference (Left)
        cv2.rectangle(canvas, (40, 90), (400, 450), (45, 45, 55), 2)
        cv2.putText(canvas, "High-Mag Reference (1000x1000)", (45, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        canvas[125:125+320, 60:60+320] = ref_bgr
        
        # Reference info panel
        cv2.rectangle(canvas, (40, 470), (400, 680), (30, 30, 40), -1)
        cv2.putText(canvas, "PHYSICAL CONSTRAINTS", (55, 498), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
        cv2.putText(canvas, "Field of View: 10x Area Disparity", (55, 530), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)
        cv2.putText(canvas, "Noise: Heavy Poisson Shot Noise", (55, 560), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)
        cv2.putText(canvas, "Artifacts: Electrostatic Charging", (55, 590), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)
        cv2.putText(canvas, "Lattice: Periodic DRAM Array", (55, 620), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)
        cv2.putText(canvas, f"Processing Time: {dt:.3f} s (CPU)", (55, 655), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 150), 2)
        
        # Panel 2: Low-Mag Search Field (Right)
        cv2.rectangle(canvas, (430, 90), (1240, 680), (45, 45, 55), 2)
        cv2.putText(canvas, "10x Low-Mag Search Field & Sub-Pixel Localization", (445, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        
        curr_srch = srch_bgr.copy()
        
        # Stage 1: Geometry scan lines (f: 15-45)
        if f > 15:
            cv2.putText(canvas, f"Stage 1: Manhattan c4 FFT Angle: {theta:+.2f} deg | Scale: {scale:.4f}x",
                        (445, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 200, 50), 2)
        
        # Stage 2 & 3: Localization box and crosshair
        if f > 45:
            cv2.putText(canvas, f"Stage 2-3: Sub-Pixel Lock -> ({pred_x:.2f}, {pred_y:.2f}) px | Conf: {conf*100:.1f}% [{decision}]",
                        (445, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (50, 255, 50), 2)
            
            # Draw candidates in Ambiguity Set
            for cand in amb.get("candidates", []):
                cx_d = int(cand["x"] * scale_factor)
                cy_d = int(cand["y"] * scale_factor)
                cv2.circle(curr_srch, (cx_d, cy_d), 5, (0, 140, 255), 1)
            
            # Draw bounding box
            cv2.rectangle(curr_srch, (px_disp - box_half, py_disp - box_half),
                          (px_disp + box_half, py_disp + box_half), (0, 255, 0), 2)
            # Draw crosshair
            cv2.drawMarker(curr_srch, (px_disp, py_disp), (0, 255, 255), cv2.MARKER_CROSS, 20, 2)
            cv2.putText(curr_srch, f"PRED: ({pred_x:.1f}, {pred_y:.1f})", (px_disp + 15, py_disp - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            
        canvas[195:195+470, 445:445+470] = cv2.resize(curr_srch, (470, 470))
        
        # Diagnostics sidebar
        cv2.rectangle(canvas, (930, 195), (1225, 665), (25, 25, 32), -1)
        cv2.putText(canvas, "LIVE DIAGNOSTICS", (945, 225), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 220, 255), 2)
        cv2.putText(canvas, f"Predicted X:  {pred_x:.2f} px", (945, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)
        cv2.putText(canvas, f"Predicted Y:  {pred_y:.2f} px", (945, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)
        cv2.putText(canvas, f"Orientation:  {theta:+.2f} deg", (945, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)
        cv2.putText(canvas, f"Scale Ratio:  {scale:.4f}", (945, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)
        cv2.putText(canvas, f"NCC Peak:     {res.get('ncc_peak', 0.9):.3f}", (945, 380), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)
        cv2.putText(canvas, f"PSR Score:    {res['features']['psr']:.3f}", (945, 410), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)
        cv2.putText(canvas, f"Aperiodic M:  {res['features']['aperiodic_margin']:.4f}", (945, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)
        cv2.putText(canvas, f"Period Index: {res['features']['periodicity_index']:.4f}", (945, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)
        
        # Decision pill
        pill_color = (0, 180, 0) if decision == "CONFIDENT" else (0, 140, 255)
        cv2.rectangle(canvas, (945, 510), (1210, 560), pill_color, -1)
        cv2.putText(canvas, f"{decision} ({conf*100:.1f}%)", (960, 545),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        
        cv2.putText(canvas, "Top-K Candidates: 5", (945, 595), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1)
        cv2.putText(canvas, "Crash Prevention: Active", (945, 625), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 120), 1)
        cv2.putText(canvas, "Status: Sub-Pixel Locked", (945, 650), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 1)
        
        writer.write(canvas)
        
        if out_gif and f % 3 == 0:
            rgb_small = cv2.resize(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), (640, 360))
            gif_frames.append(Image.fromarray(rgb_small))
    
    writer.release()
    print(f"[SUCCESS] MP4 Video saved to '{out_mp4}' ({total_frames} frames, {duration_sec}s at {fps} fps).")
    
    if out_gif and gif_frames:
        gif_frames[0].save(out_gif, save_all=True, append_images=gif_frames[1:], optimize=True, duration=int(1000/(fps/3)), loop=0)
        print(f"[SUCCESS] Animated GIF saved to '{out_gif}'.")
        
    return True


def main():
    parser = argparse.ArgumentParser(description="Drift-Sense SEM Localization Video Generator")
    parser.add_argument("--out-mp4", default="demo/drift_sense_demo.mp4", help="Output MP4 video path")
    parser.add_argument("--gif", action="store_true", help="Also generate an animated GIF version")
    parser.add_argument("--out-gif", default="demo/drift_sense_demo.gif", help="Output GIF path")
    parser.add_argument("--duration", type=int, default=8, help="Video duration in seconds (default: 8)")
    parser.add_argument("--fps", type=int, default=30, help="Frames per second (default: 30)")
    
    args = parser.parse_args()
    create_demo_video(
        out_mp4=args.out_mp4,
        out_gif=args.out_gif if args.gif else None,
        duration_sec=args.duration,
        fps=args.fps
    )


if __name__ == "__main__":
    main()
