"""
infer.py -- Standalone Localization Inference Script for PS2 Drift-Sense.
Applied Materials Hackathon Phase 2 Scoring Entrypoint.

Features:
  - Classical 3-stage coarse-to-fine localization (<1.0 s on CPU)
  - Calibrated confidence scoring with selective abstention
  - Top-K Ambiguity Set generation on periodic / ambiguous layouts

Usage:
    python infer.py --ref <path_to_ref_png> --search <path_to_search_png>
    python infer.py --ref ref.png --search search.png --json
    python infer.py --ref ref.png --search search.png --ambiguity-set
"""
import argparse
import json
import os
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "code"))
try:
    from code import localizer as L
    from code import selective as S
except (ImportError, ModuleNotFoundError):
    import localizer as L  # type: ignore
    import selective as S  # type: ignore


def load_calibration_params():
    """Load calibration weights from calibration.json if present, else use default frozen weights."""
    calib_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")
    if os.path.exists(calib_path):
        try:
            with open(calib_path) as f:
                d = json.load(f)
            return d["weights_raw"], d["bias"], d.get("tau_threshold", 0.50)
        except Exception:
            pass
    # Frozen default weights
    w = [9.6308, 21.7050, -6.6661]
    b = -6.8831
    tau = 0.50
    return w, b, tau


def run_inference(ref_path, search_path, pitch=None, style="dram", ambiguity_k=5, return_ambiguity_set=True):
    if not os.path.exists(ref_path):
        raise FileNotFoundError(f"Reference image not found: {ref_path}")
    if not os.path.exists(search_path):
        raise FileNotFoundError(f"Search image not found: {search_path}")

    ref = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE)
    search = cv2.imread(search_path, cv2.IMREAD_GRAYSCALE)

    if ref is None:
        raise ValueError(f"Could not decode reference image: {ref_path}")
    if search is None:
        raise ValueError(f"Could not decode search image: {search_path}")

    # Execute Drift-Sense pipeline with Ambiguity Set computation
    (pred_x, pred_y), info = L.localize(
        ref, search,
        geometry="sweep",
        mode="grad",
        crop=1.0,
        pitch=pitch,
        style=style,
        return_confidence=True,
        return_ambiguity_set=return_ambiguity_set,
        ambiguity_k=ambiguity_k
    )

    conf_data = info.get("confidence", {})
    psr = float(conf_data.get("psr", 1.0))
    margin = float(conf_data.get("aperiodic_margin", 0.0))
    p_idx = float(conf_data.get("periodicity_index", 0.5))

    # Evaluate calibrated confidence
    w, b, tau = load_calibration_params()
    z = (w[0] * psr) + (w[1] * margin) + (w[2] * p_idx) + b
    prob_succ = float(1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0))))

    decision = "AMBIGUOUS" if prob_succ < tau else "CONFIDENT"

    out = {
        "x": round(float(pred_x), 2),
        "y": round(float(pred_y), 2),
        "confidence": round(float(prob_succ), 4),
        "decision": decision,
        "runtime_sec": round(float(info.get("sec", 0.0)), 3),
        "theta_deg": round(float(info.get("theta", 0.0)), 2),
        "scale": round(float(info.get("scale", 1.0)), 4),
        "ncc_peak": round(float(info.get("score", 0.0)), 3),
        "features": {
            "psr": round(psr, 4),
            "aperiodic_margin": round(margin, 4),
            "periodicity_index": round(p_idx, 4)
        }
    }

    if return_ambiguity_set and "ambiguity_set" in info:
        out["ambiguity_set"] = info["ambiguity_set"]

    return out


def main():
    parser = argparse.ArgumentParser(description="PS2 Drift-Sense Localization Inference")
    parser.add_argument("--ref", required=True, help="Path to high-magnification reference image (PNG)")
    parser.add_argument("--search", required=True, help="Path to low-magnification search image (PNG)")
    parser.add_argument("--pitch", type=float, default=None, help="Master lattice pitch in px (optional)")
    parser.add_argument("--style", default="dram", choices=["dram", "finfet", "logic"], help="Semiconductor layout style")
    parser.add_argument("--ambiguity-set", action="store_true", help="Return top-K ambiguity set on periodic layouts")
    parser.add_argument("--topk", type=int, default=5, help="Number of candidate hypotheses in ambiguity set (default 5)")
    parser.add_argument("--json", action="store_true", help="Output full diagnostic JSON")
    args = parser.parse_args()

    result = run_inference(
        args.ref, args.search,
        pitch=args.pitch,
        style=args.style,
        ambiguity_k=args.topk,
        return_ambiguity_set=args.ambiguity_set or args.json
    )

    if args.json or args.ambiguity_set:
        print(json.dumps(result, indent=2))
    else:
        # Standard format expected by automated scoring harness: x, y
        print(f"{result['x']:.2f}, {result['y']:.2f}")


if __name__ == "__main__":
    main()

