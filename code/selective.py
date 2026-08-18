"""selective.py -- Calibrated confidence + abstention suite for PS2 Drift-Sense.

Fits a 3-feature logistic regression on training features:
  1. psr              Peak-to-sidelobe ratio (NCC top1 / top2)
  2. aperiodic_margin Score diff on lattice-notched residual map
  3. periodicity_index Fraction of spectral energy in lattice harmonics

Produces:
  - Frozen calibration parameters (w, b, mu, sd) saved to calibration.json
  - Expected Calibration Error (ECE) and Brier Score
  - Reliability Diagram (binned confidence vs empirical accuracy)
  - Leave-One-Feature-Out (LOFO) ablation table
  - Risk-Coverage curve and selective thresholding

No external dependencies beyond NumPy and OpenCV.
"""
import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import localizer as L   # noqa: E402

TOL = 5.0   # px -- success threshold


# ---------------------------------------------------------------------------
# Step 1: Collect features + errors
# ---------------------------------------------------------------------------
def collect(data_dir, limit=None):
    """Run the pipeline with confidence on every pair, return arrays."""
    csv_path = os.path.join(data_dir, "ground_truth.csv")
    rows = list(csv.DictReader(open(csv_path)))
    if limit:
        rows = rows[:limit]

    features, errors, metas = [], [], []
    for i, r in enumerate(rows):
        ref = cv2.imread(os.path.join(data_dir, r["ref_path"]), cv2.IMREAD_GRAYSCALE)
        srch = cv2.imread(os.path.join(data_dir, r["search_path"]), cv2.IMREAD_GRAYSCALE)
        if ref is None or srch is None:
            continue
        pitch = float(r["pitch"]) if "pitch" in r else None
        style = r.get("style", "dram")

        t0 = time.perf_counter()
        (x, y), info = L.localize(ref, srch, geometry="sweep", mode="grad",
                                  return_confidence=True, pitch=pitch, style=style)
        dt = time.perf_counter() - t0

        tx, ty = float(r["true_x"]), float(r["true_y"])
        err = float(np.hypot(x - tx, y - ty))

        c = info["confidence"]
        features.append([c["psr"], c["aperiodic_margin"], c["periodicity_index"]])
        errors.append(err)
        metas.append(dict(pair_id=r.get("pair_id", i), err=err, sec=dt,
                          pure=int(r.get("pure_periodic", 0)),
                          psr=c["psr"], margin=c["aperiodic_margin"],
                          p_index=c["periodicity_index"]))

        if (i + 1) % 25 == 0 or i + 1 == len(rows):
            print(f"  [{i+1:>3}/{len(rows)}]  {dt:.2f}s  err={err:6.1f}px  "
                  f"PSR={c['psr']:.3f}  margin={c['aperiodic_margin']:.4f}  "
                  f"p_idx={c['periodicity_index']:.4f}")

    X = np.array(features, dtype=np.float64)
    errs = np.array(errors, dtype=np.float64)
    return X, errs, metas


# ---------------------------------------------------------------------------
# Step 2: Logistic regression & Probabilistic Calibration
# ---------------------------------------------------------------------------
def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def fit_logreg(X, y, lr=0.1, epochs=3000, reg=0.01):
    """Fit logistic regression via gradient descent.

    X: (n, d) features
    y: (n,) binary labels (1=success)
    Returns: (w_orig, b_orig, mu, sd)
    """
    n, d = X.shape
    mu = X.mean(0)
    sd = X.std(0) + 1e-8
    Xs = (X - mu) / sd
    w = np.zeros(d)
    b = 0.0

    for _ in range(epochs):
        z = Xs @ w + b
        p = _sigmoid(z)
        grad_w = Xs.T @ (p - y) / n + reg * w
        grad_b = (p - y).mean()
        w -= lr * grad_w
        b -= lr * grad_b

    w_orig = w / sd
    b_orig = b - (mu / sd) @ w
    return w_orig, b_orig, mu, sd


def predict_proba(X, w, b):
    """P(success | features)."""
    return _sigmoid(X @ w + b)


# ---------------------------------------------------------------------------
# Step 3: Diagnostic Calibration Metrics (ECE, Brier, Reliability)
# ---------------------------------------------------------------------------
def compute_ece(confs, y_true, n_bins=10):
    """Expected Calibration Error (ECE) and Reliability Diagram data."""
    confs = np.asarray(confs, float)
    y_true = np.asarray(y_true, float)
    n = len(confs)
    
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    diagram = []
    
    for i in range(n_bins):
        b_lo, b_hi = bin_edges[i], bin_edges[i + 1]
        mask = (confs >= b_lo) & (confs <= b_hi if i == n_bins - 1 else confs < b_hi)
        count = int(np.sum(mask))
        if count > 0:
            bin_conf = float(np.mean(confs[mask]))
            bin_acc = float(np.mean(y_true[mask]))
            bin_err = abs(bin_acc - bin_conf)
            ece += (count / n) * bin_err
            diagram.append({
                "bin": f"[{b_lo:.1f}, {b_hi:.1f}]",
                "count": count,
                "confidence": bin_conf,
                "accuracy": bin_acc,
                "calibration_gap": bin_err
            })
        else:
            diagram.append({
                "bin": f"[{b_lo:.1f}, {b_hi:.1f}]",
                "count": 0,
                "confidence": float((b_lo + b_hi) / 2.0),
                "accuracy": float("nan"),
                "calibration_gap": 0.0
            })
            
    return float(ece), diagram


def compute_brier_score(confs, y_true):
    """Brier Score: mean squared error of probability predictions."""
    confs = np.asarray(confs, float)
    y_true = np.asarray(y_true, float)
    return float(np.mean((confs - y_true) ** 2))


def leave_one_feature_out(X, y, feature_names):
    """Ablate features one-by-one and measure drop in performance."""
    results = []
    # Full model baseline
    w_full, b_full, _, _ = fit_logreg(X, y)
    p_full = predict_proba(X, w_full, b_full)
    ece_full, _ = compute_ece(p_full, y)
    brier_full = compute_brier_score(p_full, y)
    
    results.append({
        "dropped_feature": "None (Full Model)",
        "ece": ece_full,
        "brier": brier_full,
        "log_loss": float(-np.mean(y * np.log(np.clip(p_full, 1e-12, 1.0)) + (1 - y) * np.log(np.clip(1 - p_full, 1e-12, 1.0))))
    })
    
    d = X.shape[1]
    for i in range(d):
        keep_idxs = [j for j in range(d) if j != i]
        X_sub = X[:, keep_idxs]
        w_sub, b_sub, _, _ = fit_logreg(X_sub, y)
        p_sub = predict_proba(X_sub, w_sub, b_sub)
        ece_sub, _ = compute_ece(p_sub, y)
        brier_sub = compute_brier_score(p_sub, y)
        log_loss_sub = float(-np.mean(y * np.log(np.clip(p_sub, 1e-12, 1.0)) + (1 - y) * np.log(np.clip(1 - p_sub, 1e-12, 1.0))))
        
        results.append({
            "dropped_feature": feature_names[i],
            "ece": ece_sub,
            "brier": brier_sub,
            "log_loss": log_loss_sub
        })
    return results


# ---------------------------------------------------------------------------
# Step 4: Risk-Coverage & Selective Abstention
# ---------------------------------------------------------------------------
def risk_coverage(errs, conf_scores, n_steps=50):
    """Compute the risk-coverage curve."""
    order = np.argsort(-conf_scores)
    n = len(errs)
    catastrophic_mask = errs > 100.0
    n_cat = catastrophic_mask.sum()

    coverages = np.linspace(0.1, 1.0, n_steps)
    results = []
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        included = order[:k]
        excluded = order[k:]

        covered_errs = errs[included]
        if n_cat > 0 and len(excluded) > 0:
            cat_captured = float(catastrophic_mask[excluded].sum() / n_cat)
        else:
            cat_captured = 0.0 if n_cat > 0 else float("nan")

        results.append(dict(
            coverage=float(cov),
            n_covered=int(k),
            mean_err=float(covered_errs.mean()),
            median_err=float(np.median(covered_errs)),
            p90_err=float(np.percentile(covered_errs, 90)),
            succ5=float(np.mean(covered_errs <= 5)),
            catastrophic_rate=float(np.mean(covered_errs > 100)),
            cat_captured_in_abstained=cat_captured,
        ))
    return results


def find_threshold(errs, conf_scores, target_capture=0.95):
    """Find the confidence threshold that captures >= target_capture fraction
    of catastrophic (>100 px) failures in the abstained set."""
    catastrophic_mask = errs > 100.0
    n_cat = catastrophic_mask.sum()
    if n_cat == 0:
        return 0.50, 1.0, 1.0

    order = np.argsort(-conf_scores)
    n = len(errs)

    best = None
    for k in range(1, n + 1):
        excluded = order[k:]
        if len(excluded) == 0:
            cat_cap = 0.0
        else:
            cat_cap = float(catastrophic_mask[excluded].sum() / n_cat)
        cov = k / n
        if cat_cap >= target_capture:
            thr = float(conf_scores[order[k - 1]])
            if best is None or cov > best[1]:
                best = (thr, cov, cat_cap)

    if best is None:
        return float(conf_scores.min()), 0.0, 0.0
    return best


def save_calibration(path, w, b, mu, sd, feature_names, tau=0.50, ece=None, brier=None):
    """Save frozen calibration weights to JSON."""
    data = {
        "feature_names": feature_names,
        "weights_raw": [float(x) for x in w],
        "bias": float(b),
        "mean": [float(x) for x in mu],
        "std": [float(x) for x in sd],
        "tau_threshold": float(tau),
        "ece": float(ece) if ece is not None else None,
        "brier_score": float(brier) if brier is not None else None,
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Frozen calibration saved to {path}")


def load_calibration(path):
    """Load calibration weights from JSON."""
    with open(path) as f:
        data = json.load(f)
    return np.array(data["weights_raw"]), float(data["bias"]), float(data["tau_threshold"])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Calibrated confidence and diagnostic suite for PS2 Drift-Sense.")
    ap.add_argument("--data", default="v2/train",
                    help="Path to training data split (default: v2/train)")
    ap.add_argument("--eval-data", default=None,
                    help="Optional held-out evaluation split (e.g. v2/val)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="calibration.json",
                    help="Path to save frozen calibration JSON (default: calibration.json)")
    ap.add_argument("--tol", type=float, default=5.0)
    a = ap.parse_args()

    global TOL
    TOL = a.tol
    names = ["psr", "aperiodic_margin", "periodicity_index"]

    print(f"Collecting training features from {a.data} ...")
    X_train, errs_train, _ = collect(a.data, a.limit)
    y_train = (errs_train <= TOL).astype(np.float64)
    print(f"  Loaded {len(errs_train)} training pairs. <=5px: {np.mean(y_train):.1%}")

    # Fit Logistic Regression
    w, b, mu, sd = fit_logreg(X_train, y_train, lr=0.05, epochs=3000, reg=0.01)
    conf_train = predict_proba(X_train, w, b)

    # Diagnostic evaluation
    ece_train, diag_train = compute_ece(conf_train, y_train)
    brier_train = compute_brier_score(conf_train, y_train)

    print("\n" + "=" * 70)
    print("FROZEN CALIBRATION MODEL PARAMETERS")
    print("=" * 70)
    for name, wi, mi, si in zip(names, w, mu, sd):
        direction = "(higher -> more confident)" if wi > 0 else "(higher -> less confident)"
        print(f"  w_{name:<20} = {wi:+.4f} (raw)  | mean={mi:.3f}  std={si:.3f}  {direction}")
    print(f"  bias b               = {b:+.4f}")
    print(f"  Train ECE            = {ece_train:.4f}")
    print(f"  Train Brier Score    = {brier_train:.4f}")

    # LOFO ablation
    print("\n--- LEAVE-ONE-FEATURE-OUT (LOFO) ABLATION ---")
    lofo_res = leave_one_feature_out(X_train, y_train, names)
    print(f"{'Dropped Feature':<25} {'ECE':>10} {'Brier Score':>14} {'Log-Loss':>12}")
    print("-" * 65)
    for row in lofo_res:
        print(f"{row['dropped_feature']:<25} {row['ece']:>10.4f} {row['brier']:>14.4f} {row['log_loss']:>12.4f}")

    # Reliability Diagram
    print("\n--- RELIABILITY DIAGRAM (CALIBRATION CURVE) ---")
    print(f"{'Confidence Bin':<18} {'Count':>7} {'Mean Conf':>12} {'Empirical Acc':>16} {'Gap':>10}")
    print("-" * 67)
    for d in diag_train:
        acc_str = f"{d['accuracy']*100:15.1f}%" if np.isfinite(d['accuracy']) else "            N/A"
        print(f"{d['bin']:<18} {d['count']:>7d} {d['confidence']*100:>11.1f}% {acc_str} {d['calibration_gap']*100:>9.1f}%")

    # If held-out test data is provided or available
    eval_dir = a.eval_data if a.eval_data else ("v2/val" if os.path.exists("v2/val") else None)
    if eval_dir and eval_dir != a.data:
        print(f"\n--- EVALUATION ON HELD-OUT SPLIT ({eval_dir}) ---")
        X_val, errs_val, _ = collect(eval_dir, a.limit)
        y_val = (errs_val <= TOL).astype(np.float64)
        conf_val = predict_proba(X_val, w, b)
        ece_val, diag_val = compute_ece(conf_val, y_val)
        brier_val = compute_brier_score(conf_val, y_val)
        print(f"  Held-out ECE:         {ece_val:.4f}")
        print(f"  Held-out Brier Score: {brier_val:.4f}")

    # Save frozen calibration JSON
    save_calibration(a.out, w, b, mu, sd, names, tau=0.50, ece=ece_train, brier=brier_train)


if __name__ == "__main__":
    main()

