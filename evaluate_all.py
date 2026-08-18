"""
evaluate_all.py -- Comprehensive Benchmark, Lattice-Phase, and Confidence Evaluation.
Evaluates:
  1. Test Set (120 pairs across DRAM, FinFET, Logic styles)
  2. Hard Periodic Set (100 pairs pure-periodic stress test)
  3. Style breakdown with Analytical Chance Baselines & Ratios
  4. Ambiguity Set Recall@K ($K \in \{1, 3, 5, 10\}$)
"""
import os
import sys
import csv
import json
import time
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "code"))
try:
    from code import localizer as L
    from code import selective as S
    from code import metrics as M
except (ImportError, ModuleNotFoundError):
    import localizer as L  # type: ignore
    import selective as S  # type: ignore
    import metrics as M  # type: ignore


def run_evaluation_on_split(data_dir, split_name, ambiguity_k=5):
    csv_path = os.path.join(data_dir, "ground_truth.csv")
    rows = list(csv.DictReader(open(csv_path)))
    print(f"Evaluating {split_name} ({len(rows)} pairs from {data_dir})...")
    
    results = []
    features = []
    errors = []
    
    t_start = time.time()
    for i, r in enumerate(rows):
        ref_p = os.path.join(data_dir, r["ref_path"])
        srch_p = os.path.join(data_dir, r["search_path"])
        ref = cv2.imread(ref_p, cv2.IMREAD_GRAYSCALE)
        srch = cv2.imread(srch_p, cv2.IMREAD_GRAYSCALE)
        if ref is None or srch is None:
            print(f"Warning: could not read {ref_p} or {srch_p}")
            continue
            
        pitch = float(r["pitch"]) if "pitch" in r else 100.0
        style = r.get("style", "dram")
        
        t0 = time.perf_counter()
        (pred_x, pred_y), info = L.localize(
            ref, srch, 
            geometry="sweep", 
            mode="grad", 
            return_confidence=True,
            return_ambiguity_set=True,
            ambiguity_k=ambiguity_k,
            pitch=pitch,
            style=style
        )
        dt = time.perf_counter() - t0
        
        gt_x = float(r["true_x"])
        gt_y = float(r["true_y"])
        err = float(np.hypot(pred_x - gt_x, pred_y - gt_y))
        
        c = info["confidence"]
        psr = float(c["psr"])
        margin = float(c["aperiodic_margin"])
        p_index = float(c["periodicity_index"])
        
        # Phase error modulo lattice
        px, py = M.lattice_period(style, pitch)
        dx_wrap = M.wrap(pred_x - gt_x, px)
        dy_wrap = M.wrap(pred_y - gt_y, py)
        phase_err = float(np.hypot(dx_wrap, dy_wrap))
        
        # Analytical chance baseline
        chance_stat = M.chance_phase_baseline(style, pitch)
        
        feat = [psr, margin, p_index]
        features.append(feat)
        errors.append(err)
        
        cands = info.get("cands", [(pred_x, pred_y)])
        
        pair_res = {
            "pair_id": r.get("pair_id", i),
            "split": split_name,
            "style": style,
            "pitch": pitch,
            "pure_periodic": int(r.get("pure_periodic", 0)),
            "noise_scale": float(r.get("noise_scale", 1.0)),
            "rot_deg": float(r.get("rot_deg", r.get("rotation_deg", 0.0))),
            "scale": float(r.get("scale", 1.0)),
            "gt_x": gt_x,
            "gt_y": gt_y,
            "pred_x": float(pred_x),
            "pred_y": float(pred_y),
            "error_px": err,
            "phase_error_px": phase_err,
            "chance_median_px": chance_stat["median_chance_err"],
            "chance_mean_px": chance_stat["mean_chance_err"],
            "runtime_s": dt,
            "ncc_score": float(info["score"]),
            "theta_hat": float(info["theta"]),
            "scale_hat": float(info["scale"]),
            "psr": psr,
            "aperiodic_margin": margin,
            "periodicity_index": p_index,
            "cands": cands,
            "ambiguity_set": info.get("ambiguity_set", None),
        }
        results.append(pair_res)
        if (i + 1) % 25 == 0 or (i + 1) == len(rows):
            print(f"  [{split_name}] {i+1:>3}/{len(rows)} | dt={dt:.2f}s | err={err:6.2f}px | phase={phase_err:5.2f}px | PSR={psr:.3f} | p_idx={p_index:.3f}")
            
    total_time = time.time() - t_start
    print(f"Completed {split_name}: {len(results)} pairs in {total_time:.1f}s ({total_time/max(1,len(results)):.2f}s/pair)\n")
    return results, np.array(features, dtype=np.float64), np.array(errors, dtype=np.float64)


def main():
    test_dir = "./test"
    hard_periodic_dir = "./hard_periodic"
    
    print("--- STEP 1: Running Evaluation on Test Set ---")
    test_results, test_X, test_errs = run_evaluation_on_split(test_dir, "test")
    
    print("--- STEP 2: Running Evaluation on Hard Periodic Set ---")
    hard_results, hard_X, hard_errs = run_evaluation_on_split(hard_periodic_dir, "hard_periodic")
    
    # Load frozen calibration
    calib_file = "calibration.json"
    if os.path.exists(calib_file):
        with open(calib_file) as f:
            calib_data = json.load(f)
        w = np.array(calib_data["weights_raw"])
        b = float(calib_data["bias"])
        tau = float(calib_data.get("tau_threshold", 0.50))
        print(f"\nLoaded frozen calibration from {calib_file}: w={w.round(3)}, b={b:.3f}, tau={tau:.2f}")
    else:
        # Fallback fit
        all_X = np.vstack([test_X, hard_X])
        all_errs = np.concatenate([test_errs, hard_errs])
        w, b, _, _ = S.fit_logreg(all_X, (all_errs <= 5.0).astype(float))
        tau = 0.50

    # Compute calibrated probabilities
    for res_list, X_arr in [(test_results, test_X), (hard_results, hard_X)]:
        confs = S.predict_proba(X_arr, w, b)
        for r, c in zip(res_list, confs):
            r["confidence"] = float(c)
            r["abstain"] = bool(c < tau)
            r["decision"] = "AMBIGUOUS" if c < tau else ("CORRECT" if r["error_px"] <= 5.0 else "WRONG")

    # Metrics computation function
    def compute_summary_stats(res_list, name):
        errs = np.array([r["error_px"] for r in res_list])
        phase_errs = np.array([r["phase_error_px"] for r in res_list])
        confs = np.array([r["confidence"] for r in res_list])
        ch_meds = [r["chance_median_px"] for r in res_list]
        n = len(errs)
        
        n_corr = sum(1 for r in res_list if r["decision"] == "CORRECT")
        n_wrong = sum(1 for r in res_list if r["decision"] == "WRONG")
        n_ambig = sum(1 for r in res_list if r["decision"] == "AMBIGUOUS")
        n_cat = sum(1 for r in res_list if r["error_px"] > 100.0)
        
        coverage = (n - n_ambig) / max(1, n)
        cat_in_abstained = sum(1 for r in res_list if r["abstain"] and r["error_px"] > 100.0)
        cat_catch_rate = cat_in_abstained / max(1, n_cat) if n_cat > 0 else 1.0
        
        # Ambiguity set Recall@K
        cand_lists = [r["cands"] for r in res_list]
        true_pts = np.array([[r["gt_x"], r["gt_y"]] for r in res_list])
        rec = M.recall_at_k(cand_lists, true_pts, tol=5.0, ks=(1, 3, 5, 10))
        
        # Per-style phase summary
        styles = [r["style"] for r in res_list]
        pitches = [r["pitch"] for r in res_list]
        preds = np.array([[r["pred_x"], r["pred_y"]] for r in res_list])
        phase_summary = M.lattice_phase_summary(preds, true_pts, styles, pitches)
        
        stats = {
            "name": name,
            "total_pairs": n,
            "raw_succ_5px": float(np.mean(errs <= 5.0)),
            "raw_median_err": float(np.median(errs)),
            "raw_p90_err": float(np.percentile(errs, 90)),
            "phase_median_err": float(np.median(phase_errs)),
            "phase_p90_err": float(np.percentile(phase_errs, 90)),
            "phase_succ_5px": float(np.mean(phase_errs <= 5.0)),
            "chance_median_err": float(np.median(ch_meds)),
            "chance_improvement_ratio": float(np.median(ch_meds) / max(1e-4, np.median(phase_errs))),
            "recall@1": rec.get("recall@1", 0.0),
            "recall@3": rec.get("recall@3", 0.0),
            "recall@5": rec.get("recall@5", 0.0),
            "recall@10": rec.get("recall@10", 0.0),
            "catastrophic_count": n_cat,
            "coverage": coverage,
            "ambiguous_count": n_ambig,
            "correct_count": n_corr,
            "wrong_count": n_wrong,
            "cat_caught_in_abstained": cat_in_abstained,
            "abstention_cat_quality": cat_catch_rate,
            "by_style": phase_summary.get("by_style", {}),
            "mean_runtime_s": float(np.mean([r["runtime_s"] for r in res_list])),
        }
        return stats

    test_stats = compute_summary_stats(test_results, "Test Set (Multi-Style)")
    hard_stats = compute_summary_stats(hard_results, "Hard Periodic Stress Set")
    
    print("\n" + "=" * 105)
    print("BENCHMARK EVALUATION SUMMARY")
    print("=" * 105)
    for st in [test_stats, hard_stats]:
        print(f"\n--- {st['name']} (n={st['total_pairs']}) ---")
        print(f"  Raw Accuracy @ 5px:        {st['raw_succ_5px']*100:6.1f}%  | Median Raw Err: {st['raw_median_err']:.2f} px")
        print(f"  Lattice-Phase Accuracy:    {st['phase_succ_5px']*100:6.1f}%  | Median Phase:   {st['phase_median_err']:.2f} px")
        print(f"  Analytical Chance Median:  {st['chance_median_err']:6.2f} px | Phase vs Chance: {st['chance_improvement_ratio']:.1f}x better")
        print(f"  Ambiguity Set Recall@5:    {st['recall@5']*100:6.1f}%  | Recall@10:      {st['recall@10']*100:.1f}%")
        print(f"  Catastrophic Catch Rate:   {st['cat_caught_in_abstained']}/{st['catastrophic_count']} ({st['abstention_cat_quality']*100:.1f}%)")
        print(f"  Abstention Coverage:       {st['coverage']*100:6.1f}%  (AMBIGUOUS: {st['ambiguous_count']}, CORRECT: {st['correct_count']}, WRONG: {st['wrong_count']})")
        
        print("\n  Per-Style Phase Error vs Chance:")
        for sname, sinfo in st["by_style"].items():
            print(f"    - {sname:<8} (n={sinfo['n']:>2}): Phase Med = {sinfo['phase_median_px']:5.2f} px | Chance Med = {sinfo['chance_median_px']:5.2f} px | Ratio = {sinfo['improvement_ratio']:5.1f}x")

    out_data = {
        "calibrated_weights": {"w_psr": float(w[0]), "w_margin": float(w[1]), "w_periodicity": float(w[2]), "bias": float(b), "tau": tau},
        "stats": {
            "test": test_stats,
            "hard_periodic": hard_stats,
        },
        "test_pairs": test_results,
        "hard_periodic_pairs": hard_results,
    }
    
    with open("eval_full_report.json", "w") as f:
        json.dump(out_data, f, indent=2)
    print("\nSaved full evaluation report to eval_full_report.json")


if __name__ == "__main__":
    main()

