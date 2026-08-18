# PS2 Drift-Sense — Submission Review Log

**Session started:** 2026-08-18
**Scope:** Review of the PS2 Drift-Sense wafer-localization submission (Drift-Sense: Navigation-Error Recovery track). Identify the best 5 additions/edits for uniqueness, credibility and judge impact. Classical + CPU-only. No deep-learning replacement. No real-wafer claims.

This file is a **log of the discussion**, not the discussion itself. Discussion happens in chat; this is the durable record.

---

## 0. What was read

| File | Role |
|---|---|
| `code/localizer.py` | 3-stage pipeline: Manhattan-c4 orientation, coarse→fine scale sweep, grad-NCC, top-K + NMS, lattice-notch re-rank, `confidence()` |
| `code/selective.py` | Manual logistic regression, risk–coverage curve, `find_threshold` |
| `code/metrics.py` | Lattice-aware `errors(modulo=True)`, `lattice_period()`, `recall_at_k()` |
| `code/error_budget.py` | E0→E3 oracle decomposition |
| `code/ablate.py`, `code/failed_baselines.py` | Ablations; **only place modulo scoring is actually used** |
| `evaluate_all.py` | Headline eval on top-level `test/` + `hard_periodic/` (v1 data) |
| `run_full_eval_v2.py` | Headline eval on `v2/val`, `v2/hard_noise`, `v2/hard_periodic` |
| `eval_full_report.json`, `final_evaluation_results.json` | Result artifacts |
| `v2/README.md` | Dataset card (strong; best-written doc in the repo) |

---

## 1. Verified numbers (recomputed from the shipped JSONs)

### v2 splits — `final_evaluation_results.json`

| Slice | n | ≤5 px | Median | P90 | Cat >100px | Coverage | Cat caught |
|---|---|---|---|---|---|---|---|
| Solvable (all splits) | 140 | **100%** | 0.41 px | 1.13 px | 0 | 99.3% | — |
| Pure-periodic (all) | 60 | 11.7% | 263 px | 574 px | 51 (85%) | 3.3% | 49/51 (96%) |
| Hard noise 2.0×, solvable | 47 | 100% | 0.68 px | 1.60 px | 0 | 100% | — |
| Pooled (deceptive) | 200 | 73.5% | 0.67 px | 325 px | 51 | 70.5% | 96% |

Runtime **0.88 s/pair**, single CPU core.

### Two findings hiding in the per-pair records

1. **The 7 "successes" on hard_periodic are luck, and the system knows it.** All 8 abstained-but-correct pairs have PSR 1.009–1.020 (top-1 and top-2 peaks tied to within 2%) and confidence 0.08–0.49. The system landed on the right cell by chance and correctly refused to claim it. This is the strongest calibration evidence in the project and it is currently invisible.

2. **The 2 confident-wrong cases share a signature.**

| pair | split | err | PSR | margin | p_index | conf |
|---|---|---|---|---|---|---|
| 30 | hard_periodic | 645 px | 1.060 | 0.017 | **0.407** | 0.73 |
| 47 | hard_periodic | 547 px | 1.014 | 0.008 | **0.361** | 0.66 |

Both are pure-periodic layouts whose **periodicity index reads *below* the solvable-set mean (0.397)**. `periodicity_index()` is computed on the whole 1000×1000 search image, so a field with mixed pitch or a strong DC/edge term dilutes the harmonic fraction and the feature mis-fires. Concrete, cheap fix: compute it on the **reference** and on a **local window around the top candidate**, and feed both.

### Lattice-modulo (phase) error — recomputed, with a chance baseline

Lattice-modulo error is far more meaningful than absolute error on periodic layouts — but only against a **random-guess baseline**, because folding into a small period bounds the error by construction.

| split | style | n | period (px) | modulo median | chance median | ratio |
|---|---|---|---|---|---|---|
| test | dram | 43 | 5.6 | 1.30 px | 3.49 px | 2.7× |
| test | finfet | 34 | 2.4×4.8 | 1.10 px | 2.43 px | 2.2× |
| test | logic | 43 | 66.6 | 1.37 px | 19.80 px | **14×** |
| hard_periodic | dram | 38 | 11.5 | 1.04 px | 3.00 px | 2.9× |
| hard_periodic | finfet | 34 | 4.0×7.9 | 0.84 px | 2.47 px | 2.9× |
| hard_periodic | logic | 28 | 51.0 | 0.25 px | 19.53 px | **78×** |

Aggregate on `hard_periodic` (n=100): absolute median 434 px → **modulo median 0.81 px, P90 2.25 px, 97% within 5 px**.

⚠️ Do **not** ship the aggregate number alone. On a 5.6 px dram period, a random guess already scores ~3.5 px, so "97% ≤5 px modulo" is mostly geometry, not skill. Ship it **per style, next to the chance column**, or as normalized phase fraction (dram/finfet ≈ 0.13–0.25 of a period; logic ≈ 0.005–0.03).

---

## 2. 🔴 Blocking credibility issue found

`eval_full_report.json` and `final_evaluation_results.json` tell **contradictory stories about the same system**:

| Artifact | Split labelled "solvable" | ≤5 px | Catastrophic |
|---|---|---|---|
| `final_evaluation_results.json` (v2 data) | 140 pairs | **100%** | 0% |
| `eval_full_report.json` (v1 `test/`) | 120 pairs, all `pure_periodic=0` | **10.8%** | 84% |

Diagnosis: the v1 `test/ground_truth.csv` schema is
`pair_id, ref_path, search_path, true_x, true_y, style, pitch, line_w, via_r, rot_deg, scale, noise_scale, pure_periodic`
— it has **no `aperiodic_frac` column**. The v2 generator added that column precisely because `pure_periodic=0` at the *canvas* level does not guarantee an aperiodic cue lands **inside the 100-px reference footprint**. So the v1 "solvable" label is unreliable, most of those 120 references are effectively ambiguous, and the system correctly abstains on 117/120.

The system is not broken. The **label is**. But if a judge opens both JSONs they see "100%" and "10.8%" for the same claim. Resolve before submission: regenerate `test/` with `generator_v2.py`, or keep v1 and stratify strictly by `aperiodic_frac`, and delete the stale artifact.

---

## 3. Top 5 additions (as delivered in chat)

| # | Addition | Type | Lands in |
|---|---|---|---|
| 1 | Lattice-phase scoring as a headline metric, with chance baseline | Evaluation (+~30 LOC) | `metrics.py`, both eval runners, README, 1 slide |
| 2 | Honest calibration: held-out fit, frozen weights, reliability diagram, ECE/Brier, feature ablation; rename PSR | Evaluation + code | `selective.py`, `calibration.json`, README, 1 slide |
| 3 | Ambiguity set instead of bare abstention: K lattice-consistent candidates + lattice basis + recall@K | Code (~60 LOC) | `localizer.py`, `metrics.py`, 1 slide |
| 4 | Failure atlas: the 2 confident-wrong cases + error budget E0–E3 + local periodicity fix | Evaluation + code | `failures.md`, `error_budget.py`, `localizer.py`, 1 slide |
| 5 | Reproducibility pack: top-level README, pinned deps, `reproduce.sh`, 30-s demo, resolve the JSON contradiction | Repro | repo root |

**Most important:** #1 (lattice-phase scoring with chance baseline). It converts the project's biggest apparent weakness (85% catastrophic on periodic layouts) into its strongest technical claim (0.81 px phase error, 78× better than chance on logic), using code the repo already has and never calls.

---

## 4. What not to add — recorded

- No deep learning of any kind (the repo already measured a 1.15M-param CNN at scale MAE 0.026 vs 0.011 for the sweep — keep it as a negative result, don't revive it).
- No real-wafer or fab-deployment claims.
- No new datasets/styles — depth over breadth.
- No absolute-accuracy number on periodic layouts without the phase number beside it.
- No pooled headline metric (73.5% is meaningless).
- No multi-scale pyramids, RANSAC/keypoints, GPU, or extra confidence features until #1–#5 are done.
- Do not delete `estimate_geometry_fm` or `failed_baselines.py` — measured negative results are a credibility asset.

---

## 5. Progress

- [x] Read the pipeline, evaluation, and dataset docs
- [x] Recompute headline metrics from the shipped JSONs
- [x] Recompute lattice-modulo error + chance baseline per style
- [x] Diagnose the confident-wrong failure signature
- [x] Find the v1/v2 "solvable" contradiction
- [x] Deliver top 5 / most important / what-not-to-add / slide edits / pitch
- [ ] *(next, if asked)* Implement #1 as a patch to `metrics.py` + both eval runners
- [ ] *(next, if asked)* Implement #2 held-out calibration + `calibration.json`
- [ ] *(next, if asked)* Draft the top-level `README.md` and `reproduce.sh`

---

## 6. One-line pitch (final)

> **Drift-Sense localizes a SEM reference inside a 10× search field to 0.41 px on solvable layouts at 0.9 s per pair on one CPU core — and on layouts where the answer is provably not unique, it recovers the lattice phase to 0.8 px and abstains instead of guessing, catching 96% of catastrophic errors before they reach the tool.**
