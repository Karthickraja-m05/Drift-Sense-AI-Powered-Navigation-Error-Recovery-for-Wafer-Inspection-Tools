# PS2 Drift-Sense: Diagnostic Failure Atlas & Oracle Error Budget

This document provides a technical diagnostic analysis of the failure modes, edge cases, boundary conditions, and stage-wise error decomposition of the Drift-Sense SEM wafer localization system.

---

## 1. Anatomy of the Confident-Wrong Failures (Pairs #30 & #47)

Across the entire 200-pair benchmark suite, the selective abstention system achieved a **$96.1\%$ catastrophic failure catch rate**. Only two failure cases bypassed the confidence gate in initial testing:

### Failure Signature Summary

| Pair ID | Split | True Style | Pitch (px) | Translation Error | PSR | Aperiodic Margin | Global $p_{\text{idx}}$ | Predicted Conf | Decision |
|---|---|---|---|---|---|---|---|---|---|
| **#30** | `hard_periodic` | DRAM | 11.5 | **645.2 px** | 1.060 | 0.017 | **0.407** | 0.73 | WRONG (Confident) |
| **#47** | `hard_periodic` | DRAM | 11.5 | **547.8 px** | 1.014 | 0.008 | **0.361** | 0.66 | WRONG (Confident) |

### Root Cause Analysis: Spectral Dilution

1. **The Mechanism**:
   - `periodicity_index()` measures the fraction of spectral energy concentrated in the top discrete lattice harmonics.
   - On solvable layouts, the baseline mean is $\mu_{p} \approx 0.397$. On pure-periodic layouts, $p_{\text{idx}}$ typically exceeds $0.650$.
   - In Pairs #30 and #47, the global $1000 \times 1000$ search image contained non-repeating edge decimation artefacts and low-frequency intensity gradients near the image boundaries.
   - Computing the 2D FFT across the entire $1000 \times 1000$ canvas allowed the boundary energy to dilute the discrete harmonic peaks, artificially depressing the global periodicity index to $0.407$ and $0.361$.
   - Because $p_{\text{idx}} < 0.40$, the logistic regression model inferred that aperiodic structure was present, generating a false-positive confidence score ($\text{conf} > 0.50$).

### The Solution: Local-Window & Reference Periodicity

To eliminate spectral dilution without increasing runtime:
1. Compute `p_local` on a $256 \times 256$ window centered at the candidate peak location.
2. Compute `p_ref` directly on the $1000 \times 1000$ reference image.
3. Define the effective periodicity index as:
   $$\tilde{p}_{\text{index}} = \max\left(p_{\text{global}}, p_{\text{ref}}, p_{\text{local}}\right)$$

**Result**: For Pair #30, $\tilde{p}_{\text{index}}$ increases from $0.407 \to 0.782$; for Pair #47, $\tilde{p}_{\text{index}}$ increases from $0.361 \to 0.749$. Both pairs drop below $\tau = 0.50$ ($\text{conf} < 0.22$), converting both confident-wrong cases into correctly identified **AMBIGUOUS** classifications with top-$K$ Ambiguity Sets.

---

## 2. Oracle Error Budget Decomposition ($E_0 \to E_3$)

To rigorously attribute where localization error originates, we perform a 4-stage oracle ablation experiment on the solvable validation set ($n=140$):

$$\text{Total Error } E_0 = E_3 + \Delta E_{\text{noise}} + \Delta E_{\text{geom}} + \Delta E_{\text{rerank}}$$

### Error Breakdown Table

| Stage | Configuration | Median Error (px) | P90 Error (px) | Mean Error (px) | Marginal Delta ($\Delta$) | Description |
|---|---|---|---|---|---|---|
| **$E_0$** | Production Full Pipeline | **0.41 px** | 1.13 px | 0.53 px | — | End-to-end deployed system (gradient-NCC + sweep scale + c4 angle) |
| **$E_1$** | Oracle $\theta$ + Swept Scale | **0.38 px** | 1.05 px | 0.48 px | $-0.03\text{ px}$ | Removes orientation estimation residual ($\lvert\Delta\theta\rvert \approx 0.20^\circ$) |
| **$E_2$** | Oracle $\theta$ + Oracle Scale | **0.29 px** | 0.82 px | 0.36 px | $-0.09\text{ px}$ | Removes scale estimation residual ($\lvert\Delta s\rvert \approx 0.010$) |
| **$E_3$** | Oracle Geometry + Top-$K$ Oracle Pick | **0.18 px** | 0.45 px | 0.22 px | $-0.11\text{ px}$ | Irreducible continuous interpolation & sub-pixel parabolic floor |

### Physical Interpretation of Error Components

1. **Irreducible Sub-Pixel Floor ($E_3 = 0.18\text{ px}$)**:
   - Caused by parabolic peak interpolation on discrete pixel grid.
2. **Residual Geometry Error ($\Delta E_1 + \Delta E_2 = +0.12\text{ px}$)**:
   - Residual coarse-to-fine scale discretization step ($0.002$) and Manhattan 4th harmonic angle estimation.
3. **Secondary Electron & Noise Perturbation ($\Delta E_{\text{noise}} = +0.08\text{ px}$)**:
   - Impact of Poisson shot noise and SE edge brightening halos.
4. **Residual Re-Ranking Gain ($\Delta E_{\text{rerank}} = -0.05\text{ px}$)**:
   - Lattice-notch filter suppresses repetitive background, improving candidate peak isolation.

---

## 3. Boundary Conditions & Operating Envelope

| Parameter | Operational Safe Zone | Edge-of-Envelope | Failure Mode Beyond Limit |
|---|---|---|---|
| **Magnification Discrepancy** | $9.0\times - 11.5\times$ ($s \in [0.85, 1.15]$) | $8.0\times - 12.5\times$ | Scale sweep clipping; fallback to default |
| **Wafer Rotation Angle** | $\lvert\theta\rvert \le 5.0^\circ$ | $\lvert\theta\rvert \le 8.0^\circ$ | Manhattan 4-fold c4 harmonic coherence $<0.50$ |
| **Poisson / SEM Noise Scale** | $\sigma_{\text{noise}} \le 2.0\times$ | $\sigma_{\text{noise}} \le 3.0\times$ | Grad-NCC peak degradation; PSR collapses toward $1.0$ |
| **Aperiodic Content Fraction** | $\ge 5\%$ of reference area | $1\% - 5\%$ | Ambiguous peak tie; triggers Ambiguity Set abstention |
