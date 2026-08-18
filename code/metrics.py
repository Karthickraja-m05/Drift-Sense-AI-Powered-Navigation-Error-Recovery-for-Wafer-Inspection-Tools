"""
metrics.py -- PS2 Drift-Sense evaluation metrics.

Reports, per split:
    median error, p90 error        (px, search-image scale)
    success@5 / @10 / @25 px
    catastrophic failure rate      (error > 100 px = wrong lattice site)
    runtime per pair               (CPU, single core)
    recall@K                       (Stage-2 diagnostic, gates the build)

Lattice-aware scoring & Chance Baseline
---------------------------------------
On periodic semiconductor arrays (DRAM, FinFET, Logic standard cells),
ground truth absolute coordinate matching is mathematically ill-posed
because every unit cell is identical (see US 8,139,868). Reporting raw
absolute error creates an artificial failure mode (e.g. 85% > 100px)
even when the algorithm locks onto the periodic grid with sub-pixel
phase accuracy.

We report LATTICE-PHASE (modulo) ERROR alongside an analytical
RANDOM-GUESS CHANCE BASELINE.

Period per style (in search-image px; master pitch / ZOOM=10):
  dram    x = y = pitch/10          one cell = one full period
  finfet  x = pitch/20, y = pitch/10  two fins at half pitch -> x period halves
  logic   x = y = 6*pitch/10        6x6 randomized super-block is the repeat unit
"""
import numpy as np

ZOOM = 10
LOGIC_BLK = 6


def lattice_period(style, pitch):
    """(period_x, period_y) in search-image pixels."""
    p = pitch / ZOOM
    if style == "finfet":
        return p / 2.0, p          # dense fins at half pitch in x
    if style == "logic":
        return p * LOGIC_BLK, p * LOGIC_BLK
    return p, p                     # dram


def wrap(d, period):
    """Signed distance folded into [-period/2, +period/2]."""
    if period <= 0:
        return d
    return (d + period / 2.0) % period - period / 2.0


def chance_phase_baseline(style_or_px, pitch_or_py=None):
    """Analytical random-guess baseline for a uniform guess folded into
    the periodic unit cell [-Px/2, Px/2] x [-Py/2, Py/2].

    Returns dict with 'mean_chance_err', 'median_chance_err'.
    """
    if isinstance(style_or_px, str):
        px, py = lattice_period(style_or_px, pitch_or_py)
    else:
        px, py = float(style_or_px), float(pitch_or_py if pitch_or_py is not None else style_or_px)
    
    a, b = max(1e-6, px / 2.0), max(1e-6, py / 2.0)
    
    # Exact analytical mean Euclidean distance E[sqrt(X^2 + Y^2)] for uniform in [-a, a] x [-b, b]
    mean_err = (
        (1.0 / 3.0) * np.sqrt(a**2 + b**2)
        + (a**2 / (6.0 * b)) * np.arcsinh(b / a)
        + (b**2 / (6.0 * a)) * np.arcsinh(a / b)
    )
    
    # Exact CDF inversion for median
    def cdf(r):
        if r <= 0:
            return 0.0
        if r <= min(a, b):
            area = 0.25 * np.pi * r**2
        else:
            x_max = min(a, r)
            x_b = np.sqrt(max(0.0, r**2 - b**2)) if r > b else 0.0
            x_b = min(x_b, x_max)
            area = b * x_b
            if x_max > x_b:
                int_circ = lambda x: 0.5 * (x * np.sqrt(max(0.0, r**2 - x**2)) + r**2 * np.arcsin(np.clip(x / r, -1.0, 1.0)))
                area += (int_circ(x_max) - int_circ(x_b))
        return area / (a * b)
    
    lo, hi = 0.0, np.hypot(a, b)
    for _ in range(32):
        mid = (lo + hi) / 2.0
        if cdf(mid) < 0.5:
            lo = mid
        else:
            hi = mid
    median_err = (lo + hi) / 2.0
    
    return {
        "mean_chance_err": float(mean_err),
        "median_chance_err": float(median_err),
        "period_x": float(px),
        "period_y": float(py),
    }


def errors(pred, true, styles=None, pitches=None, modulo=False):
    """Euclidean error per pair. If modulo=True, fold each axis into the
    lattice period first (phase error rather than absolute error)."""
    pred = np.asarray(pred, float)
    true = np.asarray(true, float)
    d = (pred - true).copy()
    if modulo:
        assert styles is not None and pitches is not None
        for i, (st, pi) in enumerate(zip(styles, pitches)):
            px, py = lattice_period(st, pi)
            d[i, 0] = wrap(d[i, 0], px)
            d[i, 1] = wrap(d[i, 1], py)
    return np.hypot(d[:, 0], d[:, 1])


def lattice_phase_summary(preds, true, styles, pitches, runtime_s=None):
    """Comprehensive lattice-phase error evaluation with chance baseline comparison."""
    preds = np.asarray(preds, float)
    true = np.asarray(true, float)
    styles = list(styles)
    pitches = [float(p) for p in pitches]
    
    raw_err = errors(preds, true, modulo=False)
    phase_err = errors(preds, true, styles=styles, pitches=pitches, modulo=True)
    
    unique_styles = sorted(list(set(styles)))
    style_breakdowns = {}
    
    chance_medians = []
    chance_means = []
    
    for i, (st, pi) in enumerate(zip(styles, pitches)):
        cb = chance_phase_baseline(st, pi)
        chance_medians.append(cb["median_chance_err"])
        chance_means.append(cb["mean_chance_err"])
        
    for st in unique_styles:
        idxs = [i for i, s in enumerate(styles) if s == st]
        st_phase = phase_err[idxs]
        st_raw = raw_err[idxs]
        st_chance_med = np.median([chance_medians[i] for i in idxs])
        st_chance_mean = np.mean([chance_means[i] for i in idxs])
        st_phase_med = float(np.median(st_phase))
        
        ratio = float(st_chance_med / max(1e-4, st_phase_med))
        style_breakdowns[st] = {
            "n": len(idxs),
            "raw_median_px": float(np.median(st_raw)),
            "phase_median_px": st_phase_med,
            "phase_p90_px": float(np.percentile(st_phase, 90)),
            "phase_succ@5": float(np.mean(st_phase <= 5.0)),
            "chance_median_px": float(st_chance_med),
            "chance_mean_px": float(st_chance_mean),
            "improvement_ratio": ratio,
        }
        
    agg_phase_med = float(np.median(phase_err))
    agg_chance_med = float(np.median(chance_medians))
    
    out = {
        "n": len(preds),
        "raw_median_px": float(np.median(raw_err)),
        "raw_p90_px": float(np.percentile(raw_err, 90)),
        "phase_median_px": agg_phase_med,
        "phase_p90_px": float(np.percentile(phase_err, 90)),
        "phase_succ@5": float(np.mean(phase_err <= 5.0)),
        "phase_succ@10": float(np.mean(phase_err <= 10.0)),
        "chance_median_px": agg_chance_med,
        "overall_improvement_ratio": float(agg_chance_med / max(1e-4, agg_phase_med)),
        "by_style": style_breakdowns,
    }
    if runtime_s is not None:
        out["sec_per_pair"] = float(np.mean(runtime_s))
    return out


def summarize(err, runtime_s=None, extra=None):
    err = np.asarray(err, float)
    n = len(err)
    out = {
        "n": n,
        "median_px": float(np.median(err)),
        "p90_px": float(np.percentile(err, 90)),
        "succ@5": float(np.mean(err <= 5)),
        "succ@10": float(np.mean(err <= 10)),
        "succ@25": float(np.mean(err <= 25)),
        "catastrophic>100px": float(np.mean(err > 100)),
    }
    if runtime_s is not None:
        out["sec_per_pair"] = float(np.mean(runtime_s))
    if extra:
        out.update(extra)
    return out


def recall_at_k(cand_lists, true, tol=5.0, ks=(1, 3, 5, 10, 20)):
    """cand_lists[i] = array of (x, y) candidates, best-first.
    recall@k = fraction of pairs where SOME candidate in the top k is within
    `tol` px of the truth."""
    true = np.asarray(true, float)
    out = {}
    for k in ks:
        hit = 0
        for i, c in enumerate(cand_lists):
            c = np.asarray(c, float)[:k]
            if len(c) and np.min(np.hypot(c[:, 0] - true[i, 0],
                                          c[:, 1] - true[i, 1])) <= tol:
                hit += 1
        out[f"recall@{k}"] = hit / max(1, len(cand_lists))
    return out


def fmt_table(rows, cols=None):
    """rows: list of (name, dict). Returns a markdown table."""
    if cols is None:
        cols = list(rows[0][1].keys())
    head = "| method | " + " | ".join(cols) + " |"
    sep = "|---" * (len(cols) + 1) + "|"
    body = []
    for name, d in rows:
        cells = []
        for c in cols:
            v = d.get(c, "")
            if isinstance(v, float):
                cells.append(f"{v:.1%}" if (c.startswith("succ")
                             or c.startswith("recall")
                             or c.startswith("catas")) else f"{v:.2f}")
            else:
                cells.append(str(v))
        body.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join([head, sep] + body)

