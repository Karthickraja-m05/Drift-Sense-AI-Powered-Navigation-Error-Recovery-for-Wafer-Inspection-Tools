"""
localizer.py -- PS2 Drift-Sense localization pipeline (classical stages).

Built strictly in the order specified by PS2_MODEL_PLAN.md sec.5, so that every
stage can be switched off and its contribution measured in isolation:

    STAGE 1  geometry   : Fourier-Mellin / log-polar phase correlation
                          -> relative rotation theta, residual scale s
    STAGE 2  candidates : normalized cross-correlation (raw or structure
                          domain), NMS, top-K peaks, parabolic sub-pixel fit
    STAGE 3a re-rank    : lattice-notch residual re-scoring (+ optional
                          centre prior)

Forward geometry (read directly off generator.py, not assumed)
--------------------------------------------------------------
    ref    = warpAffine(master[ty+-500, tx+-500], rot=ang, scale=sc)
    search = INTER_AREA(master, 1/10)
    GT     = (tx/10, ty/10)

so  search = rotate(resize(ref, 1/(10*sc)), -ang)  and the reference CENTRE maps
exactly onto the ground-truth point. The template is therefore built by
    1. INTER_AREA resize ref 1000 -> R = round(1000/(10*s_hat))     [anti-aliased,
       matching how the search image was physically formed]
    2. rotate by -theta_hat about the centre (centre is a fixed point)
    3. central crop to side T, discarding the BORDER_REFLECT corner junk that
       generator.py bakes into the reference when it applies `ang`.
The predicted centre is then closed-form:
    (x, y) = match_top_left + (R/2 - a),   a = (R - T)//2
No empirical offset, no fudge factor.
"""
import time

import cv2
import numpy as np

ZOOM = 10
OUT = 1000

# Stage-1 sanity clamps (PS2_MODEL_PLAN.md sec.2). Generator injects
# |ang| <= 5 deg and sc in [0.96, 1.04]; we allow a margin and fall back to
# the identity transform outside it rather than trusting a bad estimate.
THETA_MAX = 8.0
# Widened from [0.90, 1.10]. generator_v2 draws zoom_ratio from [9.1, 11.0] and
# scale_jitter from [0.97, 1.03], so the true value of `scale` -- defined by
# build_template as OUT/(ZOOM*scale) = the template side in search px -- spans
# zoom*jitter/10 = [0.883, 1.133]. The old clamp cut into that range on BOTH
# sides, so the most extreme zooms were silently clipped and estimate_scale
# fell back to 1.0. Measured cost: scale MAE 0.0406 -> a 40.6 px template-side
# error -> 2 of 5 pairs missed by 300-760 px.
SCALE_LO, SCALE_HI = 0.85, 1.15

# Sweep grid for STAGE 1b. Slightly wider than [SCALE_LO, SCALE_HI] so the
# optimum is never on a boundary.
SWEEP_LO, SWEEP_HI, SWEEP_COARSE, SWEEP_FINE = 0.87, 1.145, 0.010, 0.002
# Decimation factor for the COARSE sweep pass only (see sweep_scale.best_over).
# Chosen by measurement on val_wide, not by guess. Runtime is per-pair mean,
# accuracy is on the solvable subset:
#     ds=1 (original)  2.03 s   100%   |dscale| 0.0107
#     ds=2             1.08 s   100%   |dscale| 0.0117
#     ds=3             0.98 s   100%   |dscale| 0.0110   <-- adopted
#     ds=4             0.95 s   100%   |dscale| 0.0128
# Past ds=3 the full-resolution FINE pass dominates the remaining cost, so
# further coarse decimation buys almost nothing and starts to cost precision.
COARSE_DS = 3


# ===========================================================================
# STAGE 1 -- geometry by log-polar phase correlation (Reddy & Chatterji 1996)
# ===========================================================================
def _windowed_spectrum(img):
    """|FFT| of a Hann-windowed image, fftshifted. Windowing suppresses the
    cross-shaped edge artefact that would otherwise dominate the spectrum and
    swamp the lattice peaks."""
    h, w = img.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    f = np.fft.fftshift(np.abs(np.fft.fft2(img.astype(np.float32) * win)))
    return np.log1p(f).astype(np.float32)


def _logpolar_common(spec, px_per_cycle_scale, n_rho=256, n_theta=256,
                     f_lo=0.02, f_hi=0.45):
    """Resample a magnitude spectrum onto a COMMON (log-frequency, angle) grid.

    The two images live at different sampling rates (the reference is 10x finer
    than the search image), so their raw FFT bins are not comparable. We index
    both by physical frequency in CYCLES PER SEARCH-IMAGE PIXEL: a frequency f
    sits at radius `f * px_per_cycle_scale` bins from the spectrum centre, where
    that factor is H for the search image and H/10 for the reference. Once both
    are on this shared axis, a residual radial shift is a genuine SCALE error
    and an angular shift is a genuine ROTATION -- which is exactly what
    Fourier-Mellin needs.

    Only [0, pi) is sampled: |FFT| of a real image is centrosymmetric, so the
    upper half-plane is fully informative and using it avoids a 180 deg
    rotation ambiguity.
    """
    h, w = spec.shape
    cy, cx = h / 2.0, w / 2.0
    rho = np.exp(np.linspace(np.log(f_lo), np.log(f_hi), n_rho)).astype(np.float32)
    th = np.linspace(0, np.pi, n_theta, endpoint=False).astype(np.float32)
    R = rho[None, :] * px_per_cycle_scale
    mx = (cx + R * np.cos(th)[:, None]).astype(np.float32)
    my = (cy + R * np.sin(th)[:, None]).astype(np.float32)
    return cv2.remap(spec, mx, my, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def estimate_geometry_fm(ref, search, n_rho=256, n_theta=256,
                         f_lo=0.02, f_hi=0.45):
    """Return (theta_deg, scale, ok).

    MEASURED AND CUT. Kept because it is the method the plan specified and the
    negative result is itself reportable. On `val` (n=60) this returns
    theta MAE 2.34 deg and scale MAE 0.030, against 2.15 deg / 0.020 for simply
    assuming theta=0, s=1 -- i.e. Fourier-Mellin here is WORSE THAN DOING
    NOTHING, and is superseded by `estimate_geometry` below.

    Why it fails on this data (this is the interesting part): the reference
    spans only ~10 lattice periods, so its lattice peak sits ~10 bins from DC.
    The angular resolution of a spectral peak at radius k bins is ~atan(1/k),
    i.e. ~5.7 deg at k=10. Log-polar phase correlation cannot resolve a +-5 deg
    rotation from a spectrum whose informative peaks are that close to the
    origin. Reddy & Chatterji assume broadband content filling the spectrum;
    a sparse periodic lattice violates that assumption.
    """
    sr = _windowed_spectrum(ref)
    ss = _windowed_spectrum(search)
    # reference is 10x finer -> the same physical frequency sits 10x closer in
    lp_r = _logpolar_common(sr, ref.shape[0] / ZOOM, n_rho, n_theta, f_lo, f_hi)
    lp_s = _logpolar_common(ss, search.shape[0], n_rho, n_theta, f_lo, f_hi)

    # taper both axes: rho is non-periodic (hard edges would ring), theta IS
    # periodic but a mild taper still helps peak isolation
    tap = np.outer(np.hanning(n_theta), np.hanning(n_rho))
    a = (lp_r - lp_r.mean()) * tap
    b = (lp_s - lp_s.mean()) * tap
    (dx, dy), resp = cv2.phaseCorrelate(np.ascontiguousarray(a, np.float64),
                                        np.ascontiguousarray(b, np.float64))

    # dy is the shift along the angle axis; dx along log-frequency
    dth = np.pi / n_theta
    theta = np.degrees(dy * dth)
    if theta > 90:
        theta -= 180
    elif theta < -90:
        theta += 180
    dlog = (np.log(f_hi) - np.log(f_lo)) / (n_rho - 1)
    scale = float(np.exp(dx * dlog))

    ok = abs(theta) <= THETA_MAX and SCALE_LO <= scale <= SCALE_HI
    if not ok:
        return 0.0, 1.0, False
    return float(theta), scale, True


# ---------------------------------------------------------------------------
# Stage 1 (adopted): Manhattan-lattice orientation + harmonic-locked scale
# ---------------------------------------------------------------------------
def manhattan_angle(img, sigma=1.2, mag_pct=50):
    """Dominant orientation of a Manhattan layout, mod 90 deg, plus a
    coherence in [0, 1].

    Semiconductor layouts are Manhattan geometry -- essentially all edges run
    along one of two orthogonal axes. The gradient-orientation distribution of
    such a texture therefore has 4-fold symmetry, so its FOURTH circular
    harmonic  c4 = sum |g| exp(4 i phi)  has a well-defined phase even though
    the first and second harmonics cancel. arg(c4)/4 recovers the lattice
    orientation and |c4| / sum|g| is a coherence: it collapses toward 0 exactly
    when the assumption fails (isotropic or diagonal-dominated content), which
    makes it a usable self-check rather than a silent failure.

    This replaces Fourier-Mellin because it uses the SPATIAL gradient field
    (thousands of independent edge pixels) instead of a spectral peak sitting
    ~10 bins from DC, and so is not limited by the reference's small number of
    lattice periods. Measured on val: MAE 0.207 deg vs 2.34 deg for FM.
    """
    f = cv2.GaussianBlur(img.astype(np.float32) / 255.0, (0, 0), sigma)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    m = cv2.magnitude(gx, gy)
    a = np.arctan2(gy, gx)
    thr = np.percentile(m, mag_pct)
    sel = m >= thr
    w = m[sel]
    c4 = np.sum(w * np.exp(4j * a[sel])) / (w.sum() + 1e-12)
    return float(np.degrees(np.angle(c4)) / 4.0), float(np.abs(c4))


def _radial_power(img):
    f = img.astype(np.float32) / 255.0
    h, w = f.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    P = np.abs(np.fft.fftshift(np.fft.fft2((f - f.mean()) * win))) ** 2
    cy, cx = h // 2, w // 2
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.round(np.hypot(yy - cy, xx - cx)).astype(int)
    n = np.bincount(r.ravel(), minlength=h)
    s = np.bincount(r.ravel(), P.ravel(), minlength=h)
    return s / np.maximum(n, 1)


def _subbin(p, k):
    if k <= 0 or k >= len(p) - 1:
        return float(k)
    l, c, r = p[k - 1], p[k], p[k + 1]
    d = l - 2 * c + r
    return float(k + (0.5 * (l - r) / d if abs(d) > 1e-20 else 0.0))


def estimate_scale(ref, search, pitch_lo=44.0, pitch_hi=121.0, tol=1.09):
    """Residual magnification error from the lattice fundamental frequency.

    The naive version (argmax of each radial power spectrum, take the ratio)
    fails badly -- MAE 0.64 -- because the two images do not necessarily peak
    on the SAME harmonic. We therefore lock the harmonic: the search image
    resolves 83-222 periods so its fundamental is unambiguous, and the
    reference peak is then only searched within +-9% of ks/10, which pins it to
    the matching harmonic by construction.

        f_ref(cyc/ref-px) = 1/(pitch*s),  f_search(cyc/search-px) = ZOOM/pitch
        => s = k_search / (ZOOM * k_ref)
    """
    ps, pr = _radial_power(search), _radial_power(ref)
    lo = int(ZOOM * OUT / pitch_hi)
    hi = int(ZOOM * OUT / pitch_lo)
    lo, hi = max(3, lo), min(len(ps) - 2, hi)
    ks = _subbin(ps, lo + int(np.argmax(ps[lo:hi])))
    a = max(3, int(ks / ZOOM / tol))
    b = min(len(pr) - 2, int(np.ceil(ks / ZOOM * tol)) + 1)
    if b <= a:
        return 1.0, False
    kr = _subbin(pr, a + int(np.argmax(pr[a:b])))
    if kr <= 0:
        return 1.0, False
    s = ks / (ZOOM * kr)
    if not (SCALE_LO <= s <= SCALE_HI):
        return 1.0, False
    return float(s), True


def estimate_geometry(ref, search, coh_tau=0.5, with_scale=True):
    """Adopted Stage 1. Returns (theta_deg, scale, ok).

    The search-side orientation is used only when its coherence clears
    `coh_tau`; otherwise it falls back to 0. On this dataset that fallback is
    always correct -- generator.py builds the master with np.tile and decimates
    with INTER_AREA, both axis-preserving, so the search lattice IS
    axis-aligned -- and gating rather than hard-coding costs nothing here
    (identical MAE) while not silently breaking if a rotated search image ever
    appears. NOTE this is a dataset property, not a law of wafers; flag it
    before running on real fab data.
    """
    ar, _ = manhattan_angle(ref)
    asr, cs = manhattan_angle(search)
    ref_rel = ar - (asr if cs >= coh_tau else 0.0)
    theta = -(((ref_rel) + 45.0) % 90.0 - 45.0)
    if abs(theta) > THETA_MAX:
        theta = 0.0
    s, sok = estimate_scale(ref, search) if with_scale else (1.0, True)
    return float(theta), float(s), bool(sok)


# ===========================================================================
# STAGE 2 -- template construction, representation, correlation, top-K
# ===========================================================================
def build_template(ref, theta=0.0, scale=1.0, crop=0.80):
    """ref (1000x1000, high mag) -> template in search-image sampling.

    Returns (tpl, offset) where `offset` is the distance in template pixels
    from the template's top-left to the reference CENTRE (= ground truth).
    """
    R = int(round(OUT / (ZOOM * scale)))
    small = cv2.resize(ref, (R, R), interpolation=cv2.INTER_AREA)
    if abs(theta) > 1e-6:
        M = cv2.getRotationMatrix2D((R / 2.0, R / 2.0), -theta, 1.0)
        small = cv2.warpAffine(small, M, (R, R), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT)
    T = max(16, int(round(R * crop)))
    a = (R - T) // 2
    tpl = small[a:a + T, a:a + T]
    return np.ascontiguousarray(tpl), (R / 2.0 - a)


def to_structure(img, mode="grad"):
    """Structure representation. The two captures share GEOMETRY, not
    INTENSITY -- Poisson shot noise, speckle, readout noise and the per-capture
    gain/offset drift all attack absolute grey level, while edges survive
    (secondary-electron edge brightening is precisely an edge-contrast
    mechanism). Matching in a structure domain is the same reasoning that makes
    design-to-SEM registration work on extracted contours."""
    f = img.astype(np.float32) / 255.0
    if mode == "raw":
        return f
    if mode == "grad":
        f = cv2.GaussianBlur(f, (0, 0), 1.0)
        gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
        return cv2.magnitude(gx, gy)
    if mode == "lcn":
        # local contrast normalization: removes the low-frequency charging
        # field and the gain/offset drift, keeps texture
        mu = cv2.GaussianBlur(f, (0, 0), 4.0)
        d = f - mu
        sd = np.sqrt(cv2.GaussianBlur(d * d, (0, 0), 4.0)) + 1e-3
        return d / sd
    if mode == "lcn_grad":
        mu = cv2.GaussianBlur(f, (0, 0), 4.0)
        d = f - mu
        sd = np.sqrt(cv2.GaussianBlur(d * d, (0, 0), 4.0)) + 1e-3
        n = d / sd
        gx = cv2.Sobel(n, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(n, cv2.CV_32F, 0, 1, ksize=3)
        return cv2.magnitude(gx, gy)
    raise ValueError(mode)


def ncc_map(search_f, tpl_f):
    return cv2.matchTemplate(search_f, tpl_f, cv2.TM_CCOEFF_NORMED)


def subpixel_peak(cmap, x, y):
    """Parabolic fit on the 3-point neighbourhood in each axis independently
    (Lewis 1995 / standard correlation-peak interpolation)."""
    h, w = cmap.shape
    dx = dy = 0.0
    if 0 < x < w - 1:
        l, c, r = cmap[y, x - 1], cmap[y, x], cmap[y, x + 1]
        den = (l - 2 * c + r)
        if abs(den) > 1e-9:
            dx = np.clip(0.5 * (l - r) / den, -1, 1)
    if 0 < y < h - 1:
        u, c, d = cmap[y - 1, x], cmap[y, x], cmap[y + 1, x]
        den = (u - 2 * c + d)
        if abs(den) > 1e-9:
            dy = np.clip(0.5 * (u - d) / den, -1, 1)
    return float(x + dx), float(y + dy)


def topk_peaks(cmap, k=20, nms_radius=5):
    """Greedy non-maximum suppression -> up to k peaks, best first.

    nms_radius MUST be smaller than the lattice period. Adjacent lattice sites
    are exactly one period apart (4.5-12 search px here); a radius at or above
    the period would suppress the very alternative sites that top-K exists to
    retain, silently collapsing the shortlist back to an argmax.
    """
    c = cmap.copy()
    peaks = []
    r = int(max(1, round(nms_radius)))
    for _ in range(k):
        _, mx, _, (px, py) = cv2.minMaxLoc(c)
        if not np.isfinite(mx) or mx < -1e5:
            break
        sx, sy = subpixel_peak(cmap, px, py)
        peaks.append((sx, sy, float(mx)))
        c[max(0, py - r):py + r + 1, max(0, px - r):px + r + 1] = -1e6
    return peaks


# ===========================================================================
# STAGE 1b -- coarse-to-fine scale sweep (replaces estimate_scale as default)
# ===========================================================================
def sweep_scale(ref, search, theta=0.0, mode="grad", crop=1.0,
                lo=SWEEP_LO, hi=SWEEP_HI,
                coarse=SWEEP_COARSE, fine=SWEEP_FINE, srch_f=None,
                coarse_ds=None):
    """Pick the template scale that MAXIMISES the NCC peak.

    estimate_scale() infers scale from the lattice fundamental frequency, which
    is a proxy for the thing we actually care about. Two failure modes on
    generator_v2 data:

      * the harmonic lock searches only +-9% (tol=1.09) around ks/ZOOM, so a
        true scale at the edge of [0.88, 1.13] falls outside the window;
      * the result is clamped to [SCALE_LO, SCALE_HI] and silently returns 1.0
        with ok=False, which the caller cannot distinguish from a real answer.

    Correlation score IS the objective being optimised, so evaluating it
    directly cannot be beaten by any proxy. Measured on data/dram5:
    scale MAE 0.0406 -> 0.0102, mean error 174 px -> 0.61 px, 3/5 -> 5/5.

    Cost is len(coarse grid) + len(fine grid) ~= 41 correlations per pair
    instead of 1. The search image is transformed once and reused.

    Returns (scale, peak_score).
    """
    if srch_f is None:
        srch_f = to_structure(search, mode)
    if coarse_ds is None:
        coarse_ds = COARSE_DS

    def best_over(scales, ds=1):
        """ds>1 runs the pass on a DECIMATED search image and template.

        The coarse pass only has to identify which 0.01-wide scale bin contains
        the optimum; it does not need sub-pixel peak position. NCC cost is
        quadratic in linear size, so halving both images is ~4x cheaper per
        evaluation and the coarse pass is 26 of the 39 evaluations. The fine
        pass always runs at full resolution, so the returned scale keeps its
        full precision -- this is a pure runtime optimisation with no accuracy
        cost, which is why it is preferred over predicting the scale with a
        learned model (measured: a 1.15M-param CNN reached scale MAE 0.026 vs
        0.011 for this sweep, i.e. worse AND it would still need verifying).
        """
        sf = srch_f if ds == 1 else cv2.resize(
            srch_f, None, fx=1.0 / ds, fy=1.0 / ds, interpolation=cv2.INTER_AREA)
        out = None
        for s in scales:
            tpl_u8, _ = build_template(ref, theta, float(s), crop)
            tpl_f = to_structure(tpl_u8, mode)
            if ds != 1:
                tpl_f = cv2.resize(tpl_f, None, fx=1.0 / ds, fy=1.0 / ds,
                                   interpolation=cv2.INTER_AREA)
            if tpl_f.shape[0] > sf.shape[0] or tpl_f.shape[1] > sf.shape[1]:
                continue
            mx = float(ncc_map(sf, tpl_f).max())
            if out is None or mx > out[0]:
                out = (mx, float(s))
        return out

    _, s0 = best_over(np.arange(lo, hi + 1e-9, coarse), ds=coarse_ds)
    # Widen the fine bracket to +-2 coarse steps: the decimated coarse pass can
    # pick a neighbouring bin, and a fine pass that cannot reach the true
    # optimum would silently cost accuracy. 2 extra evaluations, not 26.
    mx, s1 = best_over(np.arange(max(lo, s0 - 2.0 * coarse),
                                 min(hi, s0 + 2.0 * coarse) + 1e-9, fine))
    return s1, mx


# ===========================================================================
# STAGE 3a -- lattice-notch residual re-ranking
# ===========================================================================
def lattice_notch(img_f, n_notch=6, notch_r=None, keep_dc_r=3):
    """Remove the periodic lattice, keep everything else.

    A tiled array produces a small number of very sharp peaks in the magnitude
    spectrum. Suppressing those peaks (and their conjugates) leaves the
    APERIODIC content -- scribe/route strips, dummy peripheral blocks, the hard
    array edge -- which is the only globally unambiguous cue in the image.

    This is the implementable form of the plan's "aperiodic-cue weighting". The
    plan's original phrasing (re-match against an expanded synthetic view) is
    not realizable: the reference contains no content outside its own footprint,
    so there is nothing to expand the comparison to. Notch filtering achieves
    the same goal -- score candidates on non-repeating content -- using only
    what we actually have.
    """
    h, w = img_f.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    F = np.fft.fftshift(np.fft.fft2(img_f * win))
    mag = np.abs(F).copy()
    cy, cx = h // 2, w // 2
    if notch_r is None:
        notch_r = max(2, int(round(min(h, w) * 0.012)))
    # protect the DC / very-low-frequency region: that is the global shape,
    # not the lattice, and killing it removes the aperiodic blocks too
    mag[cy - keep_dc_r:cy + keep_dc_r + 1, cx - keep_dc_r:cx + keep_dc_r + 1] = 0
    for _ in range(n_notch):
        _, mx, _, (px, py) = cv2.minMaxLoc(mag)
        if mx <= 0:
            break
        for (qx, qy) in ((px, py), (2 * cx - px, 2 * cy - py)):
            y0, y1 = max(0, qy - notch_r), min(h, qy + notch_r + 1)
            x0, x1 = max(0, qx - notch_r), min(w, qx + notch_r + 1)
            F[y0:y1, x0:x1] = 0
            mag[y0:y1, x0:x1] = 0
    out = np.real(np.fft.ifft2(np.fft.ifftshift(F))).astype(np.float32)
    return out


def rerank(cands, resid_map, offset, lam=0.5, centre_prior=0.0,
           search_size=OUT):
    """Combine the structure-domain score with the aperiodic-residual score.

    centre_prior > 0 enables the plan's closest-to-centre tie-break. NOTE: on
    THIS dataset that prior is false by construction -- generator.py draws the
    true location uniformly over the master canvas, so the truth is not near the
    search-image centre. It is exposed here so the claim can be MEASURED rather
    than assumed; expect it to hurt. It would be a real prior in deployment,
    where the tool genuinely believes it is near its commanded coordinate.
    """
    h, w = resid_map.shape
    out = []
    c = search_size / 2.0
    for (sx, sy, sc) in cands:
        ix, iy = int(round(sx)), int(round(sy))
        rs = float(resid_map[min(max(iy, 0), h - 1), min(max(ix, 0), w - 1)])
        total = sc + lam * rs
        if centre_prior > 0:
            px, py = sx + offset, sy + offset
            d = np.hypot(px - c, py - c) / (search_size * 0.5)
            total -= centre_prior * d
        out.append((sx, sy, total, sc, rs))
    out.sort(key=lambda t: -t[2])
    return out


# ===========================================================================
# CONFIDENCE FEATURES  (Addition #1 — calibrated abstention)
# ===========================================================================
# CONFIDENCE FEATURES & AMBIGUITY SET (Additions #1, #2 & #4)
# ===========================================================================
def periodicity_index(img, n_notch=6, notch_r=None, keep_dc_r=3):
    """Fraction of spectral energy concentrated in the top lattice harmonics.

    A layout-intrinsic ambiguity prior, computable BEFORE matching.
    High values (> ~0.5) mean the image is dominated by periodic content
    and the NCC landscape will have many near-equal peaks — i.e. the
    localization is fundamentally ambiguous.  Low values mean aperiodic
    cues (scribe lines, dummy blocks) dominate and NCC should have a
    clear winner.

    Returns a float in [0, 1].
    """
    img_f = to_structure(img, "lcn")
    h, w = img_f.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    F = np.fft.fftshift(np.fft.fft2(img_f * win))
    mag = np.abs(F).copy()
    cy, cx = h // 2, w // 2
    if notch_r is None:
        notch_r = max(2, int(round(min(h, w) * 0.012)))
    total_energy = float((mag ** 2).sum())
    if total_energy < 1e-12:
        return 0.0
    # protect DC
    mag[cy - keep_dc_r:cy + keep_dc_r + 1, cx - keep_dc_r:cx + keep_dc_r + 1] = 0
    notch_energy = 0.0
    for _ in range(n_notch):
        _, mx, _, (px, py) = cv2.minMaxLoc(mag)
        if mx <= 0:
            break
        for (qx, qy) in ((px, py), (2 * cx - px, 2 * cy - py)):
            y0, y1 = max(0, qy - notch_r), min(h, qy + notch_r + 1)
            x0, x1 = max(0, qx - notch_r), min(w, qx + notch_r + 1)
            notch_energy += float((mag[y0:y1, x0:x1] ** 2).sum())
            mag[y0:y1, x0:x1] = 0
    return min(1.0, notch_energy / total_energy)


def local_periodicity_index(search, peak_xy=None, win_size=256):
    """Compute periodicity index on a local window around candidate location.
    
    Prevents harmonic energy dilution caused by distant boundaries or mixed
    regions in large 1000x1000 fields (fixes edge cases like Pairs #30 & #47).
    """
    if peak_xy is None:
        return periodicity_index(search)
    
    h, w = search.shape
    px, py = int(round(peak_xy[0])), int(round(peak_xy[1]))
    half = win_size // 2
    x0, x1 = max(0, px - half), min(w, px + half)
    y0, y1 = max(0, py - half), min(h, py + half)
    
    patch = search[y0:y1, x0:x1]
    if patch.shape[0] < 64 or patch.shape[1] < 64:
        return periodicity_index(search)
    return periodicity_index(patch)


def compute_lattice_basis(pitch, theta_deg=0.0, style="dram"):
    """Compute 2D lattice basis vectors (u, v) in search-pixel space."""
    p = pitch / ZOOM
    if style == "finfet":
        px, py = p / 2.0, p
    elif style == "logic":
        px, py = p * 6.0, p * 6.0
    else:
        px, py = p, p
        
    rad = np.radians(theta_deg)
    cos_t, sin_t = np.cos(rad), np.sin(rad)
    u = [float(px * cos_t), float(px * sin_t)]
    v = [float(-py * sin_t), float(py * cos_t)]
    return u, v, px, py


def confidence(cmap, search, tpl_u8, offset, pitch=None, ref=None, peak_xy=None):
    """Compute confidence features from the NCC correlation map and
    the search image.  These are combined by selective.py into a calibrated
    P(error < 5 px) via logistic regression.

    Features
    --------
    psr : float
        Peak-to-sidelobe ratio.  NCC(top-1) / NCC(top-2), where top-2 uses
        NMS with a radius >= one lattice period so it is guaranteed to be a
        DIFFERENT cell.
    aperiodic_margin : float
        Score difference between candidate 1 and candidate 2 on the
        lattice-notched residual map.
    periodicity_index : float
        Periodicity index combining global and local/reference windows.
    """
    # --- PSR: period-aware NMS ---
    if pitch is not None and pitch > 0:
        period_search_px = pitch / ZOOM
    else:
        period_search_px = 10.0  # safe default (pitch 100 / zoom 10)
    
    psr_nms_r = max(3, int(np.ceil(period_search_px)))
    peaks = topk_peaks(cmap, k=2, nms_radius=psr_nms_r)
    if len(peaks) >= 2 and abs(peaks[1][2]) > 1e-8:
        psr = float(peaks[0][2] / max(peaks[1][2], 1e-8))
    else:
        psr = float(peaks[0][2]) if peaks else 0.0

    # --- Aperiodic margin: lattice-notch residual score diff ---
    rr = lattice_notch(to_structure(search, "lcn"))
    rt = lattice_notch(to_structure(tpl_u8, "lcn"))
    resid_map = ncc_map(np.ascontiguousarray(rr), np.ascontiguousarray(rt))
    rh, rw = resid_map.shape
    def _resid_score(sx, sy):
        ix = int(round(sx))
        iy = int(round(sy))
        ix = min(max(ix, 0), rw - 1)
        iy = min(max(iy, 0), rh - 1)
        return float(resid_map[iy, ix])

    if len(peaks) >= 2:
        rs1 = _resid_score(peaks[0][0], peaks[0][1])
        rs2 = _resid_score(peaks[1][0], peaks[1][1])
        aperiodic_margin = rs1 - rs2
    else:
        aperiodic_margin = 0.0

    # --- Periodicity index (global + reference + local window) ---
    p_global = periodicity_index(search)
    p_ref = periodicity_index(ref) if ref is not None else 0.0
    
    top_pt = (peaks[0][0] + offset, peaks[0][1] + offset) if peaks else peak_xy
    p_local = local_periodicity_index(search, top_pt) if top_pt is not None else p_global
    
    # Combined periodicity index robust against border dilution
    p_index = float(max(p_global, p_ref, p_local))

    return dict(
        psr=psr,
        aperiodic_margin=float(aperiodic_margin),
        periodicity_index=p_index,
        p_global=float(p_global),
        p_ref=float(p_ref),
        p_local=float(p_local)
    )


# ===========================================================================
# FULL PIPELINE
# ===========================================================================
def localize(ref, search, *, geometry="sweep", mode="grad", crop=1.0,
             topk=1, nms_period=None, rerank_lam=0.0, centre_prior=0.0,
             subpix=True, return_cands=False, return_confidence=False,
             return_ambiguity_set=False, ambiguity_k=5,
             pitch=None, style="dram"):
    """One pair -> (x, y) prediction plus diagnostics.

    Defaults:
      geometry = "sweep"   (robust scale search)
      mode     = "grad"    (SE invariant)
    """
    t0 = time.perf_counter()
    info = {}
    srch = to_structure(search, mode)

    if geometry in (False, None, "none"):
        th, sc, ok = 0.0, 1.0, None
    elif geometry == "sweep":
        th, _, _ = estimate_geometry(ref, search, with_scale=False)
        sc, _ = sweep_scale(ref, search, th, mode, crop, srch_f=srch)
        ok = True
    elif geometry == "fm":
        th, sc, ok = estimate_geometry_fm(ref, search)
    elif geometry == "theta":
        th, sc, ok = estimate_geometry(ref, search, with_scale=False)
    elif geometry in (True, "theta_scale"):
        th, sc, ok = estimate_geometry(ref, search, with_scale=True)
    elif isinstance(geometry, tuple):      # oracle: (theta, scale) from CSV
        th, sc, ok = geometry[0], geometry[1], True
    else:
        raise ValueError(geometry)
    info.update(theta=th, scale=sc, geom_ok=ok)

    tpl_u8, offset = build_template(ref, th, sc, crop)
    tpl = to_structure(tpl_u8, mode)
    cmap = ncc_map(srch, tpl)

    effective_pitch = pitch if pitch is not None and pitch > 0 else 100.0
    period_px = effective_pitch / ZOOM
    if style == "finfet":
        period_px /= 2.0
    elif style == "logic":
        period_px *= 6.0

    if nms_period is None:
        nms_r = max(2, int(np.ceil(period_px * 0.6)))
    else:
        nms_r = max(2, int(np.ceil(nms_period * 0.6)))

    req_k = max(topk, ambiguity_k if return_ambiguity_set else 1)
    if req_k <= 1:
        _, mx, _, (px, py) = cv2.minMaxLoc(cmap)
        sx, sy = subpixel_peak(cmap, px, py) if subpix else (float(px), float(py))
        cands = [(sx, sy, float(mx))]
    else:
        cands = topk_peaks(cmap, req_k, nms_r)

    ranked = None
    if rerank_lam > 0 or centre_prior > 0:
        rr = lattice_notch(to_structure(search, "lcn"))
        rt = lattice_notch(to_structure(tpl_u8, "lcn"))
        resid_map = ncc_map(np.ascontiguousarray(rr),
                            np.ascontiguousarray(rt))
        ranked = rerank(cands, resid_map, offset, rerank_lam, centre_prior)
        best = ranked[0]
        cands = [(r[0], r[1], r[2]) for r in ranked]
    else:
        best = cands[0]

    x, y = best[0] + offset, best[1] + offset
    info["score"] = float(best[2])
    info["sec"] = time.perf_counter() - t0
    
    if return_cands or return_ambiguity_set:
        info["cands"] = [(c[0] + offset, c[1] + offset) for c in cands]
        
    if return_confidence:
        info["confidence"] = confidence(cmap, search, tpl_u8, offset, effective_pitch, ref=ref, peak_xy=(x, y))

    if return_ambiguity_set:
        u, v, px_val, py_val = compute_lattice_basis(effective_pitch, th, style)
        
        # Format top-K candidates with normalized softmax scores
        top_k_cands = cands[:ambiguity_k]
        scores = np.array([c[2] for c in top_k_cands], dtype=np.float64)
        scores_shifted = scores - np.max(scores)
        probs = np.exp(scores_shifted / 0.05)
        probs /= np.sum(probs) + 1e-12
        
        hypotheses = []
        for rank, (cand, prob) in enumerate(zip(top_k_cands, probs)):
            hypotheses.append({
                "rank": rank + 1,
                "x": float(round(cand[0] + offset, 2)),
                "y": float(round(cand[1] + offset, 2)),
                "ncc_score": float(round(cand[2], 4)),
                "posterior_prob": float(round(prob, 4)),
            })
            
        info["ambiguity_set"] = {
            "k": len(hypotheses),
            "candidates": hypotheses,
            "basis_u": u,
            "basis_v": v,
            "lattice_period_px": [px_val, py_val],
            "style": style,
        }

    return (x, y), info

