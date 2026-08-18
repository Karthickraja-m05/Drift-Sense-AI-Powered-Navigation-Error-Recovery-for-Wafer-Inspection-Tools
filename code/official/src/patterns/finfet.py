"""FinFET fin/gate array. Vendored verbatim from the organizers' HF Space."""
import cv2
import numpy as np
from src.structural_defects import maybe_collapse_gap

BACKGROUND, FIN_VAL, GATE_VAL, CONTACT_VAL = 40, 150, 170, 225
POSITION_JITTER_NM = 1.0
WIDTH_JITTER_FRACTION = 0.10


def _line_positions(size_px, pitch_nm, rng):
    positions, pos = [], rng.uniform(0, pitch_nm)
    while pos < size_px:
        positions.append(pos); pos += pitch_nm + rng.normal(0, POSITION_JITTER_NM)
    return np.array(positions)


def _line_mask(size_px, positions, width_nm, collapse_threshold_nm, rng,
               width_jitter_fraction=WIDTH_JITTER_FRACTION, linewidth_bias_nm=0.0):
    mask = np.zeros(size_px, dtype=bool)
    bw = max(width_nm + linewidth_bias_nm, 1.0)
    widths = np.clip(bw * (1.0 + rng.normal(0, width_jitter_fraction, size=len(positions))), bw * 0.5, bw * 1.5)
    for i, center in enumerate(positions):
        hw = widths[i] / 2.0
        mask[max(int(round(center - hw)), 0):min(int(round(center + hw)), size_px)] = True
        if i + 1 < len(positions):
            nc, nhw = positions[i + 1], widths[i + 1] / 2.0
            if maybe_collapse_gap((nc - nhw) - (center + hw), collapse_threshold_nm, rng):
                mask[max(int(round(center + hw)), 0):min(int(round(nc - nhw)), size_px)] = True
    return mask


def generate_finfet_canvas(size_px, preset, collapse_threshold_nm, rng,
                           linewidth_bias_nm=0.0, corner_rounding_px=0.0, return_layers=False):
    canvas = np.full((size_px, size_px), BACKGROUND, dtype=np.uint8)
    fp = _line_positions(size_px, preset["fin_pitch_nm"], rng)
    gp = _line_positions(size_px, preset["gate_pitch_nm"], rng)
    col_mask = _line_mask(size_px, fp, preset["fin_width_nm"], collapse_threshold_nm, rng, linewidth_bias_nm=linewidth_bias_nm)
    row_mask = _line_mask(size_px, gp, preset["gate_length_nm"], collapse_threshold_nm, rng, linewidth_bias_nm=linewidth_bias_nm)
    canvas[:, col_mask] = np.maximum(canvas[:, col_mask], FIN_VAL)
    canvas[row_mask, :] = np.maximum(canvas[row_mask, :], GATE_VAL)
    half = max(1, int(round(max(preset["contact_size_nm"] + linewidth_bias_nm, 1.0) / 2.0)))
    for i, fin_x in enumerate(fp):
        for j in range(len(gp) - 1):
            if (i + j) % 2 == 0:
                x, y = int(round(fin_x)), int(round((gp[j] + gp[j + 1]) / 2.0))
                cv2.rectangle(canvas, (max(x - half, 0), max(y - half, 0)),
                              (min(x + half, size_px - 1), min(y + half, size_px - 1)), CONTACT_VAL, -1)
    if corner_rounding_px >= 0.5:
        k = max(1, int(round(corner_rounding_px)))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        canvas = cv2.morphologyEx(cv2.morphologyEx(canvas, cv2.MORPH_OPEN, ker), cv2.MORPH_CLOSE, ker)
    return canvas
