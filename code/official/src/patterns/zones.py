"""Large-scale mat/strip zone composition. Vendored verbatim from the organizers' HF Space."""
from __future__ import annotations
import numpy as np
from src.patterns.dram import generate_dram_canvas
from src.patterns.finfet import generate_finfet_canvas
from src.presets import presets_for_kind

_GENERATORS = {"dram": generate_dram_canvas, "finfet": generate_finfet_canvas}
STRIP_BASE_VAL, STRIP_LINE_VAL = 95, 128
STRIP_LINE_PITCH_NM, STRIP_LINE_WIDTH_NM = 220, 9


def _strip_routing_texture(size_px, rng):
    canvas = np.full((size_px, size_px), STRIP_BASE_VAL, dtype=np.uint8)
    half = STRIP_LINE_WIDTH_NM / 2.0
    for axis_positions, is_row in (
        (np.arange(rng.uniform(0, STRIP_LINE_PITCH_NM), size_px, STRIP_LINE_PITCH_NM), True),
        (np.arange(rng.uniform(0, STRIP_LINE_PITCH_NM), size_px, STRIP_LINE_PITCH_NM), False)):
        for center in axis_positions:
            lo, hi = max(int(round(center - half)), 0), min(int(round(center + half)), size_px)
            if is_row: canvas[lo:hi, :] = STRIP_LINE_VAL
            else: canvas[:, lo:hi] = STRIP_LINE_VAL
    return canvas


def _zone_grid(size_px, mat_size_nm, strip_width_nm):
    spans, pos, is_mat = [], 0.0, True
    while pos < size_px:
        end = min(pos + (mat_size_nm if is_mat else strip_width_nm), size_px)
        spans.append((is_mat, int(round(pos)), int(round(end))))
        pos, is_mat = end, not is_mat
    return spans


def generate_zone_canvas(size_px, kind, collapse_threshold_nm, rng, mat_size_nm=2600.0,
                         strip_width_nm=320.0, linewidth_bias_nm=0.0, corner_rounding_px=0.0):
    generator = _GENERATORS[kind]
    presets = presets_for_kind(kind)
    canvas = _strip_routing_texture(size_px, rng)
    row_spans = _zone_grid(size_px, mat_size_nm, strip_width_nm)
    col_spans = _zone_grid(size_px, mat_size_nm, strip_width_nm)
    mat_rects, strip_rects = [], []
    for row_is_mat, y0, y1 in row_spans:
        for col_is_mat, x0, x1 in col_spans:
            if row_is_mat and col_is_mat and y1 > y0 and x1 > x0:
                mat_h, mat_w = y1 - y0, x1 - x0
                preset = presets[int(rng.integers(0, len(presets)))]
                child_rng = np.random.default_rng(rng.integers(0, 2**31 - 1))
                mat_canvas = generator(max(mat_h, mat_w), preset, collapse_threshold_nm, child_rng,
                                       linewidth_bias_nm=linewidth_bias_nm, corner_rounding_px=corner_rounding_px)
                canvas[y0:y1, x0:x1] = mat_canvas[:mat_h, :mat_w]
                mat_rects.append((x0, y0, mat_w, mat_h))
            else:
                strip_rects.append((x0, y0, x1 - x0, y1 - y0))
    return {"canvas": canvas, "mat_rects": mat_rects, "strip_rects": strip_rects}
