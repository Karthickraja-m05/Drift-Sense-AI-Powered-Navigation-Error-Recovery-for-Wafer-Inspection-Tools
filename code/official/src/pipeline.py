"""Sample orchestration. Vendored verbatim from the organizers' HF Space.
NOTE for PS2: there is NO rotation and NO scale jitter anywhere here --
SCALE_FACTOR is exactly 10. Our Stage 1 geometry estimator is therefore
robustness headroom on this spec, not a required stage."""
from __future__ import annotations
from dataclasses import dataclass, asdict, replace
import numpy as np
from src import sem_imaging
from src.presets import get_preset
from src.patterns.dram import generate_dram_canvas
from src.patterns.finfet import generate_finfet_canvas
from src.patterns.zones import generate_zone_canvas

REFERENCE_SIZE_PX = 1000
PIXEL_SIZE_REF_NM = 1
PIXEL_SIZE_SEARCH_NM = 10
SCALE_FACTOR = PIXEL_SIZE_SEARCH_NM // PIXEL_SIZE_REF_NM
FINE_CANVAS_SIZE_PX = REFERENCE_SIZE_PX * SCALE_FACTOR


@dataclass
class GenerationParams:
    beam_spot_size_nm: float = 5.0
    collapse_threshold_nm: float = 10.0
    dose_reference: float = 2000.0
    dose_search: float = 200.0
    shear_amplitude_px: float = 1.5
    drift_jitter_px: float = 0.5
    detector_noise_sigma_ref: float = 2.0
    detector_noise_sigma_search: float = 5.0
    astigmatism_ratio: float = 1.0
    vignette_strength: float = 0.0
    gamma: float = 1.0
    barrel_distortion_k: float = 0.0
    charging_streak_prob: float = 0.0
    charging_streak_intensity: float = 0.0
    speckle_sigma: float = 0.0
    salt_pepper_prob: float = 0.0
    mat_size_nm: float = 2600.0
    strip_width_nm: float = 320.0
    boundary_bias: float = 0.35
    linewidth_bias_nm: float = 0.0
    corner_rounding_px: float = 0.0
    def as_dict(self): return asdict(self)


_GENERATORS = {"dram": generate_dram_canvas, "finfet": generate_finfet_canvas}


def generate_fine_canvas_zoned(architecture, rng, params):
    preset = get_preset(architecture)
    return generate_zone_canvas(FINE_CANVAS_SIZE_PX, preset["kind"], params.collapse_threshold_nm, rng,
                                mat_size_nm=params.mat_size_nm, strip_width_nm=params.strip_width_nm,
                                linewidth_bias_nm=params.linewidth_bias_nm,
                                corner_rounding_px=params.corner_rounding_px)


def _pick_crop_origin(zone_result, params, rng):
    max_offset = FINE_CANVAS_SIZE_PX - REFERENCE_SIZE_PX
    strip_rects = zone_result.get("strip_rects") or []
    if strip_rects and rng.random() < params.boundary_bias:
        sx, sy, sw, sh = strip_rects[int(rng.integers(0, len(strip_rects)))]
        x0 = int(np.clip(sx + sw / 2.0 - REFERENCE_SIZE_PX / 2.0 + rng.uniform(-250, 250), 0, max_offset))
        y0 = int(np.clip(sy + sh / 2.0 - REFERENCE_SIZE_PX / 2.0 + rng.uniform(-250, 250), 0, max_offset))
        return x0, y0
    return int(rng.integers(0, max_offset + 1)), int(rng.integers(0, max_offset + 1))


def generate_sample(architecture, rng, params, preset_overrides=None):
    zone_result = generate_fine_canvas_zoned(architecture, rng, params)
    fine_canvas = zone_result["canvas"]
    x0, y0 = _pick_crop_origin(zone_result, params, rng)
    crop = fine_canvas[y0:y0 + REFERENCE_SIZE_PX, x0:x0 + REFERENCE_SIZE_PX]
    reference_img = sem_imaging.image_reference(
        crop, PIXEL_SIZE_REF_NM, params.beam_spot_size_nm, params.dose_reference, rng,
        detector_noise_sigma=params.detector_noise_sigma_ref,
        drift_jitter_px=params.drift_jitter_px * 0.2, astigmatism_ratio=params.astigmatism_ratio,
        vignette_strength=params.vignette_strength * 0.5, gamma=params.gamma,
        barrel_distortion_k=params.barrel_distortion_k * 0.3,
        charging_streak_prob=params.charging_streak_prob,
        charging_streak_intensity=params.charging_streak_intensity,
        speckle_sigma=params.speckle_sigma, salt_pepper_prob=params.salt_pepper_prob)
    search_img = sem_imaging.image_search(
        fine_canvas, PIXEL_SIZE_REF_NM, PIXEL_SIZE_SEARCH_NM, params.beam_spot_size_nm,
        params.dose_search, rng, shear_amplitude_px=params.shear_amplitude_px,
        drift_jitter_px=params.drift_jitter_px, detector_noise_sigma=params.detector_noise_sigma_search,
        astigmatism_ratio=params.astigmatism_ratio, vignette_strength=params.vignette_strength,
        gamma=params.gamma, barrel_distortion_k=params.barrel_distortion_k,
        charging_streak_prob=params.charging_streak_prob,
        charging_streak_intensity=params.charging_streak_intensity,
        speckle_sigma=params.speckle_sigma, salt_pepper_prob=params.salt_pepper_prob)
    box_w = box_h = REFERENCE_SIZE_PX // SCALE_FACTOR
    gt_x0, gt_y0 = x0 / SCALE_FACTOR, y0 / SCALE_FACTOR
    return {"reference_img": reference_img, "search_img": search_img,
            "gt_x": gt_x0 + box_w / 2.0, "gt_y": gt_y0 + box_h / 2.0,
            "gt_box": (gt_x0, gt_y0, box_w, box_h), "architecture": architecture,
            "params": params.as_dict(), "mat_rects": zone_result.get("mat_rects", []),
            "strip_rects": zone_result.get("strip_rects", [])}
