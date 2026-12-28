"""End-to-end single-image grid removal orchestrator with two-pass ink/grid calibration and debug visuals."""

from __future__ import annotations

from dataclasses import dataclass
import gc
from pathlib import Path
import time

import cv2
import numpy as np

from .config import ProcessingConfig
from .grid_reconstruct import GridModelResult, apply_grid_removal, build_grid_model
from .grid_tracker import GridTrackResult, track_curved_grid
from .ink_paper import (
    InkProtectionResult,
    compute_ink_protection,
    detect_sheet_roi,
    estimate_grid_lab_signature,
    estimate_paper_field,
)


@dataclass
class ProcessResult:
    """Output image and diagnostic telemetry from processing a single sheet image."""

    image_rgb: np.ndarray
    modified: bool
    grid_detected: bool
    n_h_lines: int
    n_v_lines: int
    cell_h: float
    cell_v: float
    half_width: int
    beta_cross: float
    gamma_ink: float
    chroma_separation: float
    elapsed_sec: float


def _line_center_mask(shape: tuple[int, int], track: GridTrackResult, radius: int = 1) -> np.ndarray:
    """Build thin boolean mask on detected horizontal and vertical grid centerlines."""
    h, w = shape
    mask = np.zeros((h, w), dtype=bool)
    xs = np.arange(w, dtype=np.int32)
    for y_c, sup in zip(track.h_lines, track.h_support):
        yc = np.round(y_c).astype(np.int32)
        s_ok = sup > 0.7
        for d in range(-radius, radius + 1):
            yy = yc + d
            ok = s_ok & (yy >= 0) & (yy < h)
            mask[yy[ok], xs[ok]] = True
    ys = np.arange(h, dtype=np.int32)
    for x_c, sup in zip(track.v_lines, track.v_support):
        xc = np.round(x_c).astype(np.int32)
        s_ok = sup > 0.7
        for d in range(-radius, radius + 1):
            xx = xc + d
            ok = s_ok & (xx >= 0) & (xx < w)
            mask[ys[ok], xx[ok]] = True
    return mask


def _save_debug_artifacts(
    debug_dir: Path,
    prefix: str,
    orig_rgb: np.ndarray,
    out_rgb: np.ndarray,
    roi_mask: np.ndarray,
    ink_res: InkProtectionResult,
    track: GridTrackResult,
    model: GridModelResult,
) -> None:
    """Write diagnostic visualizations (mesh overlay, ink mask, density map, diff) for QA."""
    debug_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tracked curved grid mesh overlay
    overlay = orig_rgb.copy()
    h, w = orig_rgb.shape[:2]
    xs = np.arange(w, dtype=np.int32)
    for y_c, sup in zip(track.h_lines, track.h_support):
        ok = (sup > 0.5) & (y_c >= 0) & (y_c < h - 1)
        pts = np.column_stack([xs[ok], np.round(y_c[ok]).astype(np.int32)])
        if pts.shape[0] > 1:
            cv2.polylines(overlay, [pts], isClosed=False, color=(0, 220, 255), thickness=2)
    ys = np.arange(h, dtype=np.int32)
    for x_c, sup in zip(track.v_lines, track.v_support):
        ok = (sup > 0.5) & (x_c >= 0) & (x_c < w - 1)
        pts = np.column_stack([np.round(x_c[ok]).astype(np.int32), ys[ok]])
        if pts.shape[0] > 1:
            cv2.polylines(overlay, [pts], isClosed=False, color=(255, 60, 200), thickness=2)

    cv2.imwrite(str(debug_dir / f"{prefix}_mesh.jpg"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    # 2. Ink protection mask
    ink_vis = np.clip(ink_res.ink_mask * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(str(debug_dir / f"{prefix}_ink_mask.png"), ink_vis)

    # 3. Reconstructed grid optical density map (amplified for visibility)
    dg_vis = np.clip(model.d_grid.mean(axis=2) * 280.0, 0, 255).astype(np.uint8)
    cv2.imwrite(str(debug_dir / f"{prefix}_grid_density.png"), dg_vis)

    # 4. Amplified absolute difference |out - orig|
    diff = np.abs(out_rgb.astype(np.int16) - orig_rgb.astype(np.int16)).astype(np.uint8)
    diff_amp = np.clip(diff.astype(np.float32) * 3.0, 0, 255).astype(np.uint8)
    cv2.imwrite(str(debug_dir / f"{prefix}_diff3x.jpg"), cv2.cvtColor(diff_amp, cv2.COLOR_RGB2BGR))

    # 5. Output full preview
    cv2.imwrite(str(debug_dir / f"{prefix}_output.jpg"), cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR))


@dataclass
class AnalyzedSheet:
    """Cached analysis artifacts allowing instant re-rendering at any fade strength."""

    orig_rgb_u8: np.ndarray
    roi_mask: np.ndarray
    ink_res: InkProtectionResult
    track: GridTrackResult
    model: GridModelResult | None
    analysis_sec: float


def analyze_image(
    img_rgb_u8: np.ndarray,
    color_mode: str = "auto",
) -> AnalyzedSheet:
    """Perform two-pass curved grid tracking and physical profile calibration (strength-independent)."""
    t0 = time.perf_counter()

    if img_rgb_u8.ndim == 2:
        img_rgb_u8 = np.repeat(img_rgb_u8[..., None], 3, axis=2)
    elif img_rgb_u8.shape[2] == 4:
        img_rgb_u8 = img_rgb_u8[..., :3]

    img_f = img_rgb_u8.astype(np.float32) / 255.0
    roi_mask = detect_sheet_roi(img_rgb_u8)

    # Pass 1: Fast scale & grid-color discovery (runs at <=1400 px max dim for ~8x speedup on 10MP scans
    # with identical cell spacing and CIELAB grid signature).
    h, w = img_rgb_u8.shape[:2]
    p1_scale = min(1.0, 1400.0 / float(max(h, w)))
    if p1_scale < 0.92:
        sw = max(128, int(round(w * p1_scale)))
        sh = max(128, int(round(h * p1_scale)))
        img_p1_u8 = cv2.resize(img_rgb_u8, (sw, sh), interpolation=cv2.INTER_AREA)
        img_p1_f = img_p1_u8.astype(np.float32) / 255.0
        roi_p1 = cv2.resize(roi_mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
    else:
        p1_scale = 1.0
        img_p1_f = img_f
        roi_p1 = roi_mask

    paper_pass1 = estimate_paper_field(img_p1_f, roi_p1, approx_cell_px=None)
    ink_pass1 = compute_ink_protection(
        img_p1_f, paper_pass1, roi_p1, grid_lab_delta=None, color_mode=color_mode
    )
    track_pass1 = track_curved_grid(
        img_p1_f,
        paper_pass1,
        roi_p1,
        ink_mask=ink_pass1.ink_mask,
        approx_cell_px=None,
    )

    if not track_pass1.detected:
        del img_f
        return AnalyzedSheet(
            orig_rgb_u8=img_rgb_u8,
            roi_mask=roi_mask,
            ink_res=ink_pass1,
            track=track_pass1,
            model=None,
            analysis_sec=time.perf_counter() - t0,
        )

    # Measure empirical grid CIELAB color signature strictly along Pass-1 centerlines (radius=0)
    center_mask_p1 = _line_center_mask(img_p1_f.shape[:2], track_pass1, radius=0)
    grid_lab = estimate_grid_lab_signature(img_p1_f, paper_pass1, center_mask_p1, roi_p1)
    del paper_pass1, ink_pass1, center_mask_p1, img_p1_f, roi_p1

    # Pass 2 (full native resolution): exact paper field, refined CIELAB ink protection,
    # sub-pixel curved grid tracking, and calibrated hybrid grid + flanking-paper model.
    cell_avg = 0.5 * (track_pass1.cell_h + track_pass1.cell_v) / p1_scale
    del track_pass1
    paper_rgb_f = estimate_paper_field(img_f, roi_mask, approx_cell_px=cell_avg)
    ink_res = compute_ink_protection(
        img_f,
        paper_rgb_f,
        roi_mask,
        grid_lab_delta=grid_lab,
        color_mode=color_mode,
    )

    track = track_curved_grid(
        img_f,
        paper_rgb_f,
        roi_mask,
        ink_mask=ink_res.ink_mask,
        approx_cell_px=cell_avg,
    )
    if not track.detected:
        del img_f, paper_rgb_f
        return AnalyzedSheet(
            orig_rgb_u8=img_rgb_u8,
            roi_mask=roi_mask,
            ink_res=ink_res,
            track=track,
            model=None,
            analysis_sec=time.perf_counter() - t0,
        )

    model = build_grid_model(
        img_rgb_f=img_f,
        paper_rgb_f=paper_rgb_f,
        roi_mask=roi_mask,
        ink_mask=ink_res.ink_mask,
        ink_opacity=ink_res.ink_opacity,
        paper_noise_std=ink_res.paper_noise_std,
        h_lines=track.h_lines,
        v_lines=track.v_lines,
        h_support=track.h_support,
        v_support=track.v_support,
        cell_h=track.cell_h,
        cell_v=track.cell_v,
    )
    del img_f, paper_rgb_f
    gc.collect()

    return AnalyzedSheet(
        orig_rgb_u8=img_rgb_u8,
        roi_mask=roi_mask,
        ink_res=ink_res,
        track=track,
        model=model,
        analysis_sec=time.perf_counter() - t0,
    )


def render_analyzed(
    analyzed: AnalyzedSheet,
    strength: float = 0.85,
    polish: bool = True,
    debug_dir: Path | None = None,
    debug_prefix: str = "page",
) -> ProcessResult:
    """Apply Beer-Lambert grid fading/removal at a chosen strength to a pre-analyzed sheet."""
    t0 = time.perf_counter()

    if analyzed.model is None or not analyzed.track.detected or strength <= 0.0:
        return ProcessResult(
            image_rgb=analyzed.orig_rgb_u8.copy(),
            modified=False,
            grid_detected=analyzed.track.detected,
            n_h_lines=len(analyzed.track.h_lines),
            n_v_lines=len(analyzed.track.v_lines),
            cell_h=analyzed.track.cell_h,
            cell_v=analyzed.track.cell_v,
            half_width=analyzed.model.half_width if analyzed.model else 0,
            beta_cross=analyzed.model.beta_cross if analyzed.model else 0.0,
            gamma_ink=analyzed.model.gamma_ink if analyzed.model else 0.0,
            chroma_separation=analyzed.ink_res.chroma_separation,
            elapsed_sec=time.perf_counter() - t0,
        )

    out_rgb = apply_grid_removal(
        img_rgb_u8=analyzed.orig_rgb_u8,
        paper_rgb_f=None,
        model=analyzed.model,
        ink_mask=analyzed.ink_res.ink_mask,
        ink_opacity=analyzed.ink_res.ink_opacity,
        paper_noise_std=analyzed.ink_res.paper_noise_std,
        strength=strength,
        polish=polish,
        chroma_separation=analyzed.ink_res.chroma_separation,
    )

    if debug_dir is not None:
        _save_debug_artifacts(
            Path(debug_dir),
            debug_prefix,
            analyzed.orig_rgb_u8,
            out_rgb,
            analyzed.roi_mask,
            analyzed.ink_res,
            analyzed.track,
            analyzed.model,
        )

    return ProcessResult(
        image_rgb=out_rgb,
        modified=True,
        grid_detected=True,
        n_h_lines=len(analyzed.track.h_lines),
        n_v_lines=len(analyzed.track.v_lines),
        cell_h=analyzed.track.cell_h,
        cell_v=analyzed.track.cell_v,
        half_width=analyzed.model.half_width,
        beta_cross=analyzed.model.beta_cross,
        gamma_ink=analyzed.model.gamma_ink,
        chroma_separation=analyzed.ink_res.chroma_separation,
        elapsed_sec=time.perf_counter() - t0,
    )


def process_image(
    img_rgb_u8: np.ndarray,
    config: ProcessingConfig | None = None,
    debug_prefix: str = "page",
) -> ProcessResult:
    """Detect and fade/remove periodic notebook grid lines from an RGB uint8 image."""
    t0 = time.perf_counter()
    cfg = (config or ProcessingConfig()).validated()

    if cfg.strength <= 0.0:
        if img_rgb_u8.ndim == 2:
            img_rgb_u8 = np.repeat(img_rgb_u8[..., None], 3, axis=2)
        elif img_rgb_u8.shape[2] == 4:
            img_rgb_u8 = img_rgb_u8[..., :3]
        return ProcessResult(
            image_rgb=img_rgb_u8.copy(),
            modified=False,
            grid_detected=False,
            n_h_lines=0,
            n_v_lines=0,
            cell_h=0.0,
            cell_v=0.0,
            half_width=0,
            beta_cross=0.0,
            gamma_ink=0.0,
            chroma_separation=0.0,
            elapsed_sec=time.perf_counter() - t0,
        )

    analyzed = analyze_image(img_rgb_u8, color_mode=cfg.color_mode)
    res = render_analyzed(
        analyzed,
        strength=cfg.strength,
        polish=cfg.polish,
        debug_dir=cfg.debug_dir,
        debug_prefix=debug_prefix,
    )
    res.elapsed_sec = time.perf_counter() - t0
    return res
