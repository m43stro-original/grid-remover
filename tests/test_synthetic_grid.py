"""Quantitative synthetic ground-truth tests for curved grid removal and zero-artifact verification."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from grid_remover import ProcessingConfig, process_image


def _synthesize_curved_notebook(
    w: int = 960,
    h: int = 760,
    cell: float = 42.0,
    ink_color: tuple[float, float, float] = (0.14, 0.22, 0.62),
    grid_transmission: tuple[float, float, float] = (0.58, 0.59, 0.60),
    beta_cross: float = 0.22,
    ink_gamma: float = 0.30,
    with_margins: bool = True,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate a physically realistic curved squared notebook page with exact gridless ground truth."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Margin mask (simulates AnyScanner white borders)
    margin = 64 if with_margins else 0
    roi = np.zeros((h, w), dtype=bool)
    roi[margin : h - margin, margin : w - margin] = True

    # Smooth uneven paper illumination (shadow in top-left corner + subtle gradient)
    nx = (xx - w * 0.5) / (w * 0.5)
    ny = (yy - h * 0.5) / (h * 0.5)
    illum = 0.90 - 0.14 * np.exp(-((nx + 0.9) ** 2 + (ny + 0.9) ** 2) * 1.4) + 0.03 * nx
    paper = np.stack([illum * 0.97, illum * 0.96, illum * 0.94], axis=2)
    paper += rng.normal(0.0, 0.008, size=paper.shape).astype(np.float32)
    paper = np.clip(paper, 0.1, 0.99)

    # Smooth curved grid coordinate fields (perspective tilt + spiral page curl)
    u = (xx - margin + 0.025 * yy + 14.0 * (nx * nx) + 8.0 * ny * nx) / cell
    v = (yy - margin - 0.020 * xx + 12.0 * (ny * ny) - 7.0 * nx * ny) / cell

    # Distance in pixels to nearest integer grid line
    du_px = np.abs(u - np.round(u)) * cell
    dv_px = np.abs(v - np.round(v)) * cell

    sigma_line = 0.95
    prof_v = np.exp(-0.5 * (du_px / sigma_line) ** 2)
    prof_h = np.exp(-0.5 * (dv_px / sigma_line) ** 2)

    # Single-pass offset print intersection physics in optical density domain
    d0 = -np.log(np.array(grid_transmission, dtype=np.float32))  # (3,)
    dh = prof_h[..., None] * d0[None, None, :]
    dv = prof_v[..., None] * d0[None, None, :]
    d_grid = np.maximum(dh, dv) + beta_cross * np.minimum(dh, dv)
    d_grid[~roi] = 0.0

    # Synthetic handwriting mask: text, curved strokes, stars, AND fraction bars aligned ON grid lines!
    ink_alpha = np.zeros((h, w), dtype=np.float32)
    tmp = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(tmp, "n = 31   r = 2", (margin + 70, margin + 120), cv2.FONT_HERSHEY_SIMPLEX, 1.35, 255, 3, cv2.LINE_AA)
    cv2.putText(tmp, "30x + (600+93x)/10 = 453", (margin + 60, margin + 270), cv2.FONT_HERSHEY_SIMPLEX, 1.15, 255, 3, cv2.LINE_AA)
    cv2.putText(tmp, "x = 10   S0 = 400", (margin + 90, margin + 430), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 255, 3, cv2.LINE_AA)
    cv2.circle(tmp, (margin + 520, margin + 420), 48, 255, 3, cv2.LINE_AA)

    # Draw two horizontal fraction bars RIGHT ALONG curved horizontal grid lines!
    frac_bar_mask = np.zeros((h, w), dtype=bool)
    for target_v in (5, 9):
        on_line = roi & (np.abs(v - target_v) * cell < 1.8) & (xx > margin + 140) & (xx < margin + 480)
        frac_bar_mask |= on_line
        tmp[on_line] = 255

    ink_alpha = (tmp.astype(np.float32) / 255.0)
    ink_alpha = cv2.GaussianBlur(ink_alpha, (3, 3), sigmaX=0.6)
    ink_alpha[~roi] = 0.0

    # Ink transmission H(x, y): blends from 1.0 (paper) to ink_color where stroke is drawn
    ink_c = np.array(ink_color, dtype=np.float32)[None, None, :]
    h_trans = 1.0 - ink_alpha[..., None] * (1.0 - ink_c)

    # Physically accurate composition: paper * H * exp(-d_grid * (1 - ink_gamma * ink_alpha))
    clean_gt = paper * h_trans
    with_grid = paper * h_trans * np.exp(-d_grid * (1.0 - ink_gamma * ink_alpha[..., None]))

    # Pure white scanner margins outside sheet ROI
    if with_margins:
        clean_gt[~roi] = 1.0
        with_grid[~roi] = 1.0

    return {
        "input": np.clip(np.rint(with_grid * 255.0), 0, 255).astype(np.uint8),
        "ground_truth": np.clip(np.rint(clean_gt * 255.0), 0, 255).astype(np.uint8),
        "roi": roi,
        "d_grid": d_grid,
        "ink_alpha": ink_alpha,
        "frac_bar_mask": frac_bar_mask,
        "intersections": roi & (prof_h > 0.7) & (prof_v > 0.7) & (ink_alpha < 0.02),
        "clean_lines": roi & ((prof_h > 0.7) ^ (prof_v > 0.7)) & (ink_alpha < 0.02),
    }


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse < 1e-10:
        return 100.0
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def test_curved_blue_pen_full_removal_accuracy() -> None:
    data = _synthesize_curved_notebook(ink_color=(0.14, 0.22, 0.62), with_margins=True)
    res = process_image(data["input"], ProcessingConfig(strength=1.0, polish=True))

    assert res.grid_detected is True
    assert res.modified is True
    assert res.n_h_lines >= 10
    assert res.n_v_lines >= 12
    assert res.chroma_separation > 10.0

    out = res.image_rgb
    gt = data["ground_truth"]
    inp = data["input"]

    # 1. Whole-sheet PSNR must be very high (far above input PSNR)
    psnr_before = _psnr(inp, gt)
    psnr_after = _psnr(out, gt)
    assert psnr_after > psnr_before + 10.0
    assert psnr_after > 35.0

    # 2. Scanner margins outside ROI must remain bit-for-bit identical
    margin_diff = np.abs(out[~data["roi"]].astype(np.int16) - inp[~data["roi"]].astype(np.int16))
    assert int(margin_diff.max()) == 0

    # 3. Clean grid lines must be nearly invisible (MAE < 5 gray levels vs ground truth)
    line_err = np.abs(out[data["clean_lines"]].astype(np.float32) - gt[data["clean_lines"]].astype(np.float32))
    assert float(line_err.mean()) < 5.0

    # 4. Grid intersections (+) must have NO bright/dark dot artifacts
    inter_err = np.abs(out[data["intersections"]].astype(np.float32) - gt[data["intersections"]].astype(np.float32))
    assert float(inter_err.mean()) < 6.0

    # 5. Horizontal blue fraction bars lying DIRECTLY along grid lines must remain intact!
    bar_out = out[data["frac_bar_mask"]].astype(np.float32)
    bar_gt = gt[data["frac_bar_mask"]].astype(np.float32)
    assert float(np.abs(bar_out - bar_gt).mean()) < 14.0
    # Must still be distinctly blue (B - R > 45)
    assert float((bar_out[:, 2] - bar_out[:, 0]).mean()) > 45.0


def test_partial_fading_strength_control() -> None:
    data = _synthesize_curved_notebook(with_margins=False)
    res_75 = process_image(data["input"], ProcessingConfig(strength=0.75, polish=False))
    res_0 = process_image(data["input"], ProcessingConfig(strength=0.0))

    assert np.array_equal(res_0.image_rgb, data["input"])
    assert res_75.grid_detected is True

    # Measure remaining darkening on clean grid lines vs original darkening
    gt = data["ground_truth"].astype(np.float32)
    inp = data["input"].astype(np.float32)
    out = res_75.image_rgb.astype(np.float32)
    m = data["clean_lines"]

    orig_drop = float((gt[m] - inp[m]).mean())
    rem_drop = float((gt[m] - out[m]).mean())
    # At strength=0.75, remaining darkness should be ~20-35% of original
    ratio = rem_drop / max(orig_drop, 1.0)
    assert 0.15 <= ratio <= 0.42


def test_grayscale_black_pen_geometry_mode() -> None:
    """Ensure tool works cleanly even when pen and grid are both achromatic (no color cue)."""
    data = _synthesize_curved_notebook(
        ink_color=(0.12, 0.12, 0.12),
        grid_transmission=(0.62, 0.62, 0.62),
        with_margins=False,
        seed=7,
    )
    res = process_image(data["input"], ProcessingConfig(strength=1.0, color_mode="geometry"))
    assert res.grid_detected is True

    psnr_before = _psnr(data["input"], data["ground_truth"])
    psnr_after = _psnr(res.image_rgb, data["ground_truth"])
    assert psnr_after > psnr_before + 8.0
    assert psnr_after > 32.0


def test_gridless_page_untouched() -> None:
    img = np.full((600, 800, 3), (242, 240, 236), dtype=np.uint8)
    cv2.putText(img, "Plain Notes Without Grid", (80, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (30, 40, 140), 3, cv2.LINE_AA)
    res = process_image(img, ProcessingConfig(strength=1.0))
    assert res.grid_detected is False
    assert res.modified is False
    assert np.array_equal(res.image_rgb, img)
