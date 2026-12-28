"""Sheet ROI detection, local paper illumination estimation, and adaptive ink protection."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt, percentile_filter


@dataclass
class InkProtectionResult:
    """Soft ink protection maps and paper statistics."""

    ink_mask: np.ndarray          # float32 [0, 1], probability pixel is handwriting/drawing
    ink_opacity: np.ndarray       # float32 [0, 1], ink optical coverage for Beer-Lambert weighting
    paper_noise_std: np.ndarray   # float32 (3,), natural paper texture std per RGB channel
    chroma_separation: float      # measured color separation strength between ink and grid


def _smoothstep(x: np.ndarray, edge0: float, edge1: float) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def detect_sheet_roi(img_rgb: np.ndarray) -> np.ndarray:
    """Detect the notebook sheet area, excluding artificial white/black scanner margins.

    Handles both:
    - Phone scans embedded in white scanner borders (e.g., AnyScanner side/bottom margins)
    - Clean digital scans where the grid extends all the way to the image borders.
    """
    h, w = img_rgb.shape[:2]
    scale = min(1.0, 512.0 / max(h, w))
    sw = max(32, int(round(w * scale)))
    sh = max(32, int(round(h * scale)))

    small = cv2.resize(img_rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Cell-sized window: inside a squared sheet, every window crosses grid lines (std > 4),
    # whereas flat white scanner margins stay nearly constant (std < 2.5).
    win = max(13, int(round(min(sh, sw) / 22.0)) | 1)
    mean = cv2.boxFilter(gray, cv2.CV_32F, (win, win), borderType=cv2.BORDER_REPLICATE)
    sq_mean = cv2.boxFilter(gray * gray, cv2.CV_32F, (win, win), borderType=cv2.BORDER_REPLICATE)
    std = np.sqrt(np.maximum(0.0, sq_mean - mean * mean))

    # Flat bright white scanner border or flat dark table border connected to image frame.
    flat_white = (gray >= 246.0) & (std < 2.8)
    flat_black = (gray <= 28.0) & (std < 8.0)

    def _border_connected(mask_bool: np.ndarray) -> np.ndarray:
        n_labels, labels = cv2.connectedComponents(mask_bool.astype(np.uint8), connectivity=4)
        if n_labels <= 1:
            return np.zeros_like(mask_bool)
        border_ids = set(labels[0, :].tolist())
        border_ids.update(labels[-1, :].tolist())
        border_ids.update(labels[:, 0].tolist())
        border_ids.update(labels[:, -1].tolist())
        border_ids.discard(0)
        if not border_ids:
            return np.zeros_like(mask_bool)
        return np.isin(labels, list(border_ids))

    margin_white = _border_connected(flat_white)
    margin_black = _border_connected(flat_black)

    # Because `std` uses a wide cell-sized window, `flat_white`/`flat_black` stops ~win/2 px
    # short of the true sheet edge. Expand detected borders strictly across contiguous
    # pure-white / pure-black pixels right up to the exact sheet boundary!
    if np.any(margin_white):
        pure_white = gray >= 249.0
        n_w, lbl_w = cv2.connectedComponents(pure_white.astype(np.uint8), connectivity=4)
        seed_ids = set(lbl_w[margin_white].tolist())
        seed_ids.discard(0)
        if seed_ids:
            margin_white = np.isin(lbl_w, list(seed_ids))

    if np.any(margin_black):
        pure_black = gray <= 22.0
        n_b, lbl_b = cv2.connectedComponents(pure_black.astype(np.uint8), connectivity=4)
        seed_ids = set(lbl_b[margin_black].tolist())
        seed_ids.discard(0)
        if seed_ids:
            margin_black = np.isin(lbl_b, list(seed_ids))

    # Exclude small detached logos sitting inside the white margin (e.g., AnyScanner badge)
    # by keeping only the largest connected sheet component.
    candidate = ~(margin_white | margin_black)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidate.astype(np.uint8), connectivity=8
    )
    if n_labels <= 1:
        return np.ones((h, w), dtype=bool)

    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_id = int(np.argmax(areas)) + 1
    if areas[largest_id - 1] < 0.08 * sh * sw:
        return np.ones((h, w), dtype=bool)

    sheet_small = labels == largest_id
    sheet_small = binary_fill_holes(sheet_small)

    roi_full = cv2.resize(
        sheet_small.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
    ) > 0

    # Refine full-resolution boundary where artificial margins were detected so 1-2 px
    # upsampling quantization cannot leak pure-white scanner margins into the sheet ROI.
    if np.any(~roi_full):
        border_band = (
            cv2.dilate((~roi_full).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        ) & roi_full
        if np.any(border_band):
            gray_full = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
            roi_full[border_band & ((gray_full >= 249) | (gray_full <= 22))] = False

    return roi_full


def estimate_paper_field(
    img_rgb_f: np.ndarray,
    roi_mask: np.ndarray,
    approx_cell_px: float | None = None,
) -> np.ndarray:
    """Estimate smooth local blank paper reflectance P(x, y) in [0, 1] per RGB channel.

    Uses nearest-ROI extrapolation prior to percentile filtering so bright white margins
    never bleed halos into shadowed paper edges.
    """
    h, w = img_rgb_f.shape[:2]
    if approx_cell_px is None:
        approx_cell_px = max(24.0, min(h, w) / 30.0)

    # Downsample so cell period is ~7-9 px for fast, accurate percentile filtering.
    target_cell_small = 7.5
    scale = min(1.0, target_cell_small / max(approx_cell_px, 7.5))
    scale = max(scale, 96.0 / max(h, w))
    sw = max(32, int(round(w * scale)))
    sh = max(32, int(round(h * scale)))

    small = cv2.resize(img_rgb_f, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    roi_small = cv2.resize(roi_mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0

    # Extrapolate valid sheet values into margin pixels so margins don't bias border paper.
    if np.any(~roi_small) and np.any(roi_small):
        _, nearest_idx = distance_transform_edt(~roi_small, return_indices=True)
        small = small[nearest_idx[0], nearest_idx[1]]

    win = max(7, int(round(1.45 * approx_cell_px * scale)) | 1)
    win = min(win, max(7, (min(sh, sw) // 3) | 1))

    paper_small = np.empty_like(small)
    for c in range(3):
        p88 = percentile_filter(small[..., c], percentile=88, size=win, mode="nearest")
        paper_small[..., c] = cv2.GaussianBlur(p88, (0, 0), sigmaX=max(1.8, 0.45 * win))

    paper_full = cv2.resize(paper_small, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(paper_full, 0.06, 1.0).astype(np.float32)


def rgb_to_lab_f32(rgb_f: np.ndarray) -> np.ndarray:
    """Convert float32 RGB in [0, 1] to OpenCV CIELAB float32 (L: 0..100, a/b: -127..127)."""
    return cv2.cvtColor(np.clip(rgb_f, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2LAB)


def estimate_grid_lab_signature(
    img_rgb_f: np.ndarray,
    paper_rgb_f: np.ndarray,
    line_mask: np.ndarray,
    roi_mask: np.ndarray,
) -> tuple[float, float, float]:
    """Measure the median CIELAB delta (dL, da, db) of detected grid lines vs local paper."""
    img_lab = rgb_to_lab_f32(img_rgb_f)
    paper_lab = rgb_to_lab_f32(paper_rgb_f)

    valid = line_mask & roi_mask
    if np.count_nonzero(valid) < 50:
        return (20.0, 0.0, 0.0)

    dL = paper_lab[..., 0][valid] - img_lab[..., 0][valid]
    da = img_lab[..., 1][valid] - paper_lab[..., 1][valid]
    db = img_lab[..., 2][valid] - paper_lab[..., 2][valid]

    # Restrict to plausible grid darkening (exclude faint noise and ultra-dark ink crossings)
    good = (dL > 4.0) & (dL < 75.0)
    if np.count_nonzero(good) < 30:
        good = dL > 1.0
    if np.count_nonzero(good) < 10:
        return (20.0, 0.0, 0.0)

    dL_g = dL[good]
    da_g = da[good]
    db_g = db[good]

    # Use median for chromaticity and 75th percentile of clean center pixels for peak grid dL
    # so anti-aliased off-center pixels don't underestimate the true grid darkness ceiling.
    med_da = float(np.median(da_g))
    med_db = float(np.median(db_g))
    dist = np.hypot(da_g - med_da, db_g - med_db)
    keep = dist <= np.percentile(dist, 70.0) + 1e-3

    return (
        float(np.percentile(dL_g[keep], 75.0)),
        float(np.median(da_g[keep])),
        float(np.median(db_g[keep])),
    )


def compute_ink_protection(
    img_rgb_f: np.ndarray,
    paper_rgb_f: np.ndarray,
    roi_mask: np.ndarray,
    grid_lab_delta: tuple[float, float, float] | None = None,
    color_mode: str = "auto",
) -> InkProtectionResult:
    """Compute soft ink probability and opacity maps using CIELAB chromaticity + luminance.

    Automatically adapts to:
    - Gray grid + blue/colored pen (strong chromatic separation)
    - Cyan/blue grid + black pen (strong chromatic separation)
    - Gray grid + black pen or grayscale scan (falls back gracefully to luminance excess)
    """
    img_lab = rgb_to_lab_f32(img_rgb_f)
    paper_lab = rgb_to_lab_f32(paper_rgb_f)

    dL = np.maximum(0.0, paper_lab[..., 0] - img_lab[..., 0])
    da = img_lab[..., 1] - paper_lab[..., 1]
    db = img_lab[..., 2] - paper_lab[..., 2]

    # Estimate natural paper texture std from clean bright pixels inside ROI.
    paper_diff = img_rgb_f - paper_rgb_f
    clean_paper = roi_mask & (dL < 4.5)
    if np.count_nonzero(clean_paper) > 200:
        # Robust MAD -> std estimate per RGB channel
        noise_std = np.array(
            [
                1.4826 * float(np.median(np.abs(paper_diff[..., c][clean_paper])))
                for c in range(3)
            ],
            dtype=np.float32,
        )
        noise_std = np.clip(noise_std, 0.004, 0.05)
    else:
        noise_std = np.array([0.015, 0.015, 0.015], dtype=np.float32)

    if grid_lab_delta is None:
        # Conservative pass-1 prior before empirical grid darkness is known
        g_dL, g_da, g_db = 32.0, 0.0, 0.0
    else:
        g_dL, g_da, g_db = grid_lab_delta

    # Compare pixel chromaticity against expected scaled grid chromaticity.
    scale = np.clip(dL / max(g_dL, 6.0), 0.0, 1.4)
    chroma_err = np.hypot(da - scale * g_da, db - scale * g_db)

    # Measure whether the page actually exhibits chromatic ink distinct from the grid.
    dark_roi = roi_mask & (dL > max(10.0, 0.55 * g_dL))
    if np.count_nonzero(dark_roi) > 100:
        chroma_sep = float(np.percentile(chroma_err[dark_roi], 92.0))
    else:
        chroma_sep = 0.0

    use_color = (
        color_mode == "color+geometry"
        or (color_mode == "auto" and chroma_sep > 7.5)
    )

    if use_color:
        # Strict smoothstep: identically 0.0 on neutral gray grid noise / JPEG jitter,
        # rapidly reaches 1.0 on colored pen strokes (including thin fraction bars & edges).
        c_lo = 5.5 if grid_lab_delta is not None else 8.0
        c_hi = c_lo + 7.0
        color_ink = _smoothstep(chroma_err, c_lo, c_hi) * _smoothstep(dL, 3.0, 9.0)
    else:
        color_ink = np.zeros_like(dL, dtype=np.float32)

    # Luminance excess: identically 0.0 across clean grid lines AND intersections,
    # rising smoothly only for strokes substantially darker than the printed grid.
    if grid_lab_delta is None:
        d_lo = 48.0
        d_hi = 68.0
    else:
        d_lo = max(g_dL * 1.38, g_dL + 10.0, 28.0)
        d_hi = max(g_dL * 1.85, g_dL + 22.0, d_lo + 12.0)
    excess_dark = _smoothstep(dL, d_lo, d_hi)

    ink_mask = np.clip(np.maximum(color_ink, excess_dark), 0.0, 1.0).astype(np.float32)
    ink_mask[~roi_mask] = 0.0

    # Continuous ink optical coverage o_ink in [0, 1] used to weight Beer-Lambert restoration
    # where ink overlaps a grid line.
    lum_ratio = np.clip(
        (0.299 * img_rgb_f[..., 0] + 0.587 * img_rgb_f[..., 1] + 0.114 * img_rgb_f[..., 2])
        / np.maximum(
            0.299 * paper_rgb_f[..., 0]
            + 0.587 * paper_rgb_f[..., 1]
            + 0.114 * paper_rgb_f[..., 2],
            1e-4,
        ),
        0.01,
        1.2,
    )
    ink_darkness = np.clip(1.0 - lum_ratio, 0.0, 1.0)
    ink_opacity = np.clip(ink_mask * np.clip(ink_darkness * 1.35, 0.0, 1.0), 0.0, 1.0).astype(
        np.float32
    )

    return InkProtectionResult(
        ink_mask=ink_mask,
        ink_opacity=ink_opacity,
        paper_noise_std=noise_std,
        chroma_separation=chroma_sep,
    )
