"""Curved 2D periodic grid tracking: harmonic-comb FFT, phase integration, and sub-pixel spline lock."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.interpolate import UnivariateSpline
from scipy.ndimage import map_coordinates
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve


@dataclass
class GridTrackResult:
    """Sub-pixel curved horizontal and vertical grid line geometry."""

    detected: bool
    cell_h: float                         # approximate vertical spacing between horizontal lines (px)
    cell_v: float                         # approximate horizontal spacing between vertical lines (px)
    snr_h: float
    snr_v: float
    h_lines: list[np.ndarray]             # each shape (W,) float32: y_n(x) at full resolution
    v_lines: list[np.ndarray]             # each shape (H,) float32: x_m(y) at full resolution
    h_support: list[np.ndarray]           # each shape (W,) float32 in [0, 1]
    v_support: list[np.ndarray]           # each shape (H,) float32 in [0, 1]
    u_field: np.ndarray | None = None     # vertical-line phase field (coarse/full)
    v_field: np.ndarray | None = None     # horizontal-line phase field (coarse/full)


def build_grid_response(
    img_rgb_f: np.ndarray,
    paper_rgb_f: np.ndarray,
    roi_mask: np.ndarray,
    ink_mask: np.ndarray | None = None,
    approx_cell_px: float | None = None,
) -> np.ndarray:
    """Compute a thin-line dark response map suppressing thick blobs and detected ink."""
    h, w = img_rgb_f.shape[:2]
    img_gray = (
        0.299 * img_rgb_f[..., 0] + 0.587 * img_rgb_f[..., 1] + 0.114 * img_rgb_f[..., 2]
    ).astype(np.float32)
    paper_gray = (
        0.299 * paper_rgb_f[..., 0] + 0.587 * paper_rgb_f[..., 1] + 0.114 * paper_rgb_f[..., 2]
    ).astype(np.float32)

    darkness = np.clip(1.0 - img_gray / np.maximum(paper_gray, 1e-4), 0.0, 1.0)

    # Opening kernel slightly wider than a grid line removes thin grid lines while keeping
    # thick blobs/stars/dark borders; subtracting gives clean thin-line response.
    if approx_cell_px is None:
        k_size = max(5, int(round(min(h, w) / 220.0)) | 1)
    else:
        k_size = max(5, int(round(approx_cell_px * 0.14)) | 1)
    k_size = min(k_size, 31)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    blobs = cv2.morphologyEx(darkness, cv2.MORPH_OPEN, kernel)
    thin = np.maximum(0.0, darkness - 0.85 * blobs)

    if ink_mask is not None:
        thin = thin * (1.0 - 0.90 * np.clip(ink_mask, 0.0, 1.0))

    thin[~roi_mask] = 0.0

    # Clip extreme spikes so isolated artifacts cannot dominate FFT spectra
    valid = thin[roi_mask]
    if valid.size > 100:
        cap = float(np.percentile(valid, 99.2))
        if cap > 1e-4:
            thin = np.minimum(thin, cap)

    return thin.astype(np.float32)


def _subpixel_peak_2d(arr: np.ndarray, py: int, px: int) -> tuple[float, float]:
    """3x3 quadratic peak refinement around integer bin (py, px)."""
    h, w = arr.shape
    dy = 0.0
    dx = 0.0
    if 1 <= py < h - 1:
        denom = arr[py - 1, px] - 2.0 * arr[py, px] + arr[py + 1, px]
        if abs(denom) > 1e-9:
            dy = float(np.clip(0.5 * (arr[py - 1, px] - arr[py + 1, px]) / denom, -0.5, 0.5))
    if 1 <= px < w - 1:
        denom = arr[py, px - 1] - 2.0 * arr[py, px] + arr[py, px + 1]
        if abs(denom) > 1e-9:
            dx = float(np.clip(0.5 * (arr[py, px - 1] - arr[py, px + 1]) / denom, -0.5, 0.5))
    return py + dy, px + dx


def _harmonic_comb_map(mag: np.ndarray, cy: int, cx: int) -> np.ndarray:
    """Compute harmonic comb score |F(k)| + 0.65|F(2k)| + 0.35|F(3k)| around FFT center."""
    h, w = mag.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dy = yy - cy
    dx = xx - cx

    score = mag.copy()
    for mult, weight in ((2.0, 0.65), (3.0, 0.35)):
        hy = cy + mult * dy
        hx = cx + mult * dx
        in_bounds = (hy >= 1) & (hy < h - 2) & (hx >= 1) & (hx < w - 2)
        sampled = np.zeros_like(mag)
        if np.any(in_bounds):
            sampled[in_bounds] = map_coordinates(
                mag, [hy[in_bounds], hx[in_bounds]], order=1, mode="constant", cval=0.0
            )
        score += weight * sampled
    return score


def _estimate_global_vectors(
    response: np.ndarray,
    roi_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    """Estimate global horizontal-line wavevector kh and vertical-line wavevector kv (cycles/full-px)."""
    ys, xs = np.where(roi_mask)
    if ys.size < 200:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = response[y0:y1, x0:x1]
    ch, cw = crop.shape

    max_dim = 1024
    scale = min(1.0, max_dim / max(ch, cw))
    sw = max(128, int(round(cw * scale)))
    sh = max(128, int(round(ch * scale)))
    small = cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    small -= float(small.mean())

    win = np.outer(np.hanning(sh), np.hanning(sw)).astype(np.float32)
    fft_mag = np.abs(np.fft.fftshift(np.fft.fft2(small * win))).astype(np.float32)
    cy, cx = sh // 2, sw // 2

    # Compute local background floor via morphological/blur smoothing for scale-invariant SNR.
    comb = _harmonic_comb_map(fft_mag, cy, cx)
    bg = cv2.GaussianBlur(comb, (0, 0), sigmaX=7.0)
    snr_map = comb / (bg + 1e-6)

    # Valid frequency annulus in cycles/pixel at small scale:
    # cell period between max(8 px, min(sh,sw)/95) and min(sh,sw)/7.
    min_side = min(sh, sw)
    min_period = max(8.0, min_side / 95.0)
    max_period = max(min_period + 4.0, min_side / 7.5)
    f_min = 1.0 / max_period
    f_max = 1.0 / min_period

    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    fy = (yy - cy) / sh
    fx = (xx - cx) / sw
    fr = np.hypot(fx, fy)

    # Restrict to half-plane (fy > 0 or (fy == 0 and fx > 0)) to avoid Hermitian duplicates.
    valid = (fr >= f_min) & (fr <= f_max) & ((fy > 0) | ((fy == 0) & (fx > 0)))
    if not np.any(valid):
        return None

    masked_snr = np.where(valid, snr_map, 0.0)
    # Use comb weighted lightly by SNR so strong periodic spikes beat tiny high-freq noise.
    peak_score = np.where(valid, comb * np.maximum(0.0, snr_map - 1.5), 0.0)

    def _resolve_fundamental(py: int, px: int) -> tuple[np.ndarray, float]:
        """Ensure peak is the true fundamental k0 and not a 2nd/3rd/4th harmonic (2*k0, 3*k0...)."""
        ry, rx = _subpixel_peak_2d(fft_mag, py, px)
        dy_p = ry - cy
        dx_p = rx - cx
        peak_mag = float(fft_mag[py, px])
        best_py, best_px = py, px
        best_snr = float(snr_map[py, px])

        # Check sub-harmonics k / div: if a real periodic spike exists at k / div,
        # then k was a higher harmonic of the true fundamental!
        for div in (4, 3, 2):
            sub_y = int(round(cy + dy_p / div))
            sub_x = int(round(cx + dx_p / div))
            if not (2 <= sub_y < sh - 2 and 2 <= sub_x < sw - 2):
                continue
            # Search tiny +-2 bin window around exact sub-harmonic
            patch_m = fft_mag[sub_y - 2 : sub_y + 3, sub_x - 2 : sub_x + 3]
            patch_s = snr_map[sub_y - 2 : sub_y + 3, sub_x - 2 : sub_x + 3]
            loc_i = int(np.argmax(patch_m))
            ly, lx = divmod(loc_i, 5)
            sy_c = sub_y - 2 + ly
            sx_c = sub_x - 2 + lx
            sub_fr = float(np.hypot((sx_c - cx) / sw, (sy_c - cy) / sh))
            if not (f_min <= sub_fr <= f_max):
                continue
            sub_mag = float(patch_m[ly, lx])
            sub_snr = float(patch_s[ly, lx])
            # Also check local magnitude SNR directly on fft_mag (not diluted by DC in comb)
            mag_ring = fft_mag[max(0, sy_c - 6) : min(sh, sy_c + 7), max(0, sx_c - 6) : min(sw, sx_c + 7)]
            local_med = float(np.median(mag_ring)) + 1e-6
            mag_snr = sub_mag / local_med
            if sub_mag >= 0.35 * peak_mag and (sub_snr >= 1.8 or mag_snr >= 3.2):
                best_py, best_px = sy_c, sx_c
                best_snr = max(sub_snr, mag_snr)
                break

        ry_f, rx_f = _subpixel_peak_2d(fft_mag, best_py, best_px)
        k_vec = np.array([(rx_f - cx) / sw, (ry_f - cy) / sh], dtype=np.float64)
        return k_vec, best_snr

    idx1 = int(np.argmax(peak_score))
    p1y, p1x = divmod(idx1, sw)
    snr1 = float(masked_snr[p1y, p1x])
    if snr1 < 2.2:
        return None

    k1, snr1 = _resolve_fundamental(p1y, p1x)
    k1_norm = float(np.hypot(k1[0], k1[1]))
    k1_dir = k1 / max(k1_norm, 1e-9)

    # Search for nearly orthogonal companion peak (angle 72..108 deg, aspect 0.6..1.65).
    # Allow harmonics up to 2.2x k1_norm in search, then resolve fundamental on the winner too!
    cos_tol = np.cos(np.deg2rad(72.0))
    dot_abs = np.abs(fx * k1_dir[0] + fy * k1_dir[1]) / np.maximum(fr, 1e-9)
    ortho_valid = (
        valid
        & (dot_abs <= cos_tol)
        & (fr >= 0.60 * k1_norm)
        & (fr <= 2.35 * k1_norm)
    )
    if not np.any(ortho_valid):
        return None

    peak_score2 = np.where(ortho_valid, comb * np.maximum(0.0, snr_map - 1.5), 0.0)
    idx2 = int(np.argmax(peak_score2))
    p2y, p2x = divmod(idx2, sw)
    snr2 = float(masked_snr[p2y, p2x])
    if snr2 < 2.2:
        return None

    k2, snr2 = _resolve_fundamental(p2y, p2x)
    k2_norm = float(np.hypot(k2[0], k2[1]))
    # Ensure aspect ratio between the two resolved fundamentals is physically plausible
    if not (0.55 <= k2_norm / max(k1_norm, 1e-9) <= 1.85):
        # Retry restricting strictly around k1_norm without harmonics
        ortho_strict = (
            valid
            & (dot_abs <= cos_tol)
            & (fr >= 0.65 * k1_norm)
            & (fr <= 1.55 * k1_norm)
        )
        if not np.any(ortho_strict):
            return None
        idx2 = int(np.argmax(np.where(ortho_strict, comb * np.maximum(0.0, snr_map - 1.5), 0.0)))
        p2y, p2x = divmod(idx2, sw)
        snr2 = float(masked_snr[p2y, p2x])
        if snr2 < 2.0:
            return None
        ry2, rx2 = _subpixel_peak_2d(fft_mag, p2y, p2x)
        k2 = np.array([(rx2 - cx) / sw, (ry2 - cy) / sh], dtype=np.float64)

    # Convert cycles/small-px -> cycles/full-px (account for independent sw/cw and sh/ch)
    sx = sw / float(cw)
    sy = sh / float(ch)
    k1_full = np.array([k1[0] * sx, k1[1] * sy], dtype=np.float64)
    k2_full = np.array([k2[0] * sx, k2[1] * sy], dtype=np.float64)

    # Assign horizontal-line wavevector kh (predominantly along y, ky > 0)
    # and vertical-line wavevector kv (predominantly along x, kx > 0).
    if abs(k1_full[1]) >= abs(k2_full[1]):
        kh, kv = k1_full, k2_full
        snr_h, snr_v = snr1, snr2
    else:
        kh, kv = k2_full, k1_full
        snr_h, snr_v = snr2, snr1

    if kh[1] < 0:
        kh = -kh
    if kv[0] < 0:
        kv = -kv

    return kh, kv, snr_h, snr_v


def _fit_poly2d_irls(
    xs: np.ndarray,
    ys: np.ndarray,
    vals: np.ndarray,
    weights: np.ndarray,
    degree: int = 3,
    n_iter: int = 4,
) -> tuple[np.ndarray, int]:
    """Fit a weighted 2D polynomial of degree <= 3 using Huber IRLS."""
    # Pick polynomial degree safely according to sample count
    n = xs.size
    if n < 10:
        deg = 1
    elif n < 18:
        deg = min(degree, 2)
    else:
        deg = degree

    def _design(x: np.ndarray, y: np.ndarray, d: int) -> np.ndarray:
        cols = [np.ones_like(x)]
        if d >= 1:
            cols.extend([x, y])
        if d >= 2:
            cols.extend([x * x, x * y, y * y])
        if d >= 3:
            cols.extend([x * x * x, x * x * y, x * y * y, y * y * y])
        return np.column_stack(cols)

    A = _design(xs, ys, deg)
    w = np.maximum(weights.astype(np.float64), 1e-6)
    coeffs = np.zeros(A.shape[1], dtype=np.float64)

    # Tiny ridge regularization keeps edge extrapolation well-behaved
    reg = np.eye(A.shape[1], dtype=np.float64) * 1e-5
    reg[0, 0] = 0.0

    for _ in range(n_iter):
        Aw = A * w[:, None]
        lhs = Aw.T @ A + reg
        rhs = Aw.T @ vals
        coeffs = np.linalg.solve(lhs, rhs)
        resid = np.abs(vals - A @ coeffs)
        scale = max(1.4826 * float(np.median(resid)), 1e-5)
        huber = np.where(resid <= 1.5 * scale, 1.0, (1.5 * scale) / np.maximum(resid, 1e-9))
        w = np.maximum(weights * huber, 1e-6)

    return coeffs, deg


def _eval_poly2d(coeffs: np.ndarray, deg: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    cols = [np.ones_like(x)]
    if deg >= 1:
        cols.extend([x, y])
    if deg >= 2:
        cols.extend([x * x, x * y, y * y])
    if deg >= 3:
        cols.extend([x * x * x, x * x * y, x * y * y, y * y * y])
    out = np.zeros_like(x, dtype=np.float64)
    for c, col in zip(coeffs, cols):
        out += c * col
    return out


def _estimate_local_k_fields(
    response: np.ndarray,
    roi_mask: np.ndarray,
    kh_global: np.ndarray,
    kv_global: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Estimate smooth 2D wavevector fields kh(x, y) and kv(x, y) on a coarse grid.

    Returns (kh_x, kh_y, kv_x, kv_y, step) in cycles/full-px on coarse coordinates y=step*i, x=step*j.
    """
    h, w = response.shape
    d_global = 0.5 * (1.0 / np.hypot(*kh_global) + 1.0 / np.hypot(*kv_global))

    # Work at a resolution where cell period is ~24-32 px for fast local FFT patches.
    work_scale = min(1.0, 28.0 / max(d_global, 28.0))
    wh = max(128, int(round(h * work_scale)))
    ww = max(128, int(round(w * work_scale)))
    sx = ww / float(w)
    sy = wh / float(h)

    resp_w = cv2.resize(response, (ww, wh), interpolation=cv2.INTER_AREA).astype(np.float32)
    roi_w = cv2.resize(roi_mask.astype(np.uint8), (ww, wh), interpolation=cv2.INTER_NEAREST) > 0

    kh_w = np.array([kh_global[0] / sx, kh_global[1] / sy], dtype=np.float64)
    kv_w = np.array([kv_global[0] / sx, kv_global[1] / sy], dtype=np.float64)
    d_w = 0.5 * (1.0 / np.hypot(*kh_w) + 1.0 / np.hypot(*kv_w))

    patch_sz = int(np.clip(round(6.0 * d_w), 96, 256))
    patch_sz = (patch_sz // 2) * 2
    stride = max(32, patch_sz // 2)
    fft_sz = int(2 ** np.ceil(np.log2(patch_sz * 2)))  # 2x zero-padding for fine freq bins
    fc = fft_sz // 2

    hann = np.outer(np.hanning(patch_sz), np.hanning(patch_sz)).astype(np.float32)

    # Precompute frequency grid for local search windows
    yy, xx = np.mgrid[0:fft_sz, 0:fft_sz].astype(np.float32)
    fx_grid = (xx - fc) / fft_sz
    fy_grid = (yy - fc) / fft_sz

    def _search_mask(k_ref: np.ndarray) -> np.ndarray:
        kn = float(np.hypot(k_ref[0], k_ref[1]))
        fr = np.hypot(fx_grid, fy_grid)
        cos_ang = (fx_grid * k_ref[0] + fy_grid * k_ref[1]) / np.maximum(fr * kn, 1e-9)
        return (fr >= 0.78 * kn) & (fr <= 1.25 * kn) & (cos_ang >= np.cos(np.deg2rad(16.0)))

    mask_h = _search_mask(kh_w)
    mask_v = _search_mask(kv_w)

    ys_centers = list(range(patch_sz // 2, max(patch_sz // 2 + 1, wh - patch_sz // 2 + 1), stride))
    xs_centers = list(range(patch_sz // 2, max(patch_sz // 2 + 1, ww - patch_sz // 2 + 1), stride))
    if wh - patch_sz // 2 - ys_centers[-1] > stride // 3:
        ys_centers.append(max(patch_sz // 2, wh - patch_sz // 2))
    if ww - patch_sz // 2 - xs_centers[-1] > stride // 3:
        xs_centers.append(max(patch_sz // 2, ww - patch_sz // 2))

    pts_x_h, pts_y_h, vals_khx, vals_khy, wts_h = [], [], [], [], []
    pts_x_v, pts_y_v, vals_kvx, vals_kvy, wts_v = [], [], [], [], []

    def _find_local_peak(mag: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, float] | None:
        if not np.any(mask):
            return None
        # 2-harmonic local comb score on mask pixels
        ys_m, xs_m = np.where(mask)
        f1 = mag[ys_m, xs_m]
        hy = fc + 2 * (ys_m - fc)
        hx = fc + 2 * (xs_m - fc)
        in_b = (hy >= 0) & (hy < fft_sz) & (hx >= 0) & (hx < fft_sz)
        f2 = np.zeros_like(f1)
        f2[in_b] = mag[hy[in_b], hx[in_b]]
        comb_vals = f1 + 0.55 * f2
        best_i = int(np.argmax(comb_vals))
        med = float(np.median(comb_vals)) + 1e-6
        snr = float(comb_vals[best_i] / med)
        if snr < 1.8:
            return None
        py, px = int(ys_m[best_i]), int(xs_m[best_i])
        ry, rx = _subpixel_peak_2d(mag, py, px)
        k_loc = np.array([(rx - fc) / fft_sz, (ry - fc) / fft_sz], dtype=np.float64)
        return k_loc, snr

    half = patch_sz // 2
    for cy in ys_centers:
        y0 = max(0, min(wh - patch_sz, cy - half))
        y1 = y0 + patch_sz
        for cx in xs_centers:
            x0 = max(0, min(ww - patch_sz, cx - half))
            x1 = x0 + patch_sz
            if float(roi_w[y0:y1, x0:x1].mean()) < 0.35:
                continue
            patch = resp_w[y0:y1, x0:x1]
            if float(patch.std()) < 1e-4:
                continue
            patch_win = (patch - float(patch.mean())) * hann
            mag = np.abs(np.fft.fftshift(np.fft.fft2(patch_win, s=(fft_sz, fft_sz)))).astype(
                np.float32
            )

            nx = (x0 + half) / float(ww) * 2.0 - 1.0
            ny = (y0 + half) / float(wh) * 2.0 - 1.0

            res_h = _find_local_peak(mag, mask_h)
            if res_h is not None:
                k_loc, snr = res_h
                pts_x_h.append(nx)
                pts_y_h.append(ny)
                vals_khx.append(k_loc[0] * sx)
                vals_khy.append(k_loc[1] * sy)
                wts_h.append(snr)

            res_v = _find_local_peak(mag, mask_v)
            if res_v is not None:
                k_loc, snr = res_v
                pts_x_v.append(nx)
                pts_y_v.append(ny)
                vals_kvx.append(k_loc[0] * sx)
                vals_kvy.append(k_loc[1] * sy)
                wts_v.append(snr)

    # Evaluate smooth wavevector fields on a coarse grid (step ~ 1/120 of image max dim).
    step = max(8, int(round(max(h, w) / 160.0)))
    hc = (h + step - 1) // step + 1
    wc = (w + step - 1) // step + 1
    gy, gx = np.mgrid[0:hc, 0:wc].astype(np.float64)
    nx_grid = (gx * step) / float(w) * 2.0 - 1.0
    ny_grid = (gy * step) / float(h) * 2.0 - 1.0

    def _smooth_component(px_list, py_list, val_list, wt_list, fallback: float) -> np.ndarray:
        if len(val_list) < 6:
            return np.full((hc, wc), fallback, dtype=np.float64)
        coeffs, deg = _fit_poly2d_irls(
            np.asarray(px_list, dtype=np.float64),
            np.asarray(py_list, dtype=np.float64),
            np.asarray(val_list, dtype=np.float64),
            np.asarray(wt_list, dtype=np.float64),
            degree=3,
        )
        field = _eval_poly2d(coeffs, deg, nx_grid, ny_grid)
        # Safety clamp against wild edge extrapolation
        lo = min(fallback * 0.65, fallback * 1.35) - abs(fallback) * 0.25 - 0.005
        hi = max(fallback * 0.65, fallback * 1.35) + abs(fallback) * 0.25 + 0.005
        return np.clip(field, lo, hi)

    kh_x = _smooth_component(pts_x_h, pts_y_h, vals_khx, wts_h, kh_global[0])
    kh_y = _smooth_component(pts_x_h, pts_y_h, vals_khy, wts_h, kh_global[1])
    kv_x = _smooth_component(pts_x_v, pts_y_v, vals_kvx, wts_v, kv_global[0])
    kv_y = _smooth_component(pts_x_v, pts_y_v, vals_kvy, wts_v, kv_global[1])

    return kh_x, kh_y, kv_x, kv_y, step


def _integrate_gradient_poisson(gx: np.ndarray, gy: np.ndarray, step: int) -> np.ndarray:
    """Solve sparse least-squares min ||grad(phi) - (gx, gy)*step||^2 on a coarse grid."""
    hc, wc = gx.shape
    n = hc * wc
    gx_s = gx * step
    gy_s = gy * step

    # Build normal equations A^T A phi = A^T b directly (5-point Laplacian with Neumann BC).
    # For internal edge (i, j) -> (i, j+1): residual = phi[i, j+1] - phi[i, j] - gx_mid.
    A = lil_matrix((n, n), dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)

    for i in range(hc):
        row_off = i * wc
        for j in range(wc):
            idx = row_off + j
            diag = 0.0
            rhs = 0.0
            if j + 1 < wc:
                g = 0.5 * (gx_s[i, j] + gx_s[i, j + 1])
                A[idx, idx + 1] = -1.0
                diag += 1.0
                rhs -= g
            if j - 1 >= 0:
                g = 0.5 * (gx_s[i, j - 1] + gx_s[i, j])
                A[idx, idx - 1] = -1.0
                diag += 1.0
                rhs += g
            if i + 1 < hc:
                g = 0.5 * (gy_s[i, j] + gy_s[i + 1, j])
                A[idx, idx + wc] = -1.0
                diag += 1.0
                rhs -= g
            if i - 1 >= 0:
                g = 0.5 * (gy_s[i - 1, j] + gy_s[i, j])
                A[idx, idx - wc] = -1.0
                diag += 1.0
                rhs += g
            A[idx, idx] = diag
            b[idx] = rhs

    # Pin center node to 0 so system is full-rank.
    pin = (hc // 2) * wc + (wc // 2)
    A[pin, :] = 0.0
    A[pin, pin] = 1.0
    b[pin] = 0.0

    phi = spsolve(A.tocsr(), b).reshape((hc, wc))
    return phi


def _unwrap_phase_2d(phase: np.ndarray, quality: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Quality-guided BFS 2D phase unwrapping (values in cycles, period = 1.0)."""
    rows, cols = phase.shape
    unwrapped = np.zeros_like(phase, dtype=np.float64)
    visited = np.zeros((rows, cols), dtype=bool)

    masked_q = np.where(valid, quality, -1.0)
    if float(masked_q.max()) <= 0.0:
        return unwrapped

    # Start from highest-quality patch and expand in priority/BFS order.
    sy, sx = divmod(int(np.argmax(masked_q)), cols)
    visited[sy, sx] = True
    unwrapped[sy, sx] = phase[sy, sx]

    # Use sorted frontier (small grid ~15x15 so simple list/heap is instant)
    import heapq

    heap: list[tuple[float, int, int]] = [(-float(quality[sy, sx]), sy, sx)]
    while heap:
        _, r, c = heapq.heappop(heap)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and valid[nr, nc] and not visited[nr, nc]:
                diff = phase[nr, nc] - phase[r, c]
                diff -= np.round(diff)
                unwrapped[nr, nc] = unwrapped[r, c] + diff
                visited[nr, nc] = True
                heapq.heappush(heap, (-float(quality[nr, nc]), nr, nc))

    return unwrapped


def _correct_phase_drift(
    phi_coarse: np.ndarray,
    step: int,
    response: np.ndarray,
    roi_mask: np.ndarray,
    cell_px: float,
) -> np.ndarray:
    """Measure local circular phase offset of response w.r.t. phi_coarse, unwrap, and remove drift."""
    h, w = response.shape
    work_scale = min(1.0, 24.0 / max(cell_px, 24.0))
    wh = max(128, int(round(h * work_scale)))
    ww = max(128, int(round(w * work_scale)))

    resp_w = cv2.resize(response, (ww, wh), interpolation=cv2.INTER_AREA).astype(np.float32)
    roi_w = cv2.resize(roi_mask.astype(np.uint8), (ww, wh), interpolation=cv2.INTER_NEAREST) > 0

    # Interpolate phi_coarse to working resolution accurately using exact coarse coordinates.
    hc, wc = phi_coarse.shape
    gy = (np.arange(wh, dtype=np.float64) / work_scale) / step
    gx = (np.arange(ww, dtype=np.float64) / work_scale) / step
    yy_c, xx_c = np.meshgrid(gy, gx, indexing="ij")
    phi_w = map_coordinates(phi_coarse, [yy_c, xx_c], order=1, mode="nearest")

    # Complex phasor field: response * exp(i * 2pi * phi)
    ang = (2.0 * np.pi * phi_w).astype(np.float32)
    resp_clean = np.where(roi_w, resp_w, 0.0)
    re_map = resp_clean * np.cos(ang)
    im_map = resp_clean * np.sin(ang)

    d_w = cell_px * work_scale
    win = int(np.clip(round(3.5 * d_w), 48, 160))
    win = (win // 2) * 2
    stride = max(20, win // 2)
    hann = np.outer(np.hanning(win), np.hanning(win)).astype(np.float32)

    ys_c = list(range(win // 2, max(win // 2 + 1, wh - win // 2 + 1), stride))
    xs_c = list(range(win // 2, max(win // 2 + 1, ww - win // 2 + 1), stride))
    if wh - win // 2 - ys_c[-1] > stride // 3:
        ys_c.append(max(win // 2, wh - win // 2))
    if ww - win // 2 - xs_c[-1] > stride // 3:
        xs_c.append(max(win // 2, ww - win // 2))

    nr, nc = len(ys_c), len(xs_c)
    phase_grid = np.zeros((nr, nc), dtype=np.float64)
    qual_grid = np.zeros((nr, nc), dtype=np.float64)
    valid_grid = np.zeros((nr, nc), dtype=bool)
    pos_x = np.zeros((nr, nc), dtype=np.float64)
    pos_y = np.zeros((nr, nc), dtype=np.float64)

    half = win // 2
    for ri, cy in enumerate(ys_c):
        y0 = max(0, min(wh - win, cy - half))
        y1 = y0 + win
        for ci, cx in enumerate(xs_c):
            x0 = max(0, min(ww - win, cx - half))
            x1 = x0 + win
            pos_x[ri, ci] = (x0 + half) / float(ww) * 2.0 - 1.0
            pos_y[ri, ci] = (y0 + half) / float(wh) * 2.0 - 1.0
            if float(roi_w[y0:y1, x0:x1].mean()) < 0.25:
                continue
            re_s = float(np.sum(re_map[y0:y1, x0:x1] * hann))
            im_s = float(np.sum(im_map[y0:y1, x0:x1] * hann))
            denom = float(np.sum(resp_clean[y0:y1, x0:x1] * hann)) + 1e-6
            mag = float(np.hypot(re_s, im_s))
            coherence = mag / denom
            if coherence > 0.05 and denom > 1e-3:
                phase_grid[ri, ci] = np.arctan2(im_s, re_s) / (2.0 * np.pi)
                qual_grid[ri, ci] = coherence * np.sqrt(denom)
                valid_grid[ri, ci] = True

    if np.count_nonzero(valid_grid) < 3:
        return phi_coarse

    unwrapped = _unwrap_phase_2d(phase_grid, qual_grid, valid_grid)

    # Smooth the unwrapped residual drift onto the coarse grid using weighted polynomial
    # PLUS localized residual interpolation (handles non-polynomial paper curl cleanly!).
    gy_c, gx_c = np.mgrid[0:hc, 0:wc].astype(np.float64)
    nx_c = (gx_c * step) / float(w) * 2.0 - 1.0
    ny_c = (gy_c * step) / float(h) * 2.0 - 1.0

    vx = pos_x[valid_grid]
    vy = pos_y[valid_grid]
    vv = unwrapped[valid_grid]
    vw = qual_grid[valid_grid]

    coeffs, deg = _fit_poly2d_irls(vx, vy, vv, vw, degree=3)
    drift_poly = _eval_poly2d(coeffs, deg, nx_c, ny_c)

    # Local residual beyond degree-3 polynomial (e.g., localized page wave/crease near spiral)
    poly_at_patches = _eval_poly2d(coeffs, deg, pos_x, pos_y)
    resid_grid = np.where(valid_grid, unwrapped - poly_at_patches, 0.0)
    wt_grid = np.where(valid_grid, qual_grid, 0.0)

    # Normalized Gaussian smoothing on the patch grid for local curl residuals
    num = cv2.GaussianBlur((resid_grid * wt_grid).astype(np.float32), (0, 0), sigmaX=1.2)
    den = cv2.GaussianBlur(wt_grid.astype(np.float32), (0, 0), sigmaX=1.2)
    resid_smooth = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)

    # Map coarse grid coordinates into patch-grid indices
    if nr > 1 and nc > 1:
        y_p = np.interp(ny_c, pos_y[:, 0], np.arange(nr, dtype=np.float64))
        x_p = np.interp(nx_c, pos_x[0, :], np.arange(nc, dtype=np.float64))
        resid_coarse = map_coordinates(resid_smooth, [y_p, x_p], order=1, mode="nearest")
    else:
        resid_coarse = 0.0

    return phi_coarse - (drift_poly + resid_coarse)


def _viterbi_track_1d(
    corridor: np.ndarray,
    smooth_penalty: float = 0.12,
    max_step: int = 2,
) -> np.ndarray:
    """Find smooth maximum-response 1D path across corridor of shape (2R+1, N)."""
    n_off, n_cols = corridor.shape
    dp = np.full((n_off, n_cols), -1e12, dtype=np.float64)
    back = np.zeros((n_off, n_cols), dtype=np.int32)
    dp[:, 0] = corridor[:, 0]

    offs = np.arange(n_off)
    for t in range(1, n_cols):
        prev = dp[:, t - 1]
        best_val = np.full(n_off, -1e12, dtype=np.float64)
        best_idx = np.zeros(n_off, dtype=np.int32)
        for delta in range(-max_step, max_step + 1):
            pen = smooth_penalty * (delta * delta)
            src_idx = np.clip(offs - delta, 0, n_off - 1)
            cand = prev[src_idx] - pen
            better = cand > best_val
            best_val[better] = cand[better]
            best_idx[better] = src_idx[better]
        dp[:, t] = best_val + corridor[:, t]
        back[:, t] = best_idx

    path = np.zeros(n_cols, dtype=np.int32)
    path[-1] = int(np.argmax(dp[:, -1]))
    for t in range(n_cols - 2, -1, -1):
        path[t] = back[path[t + 1], t + 1]
    return path


def _extract_family_curves(
    phi_coarse: np.ndarray,
    ortho_coarse: np.ndarray,
    step: int,
    response_clean: np.ndarray,
    roi_mask: np.ndarray,
    cell_main: float,
    cell_ortho: float,
    horizontal: bool,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Extract sub-pixel curves y_n(x) (if horizontal) or x_m(y) (if vertical)."""
    # Transpose everything if vertical so both families share identical, bug-free logic.
    if not horizontal:
        phi_c = phi_coarse.T
        ortho_c = ortho_coarse.T
        resp = response_clean.T
        roi = roi_mask.T
    else:
        phi_c = phi_coarse
        ortho_c = ortho_coarse
        resp = response_clean
        roi = roi_mask

    h, w = resp.shape
    hc, wc = phi_c.shape

    # Evaluate phi along coarse grid columns (x = 0..w-1 sampled every col_step)
    col_step = max(2, int(round(cell_ortho / 16.0)))
    xs_sub = np.arange(0, w, col_step, dtype=np.float64)
    if xs_sub[-1] != w - 1:
        xs_sub = np.append(xs_sub, float(w - 1))
    n_sub = xs_sub.size

    ys_full = np.arange(h, dtype=np.float64)
    yc_full = ys_full / step
    xc_sub = xs_sub / step

    # Interpolate phi(y, x_sub) of shape (h, n_sub)
    yy_m, xx_m = np.meshgrid(yc_full, xc_sub, indexing="ij")
    phi_slice = map_coordinates(phi_c, [yy_m, xx_m], order=1, mode="nearest")
    ortho_slice = map_coordinates(ortho_c, [yy_m, xx_m], order=1, mode="nearest")

    # Determine integer line indices n covered inside ROI
    roi_sub = roi[:, np.round(xs_sub).astype(np.int32)]
    phi_in_roi = phi_slice[roi_sub]
    if phi_in_roi.size == 0:
        return [], []
    n_min = int(np.floor(float(phi_in_roi.min())))
    n_max = int(np.ceil(float(phi_in_roi.max())))

    # Search corridor half-height around phase level curve
    radius = int(np.clip(round(0.22 * cell_main), 4, 24))
    deltas = np.arange(-radius, radius + 1, dtype=np.float64)

    # Mild horizontal smoothing of response along x before ridge tracking suppresses pixel noise
    k_blur_x = max(3, int(round(col_step * 1.5)) | 1)
    resp_smooth = cv2.GaussianBlur(resp, (k_blur_x, 3), sigmaX=max(1.0, col_step * 0.6), sigmaY=0.6)

    # Suppress orthogonal intersections during tracking so vertical lines don't disturb horizontal lock
    ortho_frac = np.abs(ortho_slice - np.round(ortho_slice))
    inter_suppress_thresh = max(0.08, min(0.18, 4.0 / max(cell_ortho, 20.0)))

    # First pass: extract raw initial & refined sub-pixel curves on xs_sub
    raw_init_curves: list[np.ndarray] = []
    raw_offsets: list[np.ndarray] = []
    raw_confs: list[np.ndarray] = []
    raw_in_roi: list[np.ndarray] = []
    raw_ns: list[int] = []

    xs_int = np.round(xs_sub).astype(np.int32)
    x_full = np.arange(w, dtype=np.float64)

    for n in range(n_min, n_max + 1):
        # Invert strictly increasing phi_slice[:, k] == n via vectorized linear interpolation
        y_init = np.empty(n_sub, dtype=np.float64)
        valid_col = np.zeros(n_sub, dtype=bool)
        for k in range(n_sub):
            col_phi = phi_slice[:, k]
            if col_phi[0] <= n <= col_phi[-1]:
                y_init[k] = float(np.interp(n, col_phi, ys_full))
                valid_col[k] = True
            elif col_phi[-1] <= n <= col_phi[0]:
                y_init[k] = float(np.interp(n, col_phi[::-1], ys_full[::-1]))
                valid_col[k] = True
            else:
                # Extrapolate slightly outside boundary using nearest edge slope
                if n < col_phi[0]:
                    slope = max((col_phi[min(10, h - 1)] - col_phi[0]) / max(1, min(10, h - 1)), 1e-4)
                    y_init[k] = (n - col_phi[0]) / slope
                else:
                    slope = max((col_phi[-1] - col_phi[max(0, h - 11)]) / max(1, min(10, h - 1)), 1e-4)
                    y_init[k] = (h - 1) + (n - col_phi[-1]) / slope

        y_int_clip = np.clip(np.round(y_init).astype(np.int32), 0, h - 1)
        in_roi_line = valid_col & roi[y_int_clip, xs_int]
        if np.count_nonzero(in_roi_line) < max(6, int(0.08 * n_sub)):
            continue

        # Sample corridor around y_init
        yy_corr = y_init[None, :] + deltas[:, None]
        xx_corr = np.broadcast_to(xs_sub[None, :], yy_corr.shape)
        corridor = map_coordinates(resp_smooth, [yy_corr, xx_corr], order=1, mode="constant", cval=0.0)

        # Suppress columns near orthogonal intersections or outside ROI
        ortho_at_line = ortho_frac[y_int_clip, np.arange(n_sub)]
        not_inter = ortho_at_line > inter_suppress_thresh
        usable = in_roi_line & not_inter

        # Normalize corridor mildly so Viterbi penalty is scale-consistent across pages
        pos_vals = corridor[:, usable]
        scale_c = float(np.percentile(pos_vals, 90.0)) if pos_vals.size > 20 else 0.05
        scale_c = max(scale_c, 0.02)
        corr_norm = corridor / scale_c
        corr_norm[:, ~usable] = 0.0

        # Weak centering prior keeps path centered through long ink/margin gaps
        center_prior = -0.015 * ((deltas / max(radius * 0.5, 1.0)) ** 2)[:, None]
        path = _viterbi_track_1d(corr_norm + center_prior, smooth_penalty=0.18, max_step=2)

        # Sub-pixel parabolic refinement along the tracked Viterbi ridge
        sub_off = np.zeros(n_sub, dtype=np.float64)
        conf = np.zeros(n_sub, dtype=np.float64)
        for k in range(n_sub):
            if not usable[k]:
                continue
            p = int(path[k])
            val_c = float(corridor[p, k])
            if val_c < 0.18 * scale_c:
                continue
            frac = 0.0
            if 1 <= p < corridor.shape[0] - 1:
                v_m, v_0, v_p = corridor[p - 1, k], corridor[p, k], corridor[p + 1, k]
                denom = v_m - 2.0 * v_0 + v_p
                if denom < -1e-7:
                    frac = float(np.clip(0.5 * (v_m - v_p) / denom, -0.5, 0.5))
            sub_off[k] = deltas[p] + frac
            # Peak sharpness relative to corridor median gives robust confidence
            bg_c = float(np.median(corridor[:, k]))
            conf[k] = max(0.0, (val_c - bg_c) / scale_c)

        # Check that this line actually has grid energy (skip phantom border lines)
        if np.count_nonzero(conf > 0.15) < max(5, int(0.06 * np.count_nonzero(in_roi_line))):
            continue

        # Smooth sub_off along x with a weighted smoothing spline (bridges handwriting seamlessly!)
        good_k = conf > 0.12
        if np.count_nonzero(good_k) >= 6:
            # Penalized spline: smoothing factor s scales with number of points so local ripples
            # are captured while ink noise cannot pull the curve off-line.
            w_fit = np.sqrt(conf[good_k])
            s_val = float(np.sum(w_fit * w_fit)) * 0.35
            try:
                spl = UnivariateSpline(xs_sub[good_k], sub_off[good_k], w=w_fit, k=3, s=s_val)
                smooth_off = np.clip(spl(xs_sub), -radius, radius)
            except Exception:
                smooth_off = np.interp(xs_sub, xs_sub[good_k], sub_off[good_k])
        else:
            smooth_off = np.full(n_sub, float(np.median(sub_off[good_k])) if np.any(good_k) else 0.0)

        raw_init_curves.append(y_init)
        raw_offsets.append(smooth_off)
        raw_confs.append(conf)
        raw_in_roi.append(in_roi_line)
        raw_ns.append(n)

    if not raw_init_curves:
        return [], []

    # Cross-line consistency check: if a single line is heavily occluded and its offset deviates
    # sharply from neighboring lines' offsets, pull low-confidence segments toward neighbor median.
    offsets_arr = np.asarray(raw_offsets, dtype=np.float64)   # (N_lines, n_sub)
    confs_arr = np.asarray(raw_confs, dtype=np.float64)
    n_lines = offsets_arr.shape[0]
    if n_lines >= 3:
        refined_offsets = offsets_arr.copy()
        for li in range(n_lines):
            nbrs = [j for j in (li - 2, li - 1, li + 1, li + 2) if 0 <= j < n_lines]
            nbr_med = np.median(offsets_arr[nbrs, :], axis=0)
            # Local line confidence smoothed along x over ~2 cells
            sig_c = max(2.0, 1.5 * cell_ortho / col_step)
            loc_conf = cv2.GaussianBlur(
                confs_arr[li : li + 1, :].astype(np.float32), (0, 0), sigmaX=sig_c
            )[0]
            # Blend smoothly toward neighbor offset when confidence is very low or jump is huge
            jump = np.abs(offsets_arr[li] - nbr_med)
            outlier = jump > max(3.5, 0.10 * cell_main)
            blend = np.clip(loc_conf / 0.35, 0.0, 1.0)
            blend = np.where(outlier & (loc_conf < 0.45), 0.15, blend)
            refined_offsets[li] = blend * offsets_arr[li] + (1.0 - blend) * nbr_med
        offsets_arr = refined_offsets

    # Upsample final curves & support masks to full resolution 0..w-1
    curves_out: list[np.ndarray] = []
    supports_out: list[np.ndarray] = []

    for li in range(n_lines):
        y_sub = raw_init_curves[li] + offsets_arr[li]
        y_full = np.interp(x_full, xs_sub, y_sub).astype(np.float32)

        # Build smooth support envelope in [0, 1]: 1 inside notebook paper ROI, smoothly 0 outside.
        yi_full = np.clip(np.round(y_full).astype(np.int32), 0, h - 1)
        in_bounds = (y_full >= 0.0) & (y_full <= h - 1.0)
        sup = (in_bounds & roi[yi_full, np.arange(w)]).astype(np.float32)

        # Smooth taper (e.g. 6 px) at sheet boundaries so lines never cut off harshly
        sup = cv2.GaussianBlur(sup[None, :], (13, 1), sigmaX=2.5)[0]
        sup[~in_bounds] = 0.0
        sup = np.clip(sup, 0.0, 1.0)

        curves_out.append(y_full)
        supports_out.append(sup)

    return curves_out, supports_out


def track_curved_grid(
    img_rgb_f: np.ndarray,
    paper_rgb_f: np.ndarray,
    roi_mask: np.ndarray,
    ink_mask: np.ndarray | None = None,
    approx_cell_px: float | None = None,
) -> GridTrackResult:
    """Detect and track sub-pixel curved horizontal and vertical grid lines."""
    response = build_grid_response(
        img_rgb_f, paper_rgb_f, roi_mask, ink_mask=ink_mask, approx_cell_px=approx_cell_px
    )

    glob = _estimate_global_vectors(response, roi_mask)
    if glob is None:
        return GridTrackResult(
            detected=False,
            cell_h=0.0,
            cell_v=0.0,
            snr_h=0.0,
            snr_v=0.0,
            h_lines=[],
            v_lines=[],
            h_support=[],
            v_support=[],
        )

    kh_global, kv_global, snr_h, snr_v = glob
    cell_h = float(1.0 / max(np.hypot(*kh_global), 1e-9))
    cell_v = float(1.0 / max(np.hypot(*kv_global), 1e-9))

    # Rebuild response with accurate line-matched top-hat kernel if first pass had unknown scale
    if approx_cell_px is None:
        response = build_grid_response(
            img_rgb_f,
            paper_rgb_f,
            roi_mask,
            ink_mask=ink_mask,
            approx_cell_px=0.5 * (cell_h + cell_v),
        )

    kh_x, kh_y, kv_x, kv_y, step = _estimate_local_k_fields(
        response, roi_mask, kh_global, kv_global
    )

    # Integrate wavevector fields -> globally smooth phase potentials
    v_coarse = _integrate_gradient_poisson(kh_x, kh_y, step)
    u_coarse = _integrate_gradient_poisson(kv_x, kv_y, step)

    # Remove residual cumulative drift via local complex circular phase unwrapping
    v_coarse = _correct_phase_drift(v_coarse, step, response, roi_mask, cell_h)
    u_coarse = _correct_phase_drift(u_coarse, step, response, roi_mask, cell_v)

    # Extract sub-pixel curves for both line families
    h_lines, h_support = _extract_family_curves(
        v_coarse, u_coarse, step, response, roi_mask, cell_h, cell_v, horizontal=True
    )
    v_lines, v_support = _extract_family_curves(
        u_coarse, v_coarse, step, response, roi_mask, cell_v, cell_h, horizontal=False
    )

    detected = len(h_lines) >= 4 and len(v_lines) >= 4
    return GridTrackResult(
        detected=detected,
        cell_h=cell_h,
        cell_v=cell_v,
        snr_h=snr_h,
        snr_v=snr_v,
        h_lines=h_lines,
        v_lines=v_lines,
        h_support=h_support,
        v_support=v_support,
        u_field=u_coarse,
        v_field=v_coarse,
    )
