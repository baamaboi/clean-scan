"""Stage 2: Deterministic deskewing and conditional DocRes dewarping."""

from __future__ import annotations

import cv2
import numpy as np

from clean_scan.docres.engine import DocResEngine
from clean_scan.models import DewarpMode, PageMetadata


def estimate_skew_angle(img_bgr: np.ndarray, max_angle: float = 5.0) -> float:
    """Estimate page skew angle in degrees within ``[-max_angle, +max_angle]``.

    Uses coarse-to-fine horizontal projection profile variance on background-normalized
    foreground ink.
    """
    h, w = img_bgr.shape[:2]
    if h < 32 or w < 32:
        return 0.0

    scale = min(1.0, 720.0 / max(h, w))
    small = cv2.resize(img_bgr, (max(1, int(w * scale)), max(1, int(h * scale))))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    bg = cv2.medianBlur(gray, 25)
    diff = cv2.subtract(bg, gray)
    _, binary = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(binary > 0) < 0.002:
        return 0.0

    sh, sw = binary.shape
    center = (sw / 2.0, sh / 2.0)

    def _score(angle: float) -> float:
        rot = cv2.getRotationMatrix2D(center, angle, 1.0)
        warped = cv2.warpAffine(binary, rot, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=(0,))
        row_sums = warped.sum(axis=1, dtype=np.float64)
        return float(np.var(row_sums))

    coarse_angles = np.linspace(-max_angle, max_angle, 21)
    best_angle = max(coarse_angles, key=lambda a: _score(float(a)))

    fine_low = max(-max_angle, float(best_angle) - 0.6)
    fine_high = min(max_angle, float(best_angle) + 0.6)
    fine_angles = np.linspace(fine_low, fine_high, 13)
    best_fine = float(max(fine_angles, key=lambda a: _score(float(a))))

    return 0.0 if abs(best_fine) < 0.15 else best_fine


def deskew_image(img_bgr: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate ``img_bgr`` by ``angle_deg`` with bicubic interpolation and white padding."""
    if abs(angle_deg) < 0.15:
        return img_bgr
    h, w = img_bgr.shape[:2]
    rot = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(
        img_bgr,
        rot,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


AUTO_DEWARP_THRESHOLD = 0.008


def estimate_page_curvature(img_bgr: np.ndarray) -> float:
    """Estimate nonlinear text-line bow across horizontal lines (normalized by height).

    Fits a straight line ``y = a*x + b`` per wide text-line component across horizontal
    slices so flat asymmetric layouts (tables of contents, two-column pages) and residual
    page skew yield near-zero curvature while curved book-spine lines stand out.
    """
    h, w = img_bgr.shape[:2]
    if h < 64 or w < 64:
        return 0.0

    scale = min(1.0, 640.0 / max(h, w))
    small = cv2.resize(img_bgr, (max(1, int(w * scale)), max(1, int(h * scale))))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    bg = cv2.medianBlur(gray, 25)
    diff = cv2.subtract(bg, gray)
    ink = (diff > 20).astype(np.uint8)
    if float(ink.mean()) < 0.005:
        return 0.0

    sh, sw = ink.shape
    bridge_w = max(11, sw // 18)
    line_mask = cv2.dilate(ink, np.ones((1, bridge_w), np.uint8))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(line_mask, connectivity=8)

    line_curvatures: list[float] = []
    min_line_w = int(0.35 * sw)
    max_line_h = int(0.12 * sh)

    for lbl in range(1, num_labels):
        x, y, cw, ch, _area = (int(v) for v in stats[lbl])
        if cw < min_line_w or ch > max_line_h or ch < 2:
            continue
        roi_ink = ink[y : y + ch, x : x + cw] & (labels[y : y + ch, x : x + cw] == lbl)
        xs_list: list[float] = []
        ys_list: list[float] = []
        n_slices = 6
        slice_w = cw // n_slices
        if slice_w < 4:
            continue
        for s in range(n_slices):
            sx0 = s * slice_w
            sx1 = cw if s == n_slices - 1 else (s + 1) * slice_w
            sub = roi_ink[:, sx0:sx1]
            pts_y = np.where(sub > 0)[0]
            if len(pts_y) >= 3:
                xs_list.append((sx0 + sx1) * 0.5)
                ys_list.append(float(pts_y.mean()))
        if len(xs_list) >= 4:
            xs_arr = np.array(xs_list, dtype=np.float64)
            ys_arr = np.array(ys_list, dtype=np.float64)
            coeffs = np.polyfit(xs_arr, ys_arr, 1)
            residuals = ys_arr - np.polyval(coeffs, xs_arr)
            line_curvatures.append(float(residuals.max() - residuals.min()) / float(sh))

    if len(line_curvatures) < 3:
        return 0.0
    return float(np.median(line_curvatures))


def correct_geometry(
    img_bgr: np.ndarray,
    meta: PageMetadata,
    dewarp_mode: DewarpMode,
    engine: DocResEngine | None = None,
) -> np.ndarray:
    """Apply deskewing and conditional DocRes dewarping to ``img_bgr``."""
    if meta.page_type == "blank":
        return img_bgr

    angle = estimate_skew_angle(img_bgr)
    meta.skew_angle = angle
    out = deskew_image(img_bgr, angle)

    should_dewarp = False
    if dewarp_mode == "on":
        should_dewarp = True
    elif dewarp_mode == "auto":
        should_dewarp = estimate_page_curvature(out) > AUTO_DEWARP_THRESHOLD

    if should_dewarp:
        if engine is None:
            raise ValueError("DocResEngine is required when dewarping is triggered.")
        out = engine.dewarp(out)
        meta.dewarped = True

    return out
