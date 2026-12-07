"""Stage 4: Layout segmentation, Sauvola/DocRes binarization, despeckling, and graphics preservation."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from clean_scan.models import BinarizeMode, PageMetadata


def compute_graphics_mask(img_bgr: np.ndarray) -> np.ndarray:
    """Detect illustration/photo regions and return a uint8 mask (255 = graphics, 0 = text/bg)."""
    h, w = img_bgr.shape[:2]
    if h < 32 or w < 32:
        return np.zeros((h, w), dtype=np.uint8)

    scale = min(1.0, 600.0 / max(h, w))
    sw, sh = max(1, int(w * scale)), max(1, int(h * scale))
    small = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    paper_bg = float(np.percentile(gray, 85))

    # Midtone/solid regions or saturated color indicate figures/photos rather than crisp B&W text.
    non_white = (gray < min(215.0, paper_bg - 25.0)) | (hsv[:, :, 1] > 35)
    mask_small = non_white.astype(np.uint8)
    mask_small = cv2.morphologyEx(mask_small, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_small, connectivity=8)
    gfx_small = np.zeros_like(mask_small)
    total_area = float(sw * sh)

    for label in range(1, num_labels):
        x, y, cw, ch, area = (int(v) for v in stats[label])
        box_area = max(1, cw * ch)
        fill_density = area / float(box_area)
        is_large_2d = (cw >= int(0.14 * sw) and ch >= int(0.10 * sh)) or (
            area >= int(0.02 * total_area) and min(cw, ch) >= int(0.08 * min(sw, sh))
        )
        roi_sat = float((hsv[y : y + ch, x : x + cw, 1] > 35).mean())
        if is_large_2d and (fill_density > 0.45 or roi_sat > 0.12):
            gfx_small[labels == label] = 255

    if not np.any(gfx_small):
        return np.zeros((h, w), dtype=np.uint8)

    gfx_small = cv2.dilate(gfx_small, np.ones((7, 7), np.uint8), iterations=1)
    gfx_full = cv2.resize(gfx_small, (w, h), interpolation=cv2.INTER_NEAREST)
    return np.where(gfx_full > 127, 255, 0).astype(np.uint8)


def despeckle_binary(binary_255: np.ndarray, max_dust_area: int = 3) -> np.ndarray:
    """Remove isolated 1-3 px dark noise specks from a 0/255 binary image (0=ink, 255=bg)."""
    if max_dust_area <= 0:
        return binary_255

    ink_mask = (binary_255 == 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink_mask, connectivity=8)
    if num_labels <= 1:
        return binary_255

    areas = stats[:, cv2.CC_STAT_AREA]
    dust_labels = np.where((np.arange(num_labels) > 0) & (areas <= max_dust_area))[0]
    if len(dust_labels) == 0:
        return binary_255

    cleaned = binary_255.copy()
    dust_lookup = np.zeros(num_labels, dtype=bool)
    dust_lookup[dust_labels] = True
    cleaned[dust_lookup[labels]] = 255
    return cleaned


def sauvola_threshold(
    gray: np.ndarray,
    window_size: int,
    k: float = 0.2,
    r: float = 127.5,
) -> np.ndarray:
    """Compute Sauvola local threshold map using OpenCV float32 box filters."""
    g32 = gray.astype(np.float32)
    ksize = (window_size, window_size)
    mean = cv2.boxFilter(g32, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)
    sq_mean = cv2.boxFilter(g32 * g32, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)
    variance = sq_mean
    variance -= mean * mean
    np.maximum(variance, 0.0, out=variance)
    std = np.sqrt(variance, out=variance)
    # T = mean * (1 + k * (std / r - 1)) computed in-place into mean
    std /= r
    std -= 1.0
    std *= k
    std += 1.0
    mean *= std
    return mean


def sauvola_binarize(img_bgr: np.ndarray, dpi: int = 300) -> np.ndarray:
    """Binarize a BGR page image using Sauvola local thresholding + dust despeckling."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    window_size = max(15, int(dpi * 0.12) | 1)
    thresh = sauvola_threshold(gray, window_size=window_size, k=0.2)
    binary = np.where(gray > thresh, 255, 0).astype(np.uint8)
    max_dust = max(2, int((dpi / 300.0) ** 2 * 3))
    return despeckle_binary(binary, max_dust_area=max_dust)


def normalize_graphics(img_bgr: np.ndarray, gamma: float = 0.95) -> np.ndarray:
    """Apply gentle contrast and gamma normalization for preserved graphics/plate regions."""
    arr = img_bgr.astype(np.float32)
    lo = float(np.percentile(arr, 0.5))
    hi = float(np.percentile(arr, 99.5))
    if hi > lo + 1.0:
        arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    else:
        arr = np.clip(arr / 255.0, 0.0, 1.0)
    if abs(gamma - 1.0) > 1e-3:
        arr = np.power(arr, gamma)
    return np.clip(arr * 255.0, 0, 255).astype(np.uint8)


def segment_and_binarize(
    img_bgr: np.ndarray,
    meta: PageMetadata,
    binarize_mode: BinarizeMode,
    *,
    dpi: int = 300,
    docres_binarize_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, bool]:
    """Run layout segmentation and text/graphics track processing.

    Returns ``(output_image, is_binary)`` where ``output_image`` is 2D uint8 (0/255)
    when ``is_binary`` is True, or 3D BGR uint8 when False.
    """
    h, w = img_bgr.shape[:2]

    if meta.page_type == "blank":
        if binarize_mode == "off":
            return np.full((h, w, 3), 255, dtype=np.uint8), False
        return np.full((h, w), 255, dtype=np.uint8), True

    if binarize_mode == "off" or meta.page_type == "plate":
        return normalize_graphics(img_bgr), False

    if binarize_mode == "docres":
        if docres_binarize_fn is None:
            raise ValueError("docres_binarize_fn is required when binarize='docres'")
        binary = docres_binarize_fn(img_bgr)
        max_dust = max(2, int((dpi / 300.0) ** 2 * 3))
        return despeckle_binary(binary, max_dust_area=max_dust), True

    if binarize_mode == "sauvola" or meta.page_type == "text":
        return sauvola_binarize(img_bgr, dpi=dpi), True

    # Mixed content: 1-bit crisp text composited with normalized continuous-tone graphics.
    gfx_mask = compute_graphics_mask(img_bgr)
    if not np.any(gfx_mask):
        return sauvola_binarize(img_bgr, dpi=dpi), True

    text_bin = sauvola_binarize(img_bgr, dpi=dpi)
    composited = normalize_graphics(img_bgr)
    text_mask = gfx_mask == 0
    composited[text_mask] = text_bin[text_mask, None]
    return composited, False
