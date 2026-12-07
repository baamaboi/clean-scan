"""Stage 1: PDF rasterization, spread splitting, border cropping, and page classification."""

from __future__ import annotations

import cv2
import numpy as np
import pypdfium2 as pdfium

from clean_scan.models import PageSide, PageType

_PDF_POINTS_PER_INCH = 72.0
_FPDF_PAGEOBJ_TEXT = 1
_FPDF_PAGEOBJ_IMAGE = 3
_ABNORMAL_PAGE_PT = 1008.0  # 14 inches at 72 pt/in


def _capped_render_scale(
    page: pdfium.PdfPage,
    dpi: int,
    *,
    split_spreads: bool,
) -> float:
    """Compute render scale, avoiding artificial upscaling on pixel-unit MediaBoxes."""
    w_pt, h_pt = page.get_size()
    scale = dpi / _PDF_POINTS_PER_INCH
    long_pt = max(w_pt, h_pt)
    if long_pt <= 0:
        return scale

    # Some scanned PDFs store pixel dimensions directly as 72-DPI points (e.g. 2052x3339 pt).
    if long_pt > _ABNORMAL_PAGE_PT:
        has_text = next(page.get_objects(filter=[_FPDF_PAGEOBJ_TEXT]), None) is not None
        if not has_text:
            max_img_w = 0
            max_img_h = 0
            for obj in page.get_objects(filter=[_FPDF_PAGEOBJ_IMAGE]):
                if isinstance(obj, pdfium.PdfImage):
                    iw, ih = obj.get_px_size()
                    max_img_w = max(max_img_w, iw)
                    max_img_h = max(max_img_h, ih)
            if max_img_w > 0 and max_img_h > 0:
                native_scale = max(max_img_w / w_pt, max_img_h / h_pt)
                scale = min(scale, native_scale)

    max_long_px = round((22.0 if split_spreads else 14.0) * dpi)
    if long_pt * scale > max_long_px:
        scale = max_long_px / long_pt
    return max(0.1, scale)


def rasterize_pdf_page(
    pdf_doc: pdfium.PdfDocument,
    page_index: int,
    dpi: int,
    *,
    split_spreads: bool = False,
) -> np.ndarray:
    """Rasterize a single PDF page via pypdfium2 directly to a BGR uint8 numpy array."""
    page = pdf_doc[page_index]
    bitmap: pdfium.PdfBitmap | None = None
    try:
        scale = _capped_render_scale(page, dpi, split_spreads=split_spreads)
        bitmap = page.render(scale=scale)
        arr = bitmap.to_numpy()
        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        if arr.shape[2] == 4:
            return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        return arr.copy()
    finally:
        if bitmap is not None:
            bitmap.close()
        page.close()


def split_spread(img_bgr: np.ndarray) -> list[tuple[PageSide, np.ndarray]]:
    """Split a two-page landscape spread along its vertical spine gutter.

    Returns ``[("left", left_img), ("right", right_img)]`` when ``w / h > 1.25``,
    otherwise ``[("full", img_bgr)]``.
    """
    h, w = img_bgr.shape[:2]
    if w <= 0 or h <= 0 or (w / float(h)) <= 1.25:
        return [("full", img_bgr)]

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    search_left = int(w * 0.42)
    search_right = int(w * 0.58)
    if search_right <= search_left + 4:
        split_x = w // 2
        return [("left", img_bgr[:, :split_x].copy()), ("right", img_bgr[:, split_x:].copy())]

    band = gray[:, search_left:search_right]
    # Vertical text/ink edges are high in text columns and minimal in the spine gutter.
    grad_x = np.abs(cv2.Sobel(band, cv2.CV_32F, 1, 0, ksize=3))
    col_energy = grad_x.mean(axis=0)
    sigma = max(3.0, w * 0.005)
    ksize = max(5, (int(sigma * 4) | 1))
    smoothed = cv2.GaussianBlur(col_energy.reshape(1, -1), (ksize, 1), sigma).ravel()

    # Slight center prior so wide blank areas still break cleanly near 50%.
    rel_pos = np.linspace(-1.0, 1.0, len(smoothed), dtype=np.float32)
    center_penalty = 0.05 * float(np.max(smoothed) + 1e-5) * (rel_pos**2)
    split_x = search_left + int(np.argmin(smoothed + center_penalty))

    return [("left", img_bgr[:, :split_x].copy()), ("right", img_bgr[:, split_x:].copy())]


def crop_black_borders(img_bgr: np.ndarray) -> np.ndarray:
    """Deterministically crop dark scanner-edge borders using connected components."""
    h, w = img_bgr.shape[:2]
    if h < 16 or w < 16:
        return img_bgr

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    bg_level = float(np.percentile(gray, 75))
    dark_thresh = min(65.0, max(25.0, bg_level * 0.35))
    dark_mask = (gray < dark_thresh).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark_mask, connectivity=8)
    border_mask = np.zeros_like(dark_mask)

    for label in range(1, num_labels):
        x, y, cw, ch, area = (int(v) for v in stats[label])
        touches_edge = x == 0 or y == 0 or (x + cw) >= w or (y + ch) >= h
        if not touches_edge:
            continue
        # Require substantial span along an edge so interior text touching a margin isn't treated as frame.
        long_span = cw >= int(0.25 * w) or ch >= int(0.25 * h)
        dense_strip = area >= int(0.004 * w * h)
        if long_span and dense_strip:
            border_mask[labels == label] = 1

    if not np.any(border_mask):
        return img_bgr

    # Trim inward up to 18% per side wherever rows/columns are dominated by border components.
    max_trim_y = int(0.18 * h)
    max_trim_x = int(0.18 * w)
    row_frac = border_mask.mean(axis=1)
    col_frac = border_mask.mean(axis=0)

    top = 0
    while top < max_trim_y and row_frac[top] > 0.55:
        top += 1

    bottom = h
    while (h - bottom) < max_trim_y and bottom > top + 16 and row_frac[bottom - 1] > 0.55:
        bottom -= 1

    left = 0
    while left < max_trim_x and col_frac[left] > 0.55:
        left += 1

    right = w
    while (w - right) < max_trim_x and right > left + 16 and col_frac[right - 1] > 0.55:
        right -= 1

    if (bottom - top) < int(0.5 * h) or (right - left) < int(0.5 * w):
        return img_bgr
    return img_bgr[top:bottom, left:right].copy()


def classify_page(img_bgr: np.ndarray) -> PageType:
    """Tag a page as ``blank``, ``text``, ``mixed``, or ``plate``."""
    h, w = img_bgr.shape[:2]
    if h == 0 or w == 0:
        return "blank"

    # Downsample for fast, consistent classification independent of DPI.
    scale = min(1.0, 800.0 / max(h, w))
    small = cv2.resize(img_bgr, (max(1, int(w * scale)), max(1, int(h * scale))))
    sh, sw = small.shape[:2]

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    paper_bg = float(np.percentile(gray, 85))
    bg_est = cv2.medianBlur(gray, 31)
    diff = cv2.subtract(bg_est, gray)
    ink_mask = ((diff > 22) | (gray < min(210.0, paper_bg - 28.0))).astype(np.uint8)
    ink_ratio = float(ink_mask.mean())

    # Check high-contrast content variance in case of light-on-dark or low-contrast plates.
    grad = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    edge_ratio = float((np.abs(grad) > 35.0).mean())
    if ink_ratio < 0.002 and edge_ratio < 0.003:
        return "blank"

    color_ratio = float((hsv[:, :, 1] > 40).mean())

    # Detect large connected regions (illustrations, halftones, photos).
    region_mask = ((ink_mask > 0) | (hsv[:, :, 1] > 35)).astype(np.uint8)
    closed = cv2.morphologyEx(region_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    num_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)

    large_area = 0
    total_area = float(sw * sh)
    for label in range(1, num_labels):
        _, _, cw, ch, area = (int(v) for v in stats[label])
        if (cw >= int(0.14 * sw) and ch >= int(0.10 * sh)) or (
            area >= int(0.02 * total_area) and min(cw, ch) >= int(0.06 * min(sw, sh))
        ):
            large_area += area

    large_frac = large_area / total_area
    if large_frac > 0.35 or (color_ratio > 0.25 and large_frac > 0.12):
        return "plate"
    if large_frac > 0.03 or color_ratio > 0.04:
        return "mixed"
    return "text"
