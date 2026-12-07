"""Stage 5: Two-pass canonical white canvas normalization with consistent scale."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from clean_scan.models import PageMetadata, PipelineConfig


@dataclass(frozen=True, slots=True)
class CanonicalCanvas:
    """Book-wide canonical page dimensions and margin offsets in pixels."""

    content_width: int
    content_height: int
    canvas_width: int
    canvas_height: int
    margin_px: int
    gutter_px: int
    base_dpi: int = 0


def measure_content_bbox(
    img: np.ndarray,
    *,
    already_despeckled: bool = False,
) -> tuple[int, int, int, int]:
    """Measure the tight ``(x, y, w, h)`` bounding box of non-white content."""
    if img.size == 0:
        return (0, 0, 0, 0)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    fg = gray < 245
    if not np.any(fg):
        return (0, 0, 0, 0)

    if already_despeckled:
        row_has = np.flatnonzero(np.any(fg, axis=1))
        col_has = np.flatnonzero(np.any(fg, axis=0))
        y0, y1 = int(row_has[0]), int(row_has[-1]) + 1
        x0, x1 = int(col_has[0]), int(col_has[-1]) + 1
        return (x0, y0, x1 - x0, y1 - y0)

    # Filter isolated 1-pixel speckles directly via component stats without building full masks.
    fg_u8 = fg.astype(np.uint8)
    num_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
    if num_labels > 1:
        comp_stats = stats[1:]
        valid_stats = comp_stats[comp_stats[:, cv2.CC_STAT_AREA] >= 2]
        if len(valid_stats) > 0:
            x0 = int(valid_stats[:, cv2.CC_STAT_LEFT].min())
            y0 = int(valid_stats[:, cv2.CC_STAT_TOP].min())
            x1 = int((valid_stats[:, cv2.CC_STAT_LEFT] + valid_stats[:, cv2.CC_STAT_WIDTH]).max())
            y1 = int((valid_stats[:, cv2.CC_STAT_TOP] + valid_stats[:, cv2.CC_STAT_HEIGHT]).max())
            return (x0, y0, x1 - x0, y1 - y0)

    row_has = np.flatnonzero(np.any(fg, axis=1))
    col_has = np.flatnonzero(np.any(fg, axis=0))
    y0, y1 = int(row_has[0]), int(row_has[-1]) + 1
    x0, x1 = int(col_has[0]), int(col_has[-1]) + 1
    return (x0, y0, x1 - x0, y1 - y0)


def _page_scale(meta: PageMetadata, base_dpi: int) -> float:
    if base_dpi <= 0 or meta.effective_dpi <= 0:
        return 1.0
    return meta.effective_dpi / float(base_dpi)


def compute_canonical_canvas(
    metas: list[PageMetadata],
    config: PipelineConfig,
) -> CanonicalCanvas:
    """Pass 1: Compute canonical canvas from 95th-percentile book content dimensions."""
    margin_px = max(0, round(config.margins * config.dpi))
    gutter_px = max(0, round(config.effective_gutter_margin * config.dpi))

    non_blank_dims = [
        (
            m.content_bbox[2] / _page_scale(m, config.dpi),
            m.content_bbox[3] / _page_scale(m, config.dpi),
        )
        for m in metas
        if m.page_type != "blank" and m.content_bbox[2] > 0 and m.content_bbox[3] > 0
    ]

    if non_blank_dims:
        widths = np.array([d[0] for d in non_blank_dims], dtype=np.float64)
        heights = np.array([d[1] for d in non_blank_dims], dtype=np.float64)
        content_w = max(1, int(np.ceil(np.percentile(widths, 95))))
        content_h = max(1, int(np.ceil(np.percentile(heights, 95))))
    else:
        fallback_w = max(
            (round(m.width_px / _page_scale(m, config.dpi)) for m in metas if m.width_px > 0),
            default=round(8.5 * config.dpi),
        )
        fallback_h = max(
            (round(m.height_px / _page_scale(m, config.dpi)) for m in metas if m.height_px > 0),
            default=round(11.0 * config.dpi),
        )
        content_w = max(1, fallback_w - margin_px - gutter_px)
        content_h = max(1, fallback_h - 2 * margin_px)

    return CanonicalCanvas(
        content_width=content_w,
        content_height=content_h,
        canvas_width=gutter_px + content_w + margin_px,
        canvas_height=margin_px + content_h + margin_px,
        margin_px=margin_px,
        gutter_px=gutter_px,
        base_dpi=config.dpi,
    )


def place_on_canvas(
    img: np.ndarray,
    meta: PageMetadata,
    canvas: CanonicalCanvas,
) -> np.ndarray:
    """Pass 2: Place page content onto a pure-white canonical canvas at 1:1 physical scale."""
    scale = _page_scale(meta, canvas.base_dpi)
    target_canvas_w = max(1, round(canvas.canvas_width * scale))
    target_canvas_h = max(1, round(canvas.canvas_height * scale))
    target_content_w = max(1, round(canvas.content_width * scale))
    target_content_h = max(1, round(canvas.content_height * scale))
    target_margin_px = round(canvas.margin_px * scale)
    target_gutter_px = round(canvas.gutter_px * scale)

    is_gray = img.ndim == 2
    if is_gray:
        out = np.full((target_canvas_h, target_canvas_w), 255, dtype=np.uint8)
    else:
        out = np.full((target_canvas_h, target_canvas_w, 3), 255, dtype=np.uint8)

    x, y, cw, ch = meta.content_bbox
    if meta.page_type == "blank" or cw <= 0 or ch <= 0:
        return out

    crop = img[y : y + ch, x : x + cw]

    # Never stretch short pages; only shrink proportionally if an outlier exceeds the 95th-pct box.
    if cw > target_content_w or ch > target_content_h:
        shrink = min(target_content_w / float(cw), target_content_h / float(ch))
        new_w = max(1, round(cw * shrink))
        new_h = max(1, round(ch * shrink))
        interp = cv2.INTER_NEAREST if is_gray else cv2.INTER_AREA
        crop = cv2.resize(crop, (new_w, new_h), interpolation=interp)
        cw, ch = new_w, new_h

    # Odd 1-based pages (even 0-based index) place inner gutter on the left; even pages on right.
    is_odd_page = (meta.page_index % 2) == 0
    if target_gutter_px == target_margin_px:
        # Symmetric margins: center horizontally within the printable box, align top.
        x_offset = target_margin_px + max(0, (target_content_w - cw) // 2)
    elif is_odd_page:
        x_offset = target_gutter_px
    else:
        x_offset = target_canvas_w - target_gutter_px - cw

    y_offset = target_margin_px
    x_offset = max(0, min(x_offset, target_canvas_w - cw))
    y_offset = max(0, min(y_offset, target_canvas_h - ch))

    out[y_offset : y_offset + ch, x_offset : x_offset + cw] = crop
    return out
