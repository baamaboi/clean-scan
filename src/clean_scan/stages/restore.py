"""Stage 3: Hybrid frequency-split restoration with pluggable Restorer interface."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import cv2
import numpy as np

from clean_scan.docres.engine import DocResEngine
from clean_scan.models import DeblurMode

DEFAULT_DEBLUR_THRESHOLD = 8000.0


class Restorer(Protocol):
    """Pluggable interface for neural document restoration models."""

    def restore_global_illumination(self, img_bgr: np.ndarray) -> np.ndarray:
        """Estimate and remove low-frequency shadows and yellowing at full resolution."""
        ...

    def restore_tiles(self, tiles_bgr: list[np.ndarray]) -> list[np.ndarray]:
        """Restore a batch of overlapping high-resolution BGR tiles."""
        ...


class DocResRestorer:
    """Default ``Restorer`` implementation backed by ``DocResEngine``."""

    def __init__(self, engine: DocResEngine, batch_size: int = 2) -> None:
        self.engine = engine
        self.batch_size = batch_size

    def restore_global_illumination(self, img_bgr: np.ndarray) -> np.ndarray:
        """Downscale to ~1024px, estimate illumination via DocRes, and divide out smoothly."""
        h, w = img_bgr.shape[:2]
        long_edge = max(h, w)
        if long_edge > 1024:
            scale = 1024.0 / float(long_edge)
            low_w = max(8, (int(w * scale) // 8) * 8)
            low_h = max(8, (int(h * scale) // 8) * 8)
            low_in = cv2.resize(img_bgr, (low_w, low_h), interpolation=cv2.INTER_AREA)
        else:
            low_in = img_bgr

        # Run DocRes deshadowing/appearance at low resolution to estimate clean background illumination.
        low_restored = self.engine.deshadow(low_in)
        low_restored_safe = low_restored.astype(np.float32)
        np.maximum(low_restored_safe, 1.0, out=low_restored_safe)
        ratio = low_in.astype(np.float32)
        ratio /= low_restored_safe

        # Smooth heavily so only low-frequency shadow/yellowing remains; preserve sharp text.
        blur_sigma = max(3.0, min(low_in.shape[:2]) * 0.015)
        ksize = max(5, (int(blur_sigma * 4) | 1))
        ratio_smooth = cv2.GaussianBlur(ratio, (ksize, ksize), blur_sigma)

        illum_full = cv2.resize(ratio_smooth, (w, h), interpolation=cv2.INTER_CUBIC)
        np.maximum(illum_full, 0.25, out=illum_full)
        corrected = img_bgr.astype(np.float32)
        corrected /= illum_full
        np.clip(corrected, 0.0, 255.0, out=corrected)
        return corrected.astype(np.uint8)

    def restore_tiles(self, tiles_bgr: list[np.ndarray]) -> list[np.ndarray]:
        """Run batched DocRes appearance enhancement on overlapping tiles."""
        return self.engine.restore_tiles_batch(
            tiles_bgr, task="appearance", batch_size=self.batch_size
        )


def hann_window_2d(height: int, width: int) -> np.ndarray:
    """Create a 2D raised-cosine (Hann) blending window strictly positive in the interior."""
    wy = np.hanning(height + 2)[1:-1]
    wx = np.hanning(width + 2)[1:-1]
    win = np.outer(wy, wx).astype(np.float32)
    return np.maximum(win, 1e-3)


def compute_tile_boxes(
    height: int,
    width: int,
    tile_size: int = 512,
    tile_overlap: int = 64,
) -> list[tuple[int, int, int, int]]:
    """Compute ``(y0, y1, x0, x1)`` tile boxes covering the full image with overlap."""
    if tile_size <= tile_overlap:
        raise ValueError("tile_size must be greater than tile_overlap")
    stride = tile_size - tile_overlap

    y_starts = _axis_starts(height, tile_size, stride)
    x_starts = _axis_starts(width, tile_size, stride)

    boxes: list[tuple[int, int, int, int]] = []
    for y0 in y_starts:
        y1 = min(height, y0 + tile_size)
        for x0 in x_starts:
            x1 = min(width, x0 + tile_size)
            boxes.append((y0, y1, x0, x1))
    return boxes


def _axis_starts(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    last = length - tile_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def blend_tiles(
    height: int,
    width: int,
    boxes: list[tuple[int, int, int, int]],
    restored_tiles: list[np.ndarray],
) -> np.ndarray:
    """Reconstruct a full image from overlapping restored tiles via 2D Hann blending."""
    accum = np.zeros((height, width, 3), dtype=np.float32)
    weights = np.zeros((height, width, 1), dtype=np.float32)

    window_cache: dict[tuple[int, int], np.ndarray] = {}
    for (y0, y1, x0, x1), tile in zip(boxes, restored_tiles, strict=True):
        th, tw = y1 - y0, x1 - x0
        win = window_cache.get((th, tw))
        if win is None:
            win = hann_window_2d(th, tw)[:, :, None]
            window_cache[(th, tw)] = win
        accum[y0:y1, x0:x1] += tile.astype(np.float32) * win
        weights[y0:y1, x0:x1] += win

    blended = accum / np.maximum(weights, 1e-6)
    return np.clip(blended, 0, 255).astype(np.uint8)


def is_tile_dirty(
    tile_bgr: np.ndarray,
    *,
    midtone_thresh: float = 0.015,
    chroma_thresh: float = 0.01,
) -> bool:
    """Return True if a tile likely has stains, foxing, yellowing, or bleed-through.

    Clean white paper + crisp neutral ink tiles (including anti-aliased glyph edges)
    have minimal chromatic spread and a low fraction of mid-tone smudge pixels.
    """
    if tile_bgr.size == 0:
        return False

    # Subsample by 2x for fast vectorized check without missing stains/foxing (>2px).
    sub = tile_bgr[::2, ::2]
    b = sub[:, :, 0]
    g = sub[:, :, 1]
    r = sub[:, :, 2]

    max_c = np.maximum(np.maximum(b, g), r)
    min_c = np.minimum(np.minimum(b, g), r)
    chroma = max_c - min_c
    chroma_frac = float(np.mean(chroma > 22))
    if chroma_frac >= chroma_thresh:
        return True

    # Mid-tones between dark ink (<140) and clean paper (>=225) indicate smudges/bleed-through.
    gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
    midtone_frac = float(np.mean((gray >= 140) & (gray < 225)))
    return midtone_frac >= midtone_thresh


def hybrid_restore(
    img_bgr: np.ndarray,
    restorer: Restorer,
    *,
    tile_size: int = 512,
    tile_overlap: int = 64,
    tile_batch_fn: Callable[[list[np.ndarray]], list[np.ndarray]] | None = None,
    gate_clean_tiles: bool = True,
) -> np.ndarray:
    """Run global low-frequency illumination removal + local Hann-blended tile restoration."""
    illum_corrected = restorer.restore_global_illumination(img_bgr)
    h, w = illum_corrected.shape[:2]
    boxes = compute_tile_boxes(h, w, tile_size=tile_size, tile_overlap=tile_overlap)
    tiles = [illum_corrected[y0:y1, x0:x1] for y0, y1, x0, x1 in boxes]

    infer_fn = tile_batch_fn or restorer.restore_tiles
    if not gate_clean_tiles:
        restored_tiles = infer_fn(tiles)
        return blend_tiles(h, w, boxes, restored_tiles)

    dirty_indices = [idx for idx, tile in enumerate(tiles) if is_tile_dirty(tile)]
    if not dirty_indices:
        return illum_corrected

    dirty_tiles = [tiles[idx] for idx in dirty_indices]
    restored_dirty = infer_fn(dirty_tiles)
    if len(restored_dirty) != len(dirty_indices):
        raise ValueError("Restorer returned mismatched number of restored tiles.")

    merged_tiles = list(tiles)
    for idx, restored_tile in zip(dirty_indices, restored_dirty, strict=True):
        merged_tiles[idx] = restored_tile

    return blend_tiles(h, w, boxes, merged_tiles)


def estimate_blur_score(img_bgr: np.ndarray) -> float:
    """Estimate text sharpness via native-scale Laplacian variance on ink-bearing regions."""
    if img_bgr.size == 0:
        return 0.0

    h, w = img_bgr.shape[:2]
    # Sample a central 1024x1024 crop without resizing so optical blur radius is preserved.
    if h > 1024 or w > 1024:
        cy, cx = h // 2, w // 2
        y0 = max(0, cy - 512)
        x0 = max(0, cx - 512)
        roi = img_bgr[y0 : min(h, y0 + 1024), x0 : min(w, x0 + 1024)]
    else:
        roi = img_bgr

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    paper_bg = float(np.percentile(gray, 85))
    ink_thresh = max(30.0, paper_bg - 25.0)
    ink_mask = (gray < ink_thresh).astype(np.uint8)
    # Dilate slightly so stroke boundary transitions dominate over flat interior ink.
    ink_mask = cv2.dilate(ink_mask, np.ones((5, 5), np.uint8), iterations=1)

    lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F, ksize=3)
    region = lap[ink_mask > 0]
    if region.size >= 32:
        return float(np.var(region))
    return float(np.var(lap))


def _has_ink(tile_bgr: np.ndarray) -> bool:
    gray = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2GRAY) if tile_bgr.ndim == 3 else tile_bgr
    paper_bg = float(np.percentile(gray, 85))
    return float(np.mean(gray < max(30.0, paper_bg - 25.0))) >= 0.002


def maybe_deblur_image(
    img_bgr: np.ndarray,
    engine: DocResEngine | None,
    *,
    deblur_mode: DeblurMode = "auto",
    tile_size: int = 512,
    tile_overlap: int = 64,
    blur_threshold: float = DEFAULT_DEBLUR_THRESHOLD,
) -> tuple[np.ndarray, bool]:
    """Conditionally run tiled DocRes deblurring when enabled or blur score is below threshold."""
    if deblur_mode == "off" or engine is None or img_bgr.size == 0:
        return img_bgr, False

    if deblur_mode == "auto" and estimate_blur_score(img_bgr) >= blur_threshold:
        # Still allow per-tile deblur if local regions are blurry? Wait: check page first;
        # if whole page is sharp, skip overhead cleanly; otherwise run per-tile gating.
        return img_bgr, False

    h, w = img_bgr.shape[:2]
    boxes = compute_tile_boxes(h, w, tile_size=tile_size, tile_overlap=tile_overlap)
    tiles = [img_bgr[y0:y1, x0:x1] for y0, y1, x0, x1 in boxes]

    target_indices = [
        idx
        for idx, tile in enumerate(tiles)
        if _has_ink(tile) and (deblur_mode == "on" or estimate_blur_score(tile) < blur_threshold)
    ]
    if not target_indices:
        return img_bgr, False

    selected_tiles = [tiles[idx] for idx in target_indices]
    deblurred_tiles = engine.restore_tiles_batch(selected_tiles, task="deblurring")
    if len(deblurred_tiles) != len(target_indices):
        raise ValueError("DocResEngine returned mismatched number of deblurred tiles.")

    merged = list(tiles)
    for idx, tile_out in zip(target_indices, deblurred_tiles, strict=True):
        merged[idx] = tile_out

    return blend_tiles(h, w, boxes, merged), True
