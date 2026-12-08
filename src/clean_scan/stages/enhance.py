"""Optional neural super-resolution via spandrel (GPU-only tiled enhancement)."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from clean_scan.docres.engine import resolve_device
from clean_scan.models import PageType
from clean_scan.stages.restore import blend_tiles, compute_tile_boxes
from clean_scan.stages.segment import compute_graphics_mask


def _import_spandrel() -> Any:
    try:
        return importlib.import_module("spandrel")
    except ImportError as exc:
        raise ValueError(
            "Optional 'spandrel' dependency is required for neural super-resolution. "
            "Install it with: uv sync --extra sr (or pip install 'clean-scan[sr]')."
        ) from exc


class SpandrelEnhancer:
    """Tiled, FP16-safe neural super-resolution wrapper backed by ``spandrel``."""

    def __init__(
        self,
        model_path: Path,
        *,
        device: str | torch.device | None = None,
    ) -> None:
        spandrel = _import_spandrel()
        if not model_path.is_file():
            raise ValueError(f"Super-resolution model file not found: {model_path}")

        self.model_path = model_path
        self.device = resolve_device(device)
        loader = spandrel.ModelLoader(device=self.device)
        self.descriptor = loader.load_from_file(model_path)
        self.model = self.descriptor.model
        self.model.eval()

        self.scale: int = max(1, int(getattr(self.descriptor, "scale", 1)))
        self.input_channels: int = int(getattr(self.descriptor, "input_channels", 3))
        self.size_requirements = getattr(self.descriptor, "size_requirements", None)
        supports_half = bool(getattr(self.descriptor, "supports_half", False))
        self._use_half = self.device.type == "cuda" and supports_half
        if self._use_half:
            self.model = self.model.half()

    def _pad_tile(self, tile: np.ndarray) -> tuple[np.ndarray, int, int]:
        req = self.size_requirements
        if req is None:
            return tile, 0, 0
        mult = max(1, int(getattr(req, "multiple_of", 1) or 1))
        min_dim = max(0, int(getattr(req, "minimum", 0) or 0))
        h, w = tile.shape[:2]
        target_h = max(h, min_dim)
        target_w = max(w, min_dim)
        pad_h = ((target_h + mult - 1) // mult) * mult - h
        pad_w = ((target_w + mult - 1) // mult) * mult - w
        if pad_h == 0 and pad_w == 0:
            return tile, 0, 0
        padded = cv2.copyMakeBorder(tile, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
        return padded, pad_h, pad_w

    def _infer_tile(self, tile_bgr: np.ndarray) -> np.ndarray:
        h, w = tile_bgr.shape[:2]
        padded, pad_h, pad_w = self._pad_tile(tile_bgr)

        if self.input_channels == 1:
            gray = cv2.cvtColor(padded, cv2.COLOR_BGR2GRAY)
            arr = (gray.astype(np.float32) / 255.0)[None, None, :, :]
        else:
            rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
            arr = rgb.transpose(2, 0, 1).astype(np.float32)[None, :, :, :] / 255.0

        dtype = torch.float16 if self._use_half else torch.float32
        tensor = torch.from_numpy(arr).to(device=self.device, dtype=dtype)
        with torch.inference_mode():
            out = self.model(tensor)
        del tensor

        out_np = (
            out[0].clamp(0.0, 1.0).float().mul(255.0).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        )
        del out

        if pad_h or pad_w:
            out_np = out_np[: h * self.scale, : w * self.scale]

        if out_np.shape[2] == 1:
            return cv2.cvtColor(out_np[:, :, 0], cv2.COLOR_GRAY2BGR)
        return cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)

    def enhance_image(
        self,
        img_bgr: np.ndarray,
        *,
        tile_size: int = 512,
        tile_overlap: int = 64,
        out_scale: int | None = None,
    ) -> np.ndarray:
        """Run tiled neural enhancement with 2D Hann blending, returning ``out_scale`` x size.

        ``out_scale`` defaults to the model's own scale.
        """
        if img_bgr.size == 0:
            return img_bgr

        scale = self.scale if out_scale is None else out_scale
        h, w = img_bgr.shape[:2]
        boxes = compute_tile_boxes(h, w, tile_size=tile_size, tile_overlap=tile_overlap)
        out_tiles: list[np.ndarray] = []
        for y0, y1, x0, x1 in boxes:
            tile = self._infer_tile(img_bgr[y0:y1, x0:x1])
            if scale != self.scale:
                # Shrink each tile now so no full-page buffer is ever held at the model's scale.
                tile = cv2.resize(
                    tile, ((x1 - x0) * scale, (y1 - y0) * scale), interpolation=cv2.INTER_AREA
                )
            out_tiles.append(tile)
        scaled_boxes = [
            (y0 * scale, y1 * scale, x0 * scale, x1 * scale) for y0, y1, x0, x1 in boxes
        ]
        return blend_tiles(h * scale, w * scale, scaled_boxes, out_tiles)


def enhance_figures_ssaa(
    img_bgr: np.ndarray,
    enhancer: SpandrelEnhancer,
    *,
    page_type: PageType,
    tile_size: int = 512,
    tile_overlap: int = 64,
    gfx_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Enhance graphics/plate regions via SR and downsample back to target DPI (SSAA/DLAA)."""
    if img_bgr.size == 0 or page_type not in ("plate", "mixed"):
        return img_bgr

    if page_type == "plate":
        return enhancer.enhance_image(
            img_bgr, tile_size=tile_size, tile_overlap=tile_overlap, out_scale=1
        )

    mask = gfx_mask if gfx_mask is not None else compute_graphics_mask(img_bgr)
    ys, xs = np.nonzero(mask > 0)
    if ys.size == 0 or xs.size == 0:
        return img_bgr

    h, w = img_bgr.shape[:2]
    pad = min(16, max(4, tile_overlap // 2))
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + 1 + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + 1 + pad)

    roi_sr = enhancer.enhance_image(
        img_bgr[y0:y1, x0:x1], tile_size=tile_size, tile_overlap=tile_overlap, out_scale=1
    )

    out = img_bgr.copy()
    roi_mask = mask[y0:y1, x0:x1] > 0
    out[y0:y1, x0:x1][roi_mask] = roi_sr[roi_mask]
    return out
