"""DocRes inference engine supporting all restoration tasks and batched tile inference."""

from __future__ import annotations

import os
import shutil
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch
from PIL import Image
from skimage.filters import threshold_sauvola
from tqdm import tqdm

from clean_scan.docres.mbd import MBDMaskPredictor
from clean_scan.docres.restormer import Restormer

DOCRES_WEIGHTS_URL = "https://huggingface.co/DaVinciCode/doctra-docres-main/resolve/main/docres.pkl"
_FALLBACK_INFER_SIZES = (896, 768, 640, 512)

DocResTask = Literal[
    "appearance",
    "deshadowing",
    "deblurring",
    "binarization",
    "dewarping",
    "end2end",
]


def default_weights_path() -> Path:
    """Return the default cache path for the DocRes checkpoint."""
    env_path = os.environ.get("CLEAN_SCAN_MODEL_PATH")
    if env_path:
        return Path(env_path).expanduser()
    cache_home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache_home / "clean_scan" / "docres.pkl"


def ensure_weights(weights_path: Path | None = None) -> Path:
    """Ensure the DocRes model weights exist locally, downloading if missing."""
    target = weights_path or default_weights_path()
    if target.is_file() and target.stat().st_size > 0:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".pkl.part")
    try:
        with urllib.request.urlopen(DOCRES_WEIGHTS_URL) as response:
            total = int(response.headers.get("Content-Length", 0)) or None
            with (
                tmp_path.open("wb") as out_file,
                tqdm(
                    total=total,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc="Downloading docres.pkl",
                ) as bar,
            ):
                while chunk := response.read(1024 * 64):
                    out_file.write(chunk)
                    bar.update(len(chunk))
        shutil.move(str(tmp_path), str(target))
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def _strip_module_prefix(state_dict: dict[str, torch.Tensor]) -> OrderedDict[str, torch.Tensor]:
    cleaned: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key, value in state_dict.items():
        cleaned[key[7:] if key.startswith("module.") else key] = value
    return cleaned


def _stride_integral(img: np.ndarray, stride: int = 8) -> tuple[np.ndarray, int, int]:
    h, w = img.shape[:2]
    pad_h = (stride - (h % stride)) % stride
    pad_w = (stride - (w % stride)) % stride
    if pad_h:
        img = cv2.copyMakeBorder(img, pad_h, 0, 0, 0, borderType=cv2.BORDER_REPLICATE)
    if pad_w:
        img = cv2.copyMakeBorder(img, 0, 0, pad_w, 0, borderType=cv2.BORDER_REPLICATE)
    return img, pad_h, pad_w


def _get_base_coord(h: int, w: int) -> np.ndarray:
    coord_y = np.tile(np.arange(h).reshape(h, 1), (1, w)).astype(np.float32)
    coord_x = np.tile(np.arange(w).reshape(1, w), (h, 1)).astype(np.float32)
    return np.concatenate((np.expand_dims(coord_x, -1), np.expand_dims(coord_y, -1)), axis=-1)


def appearance_prompt(img_bgr: np.ndarray) -> np.ndarray:
    """Compute the DocRes DTSPrompt for document appearance enhancement."""
    h, w = img_bgr.shape[:2]
    target_dim = min(1024, max(h, w, 256))
    resized = cv2.resize(img_bgr, (target_dim, target_dim))
    kernel = np.ones((7, 7), np.uint8)
    norm_planes = []
    for plane in cv2.split(resized):
        dilated = cv2.dilate(plane, kernel)
        bg = cv2.medianBlur(dilated, 21)
        diff = 255 - cv2.absdiff(plane, bg)
        norm = cv2.normalize(
            diff, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC1
        )
        norm_planes.append(norm)
    prompt = cv2.merge(norm_planes)
    return cv2.resize(prompt, (w, h))


def deshadow_prompt(img_bgr: np.ndarray) -> np.ndarray:
    """Compute the DocRes DTSPrompt for deshadowing."""
    h, w = img_bgr.shape[:2]
    target_dim = min(1024, max(h, w, 256))
    resized = cv2.resize(img_bgr, (target_dim, target_dim))
    kernel = np.ones((7, 7), np.uint8)
    bg_imgs = []
    for plane in cv2.split(resized):
        dilated = cv2.dilate(plane, kernel)
        bg_imgs.append(cv2.medianBlur(dilated, 21))
    bg_merged = cv2.merge(bg_imgs)
    return cv2.resize(bg_merged, (w, h))


def deblur_prompt(img_bgr: np.ndarray) -> np.ndarray:
    """Compute the DocRes high-frequency Sobel DTSPrompt for deblurring."""
    grad_x = cv2.Sobel(img_bgr, cv2.CV_16S, 1, 0)
    grad_y = cv2.Sobel(img_bgr, cv2.CV_16S, 0, 1)
    abs_x = cv2.convertScaleAbs(grad_x)
    abs_y = cv2.convertScaleAbs(grad_y)
    high_freq = cv2.addWeighted(abs_x, 0.5, abs_y, 0.5, 0)
    gray = cv2.cvtColor(high_freq, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _sauvola_mod_binarization(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n1 = max(3, int(0.05 * min(img_bgr.shape[0], img_bgr.shape[1])) | 1)
    n2 = max(3, int(0.10 * min(img_bgr.shape[0], img_bgr.shape[1])) | 1)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr.copy()

    t1 = threshold_sauvola(gray, window_size=n1, k=0.5)
    max_val = float(np.amax(gray))
    c_arr = np.zeros_like(t1, dtype=np.float32)
    mask = gray > t1
    denom = max_val - t1[mask]
    denom = np.where(denom == 0, 1.0, denom)
    c_arr[mask] = (gray[mask] - t1[mask]) / denom
    new_in = np.clip(c_arr * 255.0, 0, 255).astype(np.uint8)

    t2 = threshold_sauvola(new_in, window_size=n2, k=0.5)
    binary = np.where(new_in > t2, 255, 0).astype(np.uint8)
    return binary, t2


def binarization_prompt(img_bgr: np.ndarray) -> np.ndarray:
    """Compute the DocRes DTSPrompt for binarization."""
    result, thresh = _sauvola_mod_binarization(img_bgr)
    thresh_u8 = np.clip(thresh, 0, 255).astype(np.uint8)
    result[result > 155] = 255
    result[result <= 155] = 0

    grad_x = cv2.Sobel(img_bgr, cv2.CV_16S, 1, 0)
    grad_y = cv2.Sobel(img_bgr, cv2.CV_16S, 0, 1)
    high_freq = cv2.addWeighted(
        cv2.convertScaleAbs(grad_x), 0.5, cv2.convertScaleAbs(grad_y), 0.5, 0
    )
    high_freq_gray = cv2.cvtColor(high_freq, cv2.COLOR_BGR2GRAY)
    return np.concatenate(
        (
            np.expand_dims(thresh_u8, -1),
            np.expand_dims(high_freq_gray, -1),
            np.expand_dims(result, -1),
        ),
        axis=-1,
    )


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve user device preference ('auto', 'cuda', 'cpu', or None)."""
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class DocResEngine:
    """DocRes Restormer + MBD inference engine for all restoration tasks."""

    def __init__(
        self,
        weights_path: Path | None = None,
        mbd_weights_path: Path | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.device = resolve_device(device)
        self._mbd_weights_path = mbd_weights_path
        self._mbd_predictor: MBDMaskPredictor | None = None

        resolved_weights = ensure_weights(weights_path)
        model = Restormer(
            inp_channels=6,
            out_channels=3,
            dim=48,
            num_blocks=[2, 3, 3, 4],
            num_refinement_blocks=4,
            heads=[1, 2, 4, 8],
            ffn_expansion_factor=2.66,
            bias=False,
            LayerNorm_type="WithBias",
            dual_pixel_task=True,
        )
        checkpoint = torch.load(resolved_weights, map_location=self.device, weights_only=False)
        state = checkpoint.get("model_state", checkpoint)
        model.load_state_dict(_strip_module_prefix(state))
        model.eval()
        self.model = model.to(self.device)
        self._use_half = self.device.type == "cuda"
        if self._use_half:
            self.model = self.model.half()

    def _get_mbd(self) -> MBDMaskPredictor:
        if self._mbd_predictor is None:
            self._mbd_predictor = MBDMaskPredictor(
                weights_path=self._mbd_weights_path,
                device=self.device,
            )
        return self._mbd_predictor

    def _forward_tensor(self, tensor: torch.Tensor, *, force_float: bool = False) -> torch.Tensor:
        use_fp16 = self._use_half and not force_float
        dtype = torch.float16 if use_fp16 else torch.float32
        if force_float and self._use_half:
            self.model = self.model.float()
        try:
            t_in = tensor.to(device=self.device, dtype=dtype)
            with torch.inference_mode():
                out = self.model(t_in)
            del t_in
            return out
        finally:
            if force_float and self._use_half:
                self.model = self.model.half()

    def _run_global_illumination_task(
        self,
        img_bgr: np.ndarray,
        task: Literal["appearance", "deshadowing"],
    ) -> np.ndarray:
        prompt = appearance_prompt(img_bgr) if task == "appearance" else deshadow_prompt(img_bgr)
        combined_full = np.concatenate((img_bgr, prompt), axis=-1)

        last_oom: torch.OutOfMemoryError | None = None
        for max_size in _FALLBACK_INFER_SIZES:
            try:
                return self._run_bounded_rgb(img_bgr, combined_full, max_size)
            except torch.OutOfMemoryError as exc:
                last_oom = exc
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
        assert last_oom is not None
        raise last_oom

    def _run_bounded_rgb(
        self,
        img_bgr: np.ndarray,
        combined_full: np.ndarray,
        max_size: int,
    ) -> np.ndarray:
        h, w = img_bgr.shape[:2]
        use_direct = max(w, h) <= max_size and (w * h) <= (max_size * max_size)

        pad_h = pad_w = 0
        if use_direct:
            combined, pad_h, pad_w = _stride_integral(combined_full, stride=8)
        else:
            combined = cv2.resize(combined_full, (max_size, max_size))

        tensor = torch.from_numpy((combined / 255.0).transpose(2, 0, 1)).unsqueeze(0)
        pred = self._forward_tensor(tensor)
        pred_u8 = (
            (pred[0].clamp(0.0, 1.0).float() * 255.0).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        )
        del tensor, pred

        if use_direct:
            return pred_u8[pad_h:, pad_w:]

        pred_safe = pred_u8.astype(np.float32)
        np.maximum(pred_safe, 1.0, out=pred_safe)
        base_resized = cv2.resize(img_bgr, (max_size, max_size)).astype(np.float32)
        base_resized /= pred_safe
        illumination_map = cv2.resize(base_resized, (w, h))
        np.maximum(illumination_map, 1e-5, out=illumination_map)
        out_f32 = img_bgr.astype(np.float32)
        out_f32 /= illumination_map
        np.clip(out_f32, 0.0, 255.0, out=out_f32)
        return out_f32.astype(np.uint8)

    def appearance(self, img_bgr: np.ndarray) -> np.ndarray:
        """Run DocRes appearance enhancement on a BGR image."""
        return self._run_global_illumination_task(img_bgr, "appearance")

    def deshadow(self, img_bgr: np.ndarray) -> np.ndarray:
        """Run DocRes deshadowing on a BGR image."""
        return self._run_global_illumination_task(img_bgr, "deshadowing")

    def deblur(self, img_bgr: np.ndarray) -> np.ndarray:
        """Run DocRes deblurring on a BGR image."""
        padded, pad_h, pad_w = _stride_integral(img_bgr, stride=8)
        prompt = deblur_prompt(padded)
        combined = np.concatenate((padded, prompt), axis=-1)
        tensor = torch.from_numpy((combined / 255.0).transpose(2, 0, 1)).unsqueeze(0)
        pred = self._forward_tensor(tensor)
        pred_u8 = (
            (pred[0].clamp(0.0, 1.0).float() * 255.0).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        )
        del tensor, pred
        return pred_u8[pad_h:, pad_w:]

    def binarize(self, img_bgr: np.ndarray) -> np.ndarray:
        """Run DocRes binarization on a BGR image, returning a 2D uint8 mask (0 or 255)."""
        h_org, w_org = img_bgr.shape[:2]
        padded, pad_h, pad_w = _stride_integral(img_bgr, stride=8)
        h_pad, w_pad = padded.shape[:2]
        prompt = binarization_prompt(padded)
        combined = np.concatenate((padded, prompt), axis=-1)

        max_dim = 896
        if max(h_pad, w_pad) > max_dim and (h_pad * w_pad) > (max_dim * max_dim):
            scale = max_dim / max(h_pad, w_pad)
            new_w = max(8, (int(w_pad * scale) // 8) * 8)
            new_h = max(8, (int(h_pad * scale) // 8) * 8)
            combined_in = cv2.resize(combined, (new_w, new_h))
        else:
            combined_in = combined

        tensor = torch.from_numpy((combined_in / 255.0).transpose(2, 0, 1)).unsqueeze(0)
        pred = self._forward_tensor(tensor)[:, :2, :, :]
        mask_idx = pred.argmax(dim=1)
        mask_np = (mask_idx[0].to(torch.uint8) * 255).cpu().numpy()
        del tensor, pred, mask_idx

        mask_resized = cv2.resize(mask_np, (w_pad, h_pad), interpolation=cv2.INTER_NEAREST)
        out = mask_resized[pad_h:, pad_w:]
        if out.shape[:2] != (h_org, w_org):
            out = cv2.resize(out, (w_org, h_org), interpolation=cv2.INTER_NEAREST)
        return out

    def dewarp(self, img_bgr: np.ndarray) -> np.ndarray:
        """Run DocRes MBD-guided geometric dewarping on a BGR image."""
        input_size = 256
        h_org, w_org = img_bgr.shape[:2]
        mask = self._get_mbd().predict_mask(img_bgr)
        mask_frac = float(np.mean(mask > 0))
        masked = img_bgr.copy()
        # Guard against MBD falsely masking out interior text on borderless scans.
        if mask_frac < 0.40:
            mask = np.full((h_org, w_org), 255, dtype=np.uint8)
        else:
            masked[mask == 0] = 0

        base_coord = _get_base_coord(input_size, input_size) / float(input_size)
        mask_small = cv2.resize(mask, (input_size, input_size)).astype(np.float32) / 255.0
        prompt = np.concatenate((base_coord, np.expand_dims(mask_small, -1)), axis=-1)

        img_small = cv2.resize(masked, (input_size, input_size)).astype(np.float32) / 255.0
        in_im = np.concatenate((img_small, prompt), axis=-1)
        tensor = torch.from_numpy(in_im.transpose(2, 0, 1)).unsqueeze(0)

        pred = self._forward_tensor(tensor, force_float=True)
        grid = pred[0][:2].permute(1, 2, 0).cpu().numpy() + base_coord
        del tensor, pred

        for _ in range(15):
            grid = cv2.blur(grid, (3, 3), borderType=cv2.BORDER_REPLICATE)
        grid = cv2.resize(grid, (w_org, h_org)) * np.array([w_org, h_org], dtype=np.float32)
        grid = grid.astype(np.float32)
        return cv2.remap(
            img_bgr,
            grid[:, :, 0],
            grid[:, :, 1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )

    def end2end(self, img_bgr: np.ndarray) -> np.ndarray:
        """Run DocRes end-to-end restoration (dewarp -> deshadow -> appearance)."""
        step1 = self.dewarp(img_bgr)
        step2 = self.deshadow(step1)
        return self.appearance(step2)

    def restore_tiles_batch(
        self,
        tiles_bgr: list[np.ndarray],
        task: Literal["appearance", "deshadowing", "deblurring"] = "appearance",
        batch_size: int = 2,
    ) -> list[np.ndarray]:
        """Run lazy micro-batched DocRes inference on BGR tiles."""
        if not tiles_bgr:
            return []

        prompt_fn = {
            "appearance": appearance_prompt,
            "deshadowing": deshadow_prompt,
            "deblurring": deblur_prompt,
        }[task]

        results: list[np.ndarray] = []
        idx = 0
        cur_bs = max(1, batch_size)
        while idx < len(tiles_bgr):
            raw_chunk = tiles_bgr[idx : idx + cur_bs]
            target_hw = raw_chunk[0].shape[:2]
            same_hw_tiles = [tile for tile in raw_chunk if tile.shape[:2] == target_hw]

            batch_inputs: list[np.ndarray] = []
            pads: list[tuple[int, int]] = []
            for tile in same_hw_tiles:
                padded, pad_h, pad_w = _stride_integral(tile, stride=8)
                prompt = prompt_fn(padded)
                combined = np.concatenate((padded, prompt), axis=-1)
                batch_inputs.append(combined.transpose(2, 0, 1).astype(np.float32) / 255.0)
                pads.append((pad_h, pad_w))

            batch_arr = np.stack(batch_inputs, axis=0)
            del batch_inputs
            tensor = torch.from_numpy(batch_arr)
            del batch_arr
            try:
                pred = self._forward_tensor(tensor)
                pred_u8 = (
                    (pred.clamp(0.0, 1.0).float() * 255.0)
                    .to(torch.uint8)
                    .permute(0, 2, 3, 1)
                    .cpu()
                    .numpy()
                )
                del tensor, pred
                for out_arr, (pad_h, pad_w) in zip(pred_u8, pads, strict=True):
                    results.append(out_arr[pad_h:, pad_w:])
                idx += len(same_hw_tiles)
            except torch.OutOfMemoryError:
                del tensor
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                if cur_bs > 1:
                    cur_bs = 1
                else:
                    raise

        return results


class DocResCleaner:
    """Compatibility wrapper around ``DocResEngine`` for PIL image cleaning."""

    def __init__(
        self,
        weights_path: Path | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.engine = DocResEngine(weights_path=weights_path, device=device)

    def clean_image(self, image: Image.Image) -> Image.Image:
        """Clean a single RGB PIL page image and return the restored RGB PIL image."""
        rgb = np.asarray(image.convert("RGB"))
        img_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        out_bgr = self.engine.appearance(img_bgr)
        out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(out_rgb)
