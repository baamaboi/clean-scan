"""Minimal DeepLabv3+ (ResNet-101) MBD foreground mask model for DocRes dewarping."""

from __future__ import annotations

import os
import shutil
import urllib.request
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

MBD_WEIGHTS_URL = "https://huggingface.co/DaVinciCode/doctra-docres-mbd/resolve/main/mbd.pkl"


def default_mbd_weights_path() -> Path:
    """Return the default cache path for the DocRes MBD checkpoint."""
    env_path = os.environ.get("CLEAN_SCAN_MBD_MODEL_PATH")
    if env_path:
        return Path(env_path).expanduser()
    cache_home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache_home / "clean_scan" / "mbd.pkl"


def ensure_mbd_weights(weights_path: Path | None = None) -> Path:
    """Ensure MBD weights exist locally, downloading from Hugging Face if missing."""
    target = weights_path or default_mbd_weights_path()
    if target.is_file() and target.stat().st_size > 0:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".pkl.part")
    try:
        with urllib.request.urlopen(MBD_WEIGHTS_URL) as response:
            total = int(response.headers.get("Content-Length", 0)) or None
            with (
                tmp_path.open("wb") as out_file,
                tqdm(
                    total=total,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc="Downloading mbd.pkl",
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


class _Bottleneck(nn.Module):
    expansion = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        dilation: int = 1,
        downsample: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes,
            planes,
            kernel_size=3,
            stride=stride,
            dilation=dilation,
            padding=dilation,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        out = self.relu(out + residual)
        return out


class _ResNet101Backbone(nn.Module):
    def __init__(self, output_stride: int = 16) -> None:
        super().__init__()
        self.inplanes = 64
        strides = [1, 2, 2, 1] if output_stride == 16 else [1, 2, 1, 1]
        dilations = [1, 1, 1, 2] if output_stride == 16 else [1, 1, 2, 4]

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, 3, stride=strides[0], dilation=dilations[0])
        self.layer2 = self._make_layer(128, 4, stride=strides[1], dilation=dilations[1])
        self.layer3 = self._make_layer(256, 23, stride=strides[2], dilation=dilations[2])
        self.layer4 = self._make_mg_unit(512, [1, 2, 4], stride=strides[3], dilation=dilations[3])

    def _make_layer(
        self, planes: int, blocks: int, stride: int = 1, dilation: int = 1
    ) -> nn.Sequential:
        downsample: nn.Module | None = None
        if stride != 1 or self.inplanes != planes * _Bottleneck.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.inplanes,
                    planes * _Bottleneck.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(planes * _Bottleneck.expansion),
            )
        layers: list[nn.Module] = [_Bottleneck(self.inplanes, planes, stride, dilation, downsample)]
        self.inplanes = planes * _Bottleneck.expansion
        for _ in range(1, blocks):
            layers.append(_Bottleneck(self.inplanes, planes, dilation=dilation))
        return nn.Sequential(*layers)

    def _make_mg_unit(
        self, planes: int, blocks: list[int], stride: int = 1, dilation: int = 1
    ) -> nn.Sequential:
        downsample: nn.Module | None = None
        if stride != 1 or self.inplanes != planes * _Bottleneck.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.inplanes,
                    planes * _Bottleneck.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(planes * _Bottleneck.expansion),
            )
        layers: list[nn.Module] = [
            _Bottleneck(self.inplanes, planes, stride, blocks[0] * dilation, downsample)
        ]
        self.inplanes = planes * _Bottleneck.expansion
        for block_mult in blocks[1:]:
            layers.append(
                _Bottleneck(self.inplanes, planes, stride=1, dilation=block_mult * dilation)
            )
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        low_level_feat = self.layer1(x)
        x = self.layer2(low_level_feat)
        x = self.layer3(x)
        x = self.layer4(x)
        return x, low_level_feat


class _ASPPModule(nn.Module):
    def __init__(self, inplanes: int, planes: int, kernel_size: int, padding: int, dilation: int):
        super().__init__()
        self.atrous_conv = nn.Conv2d(
            inplanes,
            planes,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            dilation=dilation,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.atrous_conv(x)))


class _ASPP(nn.Module):
    def __init__(self, output_stride: int = 16) -> None:
        super().__init__()
        inplanes = 2048
        dilations = [1, 6, 12, 18] if output_stride == 16 else [1, 12, 24, 36]
        self.aspp1 = _ASPPModule(inplanes, 256, 1, padding=0, dilation=dilations[0])
        self.aspp2 = _ASPPModule(inplanes, 256, 3, padding=dilations[1], dilation=dilations[1])
        self.aspp3 = _ASPPModule(inplanes, 256, 3, padding=dilations[2], dilation=dilations[2])
        self.aspp4 = _ASPPModule(inplanes, 256, 3, padding=dilations[3], dilation=dilations[3])
        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(inplanes, 256, 1, stride=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )
        self.conv1 = nn.Conv2d(1280, 256, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(256)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.aspp1(x)
        x2 = self.aspp2(x)
        x3 = self.aspp3(x)
        x4 = self.aspp4(x)
        x5 = F.interpolate(
            self.global_avg_pool(x), size=x4.size()[2:], mode="bilinear", align_corners=True
        )
        out = torch.cat((x1, x2, x3, x4, x5), dim=1)
        return self.dropout(self.relu(self.bn1(self.conv1(out))))


class _Decoder(nn.Module):
    def __init__(self, num_classes: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(256, 48, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(48)
        self.relu = nn.ReLU()
        self.last_conv = nn.Sequential(
            nn.Conv2d(304, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Conv2d(256, num_classes, kernel_size=1, stride=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, low_level_feat: torch.Tensor) -> torch.Tensor:
        low_level_feat = self.relu(self.bn1(self.conv1(low_level_feat)))
        x = F.interpolate(x, size=low_level_feat.size()[2:], mode="bilinear", align_corners=True)
        return self.last_conv(torch.cat((x, low_level_feat), dim=1))


class DeepLabMBD(nn.Module):
    """DeepLabv3+ (ResNet-101) document foreground segmentation model."""

    def __init__(self, num_classes: int = 1, output_stride: int = 16) -> None:
        super().__init__()
        self.backbone = _ResNet101Backbone(output_stride=output_stride)
        self.aspp = _ASPP(output_stride=output_stride)
        self.decoder = _Decoder(num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat, low_level = self.backbone(x)
        feat = self.aspp(feat)
        feat = self.decoder(feat, low_level)
        return F.interpolate(feat, size=x.size()[2:], mode="bilinear", align_corners=True)


class MBDMaskPredictor:
    """Predicts document page foreground masks for DocRes dewarping."""

    def __init__(
        self,
        weights_path: Path | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        resolved = ensure_mbd_weights(weights_path)
        model = DeepLabMBD(num_classes=1, output_stride=16)
        checkpoint = torch.load(resolved, map_location=self.device, weights_only=False)
        state = checkpoint.get("model_state", checkpoint)
        cleaned: OrderedDict[str, torch.Tensor] = OrderedDict(
            (k[7:] if k.startswith("module.") else k, v) for k, v in state.items()
        )
        model.load_state_dict(cleaned)
        model.eval()
        self.model = model.to(self.device)

    def predict_mask(self, img_bgr: np.ndarray) -> np.ndarray:
        """Return a binary uint8 mask (0 or 255) matching ``img_bgr`` dimensions."""
        h_org, w_org = img_bgr.shape[:2]
        resized = cv2.resize(img_bgr, (448, 448))
        blurred = cv2.GaussianBlur(resized, (15, 15), sigmaX=0, sigmaY=0)
        rgb = cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            pred = self.model(tensor)
            mask_t = F.interpolate(pred[:, 0:1, :, :], size=(h_org, w_org))
            mask = (mask_t.squeeze(0).squeeze(0).cpu().numpy() * 255.0).astype(np.uint8)

        del tensor, pred, mask_t
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=3)
        mask = cv2.erode(mask, kernel, iterations=3)
        mask[mask > 100] = 255
        mask[mask <= 100] = 0
        return mask
