# Third-Party Notices & Dependency Licenses

`clean-scan` itself is licensed under the [MIT License](LICENSE).

## Adapted / Derived Source Code & Model Checkpoints

### Restormer (`src/clean_scan/docres/restormer.py`)
- **Project:** [swz30/Restormer](https://github.com/swz30/Restormer) (*Restormer: Efficient Transformer for High-Resolution Image Restoration*, Syed Waqas Zamir, Aditya Arora, Salman Khan, Munawar Hayat, Fahad Shahbaz Khan, Ming-Hsuan Yang)
- **License:** MIT License

### DocRes (`src/clean_scan/docres/`)
- **Project:** [ZZZHANG-jx/DocRes](https://github.com/ZZZHANG-jx/DocRes) (*DocRes: A Generalist Model Toward Unifying Document Image Restoration Tasks*, Jiaxin Zhang et al., CVPR 2024)
- **Model Checkpoints:** `DaVinciCode/doctra-docres-main` (`docres.pkl`) and `DaVinciCode/doctra-docres-mbd` (`mbd.pkl`)
- **License:** MIT License

---

## Direct Python Dependencies (`pyproject.toml`)

All runtime dependencies below are imported dynamically by `clean-scan` rather than bundled in this repository:

| Package | Version Audited | License | Notes |
| --- | --- | --- | --- |
| `click` | `8.5.1` | BSD-3-Clause | Permissive |
| `einops` | `0.8.2` | MIT | Permissive |
| `img2pdf` | `0.6.3` | LGPL-3.0 | Weak library copyleft; compatible with MIT application code when imported unmodified. Binary/container redistributions must preserve LGPL-3.0 notices and relinking rights. |
| `numpy` | `2.5.5` | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | Permissive |
| `opencv-python-headless` | `5.1.0.95` | Apache-2.0 | Permissive (includes NOTICE / patent grant; compatible with LGPL-3.0) |
| `pikepdf` | `10.18.4` | MPL-2.0 | Weak file-level copyleft (wraps `qpdf` under Apache-2.0); compatible with MIT |
| `pillow` | `13.0.0` | MIT-CMU | Permissive |
| `pypdfium2` | `5.15.2` | BSD-3-Clause AND Apache-2.0 (+ dependency notices) | Permissive (PDFium & bundled libraries) |
| `torch` | `2.15.0` | BSD-3-Clause / Apache-2.0 / MIT (and CUDA notices) | On CUDA systems, PyTorch pulls in `nvidia-*` runtime wheels under `LicenseRef-NVIDIA-Proprietary` (`NVIDIA Proprietary Software`) |
| `tqdm` | `4.70.1` | MPL-2.0 AND MIT | Dual-licensed permissive/file-copyleft |
| `spandrel` *(optional `[sr]`)* | `0.4.2` | MIT | Permissive (`safetensors` is Apache-2.0, `torchvision` is BSD; user-supplied SR checkpoints carry their own upstream licenses) |

## Development-Only Dependencies

Used by the test suite only, never installed with `clean-scan`:

| Package | Version Audited | License | Notes |
| --- | --- | --- | --- |
| `scikit-image` | `0.26.0` | BSD-3-Clause | Reference Sauvola threshold for a parity test (transitive `scipy`, `tifffile`, `imageio`, `networkx` are BSD-2/3-Clause) |

## Optional External CLI Tools

Invoked only as separate subprocesses if installed on `PATH`:
- `ocrmypdf` (`--ocr`): MPL-2.0 (plus underlying tools such as Ghostscript/jbig2enc/Tesseract)
- `tesseract` (`--toc-method ocr`): Apache-2.0
