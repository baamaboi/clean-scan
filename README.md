# clean-scan

Hybrid (deterministic + [DocRes](https://github.com/ZZZHANG-jx/DocRes) neural) scanned-book restoration and automatic Table of Contents (ToC) bookmarking CLI powered by `pypdfium2`, OpenCV, PyTorch, `img2pdf`, `pikepdf`, and `click`.

## Features

- **Bounded streaming pipeline** (`pipeline.py`): CPU worker pools for PDF rasterization, geometry, segmentation, and encoding feed a single bounded GPU queue and stream atomic artifacts to disk so large books stay within RAM and VRAM limits.
- **Pausable, crash-safe & resumable execution (`state.py`)**: Persists per-page progress to a single append-only `state.jsonl` file (`--resume`, `--work-dir`, `--force-restart`) with two-stage `Ctrl+C` graceful pausing, crash-tolerant trailing-line replay, smart Pass 1 vs. Pass 2 invalidation, and `cancel_event` / `progress_callback` seams.
- **Six-stage restoration**:
  1. **Ingest (`stages/ingest.py`)** — Direct BGR rasterization via `pypdfium2` (with pixel-unit MediaBox scaling guard), optional two-page spread splitting along the spine gutter, deterministic dark border cropping, and page classification (`blank`, `text`, `mixed`, `plate`).
  2. **Geometry (`stages/geometry.py`)** — Projection-variance deskewing (`±5°`) and nonlinear text-line curvature-gated DocRes MBD dewarping (`auto|on|off`).
  3. **Hybrid Restoration (`stages/restore.py` & `stages/enhance.py`)** — Pluggable `Restorer` interface (`DocResRestorer` default): global low-frequency illumination removal (~1024px), smart-gated overlapping tile restoration with 2D Hann-window blending, Laplacian blur-gated DocRes deblurring (`--deblur`), and optional tiled `spandrel` neural super-resolution (`--sr-model`, `--figure-sr-model`).
  4. **Segmentation (`stages/segment.py`)** — Text vs. illustration separation; default 2x Lanczos supersampled OpenCV `float32` Sauvola binarization (`--text-enhance supersample`, stored at 2x effective DPI with preserved physical page size in inches) or DocRes 1-bit binarization + despeckling for text, continuous-tone normalization for graphics.
  5. **Canvas Normalization (`stages/normalize.py`)** — Two-pass 95th-percentile bounding box sizing (normalized to physical inches across mixed 1x/2x DPI pages) and 1:1 physical-scale placement on a pure-white canvas with optional alternating odd/even gutter margins.
  6. **Compression & Packaging (`stages/compress.py`)** — Lossless CCITT Group 4 TIFF encoding for binary pages and JPEG encoding for mixed/plate pages assembled atomically via `img2pdf` (retaining `assembled_raw.pdf` until finalized), with lossless `pikepdf` bookmark injection and optional `ocrmypdf --optimize 3` for JBIG2 + searchable OCR.
- **Automatic ToC / PDF Bookmarking (`toc/`)**:
  - Works **during cleaning** (extracting from cleaned Stage 4 ToC pages after releasing DocRes VRAM) or **standalone** (`clean-scan index ...`) on existing PDFs without re-encoding image streams.
  - Supports **VLM extraction** (default `qwen3-vl:4b` via OpenAI-compatible vision API such as local Ollama or OpenRouter, with tight whitespace cropping, 1280 px grayscale JPEG encoding, compact JSON wire format, and adaptive context-aware chunking with automatic timeout/overflow chunk splitting), **OCR + layout heuristics** (existing PDF text layer via `pypdfium2` or `tesseract` TSV), and an **editable intermediate file** (`--export-toc` / `--apply-toc`) in JSON or indented text.
  - Automatically adds a top-level `Contents` bookmark at the first `--toc-pages` page, normalizes baseline chapter levels when no `Part` headings exist, inherits start `pdf_page` targets for unnumbered chapter/part headings from their first resolved child entry, and converts LaTeX math titles into reader-friendly Unicode (`√`, `a/b`, `x²`, `uₙ`, Greek symbols).
  - Supports **non-destructive bookmark stripping** (`clean-scan index --clear-toc`).

## Installation

Requires Python 3.12 or 3.13 and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync

# Optional: include spandrel for neural super-resolution (--text-enhance neural / --sr-model)
uv sync --extra sr
```

### Model Weights & Environment Variables

DocRes checkpoints are downloaded automatically on first use from a pinned upstream commit, checked against a fixed SHA-256, and cached under `$XDG_CACHE_HOME/clean_scan/` (default `~/.cache/clean_scan/`):

- `docres.pkl` (Restormer restoration weights, ~175 MiB) — overridable via `CLEAN_SCAN_MODEL_PATH`
- `mbd.pkl` (DeepLabv3+ MBD mask weights, ~680 MiB, fetched lazily only when dewarping runs) — overridable via `CLEAN_SCAN_MBD_MODEL_PATH`
- `CLEAN_SCAN_SR_MODEL` — optional default path to a manually downloaded `spandrel` super-resolution model (`.pth` / `.safetensors`) for `--sr-model` (SR models are not auto-downloaded)

Optional VLM defaults for `--toc-method vlm` can also be set via environment variables:

- `CLEAN_SCAN_VLM_URL` (default `http://localhost:11434/v1`)
- `CLEAN_SCAN_VLM_MODEL` (default `qwen3-vl:4b`)
- `CLEAN_SCAN_VLM_MAX_CONTEXT` (default `4096`)
- `CLEAN_SCAN_VLM_API_KEY` for cloud OpenAI-compatible APIs (`OPENAI_API_KEY` is used only when the VLM URL points at `api.openai.com`)

> **Tip:** If a local thinking/reasoning VLM spends all `--vlm-max-context` tokens on internal reasoning, increase `--vlm-max-context` (e.g. `16384` or `32768`) or switch `--vlm-model` to a non-thinking vision model.

## Usage

### 1. Clean a Scanned PDF (Default Command)

```bash
# Clean an entire PDF (writes book_cleaned.pdf)
uv run clean-scan book.pdf

# Clean specific pages or ranges
uv run clean-scan book.pdf --pages 1-5,12,20-

# Full book restoration + spread splitting + ToC bookmarking
uv run clean-scan book.pdf book_restored.pdf \
  --dpi 300 \
  --split-spreads \
  --dewarp auto \
  --tile-size 512 \
  --tile-overlap 64 \
  --binarize mixed \
  --margins 0.5 \
  --gutter-margin 0.75 \
  --device auto \
  --workers 4 \
  --toc-pages 3-4 \
  --body-start 9
```

### 2. Standalone Bookmarking (`clean-scan index`)

Inject or clear PDF outlines on an existing PDF without re-encoding CCITT Group 4 or JPEG streams (writes `<stem>_indexed.pdf` or `<stem>_notoc.pdf` by default when `OUTPUT_PDF` is omitted):

```bash
# Extract ToC using local/cloud VLM (default) -> writes restored_book_indexed.pdf
uv run clean-scan index restored_book.pdf --toc-pages 5-7 --body-start 11

# Batch all ToC pages together on a larger context window (or cloud OpenAI-compatible API)
uv run clean-scan index restored_book.pdf --toc-pages 5-8 --body-start 11 --vlm-max-context 32768

# Cloud vision endpoint example (using CLEAN_SCAN_VLM_API_KEY env var)
uv run clean-scan index restored_book.pdf \
  --toc-pages 5-8 \
  --body-start 11 \
  --vlm-url https://openrouter.ai/api/v1 \
  --vlm-model qwen/qwen3-vl-8b-instruct \
  --vlm-max-context 65536

# Use OCR (PDF text layer or Tesseract) and write to a specific output PDF
uv run clean-scan index restored_book.pdf bookmarked.pdf \
  --toc-pages 5-7 \
  --toc-method ocr \
  --page-offset 10

# Hybrid review workflow: export (with resolved pdf_page) -> edit -> apply
uv run clean-scan index restored_book.pdf --toc-pages 5-7 --body-start 11 --export-toc toc.json
# (Edit toc.json or toc.txt if any title or page number needs adjustment)
uv run clean-scan index restored_book.pdf --apply-toc toc.json

# Strip all existing bookmarks only -> writes book_notoc.pdf
uv run clean-scan index book.pdf --clear-toc
```

#### Editable ToC File Formats

- **JSON (`.json`)**: Array of `{"title": str, "printed_page": int | null, "pdf_page": int | null, "level": int}` objects.
- **Indented text (any other extension, e.g. `.txt`)**: Two spaces per hierarchy level (`Title | Page`), with `@N` to target an exact 1-based PDF page directly:

```text
Part I: Foundations |
  Chapter 1: Ratio | 1
    1.1 Definitions | 4
  Appendix | @42
```

### Restoration Options (`clean-scan [clean]`)

| Option | Default | Description |
| --- | --- | --- |
| `INPUT_PDF` | required | Source PDF path |
| `OUTPUT_PDF` | `<stem>_cleaned.pdf` (`clean`) / `<stem>_indexed.pdf` (`index`) / `<stem>_notoc.pdf` (`--clear-toc`) | Output PDF path |
| `-p, --pages TEXT` | all pages | 1-based page numbers or ranges (e.g. `1-3,5`, `-3`, `4-`) |
| `--dpi INT` | `300` | Rasterization and output DPI (`>= 72`) |
| `--split-spreads` | `false` | Split two-page landscape spreads along the spine gutter |
| `--dewarp [auto\|on\|off]` | `auto` | DocRes geometric dewarping mode |
| `--deblur [auto\|on\|off]` | `auto` | Conditional DocRes Sobel-guided deblurring on blurry ink regions |
| `--text-enhance [off\|supersample\|neural\|auto]` | `supersample` | Text sharpness enhancement (`supersample` = 2x Lanczos + 2x Sauvola at 2x effective DPI; `neural` = tiled `spandrel` SR; `auto` = `sr_model` if provided else `supersample`) |
| `--sr-model PATH` | `None` | Optional `spandrel` SR model (`.pth`/`.safetensors`) for text enhancement (or `CLEAN_SCAN_SR_MODEL`) |
| `--figure-sr-model PATH` | `None` | Optional `spandrel` SR model for academic figures/line-art on `mixed`/`plate` pages (SSAA downsampled back to target DPI) |
| `--tile-size INT` | `512` | Tile size in pixels for local restoration (`>= 64`) |
| `--tile-overlap INT` | `64` | Overlap in pixels between adjacent tiles (`< --tile-size`) |
| `--binarize [sauvola\|docres\|mixed\|off]` | `mixed` | Binarization strategy for text vs. mixed/plate pages |
| `--margins FLOAT` | `0.5` | Top, bottom, and outer page margins in inches |
| `--gutter-margin FLOAT` | `--margins` | Inner gutter margin in inches (alternating odd/even) |
| `--device [auto\|cuda\|mps\|cpu]` | `auto` | Compute device for neural inference (`auto` = CUDA if available, else CPU; `mps` = Apple GPU, opt-in: faster than CPU for tiles up to ~384 px but ~2x slower at the default 512 px on an 8 GB M2) |
| `--workers INT` | `4` | CPU worker threads for ingestion, segmentation, and encoding |
| `--ocr` | `false` | Run `ocrmypdf --optimize 3` for JBIG2 + OCR layer if `ocrmypdf` is on `PATH` |
| `--keep-temp` | `false` | Keep intermediate artifacts in the work directory |
| `--resume` | `false` | Resume an interrupted run from `state.jsonl` (first `Ctrl+C` pauses cleanly after in-flight pages and prints the exact resume command; second `Ctrl+C` force-quits). A work directory holding an unfinished run requires `--resume` or `--force-restart` |
| `--work-dir PATH` | `<output_stem>.clean_scan_work` | Work directory for `state.jsonl` and intermediate artifacts (cleanup deletes only files clean-scan creates there) |
| `--force-restart` | `false` | Discard saved progress in the work directory and restart from page 1 |

### Table of Contents & Bookmarking Options (`clean` and `index`)

| Option | Default | Description |
| --- | --- | --- |
| `--toc-pages TEXT` | `None` | 1-based page numbers/ranges containing the Table of Contents (e.g. `5-8`); adds a top-level `Contents` bookmark at the first ToC page |
| `--toc-method [vlm\|ocr]` | `vlm` | Extraction backend: OpenAI-compatible vision model (`vlm`) or `pypdfium2`/`tesseract` layout heuristics (`ocr`) |
| `--body-start INT` | `None` | 1-based input-PDF page where printed page `1` starts (`offset = P - 1`); `clean` maps it through `--pages` and `--split-spreads` to the output PDF, so it must fall inside `--pages` |
| `--page-offset INT` | `None` | Explicit integer offset added to printed pages, counted in output-PDF pages (`pdf_page = printed_page + N`; mutually exclusive with `--body-start`; defaults to `0` with a warning if neither is set) |
| `--export-toc PATH` | `None` | Save extracted ToC entries (with Unicode-normalized math titles and resolved `pdf_page` when `--body-start` or `--page-offset` is provided) to an editable `.json` or `.txt` file (`index` exits without modifying the PDF if `OUTPUT_PDF` is omitted) |
| `--apply-toc PATH` | `None` | Skip ToC extraction and inject bookmarks directly from an edited `.json` or `.txt` file (uses stored `pdf_page` values, fills unnumbered headings from their first following entry, normalizes LaTeX math titles to Unicode, or recomputes targets if `--body-start`/`--page-offset` is passed) |
| `--vlm-url TEXT` | `http://localhost:11434/v1` | OpenAI-compatible vision API base URL (or `CLEAN_SCAN_VLM_URL`) |
| `--vlm-model TEXT` | `qwen3-vl:4b` | Vision model name for `--toc-method vlm` (or `CLEAN_SCAN_VLM_MODEL`) |
| `--vlm-api-key TEXT` | `None` | Bearer API key for cloud vision providers (or `CLEAN_SCAN_VLM_API_KEY`; `OPENAI_API_KEY` is sent only to `api.openai.com`) |
| `--vlm-max-context INT` | `4096` | Max context window tokens for adaptive VLM page chunking (or `CLEAN_SCAN_VLM_MAX_CONTEXT`) |
| `--dpi INT` (`index` only) | `200` | Rasterization DPI when `index` extracts ToC from scanned page images |
| `--clear-toc` (`index` only) | `false` | Strip existing PDF bookmarks only and write to `OUTPUT_PDF` (default `<stem>_notoc.pdf`; mutually exclusive with `--toc-pages`, `--apply-toc`, `--export-toc`) |

## Development

```bash
uv run pytest -v
uv run ruff check .
uv run ruff format --check .
uv run pyrefly check
```

## License

`clean-scan` is licensed under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for adapted code attributions (`DocRes`, `Restormer`) and dependency licenses (including `img2pdf` under LGPL-3.0 and `pikepdf` under MPL-2.0).
