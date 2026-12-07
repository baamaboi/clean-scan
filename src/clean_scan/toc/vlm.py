"""Approach A: OpenAI-compatible Vision-Language Model (VLM) ToC extractor."""

from __future__ import annotations

import base64
import json
import math
import os
import re
import urllib.error
import urllib.request
from typing import Any

import cv2
import numpy as np

from clean_scan.toc.models import TocConfig, TocEntry
from clean_scan.toc.validate import coerce_printed_page, validate_toc_entries

DEFAULT_VLM_URL = "http://localhost:11434/v1"
DEFAULT_VLM_MODEL = "qwen3-vl:4b"
DEFAULT_VLM_MAX_CONTEXT = 4096
_MAX_IMAGE_LONG_EDGE = 1280
_CROP_PADDING_PX = 16
_CONTEXT_RESERVE_FRAC = 0.45
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_BAD_ESCAPE_RE = re.compile(r'\\(?!["\\/nrt]|u[0-9a-fA-F]{4})')
_CONTEXT_ERROR_KEYWORDS = ("context", "length", "token", "too long", "exceed", "maximum")

_SYSTEM_PROMPT = (
    "Extract Table of Contents entries from the page image(s). "
    "Return ONLY a JSON array of 3-element arrays: "
    '[["Title", printed_page_or_null, level], ...]. '
    "Use level=1 for top-level headings (Parts, or Chapters if there are no Parts), "
    "level=2 for their sections, level=3 for subsections (or 1 if flat). "
    "Handle multi-column layouts, join wrapped titles, and strip dot leaders. "
    "Format math using plain Unicode (e.g. x², aₙ, √x, a/b, ±, \u00d7, ≤, ≥, Σ, π), NEVER LaTeX "
    "commands or $...$; if an expression cannot be written clearly in Unicode, replace it with "
    "a very short plain-text description. Set printed_page to null if Roman numeral or missing."
)


def _crop_whitespace(gray: np.ndarray, *, padding: int = _CROP_PADDING_PX) -> np.ndarray:
    """Tight-crop outer white margins while keeping ``padding`` px around content."""
    h, w = gray.shape[:2]
    if h == 0 or w == 0:
        return gray
    fg = gray < 245
    if not np.any(fg):
        return gray
    row_has = np.flatnonzero(np.any(fg, axis=1))
    col_has = np.flatnonzero(np.any(fg, axis=0))
    y0 = max(0, int(row_has[0]) - padding)
    y1 = min(h, int(row_has[-1]) + 1 + padding)
    x0 = max(0, int(col_has[0]) - padding)
    x1 = min(w, int(col_has[-1]) + 1 + padding)
    return gray[y0:y1, x0:x1]


def _prepare_vlm_image(
    img: np.ndarray,
    *,
    max_long_edge: int = _MAX_IMAGE_LONG_EDGE,
    padding: int = _CROP_PADDING_PX,
) -> tuple[str, int, int]:
    """Tight-crop whitespace, resize, and encode grayscale JPEG base64 data URL."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cropped = _crop_whitespace(gray, padding=padding)

    h, w = cropped.shape[:2]
    long_edge = max(h, w)
    if long_edge > max_long_edge and long_edge > 0:
        scale = max_long_edge / float(long_edge)
        new_w = max(1, round(w * scale))
        new_h = max(1, round(h * scale))
        resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        resized = cropped

    out_h, out_w = resized.shape[:2]
    ok, encoded = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("Failed to encode ToC page image for VLM request.")
    b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", out_w, out_h


def encode_image_for_vlm(img: np.ndarray, *, max_long_edge: int = _MAX_IMAGE_LONG_EDGE) -> str:
    """Tight-crop whitespace, resize to <= ``max_long_edge``, and return grayscale JPEG data URL."""
    data_url, _, _ = _prepare_vlm_image(img, max_long_edge=max_long_edge)
    return data_url


def estimate_vision_tokens(width: int, height: int) -> int:
    """Conservatively estimate VLM vision tokens for an image of size ``width x height``."""
    return math.ceil(max(1, width) / 28) * math.ceil(max(1, height) / 28) + 64


def parse_vlm_json_response(raw_text: str) -> list[TocEntry]:
    """Parse compact tuple arrays or legacy dict JSON from a VLM response into TocEntries."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()

    # Fallback: extract outermost JSON array if the model added brief surrounding prose.
    if not cleaned.startswith("["):
        start = cleaned.find("[")
        end = cleaned.rfind("]")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        repaired = _BAD_ESCAPE_RE.sub(r"\\\\", cleaned)
        try:
            payload = json.loads(repaired)
        except json.JSONDecodeError:
            raise ValueError(f"VLM response was not valid JSON: {exc}") from exc

    if isinstance(payload, dict):
        for key in ("entries", "toc", "items"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break

    if not isinstance(payload, list):
        raise ValueError("VLM JSON output must be an array of ToC entries.")

    raw_entries: list[TocEntry] = []
    for item in payload:
        if isinstance(item, list):
            if not item:
                continue
            title = str(item[0]).strip()
            printed_page = coerce_printed_page(item[1]) if len(item) >= 2 else None
            raw_level = item[2] if len(item) >= 3 else 1
            level = int(raw_level) if isinstance(raw_level, (int, float)) else 1
        elif isinstance(item, dict):
            title = str(item.get("title", "")).strip()
            printed_page = coerce_printed_page(item.get("printed_page"))
            raw_level = item.get("level", 1)
            level = int(raw_level) if isinstance(raw_level, (int, float)) else 1
        else:
            continue

        raw_entries.append(
            TocEntry(
                title=title,
                printed_page=printed_page,
                pdf_page=None,
                level=level,
            )
        )

    return validate_toc_entries(raw_entries)


def _is_context_length_error(status_code: int, detail: str) -> bool:
    if status_code != 400:
        return False
    lower = detail.lower()
    return any(kw in lower for kw in _CONTEXT_ERROR_KEYWORDS)


class VlmTocExtractor:
    """Extracts ToC entries via an OpenAI-compatible Vision API with adaptive chunking."""

    def __init__(self, *, timeout_s: float = 180.0) -> None:
        self.timeout_s = timeout_s

    def extract(self, page_images: list[np.ndarray], config: TocConfig) -> list[TocEntry]:
        """Send ToC page images to the configured OpenAI-compatible vision endpoint."""
        if not page_images:
            raise ValueError("No ToC page images provided for VLM extraction.")

        base_url = (
            config.vlm_url or os.environ.get("CLEAN_SCAN_VLM_URL") or DEFAULT_VLM_URL
        ).rstrip("/")
        model = config.vlm_model or os.environ.get("CLEAN_SCAN_VLM_MODEL") or DEFAULT_VLM_MODEL
        api_key = (
            config.vlm_api_key
            or os.environ.get("CLEAN_SCAN_VLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
        max_context = config.vlm_max_context
        if max_context == DEFAULT_VLM_MAX_CONTEXT and os.environ.get("CLEAN_SCAN_VLM_MAX_CONTEXT"):
            max_context = int(os.environ["CLEAN_SCAN_VLM_MAX_CONTEXT"])
        if max_context <= 0:
            raise ValueError("vlm_max_context must be positive.")

        prepared_pages = [_prepare_vlm_image(img) for img in page_images]
        token_costs = [estimate_vision_tokens(w, h) for _, w, h in prepared_pages]
        image_budget = max(1, int(max_context * (1.0 - _CONTEXT_RESERVE_FRAC)))

        chunks: list[list[int]] = []
        cur_chunk: list[int] = []
        cur_tokens = 0
        for idx, cost in enumerate(token_costs):
            if cur_chunk and (cur_tokens + cost > image_budget):
                chunks.append(cur_chunk)
                cur_chunk = [idx]
                cur_tokens = cost
            else:
                cur_chunk.append(idx)
                cur_tokens += cost
        if cur_chunk:
            chunks.append(cur_chunk)

        endpoint = f"{base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        all_entries: list[TocEntry] = []
        for chunk_indices in chunks:
            chunk_entries = self._process_chunk(
                chunk_indices=chunk_indices,
                page_images=page_images,
                prepared_pages=prepared_pages,
                carryover=all_entries[-3:],
                endpoint=endpoint,
                headers=headers,
                model=model,
                retried_downscale=False,
            )
            all_entries.extend(chunk_entries)

        return validate_toc_entries(all_entries)

    def _process_chunk(
        self,
        *,
        chunk_indices: list[int],
        page_images: list[np.ndarray],
        prepared_pages: list[tuple[str, int, int]],
        carryover: list[TocEntry],
        endpoint: str,
        headers: dict[str, str],
        model: str,
        retried_downscale: bool,
        max_long_edge: int = _MAX_IMAGE_LONG_EDGE,
    ) -> list[TocEntry]:
        urls = [
            _prepare_vlm_image(page_images[idx], max_long_edge=max_long_edge)[0]
            if max_long_edge != _MAX_IMAGE_LONG_EDGE
            else prepared_pages[idx][0]
            for idx in chunk_indices
        ]
        try:
            return self._send_chunk_request(
                data_urls=urls,
                carryover=carryover,
                endpoint=endpoint,
                headers=headers,
                model=model,
            )
        except _ChunkRetryableError as exc:
            if len(chunk_indices) > 1:
                mid = len(chunk_indices) // 2
                left_entries = self._process_chunk(
                    chunk_indices=chunk_indices[:mid],
                    page_images=page_images,
                    prepared_pages=prepared_pages,
                    carryover=carryover,
                    endpoint=endpoint,
                    headers=headers,
                    model=model,
                    retried_downscale=retried_downscale,
                    max_long_edge=max_long_edge,
                )
                next_carryover = (carryover + left_entries)[-3:]
                right_entries = self._process_chunk(
                    chunk_indices=chunk_indices[mid:],
                    page_images=page_images,
                    prepared_pages=prepared_pages,
                    carryover=next_carryover,
                    endpoint=endpoint,
                    headers=headers,
                    model=model,
                    retried_downscale=retried_downscale,
                    max_long_edge=max_long_edge,
                )
                return left_entries + right_entries

            if not exc.is_timeout and not retried_downscale:
                smaller_edge = max(256, round(max_long_edge * 0.75))
                return self._process_chunk(
                    chunk_indices=chunk_indices,
                    page_images=page_images,
                    prepared_pages=prepared_pages,
                    carryover=carryover,
                    endpoint=endpoint,
                    headers=headers,
                    model=model,
                    retried_downscale=True,
                    max_long_edge=smaller_edge,
                )
            raise ValueError(str(exc)) from exc

    def _send_chunk_request(
        self,
        *,
        data_urls: list[str],
        carryover: list[TocEntry],
        endpoint: str,
        headers: dict[str, str],
        model: str,
        include_reasoning_effort: bool = True,
    ) -> list[TocEntry]:
        prompt_text = (
            f"Extract ToC entries from these {len(data_urls)} ordered page(s) as JSON arrays."
        )
        if carryover:
            carry_compact = [[e.title, e.printed_page, e.level] for e in carryover]
            prompt_text += (
                " Previous entries for hierarchy continuity (do not repeat): "
                + json.dumps(carry_compact, ensure_ascii=False)
            )

        content_parts: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
        for url in data_urls:
            content_parts.append({"type": "image_url", "image_url": {"url": url}})

        payload_dict: dict[str, Any] = {
            "model": model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": content_parts},
            ],
        }
        if include_reasoning_effort:
            payload_dict["reasoning_effort"] = "none"

        body = json.dumps(payload_dict).encode("utf-8")
        req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            if (
                include_reasoning_effort
                and exc.code == 400
                and "reasoning_effort" in detail.lower()
            ):
                return self._send_chunk_request(
                    data_urls=data_urls,
                    carryover=carryover,
                    endpoint=endpoint,
                    headers=headers,
                    model=model,
                    include_reasoning_effort=False,
                )
            if _is_context_length_error(exc.code, detail):
                raise _ChunkRetryableError(
                    f"VLM endpoint {endpoint} returned context-length HTTP 400: {detail}"
                ) from exc
            raise ValueError(f"VLM endpoint {endpoint} returned HTTP {exc.code}: {detail}") from exc
        except TimeoutError as exc:
            raise _ChunkRetryableError(
                f"VLM endpoint {endpoint} timed out after {self.timeout_s:.0f}s "
                "(try a smaller --vlm-max-context or a faster/non-thinking model such as qwen3.5:4b).",
                is_timeout=True,
            ) from exc
        except urllib.error.URLError as exc:
            raise ValueError(f"Failed to connect to VLM endpoint {endpoint}: {exc.reason}") from exc

        try:
            message_content = resp_data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(f"Unexpected VLM response structure: {resp_data!r}") from exc

        if not isinstance(message_content, str):
            raise ValueError("VLM completion message content was not a string.")
        if not message_content.strip():
            raise ValueError(
                "VLM returned empty content (a thinking model may have spent all tokens on "
                "reasoning; increase --vlm-max-context or use a non-thinking model such as qwen3.5:4b)."
            )

        return parse_vlm_json_response(message_content)


class _ChunkRetryableError(Exception):
    """Internal signal that a VLM chunk exceeded context length or timed out."""

    def __init__(self, message: str, *, is_timeout: bool = False) -> None:
        super().__init__(message)
        self.is_timeout = is_timeout
