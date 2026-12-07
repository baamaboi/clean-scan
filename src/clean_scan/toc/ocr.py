"""Approach B: OCR (PDF text layer or Tesseract TSV) + layout heuristics ToC extractor."""

from __future__ import annotations

import csv
import io
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium

from clean_scan.toc.models import TocConfig, TocEntry
from clean_scan.toc.validate import validate_toc_entries

_DOT_LEADER_RE = re.compile(r"[.\u2026·•_\-]{2,}")
_TRAILING_ARABIC_RE = re.compile(r"^(?P<title>.+?)\s+(?P<page>\d{1,5})\s*$")
_TRAILING_ROMAN_RE = re.compile(
    r"^(?P<title>.+?)(?:\s*[.\u2026·•_\-]{2,}\s*|\s{2,}|\s+)(?P<roman>[ivxlcdm]{1,8}|[IVXLCDM]{2,8})\s*$"
)
_STRUCTURAL_PREFIX_RE = re.compile(
    r"\b(?:part|chapter|section|book|act|volume|appendix)\s*$", re.IGNORECASE
)


@dataclass(slots=True)
class WordBox:
    """Positioned OCR word or PDF text span in top-down page coordinates."""

    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    page_width: float = 1000.0

    @property
    def y_mid(self) -> float:
        return (self.y0 + self.y1) * 0.5

    @property
    def height(self) -> float:
        return max(1.0, self.y1 - self.y0)


@dataclass(slots=True)
class GroupedLine:
    """A single horizontal line of words with its left-margin x-coordinate."""

    x0: float
    y_mid: float
    text: str
    page_width: float


def group_words_into_lines(words: list[WordBox]) -> list[GroupedLine]:
    """Group positioned words/spans into horizontal lines sorted top-to-bottom."""
    if not words:
        return []

    heights = [w.height for w in words]
    median_h = float(np.median(heights)) if heights else 12.0
    y_tol = max(4.0, 0.55 * median_h)

    sorted_words = sorted(words, key=lambda w: (w.y_mid, w.x0))
    clusters: list[list[WordBox]] = []
    cluster_ys: list[float] = []

    for word in sorted_words:
        if clusters and abs(word.y_mid - cluster_ys[-1]) <= y_tol:
            clusters[-1].append(word)
            cluster_ys[-1] = float(np.mean([w.y_mid for w in clusters[-1]]))
        else:
            clusters.append([word])
            cluster_ys.append(word.y_mid)

    lines: list[GroupedLine] = []
    for cluster in clusters:
        cluster.sort(key=lambda w: w.x0)
        joined = " ".join(w.text.strip() for w in cluster if w.text.strip())
        if joined:
            lines.append(
                GroupedLine(
                    x0=cluster[0].x0,
                    y_mid=float(np.mean([w.y_mid for w in cluster])),
                    text=joined,
                    page_width=cluster[0].page_width,
                )
            )
    return lines


def parse_toc_line(raw_line: str) -> tuple[str, int | None] | None:
    """Strip dot leaders and parse trailing Arabic or Roman page number from a line."""
    had_leader = bool(_DOT_LEADER_RE.search(raw_line))
    cleaned = _DOT_LEADER_RE.sub(" ", raw_line)
    cleaned = " ".join(cleaned.split()).strip()
    if not cleaned:
        return None

    arabic_match = _TRAILING_ARABIC_RE.match(cleaned)
    if arabic_match:
        title = arabic_match.group("title").strip(" .:-")
        page_num = int(arabic_match.group("page"))
        if not title:
            return None
        return title, (page_num if page_num > 0 else None)

    # Check raw_line or cleaned for trailing Roman front-matter page numbers (e.g. 'Preface ... iv').
    roman_match = _TRAILING_ROMAN_RE.match(raw_line.strip()) or _TRAILING_ROMAN_RE.match(cleaned)
    if roman_match:
        candidate_title = _DOT_LEADER_RE.sub(" ", roman_match.group("title"))
        candidate_title = " ".join(candidate_title.split()).strip(" .:-")
        roman_tok = roman_match.group("roman")
        is_structural_numeral = bool(_STRUCTURAL_PREFIX_RE.search(candidate_title)) and (
            roman_tok.isupper() or len(roman_tok) <= 3
        )
        if candidate_title and (had_leader or not is_structural_numeral):
            return candidate_title, None

    return cleaned, None


def cluster_indentation_levels(lines: list[GroupedLine], *, max_levels: int = 3) -> list[int]:
    """Infer hierarchy level (1..3) by 1D gap clustering of left-margin x0 positions."""
    if not lines:
        return []

    norm_x0 = [line.x0 / max(1.0, line.page_width) for line in lines]
    unique_sorted = sorted(norm_x0)
    # Cluster indentations separated by at least 1.5% of page width.
    anchors: list[float] = [unique_sorted[0]]
    for x in unique_sorted[1:]:
        if x - anchors[-1] > 0.015:
            anchors.append(x)

    # Merge closest anchors if more than max_levels clusters exist.
    while len(anchors) > max_levels:
        gaps = [anchors[i + 1] - anchors[i] for i in range(len(anchors) - 1)]
        min_idx = int(np.argmin(gaps))
        merged = 0.5 * (anchors[min_idx] + anchors[min_idx + 1])
        anchors[min_idx : min_idx + 2] = [merged]

    levels: list[int] = []
    for x in norm_x0:
        nearest = min(range(len(anchors)), key=lambda idx: abs(x - anchors[idx]))
        levels.append(nearest + 1)
    return levels


def extract_lines_to_toc(page_line_groups: list[list[GroupedLine]]) -> list[TocEntry]:
    """Convert grouped lines across ToC pages into validated hierarchical TocEntries."""
    parsed_items: list[tuple[GroupedLine, str, int | None]] = []
    for page_lines in page_line_groups:
        for line in page_lines:
            parsed = parse_toc_line(line.text)
            if parsed is None:
                continue
            title, page_num = parsed
            # Skip standalone header lines like "CONTENTS" or pure page numbers without entries.
            if page_num is None and title.upper() in {"CONTENTS", "TABLE OF CONTENTS"}:
                continue
            parsed_items.append((line, title, page_num))

    if not parsed_items:
        return []

    levels = cluster_indentation_levels([item[0] for item in parsed_items], max_levels=3)
    raw_entries = [
        TocEntry(title=title, printed_page=page_num, pdf_page=None, level=level)
        for (_, title, page_num), level in zip(parsed_items, levels, strict=True)
    ]
    return validate_toc_entries(raw_entries)


def parse_tesseract_tsv(tsv_text: str, page_width: float) -> list[WordBox]:
    """Parse Tesseract TSV output into top-down WordBox instances."""
    words: list[WordBox] = []
    reader = csv.DictReader(io.StringIO(tsv_text), delimiter="\t")
    for row in reader:
        if row.get("level") != "5":
            continue
        text = (row.get("text") or "").strip()
        if not text:
            continue
        left = float(row.get("left") or 0)
        top = float(row.get("top") or 0)
        width = float(row.get("width") or 1)
        height = float(row.get("height") or 1)
        words.append(
            WordBox(
                x0=left,
                y0=top,
                x1=left + width,
                y1=top + height,
                text=text,
                page_width=page_width,
            )
        )
    return words


def extract_words_from_pdf_text_page(
    pdf_doc: pdfium.PdfDocument,
    page_index: int,
) -> list[WordBox]:
    """Extract positioned text lines from an existing PDF text layer using pypdfium2."""
    page = pdf_doc[page_index]
    textpage = page.get_textpage()
    try:
        w_pt, h_pt = page.get_size()
        n_rects = textpage.count_rects()
        words: list[WordBox] = []
        for idx in range(n_rects):
            left, bottom, right, top = textpage.get_rect(idx)
            txt = textpage.get_text_bounded(left, bottom, right, top).strip()
            if not txt:
                continue
            words.append(
                WordBox(
                    x0=float(left),
                    y0=float(h_pt - top),
                    x1=float(right),
                    y1=float(h_pt - bottom),
                    text=txt,
                    page_width=float(w_pt),
                )
            )
        return words
    finally:
        textpage.close()
        page.close()


def _run_tesseract_tsv(img: np.ndarray, tesseract_bin: str) -> list[WordBox]:
    h, w = img.shape[:2]
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_file:
        tmp_path = Path(tmp_file.name)
    try:
        cv2.imwrite(str(tmp_path), img)
        proc = subprocess.run(
            [tesseract_bin, str(tmp_path), "stdout", "--psm", "6", "tsv"],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"tesseract failed on ToC image: {exc.stderr.strip()}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    return parse_tesseract_tsv(proc.stdout, page_width=float(w if w > 0 else max(1, h)))


class OcrTocExtractor:
    """Extracts ToC entries via PDF text layer (if present) or Tesseract TSV + heuristics."""

    def extract(self, page_images: list[np.ndarray], config: TocConfig) -> list[TocEntry]:
        """Run Tesseract TSV OCR on rasterized ToC page images."""
        del config
        if not page_images:
            raise ValueError("No ToC page images provided for OCR extraction.")

        tesseract_bin = shutil.which("tesseract")
        if tesseract_bin is None:
            raise ValueError(
                "'tesseract' was not found on PATH. Install Tesseract OCR or use --toc-method vlm."
            )

        page_line_groups = [
            group_words_into_lines(_run_tesseract_tsv(img, tesseract_bin)) for img in page_images
        ]
        return extract_lines_to_toc(page_line_groups)

    def extract_from_pdf(
        self,
        pdf_doc: pdfium.PdfDocument,
        page_indices: list[int],
    ) -> list[TocEntry] | None:
        """Extract from an existing PDF text layer if all ToC pages contain text.

        Returns ``None`` if any requested ToC page lacks an embedded text layer.
        """
        page_line_groups: list[list[GroupedLine]] = []
        for idx in page_indices:
            words = extract_words_from_pdf_text_page(pdf_doc, idx)
            if not words:
                return None
            page_line_groups.append(group_words_into_lines(words))
        return extract_lines_to_toc(page_line_groups)
