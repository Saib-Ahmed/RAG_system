"""
ingestion/parser.py

Document Parser — Hybrid High-Fidelity Extraction Pipeline
Stack: Docling (Layout) + PyMuPDF (Coverage) + RapidOCR (Precision Fallback)
"""

from __future__ import annotations

import gc
import logging
import os
import re

# Strict thread limits for ONNX/NumPy memory reduction (must occur before imports)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import tempfile
import time
import numpy as np
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional, List, Dict

import fitz  # PyMuPDF

# ─────────────────────────────────────────
# Logging
# ─────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ingestion.parser")

# ─────────────────────────────────────────
# Constants
# ─────────────────────────────────────────
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".md"}
MAX_FILE_SIZE_MB = 100.0
MAX_PAGES_PER_CHUNK = 15

# Configuration imports
try:
    from config import DOCLING_MAX_PAGES
except ImportError:
    DOCLING_MAX_PAGES = 30



# ─────────────────────────────────────────
# Enums
# ─────────────────────────────────────────
class ExtractionMethod(str, Enum):
    DOCLING = "docling"
    HYBRID = "hybrid_ocr_fallback"
    SKIPPED = "skipped"
    ERROR = "error"

class ParsingMode(str, Enum):
    SMART = "smart"
    DOCLING_ONLY = "docling_only"
    OCR_ONLY = "ocr_only"

# ─────────────────────────────────────────
# Models
# ─────────────────────────────────────────
@dataclass
class PageRecord:
    page_no: int
    text: str
    char_start: int = 0
    char_end: int = 0
    page_label: str = ""

@dataclass
class ParseResult:
    file_name: str
    file_type: str
    method_used: ExtractionMethod
    markdown: str
    total_pages: int = 0
    processing_time_sec: float = 0.0
    error: Optional[str] = None
    success: bool = True
    warnings: list[str] = field(default_factory=list)
    pages: list[PageRecord] = field(default_factory=list)

# ─────────────────────────────────────────
# Post-processing Helpers
# ─────────────────────────────────────────

def _deduplicate_headers(markdown: str) -> str:
    lines = markdown.split("\n")
    seen_headings: set[str] = set()
    output: list[str] = []
    skip_until_next_heading = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            if stripped in seen_headings:
                skip_until_next_heading = True
                continue
            seen_headings.add(stripped)
            skip_until_next_heading = False
        if skip_until_next_heading and stripped.startswith("#"):
            skip_until_next_heading = False
        if not skip_until_next_heading:
            output.append(line)
    return "\n".join(output)

def _strip_header_numbering(markdown: str) -> str:
    return re.sub(r"^(#+)\s+[\d\.]+\s+", r"\1 ", markdown, flags=re.MULTILINE)

def _postprocess(markdown: str) -> str:
    if not markdown: return ""
    markdown = re.sub(r'([a-z])([A-Z])', r'\1 \2', markdown)
    markdown = re.sub(r'([a-zA-Z])(\d)', r'\1 \2', markdown)
    markdown = re.sub(r'(\d)([a-zA-Z])', r'\1 \2', markdown)
    markdown = _deduplicate_headers(markdown)

    markdown = _strip_header_numbering(markdown)
    markdown = re.sub(r"\n{3,}", "\n\n", markdown)
    return markdown.strip()

def _build_char_offsets(pages: list[PageRecord], markdown: str) -> None:
    search_start = 0
    for record in pages:
        if not record.text: continue
        probe_text = _strip_header_numbering(record.text)
        probe_text = re.sub(r"\n{3,}", "\n\n", probe_text).strip()
        probe = probe_text[:100].strip()
        if not probe: continue
        idx = markdown.find(probe, search_start)
        if idx != -1:
            record.char_start = idx
            record.char_end = idx + len(record.text)
            search_start = idx

# ─────────────────────────────────────────
# DocumentParser
# ─────────────────────────────────────────
class DocumentParser:
    def __init__(self, docling_max_pages: int = DOCLING_MAX_PAGES):
        self.docling_max_pages = docling_max_pages
        self._converter = None
        self._ocr_engine = None

    def _get_converter(self, force_ocr: bool = False):
        if self._converter is None:
            from docling.document_converter import DocumentConverter, PdfFormatOption
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions, TableStructureOptions, RapidOcrOptions, AcceleratorOptions
            pipeline_opts = PdfPipelineOptions()
            pipeline_opts.do_ocr = True
            pipeline_opts.do_table_structure = True
            pipeline_opts.generate_picture_images = False
            
            # ─────────────────────────────────────────
            # Memory & Concurrency Optimization
            # ─────────────────────────────────────────
            # Restrict threads to prevent std::bad_alloc with ONNX Models
            pipeline_opts.accelerator_options = AcceleratorOptions(num_threads=1, device="cpu")
            # Force small batching to prevent RAM ballooning (fixes ArrayMemoryError)
            pipeline_opts.ocr_batch_size = 1
            pipeline_opts.layout_batch_size = 1
            pipeline_opts.table_batch_size = 1
            
            pipeline_opts.table_structure_options = TableStructureOptions(do_cell_matching=True)
            pipeline_opts.ocr_options = RapidOcrOptions(force_full_page_ocr=force_ocr)
            self._converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts)})
        return self._converter

    def _get_ocr_engine(self):
        if self._ocr_engine is None:
            try:
                from rapidocr_onnxruntime import RapidOCR
                self._ocr_engine = RapidOCR()
            except ImportError:
                logger.error("RapidOCR not installed. Fallback to basic text.")
        return self._ocr_engine

    def doc_quality_score(self, text: str) -> float:
        """Evaluate signal quality. Weights: 25% Length, 55% Alpha, 20% Structure."""
        if not text or not text.strip(): return 0.0
        length_score = min(1.0, len(text) / 500.0)
        alpha_chars = sum(1 for c in text if c.isalnum() or ('\u0900' <= c <= '\u097F'))
        alpha_ratio = alpha_chars / len(text) if len(text) > 0 else 0.0
        lines = text.splitlines()
        non_empty = [l for l in lines if l.strip()]
        structure_score = min(1.0, len(non_empty) / max(1, len(lines) / 2))
        return (length_score * 0.25) + (alpha_ratio * 0.55) + (structure_score * 0.2)

    def should_use_ocr(self, page: fitz.Page) -> bool:
        """Determine if a page needs OCR based on coverage analysis."""
        raw_text = page.get_text("text").strip()
        if len(raw_text) < 20 and not page.get_images(): return False
        blocks = page.get_text("blocks")
        if not blocks: return True
        text_area = sum((b[2]-b[0]) * (b[3]-b[1]) for b in blocks)
        page_area = page.rect.width * page.rect.height
        coverage = text_area / page_area
        return coverage < 0.05

    def _get_ocr_text(self, page: fitz.Page) -> str:
        engine = self._get_ocr_engine()
        if not engine: return page.get_text("text").strip()
        pix = page.get_pixmap(dpi=200)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
        if pix.n == 4:
            import cv2
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
        result, _ = engine(img)
        return "\n".join([line[1] for line in result]) if result else ""

    def _get_missing_ocr_pages(self, file_path: Path, existing_pages: set[int], page_labels: dict[int, str]) -> List[PageRecord]:
        """Rule 5: Backfill pages that Docling missed or that have poor native layer coverage."""
        doc = fitz.open(str(file_path))
        missing: List[PageRecord] = []
        for i, page in enumerate(doc):
            p_no = i + 1
            if p_no not in existing_pages and self.should_use_ocr(page):
                logger.info("Backfilling scanned Page %d via OCR Fallback", p_no)
                missing.append(PageRecord(page_no=p_no, text=self._get_ocr_text(page), page_label=page_labels.get(p_no, str(p_no))))
        doc.close()
        return missing

    def _hybrid_page_level_extraction(self, file_path: Path, page_labels: dict[int, str]) -> List[PageRecord]:
        doc = fitz.open(str(file_path))
        pages: List[PageRecord] = []
        for i, page in enumerate(doc):
            p_no = i + 1
            text = self._get_ocr_text(page) if self.should_use_ocr(page) else page.get_text("text").strip()
            pages.append(PageRecord(page_no=p_no, text=text, page_label=page_labels.get(p_no, str(p_no))))
        doc.close()
        return pages

    def parse_file(self, file_path: str | Path, mode: ParsingMode = ParsingMode.SMART) -> ParseResult:
        file_path = Path(file_path)
        start = time.perf_counter()
        if not file_path.exists() or file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return ParseResult(file_name=file_path.name, file_type=file_path.suffix, method_used=ExtractionMethod.SKIPPED, markdown="", success=False, error="Unsupported file type")

        page_labels = {}
        try:
            from pypdf import PdfReader
            qr = PdfReader(str(file_path))
            if qr.page_labels: page_labels = {(i + 1): str(label) for i, label in enumerate(qr.page_labels)}
        except Exception: pass

        method = ExtractionMethod.DOCLING
        try:
            converter = self._get_converter(force_ocr=(mode == ParsingMode.OCR_ONLY))
            
            import fitz
            try:
                with fitz.open(str(file_path)) as f:
                    total_p = f.page_count
            except Exception:
                total_p = 1
                
            chunk_size = 5
            raw_markdown_chunks = []
            page_content: dict[int, list[str]] = defaultdict(list)
            
            import gc
            for start_p in range(1, total_p + 1, chunk_size):
                end_p = min(start_p + chunk_size - 1, total_p)
                logger.info("Docling chunking pages %d to %d (of %d) to preserve memory...", start_p, end_p, total_p)
                result = converter.convert(str(file_path), page_range=(start_p, end_p))
                
                raw_markdown_chunks.append(str(result.document.export_to_markdown()))
                
                for item, _ in result.document.iterate_items():
                    if hasattr(item, "prov") and item.prov:
                        p_no = item.prov[0].page_no if hasattr(item.prov[0], "page_no") else item.prov[0]
                        if hasattr(item, "text") and item.text: 
                            page_content[p_no].append(str(item.text).strip())
                del result
                gc.collect()

            raw_markdown = "\n\n".join(raw_markdown_chunks)
            score = self.doc_quality_score(raw_markdown)
            logger.info("Docling Signal Score: %.2f", score)

            if mode == ParsingMode.SMART and score < 0.5:
                logger.info("Total Fallback Mode Activated")
                pages = self._hybrid_page_level_extraction(file_path, page_labels)
                final_markdown = _postprocess("\n\n---\n\n".join([f"## Page {p.page_label}\n\n{p.text}" for p in pages]))
                method = ExtractionMethod.HYBRID
            else:
                # Page-level analysis for gaps
                # `page_content` is now already fully populated by the chunk loop above!

                
                existing_pages = set(page_content.keys())
                missing_records = self._get_missing_ocr_pages(file_path, existing_pages, page_labels)
                
                pages: List[PageRecord] = []
                for p_no in sorted(list(existing_pages) + [m.page_no for m in missing_records]):
                    if p_no in page_content:
                        pages.append(PageRecord(page_no=p_no, text="\n".join(page_content[p_no]).strip(), page_label=page_labels.get(p_no, str(p_no))))
                    else:
                        m_rec = next(m for m in missing_records if m.page_no == p_no)
                        pages.append(m_rec)
                        raw_markdown += f"\n\n---\n\n## Page {m_rec.page_label} (OCR Fallback)\n\n{m_rec.text}"
                
                final_markdown = _postprocess(raw_markdown)

            _build_char_offsets(pages, final_markdown)
            elapsed = round(time.perf_counter() - start, 3)
            logger.info("✓ Done | %s | score=%.2f | time=%.3fs", file_path.name, score, elapsed)
            return ParseResult(file_name=file_path.name, file_type=file_path.suffix, method_used=method, markdown=final_markdown, total_pages=len(pages), success=True, pages=pages, processing_time_sec=elapsed)

        except Exception as e:
            logger.error("Hybrid Parser failure: %s", e)
            return ParseResult(file_name=file_path.name, file_type=file_path.suffix, method_used=ExtractionMethod.ERROR, markdown="", success=False, error=str(e))
