"""
ingestion/parser.py

Hybrid Document Parser — High Performance
Stack: Docling (layout) + PyMuPDF (fast check) + RapidOCR (ultra-fast fallback)
"""

import os
import gc
import logging
import time
import warnings
from dataclasses import dataclass, field
from io import BytesIO
from enum import Enum
from pathlib import Path
from typing import Optional, List, Dict

import fitz  # PyMuPDF
import numpy as np
from PIL import Image

# Configuration imports
try:
    from config import DOCLING_MAX_PAGES
except ImportError:
    DOCLING_MAX_PAGES = 30

# Suppress noisy warnings
warnings.filterwarnings("ignore", message=r"Accessing `__path__` from `\.models\..*")
warnings.filterwarnings("ignore", message=r".*pin_memory.*")

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions

logger = logging.getLogger("ingestion.parser")

# ─────────────────────────────────────────
# Enums & Results
# ─────────────────────────────────────────
class ExtractionMethod(str, Enum):
    DOCLING = "docling"
    PYMUPDF = "pymupdf_text"
    OCR = "rapidocr"
    HYBRID = "hybrid_merged"

class ParsingMode(str, Enum):
    SMART = "smart"
    DOCLING_ONLY = "docling_only"
    OCR_ONLY = "ocr_only"

@dataclass
class ParseResult:
    file_name: str
    pages: List[str]
    method_used: ExtractionMethod
    processing_time: float
    success: bool = True
    error: Optional[str] = None
    warnings: List[str] = field(default_factory=list)

    @property
    def markdown(self) -> str:
        return "\n\n---\n\n".join(self.pages)

# ─────────────────────────────────────────
# DocumentParser
# ─────────────────────────────────────────
class DocumentParser:
    def __init__(self, docling_max_pages: int = DOCLING_MAX_PAGES):
        self.docling_max_pages = docling_max_pages
        self.docling_converter = self._init_docling()
        self._ocr_engine = None # Lazy load

    def _init_docling(self) -> DocumentConverter:
        """Initialize Docling with optimized pipeline options."""
        pipeline_opts = PdfPipelineOptions(
            do_ocr=False,
            do_table_structure=True, # Restore layout fidelity
        )
        return DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts)}
        )

    def _get_ocr_engine(self):
        """Lazy load RapidOCR for speed."""
        if self._ocr_engine is None:
            try:
                from rapidocr_onnxruntime import RapidOCR
                self._ocr_engine = RapidOCR()
                logger.info("RapidOCR initialized (Fast CPU mode).")
            except ImportError:
                logger.error("RapidOCR not found. Falling back to text-only.")
        return self._ocr_engine

    def doc_quality_score(self, text: str) -> float:
        """Evaluate if Docling output is high-signal."""
        if not text or not text.strip(): return 0.0
        length_score = min(1.0, len(text) / 500.0)
        # Check for Hindi and alphanumeric chars
        alpha_chars = sum(1 for c in text if c.isalnum() or ('\u0900' <= c <= '\u097F'))
        alpha_ratio = alpha_chars / len(text) if len(text) > 0 else 0.0
        lines = text.splitlines()
        non_empty = [l for l in lines if l.strip()]
        structure_score = min(1.0, len(non_empty) / max(1, len(lines) / 2))
        return (length_score * 0.25) + (alpha_ratio * 0.55) + (structure_score * 0.2)

    def _get_ocr_text(self, page: fitz.Page) -> str:
        engine = self._get_ocr_engine()
        if not engine:
            return page.get_text("text").strip()
            
        pix = page.get_pixmap(dpi=200) # Balanced DPI for RapidOCR speed/accuracy
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
        
        # RapidOCR expects RGB
        if pix.n == 4:
            import cv2
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
            
        result, _ = engine(img)
        if result:
            return "\n".join([line[1] for line in result])
        return ""

    def _get_docling_pages(self, file_path: Path) -> Dict[int, str]:
        """Convert PDF in chunks for memory safety."""
        all_page_content: Dict[int, str] = {}
        try:
            doc = fitz.open(str(file_path))
            total_pages = len(doc)
            chunk_size = 15
            
            for start_page in range(0, total_pages, chunk_size):
                end_page = min(start_page + chunk_size, total_pages)
                segment_doc = fitz.open()
                segment_doc.insert_pdf(doc, from_page=start_page, to_page=end_page-1)
                
                segment_bytes = segment_doc.tobytes()
                segment_doc.close()
                
                from docling.datamodel.base_models import DocumentStream
                stream = DocumentStream(name=f"seg_{start_page}", stream=BytesIO(segment_bytes))
                print(f"  [Parser] Processing PDF chunk {start_page//chunk_size + 1}...")
                result = self.docling_converter.convert(stream)
                
                # Assign content to pages
                for item, _ in result.document.iterate_items():
                    if hasattr(item, 'prov') and item.prov:
                        p_no = start_page + item.prov[0].page_no
                        if p_no not in all_page_content:
                            all_page_content[p_no] = ""
                        if hasattr(item, 'text') and item.text:
                            all_page_content[p_no] += (item.text + "\n")
                
                gc.collect()
            doc.close()
            return all_page_content
        except Exception as e:
            logger.error(f"Docling chunked conversion failed: {e}")
            return {}

    def parse_file(self, file_path: str | Path, mode: ParsingMode = ParsingMode.SMART) -> ParseResult:
        file_path = Path(file_path)
        start_time = time.perf_counter()
        pages: List[str] = []
        method = ExtractionMethod.HYBRID

        try:
            doc = fitz.open(str(file_path))
            total_pages = len(doc)
            
            # 1. Try Docling as primary provider for layout
            print(f">>> [Parser] Starting Docling extraction (Layout-Aware) for {file_path.name}...")
            docling_results = self._get_docling_pages(file_path)
            print(f">>> [Parser] Docling finished. Post-processing {total_pages} pages...")
            
            for i in range(1, total_pages + 1):
                d_text = docling_results.get(i, docling_results.get(i-1, ""))
                
                # Check if we need OCR
                if mode == ParsingMode.OCR_ONLY or (mode == ParsingMode.SMART and self.doc_quality_score(d_text) < 0.4):
                    print(f"  [Parser] Page {i}: Low quality text. Triggering RapidOCR...")
                    ocr_text = self._get_ocr_text(doc[i-1])
                    pages.append(f"## Page {i} (OCR)\n\n{ocr_text}")
                    method = ExtractionMethod.OCR
                else:
                    pages.append(f"## Page {i}\n\n{d_text}")
            
            print(f">>> [Parser] Extraction complete for {file_path.name} (Time: {time.perf_counter() - start_time:.2f}s)")
            doc.close()
            return ParseResult(file_path.name, pages, method, time.perf_counter() - start_time)
            
        except Exception as e:
            logger.error(f"Failed to parse {file_path}: {e}")
            return ParseResult(file_path.name, [], ExtractionMethod.SKIPPED, 0.0, False, str(e))
