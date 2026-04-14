"""
Document Processing Module for Local RAG System.

This module handles the ingestion and intelligent chunking of documents.
The key insight here is that we don't just split text arbitrarily - we use
RecursiveCharacterTextSplitter to respect semantic boundaries.
"""

import os
import json
import tempfile
import re
import html
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    DOCLING_MAX_PAGES,
    ENABLE_SECTION_AWARE_CHUNKING,
    ENABLE_SEMANTIC_PARAGRAPH_CHUNKING,
    SECTION_CHUNK_MAX_CHARS,
    CHUNK_MIN_CHARS,
    CHUNK_MIN_ALPHA_RATIO,
    ENABLE_LANGUAGE_DETECTION,
)
from ingestion.parser import DocumentParser, ParsingMode, PageRecord


class DocumentProcessor:
    """
    Handles document loading using a tiered extraction pipeline (Docling/PyMuPDF/RapidOCR)
    and semantically-aware chunking.
    """
    
    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP
    ):
        """
        Initialize the document processor.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunk_min_chars = max(20, int(CHUNK_MIN_CHARS))
        self.chunk_min_alpha_ratio = float(CHUNK_MIN_ALPHA_RATIO)
        self.enable_language_detection = bool(ENABLE_LANGUAGE_DETECTION)
        
        # New high-quality parser
        self.parser = DocumentParser(
            docling_max_pages=DOCLING_MAX_PAGES,
        )
        
        # RecursiveCharacterTextSplitter tries to split on natural boundaries
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def _sanitize_text(self, text: str) -> str:
        """Clean parser/OCR artifacts so chunks are readable and retrieval-friendly."""
        if not text:
            return ""

        cleaned = unicodedata.normalize("NFKC", html.unescape(text))

        # Remove HTML-like image placeholders and markdown comments.
        cleaned = re.sub(r"<!--\s*image\s*-->", " ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"<!--\s*image\s*-\.\.\s*", " ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"<!--.*?-->", " ", cleaned, flags=re.DOTALL)

        # --- OCR-specific deep cleaning ---

        # 1. Fix numbered section headings mangled by OCR
        #    e.g. "8 4 Throughput Throughput reflects..." -> "### 8.4 Throughput\nThroughput reflects..."
        #    Pattern: line starts with digits separated by spaces, followed by a capitalized word, then repeated or body text.
        cleaned = re.sub(
            r'(?m)^(\d+(?:\s+\d+)+)\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,3})\s+(?=[A-Z])',
            lambda m: "### " + m.group(1).replace(" ", ".") + " " + m.group(2) + "\n",
            cleaned
        )

        # 2. Fix single-number section headings: "4 Throughput reflects..." -> "### 4 Throughput\n reflects..."
        cleaned = re.sub(
            r'(?m)^(\d{1,2})\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,3})\s+(?=[A-Z][a-z])',
            r'### \1 \2\n',
            cleaned
        )

        # 3. Remove stray page numbers on their own lines (e.g. lines that are just "4" or "12")
        cleaned = re.sub(r'(?m)^\s*\d{1,3}\s*$', '', cleaned)

        # 4. Normalize bullet and dash lists for clean paragraph splitting
        cleaned = re.sub(r'(?m)^[\s]*[•·▪▸►]\s*', '- ', cleaned)
        cleaned = re.sub(r'(?m)^[\s]*[–—]\s+', '- ', cleaned)

        # 5. Fix space-before-punctuation OCR artifacts ("word . Next" -> "word. Next")
        cleaned = re.sub(r'\s+([.,;:!?])', r'\1', cleaned)

        # 6. Collapse internal whitespace
        cleaned = re.sub(r"[ \t]+", " ", cleaned)

        # 7. Keep existing markdown headings clearly formatted
        cleaned = re.sub(r"\n\s*(#{1,6})\s*", r"\n\n\1 ", cleaned)

        # 8. Collapse excessive blank lines
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

        cleaned = self._remove_repeated_boilerplate_lines(cleaned)

        return cleaned.strip()

    def _remove_repeated_boilerplate_lines(self, text: str) -> str:
        """Drop likely repeated headers/footers that appear many times in a file."""
        lines = text.splitlines()
        normalized = [re.sub(r"\s+", " ", line.strip()) for line in lines]

        candidates = [
            line for line in normalized
            if 4 <= len(line) <= 90
            and not self._is_markdown_heading(line)
            and not self._is_markdown_table_separator(line)
        ]
        frequencies = Counter(candidates)
        repeated = {line for line, count in frequencies.items() if count >= 3}

        if not repeated:
            return text

        filtered_lines: List[str] = []
        for original, norm in zip(lines, normalized):
            if norm in repeated:
                continue
            filtered_lines.append(original)

        return "\n".join(filtered_lines)

    def _detect_language(self, text: str) -> str:
        """Infer coarse language tag without external dependencies."""
        if not self.enable_language_detection:
            return ""

        letters = [char for char in (text or "") if char.isalpha()]
        if not letters:
            return "unknown"

        total = len(letters)
        devanagari = sum(1 for c in letters if "\u0900" <= c <= "\u097F")
        cjk = sum(1 for c in letters if "\u4E00" <= c <= "\u9FFF")

        if devanagari / total >= 0.20:
            return "hi"
        if cjk / total >= 0.20:
            return "zh"
        return "en"

    def _is_low_signal_chunk(self, text: str) -> bool:
        """Filter out very short or noisy chunks that degrade retrieval quality."""
        chunk = (text or "").strip()
        if len(chunk) < self.chunk_min_chars:
            return True

        compact = re.sub(r"\s+", "", chunk)
        if not compact:
            return True

        alpha_num = sum(1 for ch in compact if ch.isalnum())
        ratio = alpha_num / max(1, len(compact))
        if ratio < self.chunk_min_alpha_ratio:
            return True

        tokens = re.findall(r"[A-Za-z0-9]{3,}", chunk)
        return len(tokens) < 4


    def _is_code_block_fence(self, line: str) -> bool:
        """Return True if line is a markdown code block fence."""
        return line.strip().startswith("```")

    def _is_list_item(self, line: str) -> bool:
        """Return True if line is a markdown list item."""
        stripped = line.strip()
        return bool(re.match(r"^([\-\*]|\d+\.)\s+", stripped))

    def _is_qna_start(self, line: str) -> bool:
        """Return True if line heuristically starts a Q&A pair."""
        stripped = line.strip().lower()
        return bool(re.match(r"^(q:|question:)\s+", stripped))

    def _is_markdown_table_separator(self, line: str) -> bool:
        """Return True when line is a markdown table separator row."""
        return bool(re.match(r"^\s*\|?\s*[:\-\s|]+\|\s*$", line or ""))

    def _is_markdown_heading(self, line: str) -> bool:
        """Return True when a line is a markdown heading."""
        return bool(re.match(r"^\s{0,3}#{1,6}\s+\S", line or ""))

    def _heading_level(self, line: str) -> int:
        """Return markdown heading level for a line."""
        match = re.match(r"^\s{0,3}(#{1,6})\s+(.+)$", line or "")
        return len(match.group(1)) if match else 0

    def _heading_text(self, line: str) -> str:
        """Return normalized markdown heading text."""
        match = re.match(r"^\s{0,3}#{1,6}\s+(.+)$", line or "")
        return match.group(1).strip() if match else ""

    def _extract_date_hint(self, source: str, text: str) -> str:
        """Infer a loose date hint from the source name or chunk text."""
        source_text = f"{source or ''} {text or ''}"

        patterns = [
            r"\b(20\d{2})\b",
            r"\b(\d{4}-\d{2}-\d{2})\b",
            r"\b(\d{2}/\d{2}/\d{4})\b",
            r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(20\d{2})\b",
        ]

        for pattern in patterns:
            match = re.search(pattern, source_text, flags=re.IGNORECASE)
            if match:
                return match.group(0)

        return ""

    def _extract_blocks_with_sections(self, text: str) -> List[dict]:
        """Split text into section-aware blocks while preserving markdown tables, code, lists, and qna."""
        lines = text.splitlines()
        blocks: List[dict] = []
        text_buffer: List[str] = []
        section_stack: List[Tuple[int, str]] = []
        current_section = ""
        current_level = 0
        i = 0

        def section_path() -> str:
            return " / ".join([part for _, part in section_stack if part])

        def flush_text_buffer() -> None:
            nonlocal text_buffer
            if not text_buffer:
                return
            text_block = "\n".join(text_buffer).strip()
            text_buffer = []
            if text_block:
                blocks.append({
                    "data_type": "text",
                    "content": text_block,
                    "section": current_section,
                    "section_path": section_path(),
                    "heading_level": current_level,
                })

        while i < len(lines):
            current = lines[i]
            next_line = lines[i + 1] if i + 1 < len(lines) else ""

            # 1. Code blocks
            if self._is_code_block_fence(current):
                flush_text_buffer()
                code_lines = [current]
                i += 1
                while i < len(lines) and not self._is_code_block_fence(lines[i]):
                    code_lines.append(lines[i])
                    i += 1
                if i < len(lines):
                    code_lines.append(lines[i])
                    i += 1
                blocks.append({
                    "data_type": "code",
                    "content": "\n".join(code_lines).strip(),
                    "section": current_section,
                    "section_path": section_path(),
                    "heading_level": current_level,
                })
                continue

            # 2. Lists
            if self._is_list_item(current):
                flush_text_buffer()
                list_lines = [current]
                i += 1
                while i < len(lines):
                    if self._is_list_item(lines[i]) or (lines[i].strip() and not self._is_markdown_heading(lines[i]) and not self._is_code_block_fence(lines[i]) and "|" not in lines[i]):
                        list_lines.append(lines[i])
                        i += 1
                    else:
                        break
                blocks.append({
                    "data_type": "list",
                    "content": "\n".join(list_lines).strip(),
                    "section": current_section,
                    "section_path": section_path(),
                    "heading_level": current_level,
                })
                continue

            # 3. Q&A Pairs
            if self._is_qna_start(current):
                flush_text_buffer()
                qna_lines = [current]
                i += 1
                while i < len(lines):
                    if self._is_markdown_heading(lines[i]) or self._is_qna_start(lines[i]):
                        break
                    if not lines[i].strip() and i+1 < len(lines) and self._is_qna_start(lines[i+1]):
                        break
                    qna_lines.append(lines[i])
                    i += 1
                blocks.append({
                    "data_type": "qna",
                    "content": "\n".join(qna_lines).strip(),
                    "section": current_section,
                    "section_path": section_path(),
                    "heading_level": current_level,
                })
                continue

            # 4. Headings
            if self._is_markdown_heading(current):
                flush_text_buffer()
                level = self._heading_level(current)
                heading = self._heading_text(current)
                while section_stack and section_stack[-1][0] >= level:
                    section_stack.pop()
                section_stack.append((level, heading))
                current_section = heading
                current_level = level
                i += 1
                continue

            # 5. Tables
            if "|" in current and self._is_markdown_table_separator(next_line):
                flush_text_buffer()
                table_lines = [current, next_line]
                i += 2
                while i < len(lines) and lines[i].strip() and "|" in lines[i]:
                    table_lines.append(lines[i])
                    i += 1

                table_block = "\n".join(table_lines).strip()
                if table_block:
                    blocks.append({
                        "data_type": "table",
                        "content": table_block,
                        "section": current_section,
                        "section_path": section_path(),
                        "heading_level": current_level,
                    })
                continue

            text_buffer.append(current)
            i += 1

        flush_text_buffer()
        return blocks

    def _table_shape(self, table_markdown: str) -> Tuple[int, int]:
        """Return (columns, rows) from a markdown table block."""
        lines = [line for line in table_markdown.splitlines() if line.strip()]
        if len(lines) < 2:
            return 0, 0

        headers = [c.strip() for c in lines[0].strip().strip("|").split("|")]
        columns = len([c for c in headers if c or len(headers) == 1])
        rows = max(0, len(lines) - 2)
        return columns, rows

    def _process_table_to_json(self, table_markdown: str) -> List[dict]:
        """Convert markdown table to a list of JSON-like dict row chunks."""
        lines = [line.strip() for line in table_markdown.splitlines() if line.strip()]
        if len(lines) < 2:
            return []
        
        headers = [c.strip() for c in lines[0].strip("|").split("|")]
        json_rows = []
        for row_line in lines[2:]:
            if not row_line.strip() or "---" in row_line:
                continue
            cells = [c.strip() for c in row_line.strip("|").split("|")]
            row_dict = {}
            for idx, header in enumerate(headers):
                val = cells[idx] if idx < len(cells) else ""
                if header:
                    row_dict[header] = val
            if row_dict:
                json_rows.append(row_dict)
        return json_rows
    
    def load_document(self, file_path: str, mode: ParsingMode = ParsingMode.SMART) -> Tuple[str, List[PageRecord]]:
        """
        Load a document based on its file extension.
        Returns a tuple of (markdown_text, list_of_page_records).
        """
        path = Path(file_path)
        ext = path.suffix.lower()
        pages = []
        
        if ext in {'.pdf', '.docx', '.pptx'}:
            result = self.parser.parse_file(path, mode=mode)
            if not result.success:
                raise ValueError(f"Parsing failed for {file_path}: {result.error}")
            markdown = result.markdown
            pages = result.pages
        elif ext == '.txt':
            with open(file_path, 'r', encoding='utf-8') as f:
                markdown = f.read()
            pages = [PageRecord(page_no=1, text=markdown, char_start=0, char_end=len(markdown), page_label="1")]
        else:
            raise ValueError(f"Unsupported file type: {ext}")
            
        # USER REQUEST: Save only the latest raw extraction to a fixed file for inspection
        try:
            os.makedirs("tmp", exist_ok=True)
            with open("tmp/latest_extraction.md", "w", encoding="utf-8") as f:
                f.write(markdown)
        except Exception as e:
            print(f"Warning: Could not save latest_extraction.md: {e}")
            
        return markdown, pages
    
    def load_from_uploaded_file(self, uploaded_file, **kwargs) -> Tuple[str, List[PageRecord]]:
        """
        Load document from a Streamlit uploaded file object.
        """
        file_ext = os.path.splitext(uploaded_file.name)[1].lower()
        
        if file_ext == '.txt':
            text = uploaded_file.read().decode('utf-8')
            return text, [PageRecord(page_no=1, text=text, char_start=0, char_end=len(text), page_label="1")]
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
            tmp_file.write(uploaded_file.getbuffer())
            tmp_path = tmp_file.name
            
        try:
            return self.load_document(tmp_path, mode=kwargs.get("mode", ParsingMode.SMART))
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    
    def chunk_text(self, text: str, source: str = "uploaded_document", pages: List[PageRecord] = None) -> List[Document]:
        """
        Split text into semantically meaningful chunks.
        """
        # Clean extracted markdown/OCR artifacts before splitting.
        cleaned_text = self._sanitize_text(text)
        blocks = self._extract_blocks_with_sections(cleaned_text)

        documents: List[Document] = []
        for block in blocks:
            # Fallback block_type explicitly if missing
            data_type = block.get("data_type", block.get("block_type", "text"))
            block_content = block["content"]
            
            # Find associated page and Logical Page Label
            # We use the character offset within the cleaned text to match back to PageRecords
            page_no = 1
            page_label = "1"
            
            if pages:
                # Find where this block's content starts in the ORIGINAL markdown
                # (Heuristic search because _sanitize_text might have shifted offsets slightly)
                probe = block_content[:100].strip()
                match_idx = text.find(probe)
                if match_idx != -1:
                    for p in pages:
                        if p.char_start <= match_idx <= p.char_end:
                            page_no = p.page_no
                            page_label = p.page_label
                            break

            section = block.get("section", "")
            section_path = block.get("section_path", "")
            heading_level = int(block.get("heading_level", 0) or 0)
            date_hint = self._extract_date_hint(source, f"{section_path}\n{block_content}")
            language = self._detect_language(block_content)
            
            importance_score = 1.0
            if data_type in ["code", "list", "qna"]:
                importance_score = 1.2
            elif data_type == "table":
                importance_score = 1.5

            common_metadata = {
                "source": source,
                "type": data_type,
                "data_type": data_type,
                "page_no": page_no,
                "page_label": page_label,
                "section": section,
                "section_path": section_path,
                "heading_level": heading_level,
                "date": date_hint,
                "language": language,
                "timestamp": datetime.now().isoformat(),
                "importance_score": importance_score
            }

            if data_type == "table":
                cols, rows = self._table_shape(block_content)
                json_rows = self._process_table_to_json(block_content)
                
                # Header+row chunking if too many rows
                chunk_size_rows = 5
                
                if not json_rows:
                    # Fallback to pure string if parse fail
                    meta = common_metadata.copy()
                    meta.update({
                        "table_columns": cols,
                        "table_rows": rows,
                        "text_length": len(block_content)
                    })
                    documents.append(Document(page_content=block_content, metadata=meta))
                    continue
                
                for r_idx in range(0, len(json_rows), chunk_size_rows):
                    row_subset = json_rows[r_idx:r_idx+chunk_size_rows]
                    json_str = json.dumps(row_subset, ensure_ascii=False)
                    meta = common_metadata.copy()
                    meta.update({
                        "table_columns": cols,
                        "table_rows": len(json_rows),
                        "text_length": len(json_str)
                    })
                    documents.append(Document(page_content=json_str, metadata=meta))
                continue

            if data_type in ["code", "list", "qna"]:
                if len(block_content) <= 3000:
                    text_chunks = [block_content]
                else:
                    text_chunks = self.text_splitter.split_text(block_content)
            elif ENABLE_SECTION_AWARE_CHUNKING and len(block_content) <= SECTION_CHUNK_MAX_CHARS:
                text_chunks = [block_content]
            elif ENABLE_SEMANTIC_PARAGRAPH_CHUNKING:
                text_chunks = self.text_splitter.split_text(block_content)
            else:
                step = max(1, self.chunk_size - self.chunk_overlap)
                text_chunks = [block_content[i:i + self.chunk_size] for i in range(0, len(block_content), step)]

            for chunk in text_chunks:
                if self._is_low_signal_chunk(chunk):
                    continue
                meta = common_metadata.copy()
                meta.update({"text_length": len(chunk)})
                documents.append(Document(page_content=chunk, metadata=meta))

        total = len(documents)
        for idx, doc in enumerate(documents):
            doc.metadata["chunk_id"] = idx
            doc.metadata["total_chunks"] = total
        
        return documents
    
    def process_document(
        self, 
        file_path: str = None, 
        uploaded_file = None,
        source_name: str = None,
        mode: ParsingMode = ParsingMode.SMART
    ) -> List[Document]:
        """
        Complete pipeline: load and chunk a document.
        """
        if uploaded_file is not None:
            text, pages = self.load_from_uploaded_file(uploaded_file, mode=mode)
            source = source_name or uploaded_file.name
        elif file_path is not None:
            text, pages = self.load_document(file_path, mode=mode)
            source = source_name or os.path.basename(file_path)
        else:
            raise ValueError("Either file_path or uploaded_file must be provided")
        
        return self.chunk_text(text, source, pages=pages)