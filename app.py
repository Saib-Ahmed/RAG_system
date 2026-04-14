"""
Streamlit Application for Local RAG System.

This provides a clean, user-friendly interface for:
1. Uploading documents (PDFs, TXT files)
2. Asking questions about the documents
3. Viewing retrieved sources and answers
"""

import os
import streamlit as st
import time
import requests
import warnings
import re
import html
import logging
import hashlib
import json
from typing import List, Optional, Tuple
import streamlit.components.v1 as components


def _suppress_known_transformers_path_warning() -> None:
    """Suppress known noisy transformers warning without hiding other warnings."""
    _original_showwarning = warnings.showwarning

    def _filtered_showwarning(message, category, filename, lineno, file=None, line=None):
        text = str(message)
        if "Accessing `__path__` from `.models." in text and "Returning `__path__` instead." in text:
            return
        return _original_showwarning(message, category, filename, lineno, file=file, line=line)

    warnings.showwarning = _filtered_showwarning
    warnings.filterwarnings(
        "ignore",
        message=r"Accessing `__path__` from `\.models\..*",
    )

    class _TransformersPathFilter(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            message = record.getMessage()
            return not (
                "Accessing `__path__` from `.models." in message
                and "Returning `__path__` instead." in message
            )

    noisy_loggers = [
        "transformers",
        "transformers.utils.import_utils",
        "transformers.utils.generic",
    ]
    for logger_name in noisy_loggers:
        logging.getLogger(logger_name).addFilter(_TransformersPathFilter())


_suppress_known_transformers_path_warning()

from rag_engine import RAGEngine
from ingestion.parser import ParsingMode
from evaluation import build_benchmark_from_kb, benchmark_retrieval, summarize_telemetry
from config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    LLM_MODEL,
    EMBEDDING_MODEL,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    RETRIEVAL_TOP_K,
    RETRIEVAL_SCORE_THRESHOLD,
)


def _clean_preview_text(text: str) -> str:
    """Make source previews readable by stripping parser artifacts."""
    if not text:
        return ""
    cleaned = html.unescape(text)
    cleaned = re.sub(r"<!--.*?-->", " ", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"\n\s*#{1,6}\s*", "\n", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _split_markdown_row(row: str) -> List[str]:
    """Split a markdown table row into cells."""
    raw = row.strip().strip("|")
    return [cell.strip() for cell in raw.split("|")]


def _extract_first_markdown_table(text: str) -> Tuple[str, Optional[List[str]], str]:
    """Extract the first markdown table from text as (before, table_lines, after)."""
    lines = text.splitlines()
    table_start = -1
    separator_idx = -1

    for i in range(len(lines) - 1):
        if "|" not in lines[i]:
            continue
        if re.match(r"^\s*\|?\s*[:\-\s|]+\|\s*$", lines[i + 1]):
            table_start = i
            separator_idx = i + 1
            break

    if table_start == -1:
        return text, None, ""

    table_end = separator_idx
    for j in range(separator_idx + 1, len(lines)):
        if "|" not in lines[j] or not lines[j].strip():
            break
        table_end = j

    before = "\n".join(lines[:table_start]).strip()
    table_lines = lines[table_start : table_end + 1]
    after = "\n".join(lines[table_end + 1 :]).strip()
    return before, table_lines, after


def _parse_markdown_table(table_lines: List[str]) -> Tuple[List[str], List[List[str]]]:
    """Parse markdown table lines into headers and rows."""
    if len(table_lines) < 2:
        return [], []

    headers = _split_markdown_row(table_lines[0])
    if not headers:
        return [], []

    rows: List[List[str]] = []
    for row_line in table_lines[2:]:
        row = _split_markdown_row(row_line)
        if not any(cell for cell in row):
            continue
        if len(row) < len(headers):
            row.extend([""] * (len(headers) - len(row)))
        elif len(row) > len(headers):
            row = row[: len(headers)]
        rows.append(row)

    return headers, rows


def _render_source_card(index: int, source_name: str, chunk_id, score, raw_text: str) -> None:
    """Render a source with readable text and optional markdown table preview."""
    score_text = f" | Score {score:.3f}" if isinstance(score, (int, float)) else ""
    st.markdown(f"**Source {index}: {source_name} (Chunk {chunk_id}{score_text})**")

    preview = _clean_preview_text(raw_text)
    before, table_lines, after = _extract_first_markdown_table(preview)

    if before:
        st.markdown(before[:900] + ("..." if len(before) > 900 else ""))

    if table_lines:
        headers, rows = _parse_markdown_table(table_lines)
        if headers and rows:
            table_records = [dict(zip(headers, row)) for row in rows]
            st.dataframe(table_records, use_container_width=True, hide_index=True)
        else:
            st.code("\n".join(table_lines[:12]))

    if after:
        st.markdown(after[:500] + ("..." if len(after) > 500 else ""))

    st.divider()


def _render_copy_answer_button(answer_text: str, key_suffix: str) -> None:
    """Render a clipboard copy button for a single assistant answer."""
    if not answer_text:
        return

    safe_suffix = re.sub(r"[^a-zA-Z0-9_-]", "_", key_suffix)
    payload = json.dumps(answer_text)
    components.html(
        f"""
        <div style=\"margin: 0.35rem 0 0.5rem 0;\">
            <button id=\"copy-btn-{safe_suffix}\" style=\"
                border: 1px solid #d0d7de;
                background: #f6f8fa;
                color: #24292f;
                border-radius: 6px;
                padding: 0.35rem 0.6rem;
                cursor: pointer;
                font-size: 0.85rem;
            \">Copy Answer</button>
            <span id=\"copy-status-{safe_suffix}\" style=\"
                margin-left: 0.5rem;
                font-size: 0.82rem;
                color: #57606a;
            \"></span>
        </div>
        <script>
            const answerText = {payload};
            const btn = document.getElementById("copy-btn-{safe_suffix}");
            const status = document.getElementById("copy-status-{safe_suffix}");
            if (btn) {{
                btn.onclick = async () => {{
                    try {{
                        await navigator.clipboard.writeText(answerText);
                        status.textContent = "Copied";
                    }} catch (err) {{
                        status.textContent = "Copy failed";
                    }}
                }};
            }}
        </script>
        """,
        height=48,
    )

# Page configuration
st.set_page_config(
    page_title="Local RAG System",
    page_icon="🦙",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .source-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 0.5rem;
        border-left: 4px solid #1E88E5;
        color: #000;
        font-size: 0.95rem;
    }
    .stats-card {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
    .answer-box {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border: 1px solid #dee2e6;
    }
</style>
""", unsafe_allow_html=True)


def get_available_ollama_models():
    """Fetch list of available models from Ollama API."""
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code == 200:
            data = response.json()
            models = [model["name"] for model in data.get("models", [])]
            return sorted(models) if models else []
    except Exception as e:
        st.warning(f"⚠️ Could not fetch Ollama models: {e}")
    return []


def initialize_session_state():
    """Initialize session state with default config values."""
    if "current_llm_model" not in st.session_state:
        st.session_state.current_llm_model = LLM_MODEL
    if "current_temperature" not in st.session_state:
        st.session_state.current_temperature = LLM_TEMPERATURE
    if "current_max_tokens" not in st.session_state:
        st.session_state.current_max_tokens = LLM_MAX_TOKENS
    if "current_chunk_size" not in st.session_state:
        st.session_state.current_chunk_size = CHUNK_SIZE
    if "current_chunk_overlap" not in st.session_state:
        st.session_state.current_chunk_overlap = CHUNK_OVERLAP
    if "current_retrieval_k" not in st.session_state:
        st.session_state.current_retrieval_k = RETRIEVAL_TOP_K
    if "current_retrieval_score_threshold" not in st.session_state:
        st.session_state.current_retrieval_score_threshold = RETRIEVAL_SCORE_THRESHOLD
    if "current_source_filter" not in st.session_state:
        st.session_state.current_source_filter = "All"
    if "current_type_filter" not in st.session_state:
        st.session_state.current_type_filter = "all"
    if "current_date_filter" not in st.session_state:
        st.session_state.current_date_filter = ""
    if "current_section_filter" not in st.session_state:
        st.session_state.current_section_filter = "All"
    if "lazy_loading_mode" not in st.session_state:
        st.session_state.lazy_loading_mode = True
    if "benchmark_output_path" not in st.session_state:
        st.session_state.benchmark_output_path = "benchmark_examples/generated_benchmark.jsonl"
    if "benchmark_max_cases" not in st.session_state:
        st.session_state.benchmark_max_cases = 100
    if "benchmark_min_chars" not in st.session_state:
        st.session_state.benchmark_min_chars = 120
    if "benchmark_no_answer_cases" not in st.session_state:
        st.session_state.benchmark_no_answer_cases = 0
    if "benchmark_input_path" not in st.session_state:
        st.session_state.benchmark_input_path = "benchmark_examples/generated_benchmark.jsonl"
    if "benchmark_run_generation" not in st.session_state:
        st.session_state.benchmark_run_generation = False
    if "benchmark_top_k" not in st.session_state:
        st.session_state.benchmark_top_k = st.session_state.current_retrieval_k
    if "benchmark_results" not in st.session_state:
        st.session_state.benchmark_results = None
    if "benchmark_telemetry_path" not in st.session_state:
        st.session_state.benchmark_telemetry_path = "./qdrant_db/telemetry.jsonl"

@st.cache_resource
def get_rag_engine(llm_model, temperature, max_tokens, chunk_size, chunk_overlap, retrieval_top_k, retrieval_score_threshold, lazy_loading_mode):
    """Cached function to initialize and return the RAG engine."""
    return RAGEngine(
        llm_model=llm_model,
        temperature=temperature,
        max_tokens=max_tokens,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        retrieval_top_k=retrieval_top_k,
        retrieval_score_threshold=retrieval_score_threshold,
        auto_load_models=not lazy_loading_mode
    )


def main():
    """Main application function."""
    
    # Initialize session state
    initialize_session_state()
    
    # Header
    st.markdown('<p class="main-header">🦙 Private Local RAG System</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Chat with your documents • 100% Private • No Internet Required</p>',
        unsafe_allow_html=True
    )
    
    # Initialize RAG engine with dynamic config using caching
    try:
        rag_engine = get_rag_engine(
            llm_model=st.session_state.current_llm_model,
            temperature=st.session_state.current_temperature,
            max_tokens=st.session_state.current_max_tokens,
            chunk_size=st.session_state.current_chunk_size,
            chunk_overlap=st.session_state.current_chunk_overlap,
            retrieval_top_k=st.session_state.current_retrieval_k,
            retrieval_score_threshold=st.session_state.current_retrieval_score_threshold,
            lazy_loading_mode=st.session_state.get("lazy_loading_mode", True)
        )
    except Exception as e:
        st.error(f"""
        **Failed to initialize RAG engine.**
        
        Make sure Ollama is running and you have pulled the required models:
        ```bash
        ollama pull qwen2.5:3b
        ollama pull bge-m3
        ```
        
        Error: {str(e)}
        """)
        return
    
    # Ensure chat history file exists
    HIST_FILE = "chat_history_sessions.json"
    if not os.path.exists(HIST_FILE):
        with open(HIST_FILE, 'w', encoding='utf-8') as f:
            json.dump({}, f)

    def _safe_json_default(obj):
        """Handle non-serializable types (e.g. numpy floats) in session save."""
        try:
            return float(obj)
        except (TypeError, ValueError):
            return str(obj)

    def load_sessions():
        try:
            with open(HIST_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            return {}

    def save_sessions(sessions):
        with open(HIST_FILE, 'w', encoding='utf-8') as f:
            json.dump(sessions, f, default=_safe_json_default)

    if 'chat_sessions' not in st.session_state:
        st.session_state.chat_sessions = load_sessions()

    # Sidebar for document management
    with st.sidebar:
        st.header("⚡ System Performance")
        
        # New Consolidated Logic: Performance vs Low RAM
        perf_mode = st.radio(
            "AI Loading Strategy",
            ["🍃 Low RAM (Lazy)", "🚀 Performance (Pre-load)"],
            index=0 if st.session_state.lazy_loading_mode else 1,
            help="Low RAM loads models only when used. Performance loads all models on startup for zero-lag querying."
        )
        st.session_state.lazy_loading_mode = (perf_mode == "🍃 Low RAM (Lazy)")
        
        if st.session_state.lazy_loading_mode:
            st.caption("Low RAM Mode: AI models will sleep until a query is fired.")
        else:
            st.caption("Performance Mode: All models kept warm in RAM for instant response.")

        if st.button("🗑️ Purge All Models", help="Forcefully unload models from RAM. They will reload on next use."):
            rag_engine.purge_models()
            st.success("Models purged from RAM.")
            
        st.divider()

        st.header("💬 Chat Sessions")
        session_names = ["New Session"] + list(st.session_state.chat_sessions.keys())
        current_session_selection = st.selectbox("Select Session", session_names)

        # Handle active session logic safely (use timestamp to avoid name collisions)
        if current_session_selection == "New Session":
            session_num = len(st.session_state.chat_sessions) + 1
            candidate = f"Session {session_num}"
            while candidate in st.session_state.chat_sessions:
                session_num += 1
                candidate = f"Session {session_num}"
            st.session_state.active_session_id = candidate
        else:
            st.session_state.active_session_id = current_session_selection

        if st.session_state.active_session_id not in st.session_state.chat_sessions:
            st.session_state.chat_sessions[st.session_state.active_session_id] = []
            save_sessions(st.session_state.chat_sessions)

        # Force message reload on session switch
        st.session_state.messages = st.session_state.chat_sessions[st.session_state.active_session_id]

        st.divider()

        st.header("📄 Document Management")
        
        extraction_mode_label = st.radio(
            "Extraction Mode",
            ["🚀 Hybrid (Smart)", "📄 Docling Only (Layout)", "🔍 OCR Only (Full Scan)"],
            index=0,
            help="Hybrid uses Docling/Text for speed. Docling Only uses structured parsing. OCR Only forces full image-to-text scan."
        )
        
        mode_map = {
            "🚀 Hybrid (Smart)": ParsingMode.SMART,
            "📄 Docling Only (Layout)": ParsingMode.DOCLING_ONLY,
            "🔍 OCR Only (Full Scan)": ParsingMode.OCR_ONLY
        }
        parsing_mode = mode_map[extraction_mode_label]
        
        # File uploader
        uploaded_files = st.file_uploader(
            "Upload Documents",
            type=['pdf', 'txt', 'docx', 'pptx'],
            accept_multiple_files=True,
            help="Upload PDF, TXT, DOCX, or PPTX files to add to your knowledge base"
        )

        if uploaded_files:
            if st.button("📥 Process Documents", type="primary"):
                total_chunks = 0
                progress_text = "Preparing to process documents..."
                progress_bar = st.progress(0, text=progress_text)
                
                for idx, uploaded_file in enumerate(uploaded_files):
                    progress_val = idx / len(uploaded_files)
                    progress_bar.progress(progress_val, text=f"Processing {uploaded_file.name}...")
                    
                    def update_progress(current, total):
                        base = idx / len(uploaded_files)
                        share = 1 / len(uploaded_files)
                        p = base + (current / total) * share
                        progress_bar.progress(min(0.99, p), text=f"Saving {uploaded_file.name}: {current}/{total} chunks...")
                    
                    try:
                        num_chunks, source = rag_engine.ingest_file(
                            uploaded_file=uploaded_file,
                            progress_callback=update_progress,
                            mode=parsing_mode
                        )
                        total_chunks += num_chunks
                        st.success(f"✅ {source}: {num_chunks} chunks")
                    except Exception as e:
                        st.error(f"❌ {uploaded_file.name}: {str(e)}")
                
                progress_bar.progress(1.0, text="Finalizing database...")
                if total_chunks > 0:
                    st.success(f"Total: {total_chunks} chunks added to knowledge base")
        
        st.divider()
        
        # Database statistics
        st.header("📊 Knowledge Base Stats")
        stats = rag_engine.get_collection_stats()
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Status", stats["status"].upper())
        with col2:
            st.metric("Chunks", stats.get("num_chunks", 0))
        
        st.divider()
        
        # Configuration display
        st.header("⚙️ Configuration Editor")
        
        # Get available models
        with st.spinner("🔍 Fetching available Ollama models..."):
            available_models = get_available_ollama_models()
        
        if available_models:
            st.session_state.current_llm_model = st.selectbox(
                "🤖 LLM Model",
                options=available_models,
                index=available_models.index(st.session_state.current_llm_model) if st.session_state.current_llm_model in available_models else 0,
                help="Select which LLM model to use for Q&A"
            )
        else:
            st.selectbox(
                "🤖 LLM Model",
                options=[st.session_state.current_llm_model],
                help="Could not fetch models from Ollama. Make sure Ollama is running."
            )
        
        st.divider()
        
        st.subheader("📊 Response Settings")
        col1, col2 = st.columns(2)
        with col1:
            st.session_state.current_temperature = st.slider(
                "🌡️ Temperature",
                min_value=0.0,
                max_value=1.0,
                value=st.session_state.current_temperature,
                step=0.1,
                help="Higher = faster & creative, Lower = precise & slow"
            )
        with col2:
            st.session_state.current_max_tokens = st.slider(
                "📏 Max Tokens",
                min_value=100,
                max_value=1000,
                value=st.session_state.current_max_tokens,
                step=50,
                help="Maximum response length (higher = slower)"
            )
        
        st.divider()
        
        st.subheader("📚 Document Processing")
        col1, col2 = st.columns(2)
        with col1:
            st.session_state.current_chunk_size = st.slider(
                "Chunk Size",
                min_value=300,
                max_value=1500,
                value=st.session_state.current_chunk_size,
                step=100,
                help="Characters per chunk (smaller = faster retrieval)"
            )
        with col2:
            st.session_state.current_chunk_overlap = st.slider(
                "Chunk Overlap",
                min_value=0,
                max_value=500,
                value=st.session_state.current_chunk_overlap,
                step=50,
                help="Overlap between chunks (preserves context)"
            )
        
        st.session_state.current_retrieval_k = st.slider(
            "Retrieval Top-K",
            min_value=1,
            max_value=10,
            value=st.session_state.current_retrieval_k,
            step=1,
            help="Number of document chunks to retrieve (higher = slower)"
        )

        st.session_state.current_retrieval_score_threshold = st.slider(
            "Retrieval Score Threshold",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state.current_retrieval_score_threshold),
            step=0.05,
            help="Minimum similarity score to consider a chunk relevant"
        )
        st.info(f"Current retrieval threshold: {st.session_state.current_retrieval_score_threshold:.2f}")

        st.divider()
        st.subheader("Metadata Filters")

        available_sources = []
        try:
            available_sources = rag_engine.get_available_sources()
        except Exception:
            available_sources = []

        source_options = ["All"] + available_sources
        default_source_index = 0
        if st.session_state.current_source_filter in source_options:
            default_source_index = source_options.index(st.session_state.current_source_filter)

        st.session_state.current_source_filter = st.selectbox(
            "Source",
            options=source_options,
            index=default_source_index,
            help="Limit retrieval to one specific source document"
        )

        type_options = ["all", "text", "table"]
        st.session_state.current_type_filter = st.selectbox(
            "Chunk Type",
            options=type_options,
            index=type_options.index(st.session_state.current_type_filter)
            if st.session_state.current_type_filter in type_options
            else 0,
            help="Filter retrieval by chunk type"
        )

        st.session_state.current_date_filter = st.text_input(
            "Date (optional)",
            value=st.session_state.current_date_filter,
            placeholder="e.g. 2024",
            help="Exact metadata date match if your chunks contain a date field"
        )

        available_sections = []
        try:
            available_sections = rag_engine.get_available_sections()
        except Exception:
            available_sections = []

        section_options = ["All"] + available_sections
        default_section_index = 0
        if st.session_state.current_section_filter in section_options:
            default_section_index = section_options.index(st.session_state.current_section_filter)

        st.session_state.current_section_filter = st.selectbox(
            "Section",
            options=section_options,
            index=default_section_index,
            help="Limit retrieval to a specific section or heading path"
        )
        
        st.divider()
        
        st.subheader("📌 Current Config Summary")
        config_summary = f"""
        **LLM Model:** `{st.session_state.current_llm_model}`  
        **Temperature:** `{st.session_state.current_temperature}`  
        **Max Tokens:** `{st.session_state.current_max_tokens}`  
        **Chunk Size:** `{st.session_state.current_chunk_size}`  
        **Chunk Overlap:** `{st.session_state.current_chunk_overlap}`  
        **Retrieval Top-K:** `{st.session_state.current_retrieval_k}`  
        **Score Threshold:** `{st.session_state.current_retrieval_score_threshold}`  
        **Source Filter:** `{st.session_state.current_source_filter}`  
        **Type Filter:** `{st.session_state.current_type_filter}`  
        **Section Filter:** `{st.session_state.current_section_filter}`
        """
        st.caption(config_summary)

        st.divider()

        st.subheader("📏 Retrieval Benchmark")
        st.caption(
            "Evaluation process: build labeled test cases from indexed chunks, then run retrieval and optional generation over each case. "
            "Data used: newline-delimited JSON benchmark records (one case per line) containing a question and expected labels "
            "such as expected source/chunk, expected text span, and optional metadata filters."
        )

        st.session_state.benchmark_output_path = st.text_input(
            "Benchmark output path",
            value=st.session_state.benchmark_output_path,
            help="Where to write the generated benchmark JSONL"
        )
        st.session_state.benchmark_max_cases = st.number_input(
            "Max benchmark cases",
            min_value=10,
            max_value=1000,
            value=int(st.session_state.benchmark_max_cases),
            step=10,
        )
        st.session_state.benchmark_min_chars = st.number_input(
            "Min chunk chars",
            min_value=20,
            max_value=2000,
            value=int(st.session_state.benchmark_min_chars),
            step=10,
        )
        st.session_state.benchmark_no_answer_cases = st.number_input(
            "NO_ANSWER cases",
            min_value=0,
            max_value=50,
            value=int(st.session_state.benchmark_no_answer_cases),
            step=1,
            help="Append synthetic rejection tests to the generated benchmark"
        )

        build_col1, build_col2 = st.columns(2)
        with build_col1:
            if st.button("Build benchmark"):
                with st.spinner("Building benchmark from the knowledge base..."):
                    try:
                        benchmark_output_path = str(st.session_state.get("benchmark_output_path") or "benchmark_examples/generated_benchmark.jsonl")
                        result = build_benchmark_from_kb(
                            benchmark_output_path,
                            max_cases=int(st.session_state.benchmark_max_cases),
                            min_chars=int(st.session_state.benchmark_min_chars),
                            no_answer_cases=int(st.session_state.benchmark_no_answer_cases),
                        )
                        st.session_state.benchmark_results = result
                        st.success(f"Wrote {result.get('cases', 0)} case(s) to {result.get('output_path')}")
                    except Exception as e:
                        st.error(f"Benchmark build failed: {e}")
        with build_col2:
            if st.button("Refresh telemetry summary"):
                try:
                    telemetry_path = st.session_state.benchmark_telemetry_path
                    st.session_state.benchmark_results = summarize_telemetry(telemetry_path)
                    st.success("Telemetry summary refreshed")
                except Exception as e:
                    st.error(f"Telemetry summary failed: {e}")

        st.session_state.benchmark_input_path = st.text_input(
            "Benchmark input path",
            value=st.session_state.benchmark_input_path,
            help="JSONL benchmark file to evaluate"
        )
        st.session_state.benchmark_top_k = st.slider(
            "Benchmark top-k",
            min_value=1,
            max_value=20,
            value=int(st.session_state.benchmark_top_k),
            step=1,
        )
        st.session_state.benchmark_run_generation = st.checkbox(
            "Include generation latency",
            value=bool(st.session_state.benchmark_run_generation),
            help="Measure end-to-end latency, not just retrieval"
        )

        if st.button("Run benchmark"):
            with st.spinner("Running retrieval benchmark..."):
                try:
                    benchmark_input_path = str(st.session_state.get("benchmark_input_path") or "benchmark_examples/generated_benchmark.jsonl")
                    result = benchmark_retrieval(
                        benchmark_input_path,
                        top_k=int(st.session_state.benchmark_top_k),
                        run_generation=bool(st.session_state.benchmark_run_generation),
                    )
                    st.session_state.benchmark_results = result
                    st.success("Benchmark complete")
                except Exception as e:
                    st.error(f"Benchmark failed: {e}")

        if st.session_state.benchmark_results:
            if st.session_state.benchmark_results.get("generation_enabled"):
                st.info(
                    "This run includes end-to-end evaluation: retrieval matching plus answer-generation latency measured on labeled JSONL cases."
                )
            else:
                st.info(
                    "This run includes retrieval-only evaluation: recall and retrieval latency measured on labeled JSONL cases."
                )
            st.json(st.session_state.benchmark_results)
        
        st.divider()
        
        # Clear database button
        if st.button("🗑️ Clear Knowledge Base", type="secondary"):
            rag_engine.clear_database()
            st.cache_resource.clear()
            st.success("Knowledge base cleared!")
            st.rerun()
    
    # Main chat interface
    st.header("💬 Ask Your Documents")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                suffix_seed = f"history-{len(message['content'])}-{message['content'][:80]}"
                suffix = hashlib.md5(suffix_seed.encode("utf-8")).hexdigest()[:10]
                _render_copy_answer_button(message["content"], f"assistant-{suffix}")
            if "sources" in message and message["sources"]:
                with st.expander("📚 View Sources"):
                    for i, source in enumerate(message["sources"]):
                        score = source["metadata"].get("retrieval_score")
                        _render_source_card(
                            index=i + 1,
                            source_name=source["metadata"].get("source", "Unknown"),
                            chunk_id=source["metadata"].get("chunk_id", "?"),
                            score=score,
                            raw_text=source["content"],
                        )
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            # Use a status container for better reasoning feedback
            with st.status("Thinking...", expanded=True) as status:
                start_time = time.time()
                query_filters = {}
                
                # Internal callback to update status
                def update_status(text, progress_float):
                    status.update(label=text, state="running")
                
                if st.session_state.current_source_filter != "All":
                    query_filters["source"] = st.session_state.current_source_filter
                if st.session_state.current_type_filter != "all":
                    query_filters["type"] = st.session_state.current_type_filter
                date_filter_raw = st.session_state.get("current_date_filter", "")
                date_filter = date_filter_raw.strip() if isinstance(date_filter_raw, str) else ""
                if date_filter:
                    query_filters["date"] = date_filter
                if st.session_state.current_section_filter != "All":
                    query_filters["section"] = st.session_state.current_section_filter

                # Pass history
                history = st.session_state.messages[:-1] # Exclude current prompt
                
                answer, sources = rag_engine.query(
                    prompt,
                    metadata_filters=query_filters if query_filters else None,
                    chat_history=history,
                    status_callback=update_status
                )
                elapsed_time = time.time() - start_time
                status.update(label=f"Done! ({elapsed_time:.1f}s)", state="complete", expanded=False)
            
            st.markdown(answer)
            _render_copy_answer_button(answer, f"live-{len(st.session_state.messages)}")
            st.caption(f"⏱️ Response generated in {elapsed_time:.2f} seconds")
            metrics = getattr(rag_engine, "last_query_metrics", {}) or {}
            if metrics:
                confidence = metrics.get("confidence")
                validation_passed = metrics.get("validation_passed")
                if confidence is not None:
                    st.caption(f"🧠 Confidence: {confidence:.2f}")
                if validation_passed is not None:
                    st.caption(f"✅ Grounding check: {'passed' if validation_passed else 'failed'}")
            
            # Show sources
            if sources:
                with st.expander("📚 View Sources"):
                    for i, doc in enumerate(sources):
                        _render_source_card(
                            index=i + 1,
                            source_name=doc.metadata.get("source", "Unknown"),
                            chunk_id=doc.metadata.get("chunk_id", "?"),
                            score=doc.metadata.get("retrieval_score"),
                            raw_text=doc.page_content,
                        )
        
        # Add assistant message to chat history
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": [
                {"content": doc.page_content, "metadata": doc.metadata}
                for doc in sources
            ]
        })
        
        # Save active session to file
        st.session_state.chat_sessions[st.session_state.active_session_id] = st.session_state.messages
        save_sessions(st.session_state.chat_sessions)
    
    # Example questions section
    if stats.get("num_chunks", 0) > 0 and len(st.session_state.messages) == 0:
        st.markdown("---")
        st.subheader("💡 Example Questions")
        st.markdown("""
        Try asking questions like:
        - "What are the main concepts discussed in this document?"
        - "Can you explain [specific topic] from the text?"
        - "What does the document say about [specific term]?"
        - "Summarize the key points from [section/page]."
        """)


if __name__ == "__main__":
    main()