"""
RAG Engine Module - The Core of the System.

This module connects all components:
1. BGE-M3 embeddings for semantic understanding
2. QdrantDB for persistent vector storage
3. Qwen2.5:3B for reasoning and answer generation
4. LangChain to orchestrate the pipeline
"""

import os
import re
import html
import json
import math
import uuid
import hashlib
import shutil
import time
import logging
from datetime import datetime, timezone
from collections import defaultdict, Counter
from typing import List, Optional, Tuple
from langchain_ollama import OllamaEmbeddings
from langchain_ollama import OllamaLLM
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    SparseVectorParams,
    SparseVector,
    Modifier,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    Prefetch,
    FusionQuery,
    Fusion,
)
from langchain_core.documents import Document

from config import (
    LLM_MODEL,
    EMBEDDING_MODEL,
    QDRANT_PATH,
    COLLECTION_NAME,
    RETRIEVAL_TOP_K,
    RETRIEVAL_SCORE_THRESHOLD,
    RETRIEVAL_MIN_KEYWORD_OVERLAP,
    TABLE_QUERY_BOOST,
    RETRIEVAL_CANDIDATE_K,
    HYBRID_VECTOR_WEIGHT,
    HYBRID_KEYWORD_WEIGHT,
    ENABLE_QUERY_REWRITE,
    ENABLE_MULTI_QUERY,
    MULTI_QUERY_COUNT,
    ENABLE_METADATA_ROUTING,
    ENABLE_LOCAL_RERANKER,
    LOCAL_RERANKER_MODEL,
    LOCAL_RERANKER_BATCH_SIZE,
    LOCAL_RERANKER_CANDIDATE_K,
    ENABLE_CONTEXT_CLEANING,
    CONTEXT_MAX_CHARS,
    ENABLE_ANSWER_VALIDATION,
    ENABLE_CONFIDENCE_SCORING,
    ENABLE_TELEMETRY_LOGGING,
    TELEMETRY_LOG_PATH,
    ANSWER_VALIDATION_MIN_OVERLAP,
    ANSWER_VALIDATION_MAX_TOKENS,
    SYSTEM_PROMPT,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    FALLBACK_ANSWER,
    FINAL_CHUNKS_TO_LLM
)
from document_processor import DocumentProcessor
from ingestion.parser import ParsingMode

try:
    from sentence_transformers import CrossEncoder
except Exception:
    CrossEncoder = None


# Suppress noisy per-request httpx INFO logs.
logging.getLogger("httpx").setLevel(logging.WARNING)

# Module-level shared client to prevent multiple locks on same path
_SHARED_QDRANT_CLIENT: Optional[QdrantClient] = None

class RAGEngine:
    """
    The complete RAG (Retrieval Augmented Generation) engine.
    
    Architecture:
    - Embeddings: BGE-M3 converts text to vectors
    - Vector Store: QdrantDB stores and indexes these vectors locally
    - LLM: Qwen2.5:3B generates answers based on retrieved context
    - Chain: LangChain orchestrates the retrieve-then-generate flow
    """
    
    def __init__(self, llm_model=None, temperature=None, max_tokens=None, chunk_size=None, chunk_overlap=None, retrieval_top_k=None, retrieval_score_threshold=None, auto_load_models=False):
        """Initialize the RAGEngine."""
        global _SHARED_QDRANT_CLIENT
        
        # Use provided values or fall back to config defaults
        self.llm_model = llm_model or LLM_MODEL
        self.temperature = temperature if temperature is not None else LLM_TEMPERATURE
        self.max_tokens = max_tokens if max_tokens is not None else LLM_MAX_TOKENS
        self.chunk_size = chunk_size if chunk_size is not None else CHUNK_SIZE
        self.chunk_overlap = chunk_overlap if chunk_overlap is not None else CHUNK_OVERLAP
        self.retrieval_top_k = retrieval_top_k if retrieval_top_k is not None else RETRIEVAL_TOP_K
        self.retrieval_score_threshold = (
            retrieval_score_threshold
            if retrieval_score_threshold is not None
            else RETRIEVAL_SCORE_THRESHOLD
        )
        self.retrieval_min_keyword_overlap = float(RETRIEVAL_MIN_KEYWORD_OVERLAP)
        self.table_query_boost = TABLE_QUERY_BOOST
        self.candidate_k = max(self.retrieval_top_k, RETRIEVAL_CANDIDATE_K)
        self.hybrid_vector_weight = HYBRID_VECTOR_WEIGHT
        self.hybrid_keyword_weight = HYBRID_KEYWORD_WEIGHT
        self.enable_query_rewrite = ENABLE_QUERY_REWRITE
        self.enable_multi_query = ENABLE_MULTI_QUERY
        self.multi_query_count = max(1, MULTI_QUERY_COUNT)
        self.enable_metadata_routing = ENABLE_METADATA_ROUTING
        self.enable_local_reranker = ENABLE_LOCAL_RERANKER
        self.local_reranker_model = LOCAL_RERANKER_MODEL
        self.local_reranker_batch_size = max(1, int(LOCAL_RERANKER_BATCH_SIZE))
        self.local_reranker_candidate_k = max(self.retrieval_top_k, int(LOCAL_RERANKER_CANDIDATE_K))
        self.enable_context_cleaning = ENABLE_CONTEXT_CLEANING
        self.context_max_chars = max(1000, int(CONTEXT_MAX_CHARS))
        self.enable_answer_validation = ENABLE_ANSWER_VALIDATION
        self.enable_confidence_scoring = ENABLE_CONFIDENCE_SCORING
        self.enable_telemetry_logging = ENABLE_TELEMETRY_LOGGING
        self.telemetry_log_path = TELEMETRY_LOG_PATH
        self.answer_validation_min_overlap = float(ANSWER_VALIDATION_MIN_OVERLAP)
        self.answer_validation_max_tokens = max(20, int(ANSWER_VALIDATION_MAX_TOKENS))
        self.last_query_metrics: dict = {}
        self._query_ans_cache = {}
        
        # Internal model handles for lazy-loading properties
        self._embeddings = None
        self._llm = None
        self._reranker = None
        
        # Initialize document processor (lightweight)
        self.doc_processor = DocumentProcessor(self.chunk_size, self.chunk_overlap)
        
        # Manage the Qdrant Client (Shared)
        if _SHARED_QDRANT_CLIENT is None:
            try:
                _SHARED_QDRANT_CLIENT = QdrantClient(path=QDRANT_PATH)
            except Exception as e:
                print(f"Critical: Failed to open Qdrant database: {e}")
                raise e
        
        self.client = _SHARED_QDRANT_CLIENT
        self._load_existing_store()
        
        # If auto_load is requested, trigger the lazy-load getters immediately
        if auto_load_models:
            print("⚡ [AutoLoad] Pre-loading all AI models for high performance...")
            _ = self.embeddings
            _ = self.llm
            if self.enable_local_reranker:
                _ = self.reranker
                
        if self.enable_telemetry_logging:
            telemetry_dir = os.path.dirname(self.telemetry_log_path)
            if telemetry_dir:
                os.makedirs(telemetry_dir, exist_ok=True)

    @property
    def embeddings(self):
        """Lazy-load the embedding model only when needed."""
        if self._embeddings is None:
            print(f"📦 [LazyLoad] Initializing {EMBEDDING_MODEL} embeddings...")
            self._embeddings = OllamaEmbeddings(
                model=EMBEDDING_MODEL,
                base_url="http://localhost:11434"
            )
        return self._embeddings

    @property
    def llm(self):
        """Lazy-load the LLM only when generating or rewriting."""
        if self._llm is None:
            print(f"📦 [LazyLoad] Initializing {self.llm_model} LLM...")
            self._llm = OllamaLLM(
                model=self.llm_model,
                base_url="http://localhost:11434",
                temperature=self.temperature,
                num_predict=self.max_tokens
            )
        return self._llm

    @property
    def reranker(self):
        """Lazy-load the local reranker cross-encoder only on query."""
        if not self.enable_local_reranker:
            return None
        if self._reranker is None:
            if CrossEncoder is None:
                print("Local reranker skipped: sentence-transformers not installed")
                return None
            try:
                print(f"📦 [LazyLoad] Loading local reranker: {self.local_reranker_model}...")
                self._reranker = CrossEncoder(self.local_reranker_model)
            except Exception as e:
                print(f"Local reranker initialization failed: {e}")
                self._reranker = None
        return self._reranker

    def purge_models(self) -> None:
        """Clear model instances from memory and trigger garbage collection."""
        print("🗑️ Purging AI models from memory...")
        self._embeddings = None
        self._llm = None
        self._reranker = None
        import gc
        gc.collect()
    
    def _load_existing_store(self):
        """Connect to existing collection metadata if available."""
        try:
            collections = self.client.get_collections().collections
            exists = any(c.name == COLLECTION_NAME for c in collections)
            if exists:
                info = self.client.get_collection(COLLECTION_NAME)
                vectors_cfg = info.config.params.vectors
                sparse_cfg = info.config.params.sparse_vectors

                has_named_dense = isinstance(vectors_cfg, dict) and "dense" in vectors_cfg
                has_named_sparse = isinstance(sparse_cfg, dict) and "sparse" in sparse_cfg
                if not (has_named_dense and has_named_sparse):
                    raise RuntimeError(
                        "Existing collection is legacy (dense-only). "
                        "Clear Knowledge Base once to recreate as hybrid (dense+sparse)."
                    )

                count = info.points_count
                print(f"Connected to existing vector store with {count} chunks")
        except Exception as e:
            print(f"Error loading existing store: {e}")
            raise

    def _collection_exists(self) -> bool:
        """Return True if the configured collection already exists."""
        try:
            collections = self.client.get_collections().collections
            return any(c.name == COLLECTION_NAME for c in collections)
        except Exception:
            return False

    def _ensure_collection(self, sample_text: str) -> None:
        """Create dense+sparse collection if needed."""
        if self._collection_exists():
            return

        vector = self.embeddings.embed_query(sample_text)
        vector_size = len(vector)

        self.client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                "dense": VectorParams(size=vector_size, distance=Distance.COSINE),
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(modifier=Modifier.IDF),
            },
        )

    def _token_to_index(self, token: str) -> int:
        """Map a token to a deterministic sparse vector dimension."""
        digest = hashlib.md5(token.encode("utf-8")).hexdigest()
        return int(digest[:8], 16)

    def _build_sparse_vector(self, text: str) -> SparseVector:
        """Build sparse representation from token frequencies."""
        tokens = self._tokenize_for_keyword(text)
        if not tokens:
            return SparseVector(indices=[0], values=[0.0])

        counts = Counter(tokens)
        total = float(sum(counts.values()))
        indices = [self._token_to_index(tok) for tok in counts.keys()]
        values = [float(cnt) / total for cnt in counts.values()]
        return SparseVector(indices=indices, values=values)

    def _document_from_payload(self, payload: dict, retrieval_score: float) -> Document:
        """Convert Qdrant payload back into LangChain Document."""
        page_content = payload.get("text", "")

        metadata = {
            "source": payload.get("source", "Unknown"),
            "chunk_id": payload.get("chunk_id", "?"),
            "total_chunks": payload.get("total_chunks", 0),
            "type": payload.get("type", "text"),
            "page_no": payload.get("page_no", 1),
            "page_label": payload.get("page_label", "1"),
            "section": payload.get("section", ""),
            "section_path": payload.get("section_path", ""),
            "heading_level": payload.get("heading_level", 0),
            "date": payload.get("date", ""),
            "language": payload.get("language", ""),
            "table_columns": payload.get("table_columns", 0),
            "table_rows": payload.get("table_rows", 0),
            "text_length": payload.get("text_length", 0),
            "retrieval_score": float(retrieval_score),
        }
        return Document(page_content=page_content, metadata=metadata)

    def _is_fallback_answer(self, text: str) -> bool:
        """Return True when model output is essentially the configured fallback response."""
        normalized = (text or "").strip().lower()
        fallback_norm = FALLBACK_ANSWER.strip().lower()
        # Strict: answer must be just the fallback (possibly with minor punctuation)
        # or start with it (model might append a small apology)
        clean = re.sub(r'[^a-z0-9 ]', '', normalized)
        clean_fb = re.sub(r'[^a-z0-9 ]', '', fallback_norm)
        return clean.startswith(clean_fb) or clean_fb in clean

    def _build_best_effort_prompt(self, question: str, docs: List[Document]) -> str:
        """Build a strict best-effort prompt to avoid unnecessary refusals."""
        # Clean chunks for context
        context_blocks = []
        for doc in docs:
            source = doc.metadata.get("source", "Unknown")
            chunk = doc.metadata.get("chunk_id", "?")
            text = self._clean_display_text(doc.page_content)
            context_blocks.append(f"[Source: {source}, Chunk {chunk}]\n{text}")
        
        context = "\n\n---\n\n".join(context_blocks)
        
        # Format the system prompt with the context and question
        return SYSTEM_PROMPT.format(
            context=context,
            question=question
        )

    def _build_extractive_answer(self, docs: List[Document]) -> str:
        """Build a deterministic answer directly from retrieved chunks."""
        lines: List[str] = []
        for doc in docs[:3]:
            source = doc.metadata.get("source", "Unknown")
            chunk = doc.metadata.get("chunk_id", "?")
            snippet = self._clean_display_text(doc.page_content or "")
            snippet = " ".join(snippet.split())
            snippet = snippet[:280] + ("..." if len(snippet) > 280 else "")
            lines.append(f"- {snippet} [Source: {source}, Chunk {chunk}]")
        return "\n".join(lines)

    def _answer_has_per_statement_citations(self, answer: str) -> bool:
        """Require citations on each substantive statement line."""
        text = (answer or "").strip()
        if not text:
            return False

        citation_pattern = re.compile(r"\[Source:\s*[^,\]]+,\s*Chunk:?\s*[^\]]+\]")
        if not citation_pattern.search(text):
            return False

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        for line in lines:
            if line.startswith("#"):
                continue
            if line.endswith(":") and len(line.split()) <= 12:
                continue
            if not citation_pattern.search(line):
                return False

        return True

    def _clean_display_text(self, text: str) -> str:
        """Clean noisy parser artifacts before feeding/presenting text."""
        if not text:
            return ""

        cleaned = html.unescape(text)
        cleaned = re.sub(r"<!--.*?-->", " ", cleaned, flags=re.DOTALL)
        cleaned = re.sub(r"\n\s*#{1,6}\s*", "\n", cleaned)
        cleaned = re.sub(r"[ \t]+", " ", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    def _build_context_from_docs(self, docs: List[Document]) -> str:
        """Build a smart formatted context, grouping by source and highlighting structures."""
        context_blocks = []
        for doc in docs:
            source = doc.metadata.get("source", "Unknown")
            section = doc.metadata.get("section", "")
            data_type = doc.metadata.get("type", "text")
                
            page_label = doc.metadata.get("page_label", "1")
                
            content = self._clean_display_text(doc.page_content or "")
            chunk_id = doc.metadata.get('chunk_id', '?')
            
            header = f"### [Source: {source}, Page {page_label}, Chunk {chunk_id}]"
            if section:
                header += f" | Section: {section}"
                
            if data_type == "table":
                block = f"{header}\n[TABLE DATA (JSON ROWS)]\n{content}"
            elif data_type == "code":
                block = f"{header}\n[CODE BLOCK]\n{content}"
            elif data_type == "list":
                block = f"{header}\n[LIST ITEMS]\n{content}"
            elif data_type == "qna":
                block = f"{header}\n[FAQ / Q&A]\n{content}"
            else:
                block = f"{header}\n{content}"
                
            context_blocks.append(block)
            
        return "\n\n---\n\n".join(context_blocks)

    def _truncate_for_validation(self, text: str) -> str:
        """Limit text length for lightweight validation scoring."""
        tokens = (text or "").split()
        if len(tokens) <= self.answer_validation_max_tokens:
            return text or ""
        return " ".join(tokens[: self.answer_validation_max_tokens])

    def _validation_overlap(self, answer: str, context: str) -> float:
        """Compute lexical overlap between answer and context in [0, 1]."""
        answer_tokens = [tok for tok in self._tokenize_for_keyword(self._truncate_for_validation(answer)) if len(tok) > 2]
        context_tokens = set(tok for tok in self._tokenize_for_keyword(context) if len(tok) > 2)
        if not answer_tokens or not context_tokens:
            return 0.0

        matched = sum(1 for token in set(answer_tokens) if token in context_tokens)
        return matched / max(1, len(set(answer_tokens)))

    def _answer_uses_unseen_numbers(self, answer: str, context: str) -> bool:
        """Detect unsupported numeric claims in a candidate answer."""
        answer_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", answer or ""))
        if not answer_numbers:
            return False
        context_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", context or ""))
        return not answer_numbers.issubset(context_numbers)

    def _validate_answer_against_context(self, answer: str, docs: List[Document]) -> bool:
        """Run a lightweight groundedness check before finalizing the answer."""
        if not self.enable_answer_validation:
            return True
        if not docs:
            return False

        normalized_answer = (answer or "").strip()
        if not normalized_answer or self._is_fallback_answer(normalized_answer):
            return True

        context = self._build_context_from_docs(docs)
        overlap = self._validation_overlap(normalized_answer, context)
        if overlap < self.answer_validation_min_overlap:
            return False

        if self._answer_uses_unseen_numbers(normalized_answer, context):
            return False

        if not self._answer_has_per_statement_citations(normalized_answer):
            return False

        return True

    def _compute_confidence(self, answer: str, docs: List[Document], validation_passed: bool) -> float:
        """Estimate answer confidence from retrieval and grounding signals."""
        if not self.enable_confidence_scoring or not docs:
            return 0.0

        top_scores = [float(doc.metadata.get("retrieval_score", 0.0)) for doc in docs[:3]]
        retrieval_strength = sum(top_scores) / max(1, len(top_scores))
        context = self._build_context_from_docs(docs)
        overlap = self._validation_overlap(answer or "", context)

        confidence = (0.55 * retrieval_strength) + (0.45 * overlap)
        if not validation_passed:
            confidence *= 0.55

        return round(max(0.0, min(1.0, confidence)), 3)

    def _log_query_telemetry(
        self,
        question: str,
        answer: str,
        docs: List[Document],
        validation_passed: bool,
        confidence: float,
        metadata_filters: Optional[dict] = None,
    ) -> None:
        """Persist a single retrieval trace for later evaluation."""
        if not self.enable_telemetry_logging:
            return

        payload = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "question": question,
            "answer": answer,
            "validation_passed": validation_passed,
            "confidence": confidence,
            "metadata_filters": metadata_filters or {},
            "sources": [
                {
                    "source": doc.metadata.get("source", "Unknown"),
                    "chunk_id": doc.metadata.get("chunk_id", "?"),
                    "type": doc.metadata.get("type", "text"),
                    "section": doc.metadata.get("section", ""),
                    "section_path": doc.metadata.get("section_path", ""),
                    "date": doc.metadata.get("date", ""),
                    "page_no": doc.metadata.get("page_no", 1),
                    "page_label": doc.metadata.get("page_label", "1"),
                    "retrieval_score": float(doc.metadata.get("retrieval_score", 0.0)),
                }
                for doc in docs
            ],
        }

        try:
            with open(self.telemetry_log_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"Telemetry logging failed: {e}")

    def _is_table_query(self, question: str) -> bool:
        """Detect when the query likely expects tabular retrieval/formatting."""
        query = (question or "").lower()
        table_keywords = [
            "table", "tabular", "column", "row", "rows", "columns", "sheet",
            "compare", "comparison", "matrix", "price list", "spec", "specs",
            "key value", "dataset", "csv",
        ]
        return any(keyword in query for keyword in table_keywords)

    def _tokenize_for_keyword(self, text: str) -> List[str]:
        """Tokenize text for lightweight lexical scoring."""
        if not text:
            return []
        return re.findall(r"\w+", text.lower())

    def _keyword_score(self, query: str, content: str) -> float:
        """Compute a simple lexical overlap score in [0, 1] with keyword boosting."""
        q_tokens = self._tokenize_for_keyword(query)
        d_tokens = self._tokenize_for_keyword(content)
        if not q_tokens or not d_tokens:
            return 0.0

        # Expand query tokens with domain-related synonyms for keyword boosting
        expanded_q = set(q_tokens)
        expanded_q.update(self._get_keyword_expansions(query))

        doc_vocab = set(d_tokens)
        matched = sum(1 for token in expanded_q if token in doc_vocab)
        return matched / max(1, len(expanded_q))

    def _get_keyword_expansions(self, query: str) -> List[str]:
        """Return domain-related keywords to boost recall for common concepts."""
        query_lower = (query or "").lower()
        expansions = []

        # Domain keyword maps: query concept -> related terms likely in documents
        KEYWORD_BOOST_MAP = {
            "performance": ["accuracy", "throughput", "efficiency", "speed", "error", "rate", "measure"],
            "measure": ["accuracy", "throughput", "efficiency", "metric", "evaluation", "rate", "score"],
            "evaluate": ["accuracy", "throughput", "measure", "metric", "performance", "test", "benchmark"],
            "ocr": ["character", "recognition", "optical", "page", "reader", "scanner", "image"],
            "error": ["substitution", "insertion", "deletion", "mistake", "misidentified", "accuracy"],
            "accuracy": ["character", "word", "correct", "error", "rate", "percentage"],
            "compare": ["comparison", "versus", "difference", "better", "worse", "ranking"],
            "result": ["finding", "outcome", "score", "performance", "test", "data"],
        }

        for concept, related_terms in KEYWORD_BOOST_MAP.items():
            if concept in query_lower:
                expansions.extend(related_terms)

        return expansions

    def _query_context_overlap(self, query: str, docs: List[Document]) -> float:
        """Measure query keyword overlap against the aggregated retrieved context."""
        query_tokens = [token for token in self._tokenize_for_keyword(query) if len(token) > 2]
        if not query_tokens:
            return 1.0

        context_text = "\n".join(doc.page_content or "" for doc in docs)
        context_tokens = set(token for token in self._tokenize_for_keyword(context_text) if len(token) > 2)
        if not context_tokens:
            return 0.0

        unique_query_tokens = set(query_tokens)
        matched = sum(1 for token in unique_query_tokens if token in context_tokens)
        return matched / max(1, len(unique_query_tokens))

    def _fused_score(self, vector_score: float, keyword_score: float, is_table: bool, is_table_query: bool) -> float:
        """Fuse dense and keyword scores and optionally boost table chunks."""
        score = (self.hybrid_vector_weight * float(vector_score)) + (
            self.hybrid_keyword_weight * float(keyword_score)
        )
        if is_table and is_table_query:
            score += self.table_query_boost
        return score

    def _rewrite_query_for_retrieval(self, question: str) -> str:
        """Use the LLM to rewrite ambiguous user question into a clearer retrieval query."""
        if not self.enable_query_rewrite:
            return question

        prompt = f"""Rewrite this user question for document retrieval.
Rules:
- Keep all original entities and numbers.
- Make it specific and technically searchable.
- If the question involves an OCR technique, include terms like "formula", "insertions", "deletions", "substitutions" if relevant to help recall.
- Return ONE single line only.

User question: {question}
Rewritten query:"""
        try:
            rewritten = str(self.llm.invoke(prompt)).strip()
            rewritten = rewritten.replace("\n", " ").strip(" \"'")
            if rewritten and len(rewritten) >= 4:
                return rewritten
        except Exception:
            pass

        return question

    def _generate_query_variants(self, question: str) -> List[str]:
        """Create retrieval queries. When expansion is disabled, use only the original query."""
        # OPTIMIZATION: Skip all LLM calls when expansion is disabled
        if not self.enable_query_rewrite and not self.enable_multi_query:
            return [question]

        base = self._rewrite_query_for_retrieval(question)
        variants = [base]
        if base.lower().strip() != question.lower().strip():
            variants.append(question)

        if self.enable_multi_query:
            prompt = f"""Generate {self.multi_query_count} distinct retrieval queries for the same intent.
Rules:
- Keep names, numbers, and domain terms.
- Keep each query short.
- Return one query per line and nothing else.

Question: {base}"""
            try:
                raw = str(self.llm.invoke(prompt))
                for line in raw.splitlines():
                    q = line.strip(" -\t\"'")
                    if q:
                        variants.append(q)
            except Exception:
                pass

        # Deduplicate while preserving order.
        seen = set()
        deduped: List[str] = []
        for query in variants:
            key = query.lower().strip()
            if not key or key in seen:
                continue
            seen.add(key)
            deduped.append(query)

        return deduped[: max(self.multi_query_count + 1, 3)]

    def _get_metadata_route(self, question: str) -> Optional[str]:
        """Choose metadata type route: table for tabular questions, otherwise text."""
        if not self.enable_metadata_routing:
            return None
        return "table" if self._is_table_query(question) else "text"

    def _build_query_filter(self, route_type: Optional[str], metadata_filters: Optional[dict]) -> Optional[Filter]:
        """Build Qdrant metadata filter from route type and user filters."""
        must_conditions: List[FieldCondition] = []

        # User-specified type filter takes precedence over automatic routing.
        user_type = (metadata_filters or {}).get("type")
        if route_type and not user_type:
            must_conditions.append(FieldCondition(key="type", match=MatchValue(value=route_type)))

        if metadata_filters:
            source = metadata_filters.get("source")
            doc_type = metadata_filters.get("type")
            date = metadata_filters.get("date")
            section = metadata_filters.get("section")

            if source:
                must_conditions.append(FieldCondition(key="source", match=MatchValue(value=str(source))))
            if doc_type and str(doc_type).lower() in {"text", "table"}:
                must_conditions.append(FieldCondition(key="type", match=MatchValue(value=str(doc_type).lower())))
            if date:
                must_conditions.append(FieldCondition(key="date", match=MatchValue(value=str(date))))
            if section:
                must_conditions.append(FieldCondition(key="section", match=MatchValue(value=str(section))))

        return Filter(must=must_conditions) if must_conditions else None

    def _vector_search_with_optional_route(
        self,
        query: str,
        k: int,
        route_type: Optional[str],
        metadata_filters: Optional[dict] = None,
        dense_vector: Optional[List[float]] = None,
    ) -> List[Tuple[Document, float]]:
        """Run native Qdrant hybrid search (dense+sparse) with optional metadata filtering.

        Args:
            dense_vector: Pre-computed dense embedding to avoid a redundant HTTP call.
        """
        query_filter = self._build_query_filter(route_type=route_type, metadata_filters=metadata_filters)

        dense_query = dense_vector if dense_vector is not None else self.embeddings.embed_query(query)
        sparse_query = self._build_sparse_vector(query)
        response = self.client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                Prefetch(query=dense_query, using="dense", filter=query_filter, limit=k),
                Prefetch(query=sparse_query, using="sparse", filter=query_filter, limit=k),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            limit=k,
            with_payload=True,
            with_vectors=False,
        )

        results: List[Tuple[Document, float]] = []
        for point in response.points:
            payload = dict(point.payload or {})
            doc = self._document_from_payload(payload, float(point.score))
            results.append((doc, float(point.score)))
        return results

    def _merge_hits_into(
        self,
        merged: dict,
        hits: List[Tuple[Document, float]],
        question: str,
    ) -> None:
        """Merge search hits into an accumulator dict, keeping best scores and applying relevance guard."""
        # Detect if query has "must-have" heavy keywords (like technical terms)
        q_tokens = [t for t in self._tokenize_for_keyword(question) if len(t) > 3]
        
        for doc, vector_score in hits:
            source = str(doc.metadata.get("source", "Unknown"))
            chunk_id = str(doc.metadata.get("chunk_id", "?"))
            key = (source, chunk_id)

            lexical_score = self._keyword_score(question, doc.page_content)
            
            # Relaxed RELEVANCE GUARD: We no longer strictly drop chunks for ZERO keyword overlap,
            # as dense embeddings can capture valid semantic synonyms that keyword overlap misses.

            prev = merged.get(key)
            if not prev or float(vector_score) > float(prev["vector_score"]):
                merged[key] = {
                    "doc": doc,
                    "vector_score": float(vector_score),
                    "keyword_score": float(lexical_score),
                }
            else:
                prev["keyword_score"] = max(float(prev["keyword_score"]), float(lexical_score))

    def _collect_candidates(self, question: str, metadata_filters: Optional[dict] = None) -> List[Tuple[Document, float, float]]:
        """Collect multi-query candidates and attach lexical scores."""
        route_type = self._get_metadata_route(question)
        search_queries = self._generate_query_variants(question)

        # Batch-embed all query variants in a single HTTP call.
        dense_vectors = self.embeddings.embed_documents(search_queries)

        search_k = max(self.candidate_k, self.local_reranker_candidate_k)
        merged: dict[Tuple[str, str], dict] = defaultdict(dict)
        for query, dense_vec in zip(search_queries, dense_vectors):
            hits = self._vector_search_with_optional_route(
                query=query,
                k=search_k,
                route_type=route_type,
                metadata_filters=metadata_filters,
                dense_vector=dense_vec,
            )
            self._merge_hits_into(merged, hits, question)

        candidates: List[Tuple[Document, float, float]] = [
            (item["doc"], item["vector_score"], item["keyword_score"])
            for item in merged.values()
        ]
        # FIX: Explicitly sort candidates by baseline vector_score so the reranker 
        # receives the true top hits rather than arbitrary dictionary insertion order.
        candidates.sort(key=lambda row: row[1], reverse=True)

        # If strict routing returned nothing (for example no table chunks yet), fall back to unfiltered search.
        if not candidates and route_type is not None:
            fallback_merged: dict[Tuple[str, str], dict] = defaultdict(dict)
            for query, dense_vec in zip(search_queries, dense_vectors):
                hits = self._vector_search_with_optional_route(
                    query=query,
                    k=search_k,
                    route_type=None,
                    metadata_filters=metadata_filters,
                    dense_vector=dense_vec,
                )
                self._merge_hits_into(fallback_merged, hits, question)

            candidates = [
                (item["doc"], item["vector_score"], item["keyword_score"])
                for item in fallback_merged.values()
            ]
            candidates.sort(key=lambda row: row[1], reverse=True)

        return candidates

    def _apply_local_reranker(
        self,
        question: str,
        candidates: List[Tuple[Document, float, float]],
    ) -> List[Tuple[Document, float, float]]:
        """Optionally rerank candidates using a local cross-encoder."""
        if not candidates:
            return candidates
        if not self.enable_local_reranker or self.reranker is None:
            return candidates

        top_candidates = candidates[: self.local_reranker_candidate_k]
        
        # Prepend section metadata so the Cross-Encoder doesn't score lists/tables as zero.
        pairs = []
        for doc, _, _ in top_candidates:
            section = doc.metadata.get("section", "")
            data_type = doc.metadata.get("type", "text")
            contextualized_text = f"[{data_type.upper()}] {section}\n{doc.page_content or ''}" if section else doc.page_content or ""
            pairs.append((question, contextualized_text))

        try:
            ce_scores = self.reranker.predict(
                pairs,
                batch_size=self.local_reranker_batch_size,
                show_progress_bar=False,
            )
        except Exception as e:
            print(f"Local reranker inference failed, fallback to heuristic ranking: {e}")
            return candidates

        reranked: List[Tuple[Document, float, float]] = []
        for (doc, dense_score, keyword_score), ce_score in zip(top_candidates, ce_scores):
            # Normalize cross-encoder logits to [0, 1] using a sigmoid
            try:
                normalized_ce = 1 / (1 + math.exp(-float(ce_score)))
            except OverflowError:
                normalized_ce = 0.0 if float(ce_score) < 0 else 1.0
            reranked.append((doc, float(normalized_ce), float(keyword_score)))

        reranked.sort(key=lambda item: item[1], reverse=True)
        return reranked + candidates[self.local_reranker_candidate_k :]

    def _normalize_for_dedup(self, text: str) -> str:
        """Normalize content for near-duplicate suppression."""
        norm = (text or "").lower()
        norm = re.sub(r"\s+", " ", norm).strip()
        return norm

    def _merge_adjacent_docs(self, docs: List[Document]) -> List[Document]:
        """Merge adjacent chunk ids from the same source into larger coherent blocks."""
        if not docs:
            return docs

        sortable = []
        for doc in docs:
            source = str(doc.metadata.get("source", "Unknown"))
            chunk = doc.metadata.get("chunk_id", -1)
            try:
                chunk_num = int(chunk)
            except Exception:
                chunk_num = -1
            sortable.append((source, chunk_num, doc))

        sortable.sort(key=lambda row: (row[0], row[1]))
        merged_docs: List[Document] = []

        current = None
        current_source = None
        current_chunk = None

        for source, chunk_num, doc in sortable:
            if current is None:
                current = doc
                current_source = source
                current_chunk = chunk_num
                continue

            can_merge = (
                source == current_source
                and chunk_num >= 0
                and current_chunk >= 0
                and chunk_num == current_chunk + 1
            )

            if can_merge:
                merged_text = f"{current.page_content}\n\n{doc.page_content}".strip()
                current.page_content = merged_text
                current.metadata["chunk_id"] = f"{current.metadata.get('chunk_id', '?')}-{doc.metadata.get('chunk_id', '?')}"
                current.metadata["retrieval_score"] = max(
                    float(current.metadata.get("retrieval_score", 0.0)),
                    float(doc.metadata.get("retrieval_score", 0.0)),
                )
                current_chunk = chunk_num
            else:
                merged_docs.append(current)
                current = doc
                current_source = source
                current_chunk = chunk_num

        if current is not None:
            merged_docs.append(current)

        return merged_docs

    def _optimize_context_docs(self, docs: List[Document]) -> List[Document]:
        """Deduplicate, merge related chunks, and enforce context character budget."""
        if not docs:
            return docs
        if not self.enable_context_cleaning:
            return docs

        deduped: List[Document] = []
        seen = set()
        for doc in docs:
            key = self._normalize_for_dedup(doc.page_content)
            if not key or key in seen:
                continue
            seen.add(key)
            deduped.append(doc)

        merged = self._merge_adjacent_docs(deduped)
        merged.sort(
            key=lambda d: float(d.metadata.get("retrieval_score", 0.0)),
            reverse=True,
        )

        selected: List[Document] = []
        total_chars = 0
        for doc in merged:
            size = len(doc.page_content or "")
            if selected and total_chars + size > self.context_max_chars:
                continue
            selected.append(doc)
            total_chars += size
            if total_chars >= self.context_max_chars:
                break

        return selected if selected else merged[:1]

    def _hybrid_rerank(self, question: str, candidates: List[Tuple[Document, float, float]]) -> List[Tuple[Document, float]]:
        """Fuse vector + keyword scores and return top ranked docs."""
        is_table_query = self._is_table_query(question)
        ranked: List[Tuple[Document, float]] = []

        max_score = max([v for _, v, _ in candidates] + [0.0])
        # RRF scores from Qdrant usually top out around 0.016 to 0.03. If max score is tiny, bypass absolute threshold.
        is_rrf_scale = max_score < 0.1

        for doc, vector_score, keyword_score in candidates:
            is_table = str(doc.metadata.get("type", "")).lower() == "table"
            score = self._fused_score(
                vector_score=vector_score,
                keyword_score=keyword_score,
                is_table=is_table,
                is_table_query=is_table_query,
            )
            if is_rrf_scale or score >= self.retrieval_score_threshold:
                ranked.append((doc, score))

        # Avoid empty context if threshold is too strict.
        if not ranked and candidates:
            fallback_ranked = []
            for doc, vector_score, keyword_score in candidates:
                is_table = str(doc.metadata.get("type", "")).lower() == "table"
                score = self._fused_score(vector_score, keyword_score, is_table, is_table_query)
                fallback_ranked.append((doc, score))
            fallback_ranked.sort(key=lambda item: item[1], reverse=True)
            return fallback_ranked[:1]

        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked[: self.retrieval_top_k]

    def retrieve(self, question: str, metadata_filters: Optional[dict] = None) -> List[Document]:
        """Run the retrieval pipeline without generating an answer."""
        candidates = self._collect_candidates(question, metadata_filters=metadata_filters)
        candidates = self._apply_local_reranker(question, candidates)
        filtered_results = self._hybrid_rerank(question, candidates)

        relevant_docs: List[Document] = []
        for doc, score in filtered_results:
            doc.metadata["retrieval_score"] = float(score)
            relevant_docs.append(doc)

        return self._optimize_context_docs(relevant_docs)

    def add_documents(self, documents: List[Document], progress_callback: Optional[callable] = None) -> int:

        """
        Add documents to the vector store.
        
        This is where the "magic" happens:
        1. Each document chunk is passed to BGE-M3
        2. BGE-M3 converts it to a high-dimensional vector
        3. QdrantDB indexes these vectors for fast similarity search
        
        Args:
            documents: List of chunked Document objects
            
        Returns:
            Number of documents added
        """
        if not documents:
            return 0

        # First ingestion in a fresh DB needs an explicit collection create.
        self._ensure_collection(documents[0].page_content)

        # Batch-embed all chunks with formatting to ensure semantic integrity
        texts = []
        for doc in documents:
            section = doc.metadata.get("section", "")
            data_type = doc.metadata.get("type", "text")
            context_text = f"[{data_type.upper()}] {section}\n{doc.page_content or ''}" if section else doc.page_content or ""
            texts.append(context_text)
            
        batch_size = 25
        dense_vectors = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            print(f"  [Embedder] Vectorizing batch {i // batch_size + 1} of {len(texts) // batch_size + 1}...")
            batch_vecs = self.embeddings.embed_documents(batch_texts)
            dense_vectors.extend(batch_vecs)
            if progress_callback:
                progress_callback(len(dense_vectors), len(texts))

        print(f"  [Database] Upserting {len(documents)} points to Qdrant...")
        points: List[PointStruct] = []
        for doc, dense_vec in zip(documents, dense_vectors):
            text = doc.page_content or ""
            sparse_vec = self._build_sparse_vector(text)
            payload = {
                "text": text,
                "source": doc.metadata.get("source", "Unknown"),
                "chunk_id": int(doc.metadata.get("chunk_id", 0)),
                "total_chunks": int(doc.metadata.get("total_chunks", 0)),
                "type": doc.metadata.get("type", "text"),
                "page_no": int(doc.metadata.get("page_no", 1)),
                "page_label": str(doc.metadata.get("page_label", "1")),
                "section": doc.metadata.get("section", ""),
                "section_path": doc.metadata.get("section_path", ""),
                "heading_level": int(doc.metadata.get("heading_level", 0)),
                "date": doc.metadata.get("date", ""),
                "language": doc.metadata.get("language", ""),
                "table_columns": int(doc.metadata.get("table_columns", 0)),
                "table_rows": int(doc.metadata.get("table_rows", 0)),
                "text_length": int(doc.metadata.get("text_length", 0)),
                "file_hash": doc.metadata.get("file_hash", ""),
            }
            point = PointStruct(
                id=str(uuid.uuid4()),
                vector={"dense": dense_vec, "sparse": sparse_vec},
                payload=payload,
            )
            points.append(point)

        self.client.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)
        
        return len(documents)
    
    def ingest_file(self, file_path: str = None, uploaded_file = None, progress_callback: Optional[callable] = None, mode: ParsingMode = ParsingMode.SMART) -> Tuple[int, str]:
        """
        Complete ingestion pipeline for a file with deduplication check.
        """
        
        file_hash = None
        source_name = uploaded_file.name if uploaded_file else os.path.basename(file_path)
        
        if uploaded_file:
            content = uploaded_file.getvalue()
            file_hash = hashlib.sha256(content).hexdigest()
            uploaded_file.seek(0)
        elif file_path:
            with open(file_path, 'rb') as f:
                file_hash = hashlib.sha256(f.read()).hexdigest()

        # Deduplication Check
        if self._collection_exists() and file_hash:
            points, _ = self.client.scroll(
                collection_name=COLLECTION_NAME,
                scroll_filter=Filter(
                    must=[FieldCondition(key="file_hash", match=MatchValue(value=file_hash))]
                ),
                limit=1,
                with_payload=True
            )
            if points:
                print(f"File {source_name} already ingested (Hash Match). Skipping.")
                return 0, source_name

        documents = self.doc_processor.process_document(
            file_path=file_path,
            uploaded_file=uploaded_file,
            mode=mode
        )
        
        for doc in documents:
            doc.metadata["file_hash"] = file_hash
            
        num_added = self.add_documents(documents, progress_callback=progress_callback)
        return num_added, source_name

    def _apply_intent_priority_filter(self, question: str, candidates: List[Tuple[Document, float, float]]) -> List[Tuple[Document, float, float]]:
        """
        Dynamically boosts and filters chunks based on strong explicit intent markers 
        (like "benefits", "responsibilities", "differences") found in the question.
        Returns the prioritized list.
        """
        question_lower = question.lower()
        
        intents = {
            "benefit": ["benefit", "advantage", "pro ", "pros "],
            "responsibility": ["responsibility", "role", "duty"],
            "difference": ["difference", "compare", "vs ", "versus"],
            "limitation": ["limitation", "disadvantage", "con ", "cons ", "drawback"]
        }
        
        active_markers = []
        for intent, markers in intents.items():
            if any(m in question_lower for m in markers):
                active_markers.extend(markers)
                
        if not active_markers:
            return candidates
            
        priority_candidates = []
        for doc, dense, key in candidates:
            text = (doc.metadata.get("section", "") + "\n" + (doc.page_content or "")).lower()
            
            # Check if chunk explicitly satisfies any of the active intents
            has_intent = any(marker in text for marker in active_markers)
            
            if has_intent:
                # 1. Section Boost: Increment dense score artificially to guarantee reranker visibility
                boosted_dense = float(dense) + 0.2
                priority_candidates.append((doc, boosted_dense, key))
                
        # 2. Hard Priority Filter: If ANY chunks match explicitly, flush out all irrelevant chunks
        if priority_candidates:
            priority_candidates.sort(key=lambda row: row[1], reverse=True)
            return priority_candidates
            
        return candidates
    
    def query(self, question: str, metadata_filters: Optional[dict] = None, chat_history: Optional[List[dict]] = None, status_callback: Optional[callable] = None) -> Tuple[str, List[Document]]:
        """
        Query the RAG system.
        """
        cache_key = f"{question}_{metadata_filters}"
        # INSTRUCTION: User requested to disable answer caching so identical questions generate fresh responses.
        # if cache_key in self._query_ans_cache:
        #     print("Serving query from cache...")
        #     self.last_query_metrics = {"confidence": 0.99, "cached": True}
        #     return self._query_ans_cache[cache_key]

        if not self._collection_exists():
            return "No documents have been uploaded yet. Please upload a document first.", []

        if status_callback:
            status_callback("Searching for relevant information...", 0.3)
        relevant_docs_raw = self._collect_candidates(question, metadata_filters=metadata_filters)
        
        # Apply Section Boosting and Hard Priority Filter (Intent Logic)
        relevant_docs_raw = self._apply_intent_priority_filter(question, relevant_docs_raw)
        
        if status_callback:
            status_callback("Reranking results for highest accuracy...", 0.6)
        candidates = self._apply_local_reranker(question, relevant_docs_raw)
        
        filtered_results = self._hybrid_rerank(question, candidates)

        relevant_docs: List[Document] = []
        for doc, score in filtered_results:
            doc.metadata["retrieval_score"] = float(score)
            relevant_docs.append(doc)

        relevant_docs = self._optimize_context_docs(relevant_docs)

        if not relevant_docs:
            return FALLBACK_ANSWER, []

        # Hard relevance guard: refuse early when retrieved context has weak lexical support.
        query_overlap = self._query_context_overlap(question, relevant_docs)
        if query_overlap < self.retrieval_min_keyword_overlap:
            self.last_query_metrics = {
                "confidence": 0.0,
                "validation_passed": True,
                "source_count": len(relevant_docs),
                "filters": metadata_filters or {},
                "query_keyword_overlap": round(query_overlap, 3),
            }
            self._log_query_telemetry(
                question=question,
                answer=FALLBACK_ANSWER,
                docs=relevant_docs,
                validation_passed=True,
                confidence=0.0,
                metadata_filters=metadata_filters,
            )
            return FALLBACK_ANSWER, relevant_docs
        
        llm_docs = relevant_docs[:FINAL_CHUNKS_TO_LLM]
        context = self._build_context_from_docs(llm_docs)
        
        # Format the prompt
        history_context = ""
        if chat_history:
            # Only use the last 3 exchanges to save tokens
            recent_history = chat_history[-6:]
            history_lines = ["\n--- conversational context ---"]
            for msg in recent_history:
                role = msg.get("role", "user")
                if role == "assistant":
                    history_lines.append(f"Assistant: {msg.get('content', '')}")
                else:
                    history_lines.append(f"User: {msg.get('content', '')}")
            history_lines.append("-----------------------------\n")
            history_context = "\n".join(history_lines)
            
        final_question = f"{history_context}Current Question: {question}" if chat_history else question
        prompt = SYSTEM_PROMPT.format(context=context, question=final_question)
        
        if status_callback:
            status_callback("Generating answer with Expert reasoning...", 0.8)
        
        # Generate answer using Qwen2.5:3B
        answer = self.llm.invoke(prompt)

        # If model over-refuses while evidence exists, run a stricter best-effort pass.
        if self._is_fallback_answer(str(answer)):
            recovery_prompt = self._build_best_effort_prompt(question, llm_docs)
            recovery_answer = self.llm.invoke(recovery_prompt)
            if recovery_answer and not self._is_fallback_answer(str(recovery_answer)):
                answer = recovery_answer
            else:
                answer = self._build_extractive_answer(llm_docs)

        if not answer or not str(answer).strip():
            answer = FALLBACK_ANSWER

        validation_passed = self._validate_answer_against_context(str(answer), llm_docs)
        if not validation_passed and llm_docs:
            answer = self._build_extractive_answer(llm_docs)
            validation_passed = True

        confidence = self._compute_confidence(str(answer), relevant_docs, validation_passed)
        self.last_query_metrics = {
            "confidence": confidence,
            "validation_passed": validation_passed,
            "source_count": len(relevant_docs),
            "filters": metadata_filters or {},
            "query_keyword_overlap": round(query_overlap, 3),
        }
        self._log_query_telemetry(
            question=question,
            answer=str(answer),
            docs=relevant_docs,
            validation_passed=validation_passed,
            confidence=confidence,
            metadata_filters=metadata_filters,
        )
        
        # Cache successful query if confidently validated
        # if validation_passed and confidence > 0.5 and not self._is_fallback_answer(str(answer)):
        #     self._query_ans_cache[cache_key] = (str(answer), relevant_docs)

        return str(answer), relevant_docs

    def get_available_sources(self) -> List[str]:
        """Return unique source names from payload metadata for UI filtering."""
        if not self._collection_exists():
            return []

        sources = set()
        offset = None
        while True:
            points, next_offset = self.client.scroll(
                collection_name=COLLECTION_NAME,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                source = payload.get("source")
                if source:
                    sources.add(str(source))
            if next_offset is None:
                break
            offset = next_offset

        return sorted(sources)

    def get_available_sections(self) -> List[str]:
        """Return unique section names from payload metadata for UI filtering."""
        if not self._collection_exists():
            return []

        sections = set()
        offset = None
        while True:
            points, next_offset = self.client.scroll(
                collection_name=COLLECTION_NAME,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                section = payload.get("section")
                section_path = payload.get("section_path")
                if section_path:
                    sections.add(str(section_path))
                elif section:
                    sections.add(str(section))
            if next_offset is None:
                break
            offset = next_offset

        return sorted(sections)
    
    def get_collection_stats(self) -> dict:
        """Get statistics about the current vector store."""
        if not self._collection_exists():
            return {"status": "empty", "num_chunks": 0}
        
        try:
            collection_info = self.client.get_collection(COLLECTION_NAME)
            count = collection_info.points_count
            return {
                "status": "ready",
                "mode": "hybrid",
                "num_chunks": count,
                "persist_directory": QDRANT_PATH
            }
        except Exception as e:
            return {"status": "error", "error": str(e)}
    
    def clear_database(self):
        """Clear all documents from the vector store."""
        global _SHARED_QDRANT_CLIENT
        
        try:
            # Close the shared client if it exists
            if _SHARED_QDRANT_CLIENT is not None:
                _SHARED_QDRANT_CLIENT.close()
                _SHARED_QDRANT_CLIENT = None
        except Exception as e:
            print(f"Warning during client close: {e}")
            
        # Also remove persisted files
        if os.path.exists(QDRANT_PATH):
            try:
                shutil.rmtree(QDRANT_PATH, ignore_errors=True)
                # Retry once more in case of locked files
                if os.path.exists(QDRANT_PATH):
                    time.sleep(1.0)
                    shutil.rmtree(QDRANT_PATH, ignore_errors=True)
            except Exception as e:
                print(f"Warning: Could not remove database directory: {e}")
        
        print("Database cleared successfully")
