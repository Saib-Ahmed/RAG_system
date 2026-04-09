"""
Configuration settings for the Local RAG System.
Modify these values to experiment with different parameters.
"""

# Ollama Model Configuration
LLM_MODEL = "qwen2.5:3b"  # The reasoning model
EMBEDDING_MODEL = "bge-m3"  # The embedding model for semantic search
LLM_TEMPERATURE = 0.1  # Higher temp = faster, more concise responses (0.6-0.8 recommended)
LLM_MAX_TOKENS = 700  # Limit output length for speed

# Chunking Configuration
# These are critical parameters that affect retrieval quality
CHUNK_SIZE = 1000  # Characters per chunk - smaller = faster retrieval
CHUNK_OVERLAP = 200  # Overlap between chunks - preserves context at boundaries
CHUNK_MIN_CHARS = 80  # Discard tiny chunks that are usually low-signal
CHUNK_MIN_ALPHA_RATIO = 0.45  # Filter chunks with too little alphanumeric content
ENABLE_SECTION_AWARE_CHUNKING = True  # Split chunks by markdown sections when available
ENABLE_SEMANTIC_PARAGRAPH_CHUNKING = True  # Keep paragraph boundaries intact before splitting
SECTION_CHUNK_MAX_CHARS = 1800  # Soft limit for section blocks before recursive splitting
ENABLE_LANGUAGE_DETECTION = True  # Add a coarse language tag to chunk metadata

# Parsing Configuration
DOCLING_MAX_PAGES = 30  # Skip docling on larger PDFs to avoid memory spikes
DPI = 200  # Resolution for PDF ingestion & OCR (higher = better quality, more memory)

# Qdrant Configuration
QDRANT_PATH = "./qdrant_db"
COLLECTION_NAME = "local_documents"

# Retrieval Configuration
RETRIEVAL_TOP_K = 5  # Increased: pull more chunks to give LLM broader coverage
RETRIEVAL_SCORE_THRESHOLD = 0.55  # Relaxed: let the reranker decide quality, not a hard cutoff
RETRIEVAL_MIN_KEYWORD_OVERLAP = 0.03  # Very relaxed: semantic matches often lack exact keywords
TABLE_QUERY_BOOST = 0.20  # Boost table chunks when the question is table/column oriented
RETRIEVAL_CANDIDATE_K = 20  # Increased: wider net before reranking catches more relevant chunks
HYBRID_VECTOR_WEIGHT = 0.90
HYBRID_KEYWORD_WEIGHT = 0.10
ENABLE_QUERY_REWRITE = False  # DISABLED: biggest perf win, avoids LLM round-trip for query
ENABLE_MULTI_QUERY = False  # DISABLED: single focused query outperforms noisy expansion
MULTI_QUERY_COUNT = 3  # Number of query variants (unused when multi-query is off)
ENABLE_METADATA_ROUTING = True  # Route table-like questions to table chunks first
FINAL_CHUNKS_TO_LLM = 5  # Sweet spot: enough coverage without overwhelming small LLM

# Reranker Configuration (Local, optional)
ENABLE_LOCAL_RERANKER = True  # Use local cross-encoder reranker for final ranking
LOCAL_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"  # High-performance multilingual reranker (supports Hindi)
LOCAL_RERANKER_BATCH_SIZE = 16
LOCAL_RERANKER_CANDIDATE_K = 20  # Increased to match RETRIEVAL_CANDIDATE_K for full reranking coverage

# Context Optimization
ENABLE_CONTEXT_CLEANING = True  # Deduplicate and merge context blocks
CONTEXT_MAX_CHARS = 9000  # Keep context under this character budget

# Phase 3: Validation, telemetry, and evaluation
ENABLE_ANSWER_VALIDATION = False  # Disabled to prevent raw chunks overriding generated answers
ENABLE_CONFIDENCE_SCORING = True  # Compute an approximate answer confidence score
ENABLE_TELEMETRY_LOGGING = True  # Write retrieval/answer traces to JSONL for later analysis
TELEMETRY_LOG_PATH = "./qdrant_db/telemetry.jsonl"
ANSWER_VALIDATION_MIN_OVERLAP = 0.12  # Minimum lexical overlap with context to avoid hallucinated answers
ANSWER_VALIDATION_MAX_TOKENS = 220  # Keep validation heuristic focused on the core answer

# The response to return when no relevant information is found
FALLBACK_ANSWER = "I don't have enough information in the provided documents to answer this question."

SYSTEM_PROMPT = """You are an expert AI assistant.

Answer the question using ONLY the provided context.

STRICT RULES:
- Do NOT copy or return the context.
- Do NOT output raw chunks.
- Always explain in your own words.
- Answer in the same language as the question.
- Be concise but COMPLETE.

IMPORTANT:
- If the question asks for "benefits", "responsibilities", or "roles", list ALL relevant points.
- If the question asks for a "difference", provide a structured comparison.
- Combine information from multiple context chunks if needed.

If the answer is not in the context, say:
"I could not find this in the document."

Context:
{context}

Question:
{question}

Answer:"""