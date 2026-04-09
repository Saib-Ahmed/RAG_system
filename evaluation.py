"""
Local evaluation helpers for the RAG system.

Evaluation process:
1. Load labeled benchmark cases.
2. Run retrieval and, when requested, full answer generation for each case.
3. Compare outputs against expected labels to compute retrieval quality and latency metrics.
4. Optionally summarize telemetry logs collected during real queries.

Data type used for evaluation:
- Newline-delimited JSON (JSONL), one labeled case per line.
- Each case includes a `question` and may include labels such as
    `expected_source`, `expected_chunk_id`, `expected_contains`, `expected`, and `metadata_filters`.

Example JSONL record:
{
    "question": "What is the pricing table?",
    "expected_source": "invoice.pdf",
    "expected_chunk_id": 3,
    "expected_contains": "Total",
    "metadata_filters": {"type": "table"}
}
"""

from __future__ import annotations

import argparse
import json
import time
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional

from rag_engine import RAGEngine, FALLBACK_ANSWER
from qdrant_client import QdrantClient

from config import COLLECTION_NAME, QDRANT_PATH


@dataclass
class EvalCase:
    question: str
    expected: str = ""
    expected_source: str = ""
    expected_chunk_id: str = ""
    expected_contains: str = ""
    metadata_filters: Optional[dict] = None


def load_jsonl(path: str | Path) -> List[dict]:
    """Load newline-delimited JSON records and normalize field names."""
    records: List[dict] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            # Normalize field names: 'source' -> 'expected_source'
            if "source" in data and "expected_source" not in data:
                data["expected_source"] = data.pop("source")
            records.append(data)
    return records


def _normalize(text: str) -> str:
    return " ".join((text or "").lower().split())


def _tokenize(text: str) -> List[str]:
    """Tokenize text into lowercase word tokens."""
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _stopwords() -> set[str]:
    """Small stopword set for deterministic keyword extraction."""
    return {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "had", "what", "when", "where", "how", "why", "which", "into",
        "about", "your", "their", "there", "section", "table", "page", "document",
        "documents", "value", "values", "data", "info", "information", "also", "than",
        "then", "only", "into", "over", "under", "between", "each", "any", "all",
    }


def _extract_keywords(text: str, limit: int = 3) -> List[str]:
    """Extract a few deterministic keywords from a chunk."""
    tokens = _tokenize(text)
    seen = set()
    keywords: List[str] = []
    stopwords = _stopwords()

    for token in tokens:
        if len(token) < 4 or token in stopwords or token in seen:
            continue
        seen.add(token)
        keywords.append(token)
        if len(keywords) >= limit:
            break

    return keywords


def _extract_table_headers(text: str) -> List[str]:
    """Extract the first markdown table header row if present."""
    lines = (text or "").splitlines()
    for index in range(len(lines) - 1):
        current = lines[index]
        next_line = lines[index + 1]
        if "|" not in current:
            continue
        if re.match(r"^\s*\|?\s*[:\-\s|]+\|\s*$", next_line):
            headers = [cell.strip() for cell in current.strip().strip("|").split("|")]
            return [header for header in headers if header]
    return []


def _first_sentence(text: str, limit: int = 220) -> str:
    """Get a short, readable excerpt from text."""
    cleaned = _normalize(text)
    if not cleaned:
        return ""
    sentence = re.split(r"(?<=[.!?])\s+", cleaned)[0]
    return sentence[:limit].strip()


def _payload_metadata_filters(payload: dict) -> dict:
    """Return the metadata filters that can reproduce a specific chunk."""
    filters: dict = {}
    for key in ("source", "type", "section", "date"):
        value = payload.get(key)
        if value:
            filters[key] = str(value)
    return filters


def _build_question_from_payload(payload: dict) -> str:
    """Build a deterministic retrieval question from a chunk payload."""
    text = str(payload.get("text", ""))
    source = str(payload.get("source", "document"))
    section = str(payload.get("section_path") or payload.get("section") or "")
    chunk_type = str(payload.get("type", "text")).lower()

    if chunk_type == "table":
        headers = _extract_table_headers(text)
        if len(headers) >= 2:
            focus = f"{headers[0]} and {headers[1]}"
        elif len(headers) == 1:
            focus = headers[0]
        else:
            focus = "the table"

        if section:
            return f"What does the table in the {section} section say about {focus}?"
        return f"What does the table in {source} say about {focus}?"

    keywords = _extract_keywords(f"{section} {text}", limit=3)
    if keywords:
        if len(keywords) >= 2:
            focus = f"{keywords[0]} and {keywords[1]}"
        else:
            focus = keywords[0]
    else:
        focus = section or source

    if section:
        return f"What does the {section} section say about {focus}?"
    return f"What does {source} say about {focus}?"


def _build_expected_contains(payload: dict) -> str:
    """Build a short ground-truth excerpt for answer-overlap checks."""
    text = str(payload.get("text", ""))
    if str(payload.get("type", "text")).lower() == "table":
        headers = _extract_table_headers(text)
        if headers:
            return " | ".join(headers[:4])
    return _first_sentence(text)


def build_benchmark_from_kb(
    output_path: str | Path,
    max_cases: int = 100,
    min_chars: int = 120,
    no_answer_cases: int = 0,
) -> Dict[str, Any]:
    """Export labeled retrieval benchmark cases from the current knowledge base."""
    # Reuse the shared client when running inside the Streamlit app to avoid
    # locking conflicts; fall back to a fresh client for standalone CLI usage.
    import rag_engine as _re
    client = _re._SHARED_QDRANT_CLIENT
    if client is None:
        client = QdrantClient(path=QDRANT_PATH)
    collections = client.get_collections().collections
    if not any(collection.name == COLLECTION_NAME for collection in collections):
        return {
            "cases": 0,
            "output_path": str(output_path),
            "status": "no_collection",
        }

    points: List[dict] = []
    offset = None
    while True:
        batch, next_offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in batch:
            points.append(point.payload or {})
        if next_offset is None:
            break
        offset = next_offset

    selected_cases: List[dict] = []
    seen_questions = set()

    for payload in points:
        text = str(payload.get("text", "")).strip()
        if len(text) < min_chars:
            continue

        question = _build_question_from_payload(payload)
        normalized_question = _normalize(question)
        if not question or normalized_question in seen_questions:
            continue

        seen_questions.add(normalized_question)
        selected_cases.append(
            {
                "question": question,
                "expected_source": str(payload.get("source", "")),
                "expected_chunk_id": str(payload.get("chunk_id", "")),
                "expected_contains": _build_expected_contains(payload),
                "metadata_filters": _payload_metadata_filters(payload),
            }
        )

        if len(selected_cases) >= max_cases:
            break

    # Optional negative/rejection cases to verify fallback behavior.
    if no_answer_cases > 0:
        fallback_questions = [
            "What is the weather forecast for tomorrow in Tokyo?",
            "Who won the latest Formula 1 race this week?",
            "What is the stock price of Microsoft right now?",
            "What are the current movie showtimes near me?",
            "Who is the current captain of the national cricket team?",
        ]
        for question in fallback_questions[: max(0, int(no_answer_cases))]:
            selected_cases.append(
                {
                    "question": question,
                    "expected": "NO_ANSWER",
                }
            )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for case in selected_cases:
            handle.write(json.dumps(case, ensure_ascii=False) + "\n")

    return {
        "cases": len(selected_cases),
        "output_path": str(output_path),
        "status": "written",
    }


def _p95(values: List[float]) -> float:
    """Compute a simple p95 value without external dependencies."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = int(round(0.95 * (len(ordered) - 1)))
    return round(float(ordered[index]), 3)


def summarize_telemetry(log_path: str | Path) -> Dict[str, Any]:
    """Summarize confidence and validation trends from telemetry logs."""
    records = load_jsonl(log_path)
    if not records:
        return {
            "queries": 0,
            "avg_confidence": 0.0,
            "validation_pass_rate": 0.0,
            "avg_sources": 0.0,
        }

    confidences = [float(record.get("confidence", 0.0)) for record in records]
    validations = [bool(record.get("validation_passed", False)) for record in records]
    source_counts = [len(record.get("sources", [])) for record in records]

    return {
        "queries": len(records),
        "avg_confidence": round(mean(confidences), 3),
        "validation_pass_rate": round(sum(validations) / len(validations), 3),
        "avg_sources": round(mean(source_counts), 3),
    }


def evaluate_dataset(dataset_path: str | Path, top_k: int = 5) -> Dict[str, Any]:
    """Run labeled JSONL cases through live query flow and score retrieval/answer quality metrics."""
    engine = RAGEngine(retrieval_top_k=top_k)
    cases = load_jsonl(dataset_path)
    if not cases:
        return {
            "cases": 0,
            "retrieval_hit_rate": 0.0,
            "answer_overlap": 0.0,
            "avg_confidence": 0.0,
        }

    retrieval_hits = 0
    rejection_total = 0
    rejection_correct = 0
    answer_overlaps: List[float] = []
    confidences: List[float] = []

    for raw_case in cases:
        case = EvalCase(
            question=raw_case["question"],
            expected=str(raw_case.get("expected", "")),
            expected_source=raw_case.get("expected_source", ""),
            expected_chunk_id=str(raw_case.get("expected_chunk_id", "")),
            expected_contains=raw_case.get("expected_contains", ""),
            metadata_filters=raw_case.get("metadata_filters") or None,
        )

        answer, docs = engine.query(case.question, metadata_filters=case.metadata_filters)
        metrics = getattr(engine, "last_query_metrics", {}) or {}

        if case.expected.upper() == "NO_ANSWER":
            rejection_total += 1
            if FALLBACK_ANSWER.lower() in _normalize(answer):
                rejection_correct += 1
            answer_overlaps.append(0.0)
            confidences.append(float(metrics.get("confidence", 0.0)))
            continue

        sources = {str(doc.metadata.get("source", "")) for doc in docs}
        if case.expected_source and case.expected_source in sources:
            retrieval_hits += 1

        if case.expected_contains:
            # Handle list or string expected_contains
            if isinstance(case.expected_contains, list):
                expected_text = " ".join([str(x) for x in case.expected_contains])
            else:
                expected_text = str(case.expected_contains)
                
            expected_text = _normalize(expected_text)
            answer_text = _normalize(answer)
            expected_tokens = set(expected_text.split())
            answer_tokens = set(answer_text.split())
            if expected_tokens:
                answer_overlaps.append(len(expected_tokens & answer_tokens) / len(expected_tokens))
            else:
                answer_overlaps.append(0.0)
        else:
            answer_overlaps.append(0.0)

        confidences.append(float(metrics.get("confidence", 0.0)))

    total = len(cases)
    return {
        "cases": total,
        "retrieval_hit_rate": round(retrieval_hits / total, 3),
        "answer_overlap": round(mean(answer_overlaps), 3),
        "avg_confidence": round(mean(confidences), 3),
        "rejection_accuracy": round((rejection_correct / rejection_total), 3) if rejection_total else None,
    }


def _doc_matches_case(doc, case: EvalCase) -> bool:
    """Check whether a retrieved document matches the expected retrieval target."""
    source = str(doc.metadata.get("source", ""))
    chunk_id = str(doc.metadata.get("chunk_id", ""))

    if case.expected_source and case.expected_source != source:
        return False
    if case.expected_chunk_id and case.expected_chunk_id != chunk_id:
        return False
    return bool(case.expected_source or case.expected_chunk_id)


def benchmark_retrieval(dataset_path: str | Path, top_k: int = 5, run_generation: bool = False) -> Dict[str, Any]:
    """Measure recall and latency over labeled JSONL cases, with optional generation timing."""
    engine = RAGEngine(retrieval_top_k=top_k)
    cases = load_jsonl(dataset_path)
    if not cases:
        return {
            "cases": 0,
            "recall_at_k": 0.0,
            "avg_retrieval_latency_ms": 0.0,
            "p95_retrieval_latency_ms": 0.0,
            "avg_total_latency_ms": 0.0,
            "p95_total_latency_ms": 0.0,
        }

    recall_hits = 0
    recall_total = 0
    rejection_total = 0
    rejection_correct = 0
    retrieval_latencies: List[float] = []
    total_latencies: List[float] = []

    for raw_case in cases:
        case = EvalCase(
            question=raw_case["question"],
            expected=str(raw_case.get("expected", "")),
            expected_source=raw_case.get("expected_source", ""),
            expected_chunk_id=str(raw_case.get("expected_chunk_id", "")),
            expected_contains=raw_case.get("expected_contains", ""),
            metadata_filters=raw_case.get("metadata_filters") or None,
        )

        retrieval_start = time.perf_counter()
        docs = engine.retrieve(case.question, metadata_filters=case.metadata_filters)
        retrieval_end = time.perf_counter()
        retrieval_latencies.append((retrieval_end - retrieval_start) * 1000.0)

        if case.expected.upper() == "NO_ANSWER":
            rejection_total += 1
        else:
            recall_total += 1
            if any(_doc_matches_case(doc, case) for doc in docs[:top_k]):
                recall_hits += 1

        total_start = retrieval_start
        if run_generation:
            answer, _ = engine.query(case.question, metadata_filters=case.metadata_filters)
            if case.expected.upper() == "NO_ANSWER" and FALLBACK_ANSWER.lower() in _normalize(answer):
                rejection_correct += 1
        total_end = time.perf_counter()
        total_latencies.append((total_end - total_start) * 1000.0)

    total = len(cases)
    avg_total_latency = mean(total_latencies) if total_latencies else 0.0

    return {
        "cases": total,
        "recall_at_k": round(recall_hits / recall_total, 3) if recall_total else 0.0,
        "avg_retrieval_latency_ms": round(mean(retrieval_latencies), 3),
        "p95_retrieval_latency_ms": _p95(retrieval_latencies),
        "avg_total_latency_ms": round(avg_total_latency, 3),
        "p95_total_latency_ms": _p95(total_latencies),
        "rejection_accuracy": (
            round(rejection_correct / rejection_total, 3)
            if run_generation and rejection_total
            else None
        ),
        "rejection_cases": rejection_total,
        "generation_enabled": bool(run_generation),
        "top_k": top_k,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the local RAG system.")
    parser.add_argument("--telemetry", type=str, help="Path to telemetry JSONL to summarize")
    parser.add_argument("--dataset", type=str, help="Path to labeled evaluation JSONL")
    parser.add_argument("--benchmark", type=str, help="Path to labeled retrieval benchmark JSONL")
    parser.add_argument("--build-benchmark", type=str, help="Write a benchmark JSONL generated from the live knowledge base")
    parser.add_argument("--max-cases", type=int, default=100, help="Maximum cases to export when building a benchmark")
    parser.add_argument("--no-answer-cases", type=int, default=0, help="Append synthetic NO_ANSWER rejection cases")
    parser.add_argument("--top-k", type=int, default=5, help="Retrieval top-k for dataset evaluation")
    parser.add_argument("--with-generation", action="store_true", help="Include answer generation in benchmark latency")
    args = parser.parse_args()

    if args.telemetry:
        print(json.dumps(summarize_telemetry(args.telemetry), indent=2))
        return

    if args.dataset:
        print(json.dumps(evaluate_dataset(args.dataset, top_k=args.top_k), indent=2))
        return

    if args.benchmark:
        print(json.dumps(benchmark_retrieval(args.benchmark, top_k=args.top_k, run_generation=args.with_generation), indent=2))
        return

    if args.build_benchmark:
        print(
            json.dumps(
                build_benchmark_from_kb(
                    args.build_benchmark,
                    max_cases=args.max_cases,
                    no_answer_cases=args.no_answer_cases,
                ),
                indent=2,
            )
        )
        return

    parser.error("Provide --telemetry, --dataset, --benchmark, or --build-benchmark")


if __name__ == "__main__":
    main()
