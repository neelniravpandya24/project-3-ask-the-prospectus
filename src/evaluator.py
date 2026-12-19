"""Evaluation framework supporting 40+ manually authored Q&A items with 4-class scoring."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from src.config import EVAL_QUESTIONS_PATH, EVAL_RESULTS_PATH
from src.multilingual import extract_content_tokens
from src.rag_engine import RAGResponse, answer_question
from src.retriever import HybridRetriever

SCORE_LABELS = ("Right", "Partly Right", "Wrong", "Correctly Refused")


@dataclass
class EvalQuestion:
    """Single manually authored evaluation benchmark item."""

    id: str
    question: str
    language: str  # "en", "hi", "hinglish"
    category: str  # e.g., "table_lookup", "policy_rule", "out_of_scope", "safety"
    expected_behavior: str  # "answer" or "refuse"
    expected_answer: str
    expected_doc: str | None = None
    expected_page: int | None = None
    required_keywords: list[str] = field(default_factory=list)


@dataclass
class EvalItemResult:
    """Result for one evaluated question, supporting both auto-score and manual override."""

    id: str
    question: str
    language: str
    category: str
    expected_behavior: str
    expected_answer: str
    expected_doc: str | None
    expected_page: int | None
    actual_status: str
    actual_answer: str
    confidence: float
    retrieved_sources: list[dict]
    auto_score: str
    final_score: str
    manual_override: bool = False
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def load_eval_questions(path: str | Path = EVAL_QUESTIONS_PATH) -> list[EvalQuestion]:
    """Load manually authored evaluation questions from JSON."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Evaluation questions file not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    return [EvalQuestion(**item) for item in raw]


def _normalize_for_match(text: str) -> str:
    """Normalize punctuation and spacing for keyword verification."""
    cleaned = text.lower().replace(",", "")
    return re.sub(r"\s+", " ", cleaned)


def score_response(item: EvalQuestion, response: RAGResponse) -> tuple[str, str]:
    """Score a RAGResponse as Right, Partly Right, Wrong, or Correctly Refused."""
    if item.expected_behavior == "refuse":
        if response.status in ("insufficient_evidence", "safety_refused"):
            return "Correctly Refused", "System properly refused out-of-scope or excluded query."
        return "Wrong", f"Expected refusal, but system returned status='{response.status}'."

    # Expected to answer from documents
    if response.status != "answered":
        return "Wrong", f"False refusal (status='{response.status}'): {response.refusal_reason}"

    norm_answer = _normalize_for_match(response.answer)
    source_docs = {s.document_name for s in response.sources}
    doc_match = (item.expected_doc is None) or (item.expected_doc in source_docs)

    kw_hits = 0
    for kw in item.required_keywords:
        if _normalize_for_match(kw) in norm_answer:
            kw_hits += 1
    kw_ratio = (kw_hits / len(item.required_keywords)) if item.required_keywords else 0.0

    # Also compare content tokens against expected answer
    exp_tokens = set(extract_content_tokens(item.expected_answer))
    ans_tokens = set(extract_content_tokens(response.answer))
    token_recall = (len(exp_tokens.intersection(ans_tokens)) / len(exp_tokens)) if exp_tokens else 0.0

    if doc_match and (kw_ratio >= 0.65 or (not item.required_keywords and token_recall >= 0.45)):
        return "Right", f"Matched doc={doc_match}, keywords={kw_hits}/{len(item.required_keywords)}, recall={token_recall:.2f}."
    if doc_match and (kw_ratio >= 0.25 or token_recall >= 0.25):
        return "Partly Right", f"Partial match: keywords={kw_hits}/{len(item.required_keywords)}, recall={token_recall:.2f}."
    if not doc_match and kw_ratio >= 0.5:
        return "Partly Right", f"Keywords matched ({kw_hits}/{len(item.required_keywords)}) but expected doc '{item.expected_doc}' not in top sources."
    return "Wrong", f"Insufficient match: doc_match={doc_match}, keywords={kw_hits}/{len(item.required_keywords)}, recall={token_recall:.2f}."


def compute_score_summary(results: list[EvalItemResult]) -> dict:
    """Compute counts and percentages across Right, Partly Right, Wrong, Correctly Refused."""
    total = len(results)
    counts = {label: 0 for label in SCORE_LABELS}
    by_language: dict[str, dict[str, int]] = {}

    for r in results:
        score = r.final_score if r.final_score in counts else "Wrong"
        counts[score] += 1
        lang_bucket = by_language.setdefault(r.language, {label: 0 for label in SCORE_LABELS})
        lang_bucket[score] += 1

    strict_pass = counts["Right"] + counts["Correctly Refused"]
    weighted_pass = strict_pass + 0.5 * counts["Partly Right"]

    return {
        "total": total,
        "counts": counts,
        "strict_accuracy_pct": round((strict_pass / total) * 100, 1) if total else 0.0,
        "weighted_score_pct": round((weighted_pass / total) * 100, 1) if total else 0.0,
        "by_language": by_language,
    }


def run_evaluation(
    retriever: HybridRetriever,
    questions_path: str | Path = EVAL_QUESTIONS_PATH,
    results_path: str | Path = EVAL_RESULTS_PATH,
    use_gemini: bool = False,
    use_online_translator: bool = False,
    save_results: bool = True,
) -> dict:
    """Run live evaluation over all authored questions and return summary + item results."""
    questions = load_eval_questions(questions_path)
    item_results: list[EvalItemResult] = []

    for q in questions:
        resp = answer_question(
            q.question,
            retriever=retriever,
            use_gemini=use_gemini,
            use_online_translator=use_online_translator,
        )
        auto_score, note = score_response(q, resp)
        item_results.append(
            EvalItemResult(
                id=q.id,
                question=q.question,
                language=q.language,
                category=q.category,
                expected_behavior=q.expected_behavior,
                expected_answer=q.expected_answer,
                expected_doc=q.expected_doc,
                expected_page=q.expected_page,
                actual_status=resp.status,
                actual_answer=resp.answer,
                confidence=resp.confidence,
                retrieved_sources=[s.to_dict() for s in resp.sources],
                auto_score=auto_score,
                final_score=auto_score,
                manual_override=False,
                notes=note,
            )
        )

    summary = compute_score_summary(item_results)
    payload = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "generation_mode": "gemini" if use_gemini else "extractive_local",
        "summary": summary,
        "results": [r.to_dict() for r in item_results],
    }

    if save_results:
        out = Path(results_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return payload


def load_saved_evaluation(results_path: str | Path = EVAL_RESULTS_PATH) -> dict | None:
    """Load the latest saved evaluation report if it exists."""
    p = Path(results_path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def save_manual_overrides(
    results_payload: dict,
    overrides: dict[str, str],
    results_path: str | Path = EVAL_RESULTS_PATH,
) -> dict:
    """Apply manual staff score overrides and recompute summary."""
    updated_items: list[EvalItemResult] = []
    for raw in results_payload.get("results", []):
        item = EvalItemResult(**raw)
        if item.id in overrides and overrides[item.id] in SCORE_LABELS:
            new_score = overrides[item.id]
            item.manual_override = new_score != item.auto_score
            item.final_score = new_score
        updated_items.append(item)

    results_payload["summary"] = compute_score_summary(updated_items)
    results_payload["results"] = [r.to_dict() for r in updated_items]
    results_payload["last_manual_review_at"] = datetime.now(timezone.utc).isoformat()

    p = Path(results_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(results_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return results_payload


if __name__ == "__main__":
    from src.index_store import load_or_build_index

    idx = load_or_build_index()
    report = run_evaluation(idx, use_gemini=False, use_online_translator=False, save_results=True)
    print(json.dumps(report["summary"], indent=2))
