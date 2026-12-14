"""Lab 2 evaluation harness and CI eval gate.

Runs golden.json against Baseline (vector-only, no gate, no rewrite) and Improved
(hybrid BM25+vector+RRF, rerank, gate, rewrite), writes report.md, and enforces
--min-score for GitHub Actions CI.

Supports two execution modes:
1. Local pipeline (default when API keys are set): runs Baseline vs Improved in-process.
2. Remote server (--url https://your-app.onrender.com): evaluates your live Render /answer
   endpoint without storing any API keys in GitHub Secrets.

Usage:
    python eval.py                                                # Full 30-question Baseline vs Improved
    python eval.py --n 10 --min-score 0.70                        # Local CI gate
    python eval.py --url https://itech-lab.onrender.com --n 10 --min-score 0.70  # Keyless CI gate via Render
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from llm.cache import Cache
from llm.config import Settings, load_settings
from llm.providers import Provider, build_providers
from llm.router import Router
from rag.embeddings import Embedder
from rag.pipeline import RAGPipeline, RAGResult, is_idk_answer
from rag.rerank import Reranker
from rag.store import load_store

# Paid-tier reference pricing (USD per 1M tokens) for cost estimation on free tiers.
# Source: https://ai.google.dev/gemini-api/docs/pricing (Gemini 2.5 Flash-Lite paid tier)
PAID_INPUT_USD_PER_1M = 0.10
PAID_OUTPUT_USD_PER_1M = 0.40
PRICING_SOURCE_URL = "https://ai.google.dev/gemini-api/docs/pricing"

JUDGE_SYSTEM = (
    "You are an impartial grading judge for a document QA system. "
    "Compare the candidate answer against the expected answer for the given question. "
    "Respond with ONLY a JSON object: {\"correct\": true} or {\"correct\": false}. "
    "Mark correct=true if the candidate answer conveys the same factual answer as the "
    "expected answer (minor wording differences are fine). Do not add any other text."
)


@dataclass
class QuestionOutcome:
    index: int
    question: str
    q_type: str
    expected_answer: str
    source_page: int | None
    answer: str
    found: bool
    citations: list[dict]
    retrieved_pages: list[int]
    right_page_in_top5: bool
    right_page_cited: bool
    correct: bool
    latency_s: float
    prompt_tokens: int
    completion_tokens: int
    top_score: float


@dataclass
class RunSummary:
    name: str
    outcomes: list[QuestionOutcome] = field(default_factory=list)

    @property
    def answerable(self) -> list[QuestionOutcome]:
        return [o for o in self.outcomes if o.q_type != "unanswerable"]

    @property
    def unanswerable(self) -> list[QuestionOutcome]:
        return [o for o in self.outcomes if o.q_type == "unanswerable"]

    @property
    def right_page_top5_count(self) -> int:
        return sum(1 for o in self.answerable if o.right_page_in_top5)

    @property
    def right_page_cited_count(self) -> int:
        return sum(1 for o in self.answerable if o.right_page_cited)

    @property
    def correct_count(self) -> int:
        return sum(1 for o in self.outcomes if o.correct)

    @property
    def overall_score(self) -> float:
        return self.correct_count / len(self.outcomes) if self.outcomes else 0.0

    @property
    def correct_idk_count(self) -> int:
        return sum(1 for o in self.unanswerable if not o.found or is_idk_answer(o.answer))

    @property
    def wrong_idk_count(self) -> int:
        return sum(1 for o in self.answerable if not o.found or is_idk_answer(o.answer))

    @property
    def median_seconds(self) -> float:
        if not self.outcomes:
            return 0.0
        return statistics.median(o.latency_s for o in self.outcomes)

    @property
    def p95_seconds(self) -> float:
        if not self.outcomes:
            return 0.0
        ordered = sorted(o.latency_s for o in self.outcomes)
        idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
        return ordered[idx]

    @property
    def avg_tokens(self) -> float:
        if not self.outcomes:
            return 0.0
        return sum(o.prompt_tokens + o.completion_tokens for o in self.outcomes) / len(
            self.outcomes
        )

    @property
    def avg_cost_usd(self) -> float:
        if not self.outcomes:
            return 0.0
        total = 0.0
        for o in self.outcomes:
            total += (o.prompt_tokens / 1_000_000) * PAID_INPUT_USD_PER_1M
            total += (o.completion_tokens / 1_000_000) * PAID_OUTPUT_USD_PER_1M
        return total / len(self.outcomes)


def estimate_cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    return (
        (prompt_tokens / 1_000_000) * PAID_INPUT_USD_PER_1M
        + (completion_tokens / 1_000_000) * PAID_OUTPUT_USD_PER_1M
    )


def heuristic_grade(expected: str, actual: str, q_type: str) -> bool:
    """Deterministic grader (exact/keyword match + 'I don't know' check)."""
    if q_type == "unanswerable":
        return is_idk_answer(actual)
    if is_idk_answer(actual):
        return False
    exp_norm = " ".join(expected.lower().split())
    act_norm = " ".join(actual.lower().split())
    if not exp_norm:
        return False
    if exp_norm in act_norm:
        return True
    exp_tokens = {w.strip(".,;:!?()[]\"'") for w in exp_norm.split() if len(w) > 2}
    act_tokens = {w.strip(".,;:!?()[]\"'") for w in act_norm.split() if len(w) > 2}
    if not exp_tokens:
        return exp_norm in act_norm
    overlap = len(exp_tokens & act_tokens) / len(exp_tokens)
    return overlap >= 0.6


def pick_judge_provider(
    settings: Settings, answer_providers: list[Provider]
) -> Provider | None:
    """Pick a judge provider/model that differs from the primary answering model."""
    primary_model = answer_providers[0].model if answer_providers else ""
    primary_name = answer_providers[0].name if answer_providers else ""

    all_providers = build_providers(
        Settings(
            **{
                **settings.__dict__,
                "provider_order": [
                    settings.judge_provider,
                    "nvidia",
                    "openrouter",
                    "groq",
                    "gemini",
                ],
                "nvidia_model": settings.judge_model
                if settings.judge_provider == "nvidia"
                else settings.nvidia_model,
            }
        )
    )
    for prov in all_providers:
        if prov.model != primary_model or prov.name != primary_name:
            return prov
    return None


async def judge_answer(
    judge_router: Router | None,
    question: str,
    expected: str,
    actual: str,
    q_type: str,
) -> bool:
    """Grade an answer using a separate judge model (same material for every run)."""
    if q_type == "unanswerable":
        return is_idk_answer(actual)
    if is_idk_answer(actual):
        return False
    if judge_router is None or not judge_router.providers:
        return heuristic_grade(expected, actual, q_type)

    messages = [
        {"role": "system", "content": JUDGE_SYSTEM},
        {
            "role": "user",
            "content": (
                f"Question: {question}\n"
                f"Expected answer: {expected}\n"
                f"Candidate answer: {actual}"
            ),
        },
    ]
    try:
        completion = await judge_router.complete(messages, temperature=0.0)
        raw = completion.text.strip()
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1:
            parsed = json.loads(raw[start : end + 1])
            if "correct" in parsed:
                return bool(parsed["correct"])
    except Exception:
        pass
    return heuristic_grade(expected, actual, q_type)


def select_golden_subset(items: list[dict], n: int | None) -> list[dict]:
    """Select all items (or a balanced subset of n items for CI)."""
    if n is None or n >= len(items):
        return list(items)
    by_type: dict[str, list[dict]] = {}
    for item in items:
        by_type.setdefault(item.get("type", "text"), []).append(item)

    selected: list[dict] = []
    types = list(by_type.keys())
    idx = 0
    while len(selected) < n and any(by_type.values()):
        t = types[idx % len(types)]
        if by_type[t]:
            selected.append(by_type[t].pop(0))
        idx += 1
    return selected


async def evaluate_remote(
    base_url: str,
    questions: list[dict],
    delay: float = 1.0,
) -> RunSummary:
    """Evaluate a live Render /answer endpoint without requiring API keys in GitHub."""
    url = f"{base_url.rstrip('/')}/answer"
    summary = RunSummary(name="Improved (Remote)")

    async with httpx.AsyncClient(timeout=httpx.Timeout(90.0, connect=30.0)) as client:
        # Wake up free Render instance before timing questions
        try:
            await client.get(f"{base_url.rstrip('/')}/health")
        except Exception:
            pass

        for idx, item in enumerate(questions, start=1):
            q = item["question"]
            expected = item.get("expected_answer", "")
            source_page = item.get("source_page")
            q_type = item.get("type", "text")
            history = item.get("history", [])

            started = time.perf_counter()
            resp = await client.post(url, json={"question": q, "history": history})
            resp.raise_for_status()
            body = resp.json()
            latency_s = time.perf_counter() - started

            answer = body.get("answer", "")
            found = bool(body.get("found", False))
            citations = body.get("citations", []) or []
            cited_pages = [c.get("page") for c in citations if isinstance(c, dict)]
            right_cited = source_page is not None and source_page in cited_pages
            is_correct = heuristic_grade(expected, answer, q_type)

            summary.outcomes.append(
                QuestionOutcome(
                    index=idx,
                    question=q,
                    q_type=q_type,
                    expected_answer=expected,
                    source_page=source_page,
                    answer=answer,
                    found=found,
                    citations=citations,
                    retrieved_pages=cited_pages,
                    right_page_in_top5=right_cited,
                    right_page_cited=right_cited,
                    correct=is_correct,
                    latency_s=latency_s,
                    prompt_tokens=max(1, len(q) // 4),
                    completion_tokens=max(1, len(answer) // 4),
                    top_score=1.0 if found else 0.0,
                )
            )
            if delay > 0 and idx < len(questions):
                await asyncio.sleep(delay)

    return summary


async def evaluate_mode(
    name: str,
    pipeline: RAGPipeline,
    questions: list[dict],
    judge_router: Router | None,
    *,
    use_hybrid: bool,
    use_rerank: bool,
    use_gate: bool,
    use_rewrite: bool,
    delay: float = 0.5,
    threshold: float | None = None,
) -> RunSummary:
    summary = RunSummary(name=name)

    for idx, item in enumerate(questions, start=1):
        q = item["question"]
        expected = item.get("expected_answer", "")
        source_page = item.get("source_page")
        q_type = item.get("type", "text")
        history = item.get("history", [])

        result: RAGResult = await pipeline.answer(
            question=q,
            history=history,
            use_hybrid=use_hybrid,
            use_rerank=use_rerank,
            use_gate=use_gate,
            use_rewrite=use_rewrite,
            use_cache=False,
            rerank_threshold=threshold,
        )

        cited_pages = [c["page"] for c in result.citations]
        right_top5 = (
            source_page is not None and source_page in result.retrieved_pages
        )
        right_cited = source_page is not None and source_page in cited_pages
        is_correct = await judge_answer(
            judge_router, q, expected, result.answer, q_type
        )

        summary.outcomes.append(
            QuestionOutcome(
                index=idx,
                question=q,
                q_type=q_type,
                expected_answer=expected,
                source_page=source_page,
                answer=result.answer,
                found=result.found,
                citations=result.citations,
                retrieved_pages=result.retrieved_pages,
                right_page_in_top5=right_top5,
                right_page_cited=right_cited,
                correct=is_correct,
                latency_s=result.latency_ms / 1000.0,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                top_score=result.top_score,
            )
        )
        if delay > 0 and idx < len(questions):
            await asyncio.sleep(delay)

    return summary


def render_report(
    baseline: RunSummary | None,
    improved: RunSummary,
    judge_label: str,
) -> str:
    n_ans = len(improved.answerable)
    n_unans = len(improved.unanswerable)
    n_total = len(improved.outcomes)

    def _fmt(summary: RunSummary | None, fn) -> str:
        return fn(summary) if summary is not None else "—"

    lines = [
        "# Lab 2 Evaluation Report",
        "",
        f"Evaluated **{n_total} questions** ({n_ans} answerable, {n_unans} unanswerable).",
        f"Judge: `{judge_label}`.",
        "",
        "## Baseline vs Improved",
        "",
        "| Number in report.md | Baseline | Improved |",
        "|---------------------|----------|----------|",
        (
            f"| Right page in the top 5 (of {n_ans} answerable) | "
            f"{_fmt(baseline, lambda s: f'{s.right_page_top5_count}/{n_ans}')} | "
            f"{improved.right_page_top5_count}/{n_ans} |"
        ),
        (
            f"| Right page cited in the answer | "
            f"{_fmt(baseline, lambda s: f'{s.right_page_cited_count}/{n_ans}')} | "
            f"{improved.right_page_cited_count}/{n_ans} |"
        ),
        (
            f"| Answer correct (judge or exact match) | "
            f"{_fmt(baseline, lambda s: f'{s.correct_count}/{n_total} ({s.overall_score:.0%})')} | "
            f"{improved.correct_count}/{n_total} ({improved.overall_score:.0%}) |"
        ),
        (
            f"| Correct \"I don't know\" on unanswerable questions (of {n_unans}) | "
            f"{_fmt(baseline, lambda s: f'{s.correct_idk_count}/{n_unans}')} | "
            f"{improved.correct_idk_count}/{n_unans} |"
        ),
        (
            f"| Wrong \"I don't know\" on answerable questions (of {n_ans}) | "
            f"{_fmt(baseline, lambda s: f'{s.wrong_idk_count}/{n_ans}')} | "
            f"{improved.wrong_idk_count}/{n_ans} |"
        ),
        (
            f"| Median seconds and p95 seconds | "
            f"{_fmt(baseline, lambda s: f'{s.median_seconds:.2f}s / {s.p95_seconds:.2f}s')} | "
            f"{improved.median_seconds:.2f}s / {improved.p95_seconds:.2f}s |"
        ),
        (
            f"| Tokens and cost per question | "
            f"{_fmt(baseline, lambda s: f'{s.avg_tokens:.0f} tok (${s.avg_cost_usd:.5f})')} | "
            f"{improved.avg_tokens:.0f} tok (${improved.avg_cost_usd:.5f}) |"
        ),
        "",
        "## Cost Methodology",
        "",
        (
            f"Free tiers cost $0.00, so cost per question is estimated from measured token counts "
            f"using paid-tier pricing of **${PAID_INPUT_USD_PER_1M:.2f} / 1M input tokens** and "
            f"**${PAID_OUTPUT_USD_PER_1M:.2f} / 1M output tokens** "
            f"(source: {PRICING_SOURCE_URL})."
        ),
        "",
        "## Failure Analysis (Manual Review)",
        "",
    ]

    failures = [o for o in improved.outcomes if not o.correct]
    if not failures:
        lines.append("No failures detected in the Improved run.")
    else:
        lines.append(
            f"Found **{len(failures)}** failure(s) in the Improved run. "
            "Review each failure manually and record the fix tried for at least 3 failures below:"
        )
        lines.append("")
        for fail in failures[:10]:
            lines.append(f"### Failure #{fail.index} ({fail.q_type})")
            lines.append(f"- **Question:** {fail.question}")
            lines.append(
                f"- **Expected (p.{fail.source_page}):** {fail.expected_answer}"
            )
            lines.append(
                f"- **Got (top_score={fail.top_score:.3f}, pages={fail.retrieved_pages}):** {fail.answer}"
            )
            lines.append("- **Fix tried:** _[Document the change you made and its effect]_")
            lines.append("")

    return "\n".join(lines).strip() + "\n"


async def run_eval(args: argparse.Namespace) -> int:
    settings = load_settings()
    golden_path = Path(args.golden)
    items = json.loads(golden_path.read_text(encoding="utf-8"))
    selected = select_golden_subset(items, args.n)

    remote_url = (args.url or os.getenv("RENDER_URL", "")).strip()
    providers = build_providers(settings)

    # Remote Render evaluation mode (no API keys needed in GitHub Secrets)
    if remote_url and (args.url or not providers):
        print(f"Evaluating remote server {remote_url} on {len(selected)} questions...")
        improved_summary = await evaluate_remote(
            remote_url, selected, delay=args.delay
        )
        report_md = render_report(None, improved_summary, "heuristic-exact-match (remote)")
        if args.report:
            Path(args.report).write_text(report_md, encoding="utf-8")
            print(f"Wrote evaluation report to {args.report}")
        score = improved_summary.overall_score
        print(
            f"Remote score: {improved_summary.correct_count}/{len(selected)} ({score:.2%})"
        )
        if args.min_score is not None and score < args.min_score:
            print(
                f"FAIL: score {score:.2%} is below --min-score {args.min_score:.2%}",
                file=sys.stderr,
            )
            return 1
        return 0

    if not providers:
        print(
            "ERROR: No LLM provider API key configured and no --url / RENDER_URL given. "
            "Pass --url https://itech-lab.onrender.com or set GEMINI_API_KEY / NVIDIA_API_KEY.",
            file=sys.stderr,
        )
        return 1

    router = Router(
        providers,
        first_token_timeout=settings.first_token_timeout,
        chunk_timeout=settings.provider_timeout,
        temperature=0.0,
    )
    store = load_store(settings)
    cache = Cache(ttl_seconds=settings.cache_ttl_seconds, max_entries=500, path=None)
    pipeline = RAGPipeline(
        settings=settings,
        router=router,
        cache=cache,
        store=store,
        embedder=Embedder(settings),
        reranker=Reranker(settings),
    )

    judge_prov = pick_judge_provider(settings, providers)
    judge_router = (
        Router([judge_prov], chunk_timeout=settings.provider_timeout, temperature=0.0)
        if judge_prov is not None
        else None
    )
    if judge_prov is None:
        judge_label = "heuristic-exact-match"
    elif judge_prov.model.startswith(f"{judge_prov.name}/"):
        judge_label = judge_prov.model
    else:
        judge_label = f"{judge_prov.name}/{judge_prov.model}"

    try:
        baseline_summary: RunSummary | None = None
        run_both = args.mode == "both" and args.min_score is None
        if args.mode == "baseline" or run_both:
            print(f"Running Baseline on {len(selected)} questions...")
            baseline_summary = await evaluate_mode(
                "Baseline",
                pipeline,
                selected,
                judge_router,
                use_hybrid=False,
                use_rerank=False,
                use_gate=False,
                use_rewrite=False,
                delay=args.delay,
                threshold=args.threshold,
            )

        print(f"Running Improved on {len(selected)} questions...")
        improved_summary = await evaluate_mode(
            "Improved",
            pipeline,
            selected,
            judge_router,
            use_hybrid=True,
            use_rerank=True,
            use_gate=True,
            use_rewrite=True,
            delay=args.delay,
            threshold=args.threshold,
        )
    finally:
        for prov in providers:
            await prov.aclose()
        if judge_prov is not None:
            await judge_prov.aclose()

    report_md = render_report(baseline_summary, improved_summary, judge_label)
    if args.report:
        Path(args.report).write_text(report_md, encoding="utf-8")
        print(f"Wrote evaluation report to {args.report}")

    score = improved_summary.overall_score
    print(
        f"Improved score: {improved_summary.correct_count}/{len(selected)} "
        f"({score:.2%})"
    )

    if args.min_score is not None and score < args.min_score:
        print(
            f"FAIL: score {score:.2%} is below --min-score {args.min_score:.2%}",
            file=sys.stderr,
        )
        return 1
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate Lab 2 RAG pipeline against golden.json."
    )
    parser.add_argument(
        "--golden", default="golden.json", help="Path to golden set JSON"
    )
    parser.add_argument(
        "--report", default="report.md", help="Output path for Markdown report"
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Remote server base URL (e.g. https://itech-lab.onrender.com) to run eval without API keys in CI",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=None,
        help="Run only N questions (e.g. --n 10 in CI)",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="Fail with exit code 1 if score is below this threshold",
    )
    parser.add_argument(
        "--mode",
        choices=("both", "improved", "baseline"),
        default="both",
        help="Evaluation mode (defaults to improved-only when --min-score is set)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Seconds to pause between questions to avoid HTTP 429 limits",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override RERANK_THRESHOLD for tuning",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    sys.exit(asyncio.run(run_eval(args)))


if __name__ == "__main__":
    main()
