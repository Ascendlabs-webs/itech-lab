import eval as eval_mod


def test_select_golden_subset_balances_types():
    items = (
        [{"question": f"t{i}", "type": "text"} for i in range(12)]
        + [{"question": f"tb{i}", "type": "table"} for i in range(6)]
        + [{"question": f"s{i}", "type": "scan"} for i in range(6)]
        + [{"question": f"u{i}", "type": "unanswerable"} for i in range(6)]
    )
    subset = eval_mod.select_golden_subset(items, 10)
    assert len(subset) == 10
    types = {item["type"] for item in subset}
    assert types == {"text", "table", "scan", "unanswerable"}


def test_run_summary_metrics_and_report_rendering():
    outcomes = [
        eval_mod.QuestionOutcome(
            index=1,
            question="How many credits?",
            q_type="table",
            expected_answer="4 credits",
            source_page=12,
            answer="It has 4 credits [p.12].",
            found=True,
            citations=[{"source": "doc.pdf", "page": 12, "quote": "4 credits"}],
            retrieved_pages=[12, 3],
            right_page_in_top5=True,
            right_page_cited=True,
            correct=True,
            latency_s=1.2,
            prompt_tokens=400,
            completion_tokens=40,
            top_score=0.88,
        ),
        eval_mod.QuestionOutcome(
            index=2,
            question="What is the Wi-Fi password?",
            q_type="unanswerable",
            expected_answer="I don't know",
            source_page=None,
            answer="I don't know. I could not find this in the document.",
            found=False,
            citations=[],
            retrieved_pages=[1],
            right_page_in_top5=False,
            right_page_cited=False,
            correct=True,
            latency_s=0.3,
            prompt_tokens=0,
            completion_tokens=0,
            top_score=0.05,
        ),
    ]
    summary = eval_mod.RunSummary(name="Improved", outcomes=outcomes)
    assert summary.right_page_top5_count == 1
    assert summary.right_page_cited_count == 1
    assert summary.correct_idk_count == 1
    assert summary.wrong_idk_count == 0
    assert summary.overall_score == 1.0

    md = eval_mod.render_report(None, summary, "nvidia/test-judge")
    assert "Right page in the top 5" in md
    assert "Tokens and cost per question" in md
    assert "ai.google.dev/gemini-api/docs/pricing" in md


def test_heuristic_grade():
    assert eval_mod.heuristic_grade("I don't know", "I don't know. Not in document.", "unanswerable") is True
    assert eval_mod.heuristic_grade("4 credits", "The course carries 4 credits [p.12].", "table") is True
    assert eval_mod.heuristic_grade("4 credits", "I don't know.", "table") is False
