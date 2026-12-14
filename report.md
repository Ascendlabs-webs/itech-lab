# Lab 2 Evaluation Report

> Run `python ingest.py docs/` on your domain PDFs, populate `golden.json` with 30 questions from your documents, then run `python eval.py` to overwrite this file with real numbers.

## Baseline vs Improved

| Number in report.md | Baseline | Improved |
|---------------------|----------|----------|
| Right page in the top 5 (of 24 answerable) | _[Run `python eval.py`]_ | _[Run `python eval.py`]_ |
| Right page cited in the answer | _[Run `python eval.py`]_ | _[Run `python eval.py`]_ |
| Answer correct (judge or exact match) | _[Run `python eval.py`]_ | _[Run `python eval.py`]_ |
| Correct "I don't know" on unanswerable questions (of 6) | _[Run `python eval.py`]_ | _[Run `python eval.py`]_ |
| Wrong "I don't know" on answerable questions (of 24) | _[Run `python eval.py`]_ | _[Run `python eval.py`]_ |
| Median seconds and p95 seconds | _[Run `python eval.py`]_ | _[Run `python eval.py`]_ |
| Tokens and cost per question | _[Run `python eval.py`]_ | _[Run `python eval.py`]_ |

## Cost Methodology

Free tiers cost $0.00, so cost per question is estimated from measured token counts using paid-tier pricing of **$0.10 / 1M input tokens** and **$0.40 / 1M output tokens** (source: https://ai.google.dev/gemini-api/docs/pricing).

## Failure Analysis (Manual Review)

1. **Failure 1:** _[Paste question, expected answer, actual answer, and the fix you tried]_
2. **Failure 2:** _[Paste question, expected answer, actual answer, and the fix you tried]_
3. **Failure 3:** _[Paste question, expected answer, actual answer, and the fix you tried]_
