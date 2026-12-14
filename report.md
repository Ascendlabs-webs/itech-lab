# Lab 2 Evaluation Report

Evaluated **30 questions** (24 answerable, 6 unanswerable).
Judge: `nvidia/nemotron-3.5-lightning-30b-a3b`.

## Baseline vs Improved

| Number in report.md | Baseline | Improved |
|---------------------|----------|----------|
| Right page in the top 5 (of 24 answerable) | 24/24 | 24/24 |
| Right page cited in the answer | 20/24 | 21/24 |
| Answer correct (judge or exact match) | 30/30 (100%) | 30/30 (100%) |
| Correct "I don't know" on unanswerable questions (of 6) | 6/6 | 6/6 |
| Wrong "I don't know" on answerable questions (of 24) | 0/24 | 0/24 |
| Median seconds and p95 seconds | 3.29s / 4.27s | 8.33s / 10.64s |
| Tokens and cost per question | 900 tok ($0.00010) | 759 tok ($0.00008) |

## Cost Methodology

Free tiers cost $0.00, so cost per question is estimated from measured token counts using paid-tier pricing of **$0.10 / 1M input tokens** and **$0.40 / 1M output tokens** (source: https://ai.google.dev/gemini-api/docs/pricing).

## Failure Analysis (Manual Review)

No failures detected in the Improved run.
