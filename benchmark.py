"""Measure per-provider latency and print a markdown table for the README."""

import argparse
import asyncio
import statistics
import time

from llm.config import load_settings
from llm.providers import build_providers

DEFAULT_PROMPT = "In one short sentence, explain what an API is."


async def measure_provider(provider, prompt, runs, timeout):
    messages = [{"role": "user", "content": prompt}]
    totals = []
    first_tokens = []
    errors = []

    for _ in range(runs):
        started = time.perf_counter()
        try:
            text = await asyncio.wait_for(
                provider.complete(messages, 0.0), timeout=timeout
            )
            if not text:
                raise RuntimeError("empty response")
            totals.append(time.perf_counter() - started)
        except Exception as exc:
            errors.append(f"complete: {exc}")
            break
        await asyncio.sleep(0.5)

    for _ in range(runs):
        started = time.perf_counter()
        iterator = None
        try:
            iterator = provider.stream_chat(messages, 0.0).__aiter__()
            text = await asyncio.wait_for(
                iterator.__anext__(), timeout=timeout
            )
            if not text:
                raise RuntimeError("empty first token")
            first_tokens.append(time.perf_counter() - started)
        except Exception as exc:
            errors.append(f"stream: {exc}")
            break
        finally:
            if iterator is not None:
                try:
                    await iterator.aclose()
                except Exception:
                    pass
        await asyncio.sleep(0.5)

    return totals, first_tokens, errors


def average(values):
    return statistics.mean(values) if values else None


def seconds(value):
    return "n/a" if value is None else f"{value:.2f}"


def render_table(rows):
    lines = [
        "| Provider | Model | Avg total (s) | Avg first token (s) | Runs |",
        "|----------|-------|---------------|---------------------|------|",
    ]
    for name, model, totals, first_tokens, errors in rows:
        runs = f"{len(totals)}/{len(first_tokens)}"
        if errors:
            runs += f" (error: {errors[0][:60]})"
        lines.append(
            f"| {name} | `{model}` | {seconds(average(totals))} "
            f"| {seconds(average(first_tokens))} | {runs} |"
        )
    return "\n".join(lines)


async def main():
    parser = argparse.ArgumentParser(
        description="Measure LLM provider latency for the README table."
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    args = parser.parse_args()

    settings = load_settings()
    providers = build_providers(settings)
    if not providers:
        print(
            "No provider keys configured. Copy .env.example to .env "
            "and add your keys first."
        )
        return

    print(f"Prompt: {args.prompt}")
    print(f"Runs per measurement: {args.runs}")
    print("")

    rows = []
    for provider in providers:
        totals, first_tokens, errors = await measure_provider(
            provider, args.prompt, args.runs, settings.provider_timeout
        )
        rows.append(
            (
                provider.name,
                provider.model,
                totals,
                first_tokens,
                errors,
            )
        )
        state = "ok" if not errors else f"error: {errors[0][:80]}"
        print(f"{provider.name}: {state}")
        await asyncio.sleep(1)

    print("")
    print(render_table(rows))

    for provider in providers:
        await provider.aclose()


if __name__ == "__main__":
    asyncio.run(main())
