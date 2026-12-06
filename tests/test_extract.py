import asyncio

import pytest

from llm.extract import (
    ExtractedData,
    ExtractionError,
    Extractor,
    parse_json_object,
)
from llm.router import Completion


class ScriptedRouter:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    async def complete(self, messages, temperature=0.0):
        self.calls += 1
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return Completion(
            text=response,
            provider="fake",
            model="fake-1",
            latency_ms=5,
        )


def test_parse_json_from_code_fence():
    raw = '```json\n{"name": "Rahul", "amount": 500}\n```'
    assert parse_json_object(raw) == {"name": "Rahul", "amount": 500}


def test_values_are_normalized():
    data = ExtractedData.model_validate(
        {
            "name": "  Rahul ",
            "amount": "₹1,299.50",
            "date": "3 Dec 2026",
            "currency": "rupees",
        }
    )
    assert data.name == "Rahul"
    assert data.amount == 1299.50
    assert data.date == "2026-12-03"
    assert data.currency == "INR"


def test_repair_retry_on_invalid_json():
    async def scenario():
        router = ScriptedRouter(
            [
                "not json at all",
                (
                    '{"name": "Rahul", "amount": 500, '
                    '"date": "2026-12-03", "currency": "INR"}'
                ),
            ]
        )
        result = await Extractor(router).execute(
            "Rahul paid 500 rupees on 3 Dec"
        )
        return result, router

    result, router = asyncio.run(scenario())
    assert router.calls == 2
    assert result.attempts == 2
    assert result.data.name == "Rahul"
    assert result.data.amount == 500.0


def test_double_failure_raises():
    async def scenario():
        router = ScriptedRouter(["nope", "still nope"])
        return await Extractor(router).execute("x")

    with pytest.raises(ExtractionError):
        asyncio.run(scenario())
