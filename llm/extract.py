"""Structured extraction with validation and a single repair retry."""

import json
import re
from dataclasses import dataclass
from datetime import date, datetime

from pydantic import BaseModel, field_validator

from .prompts import build_extract_messages
from .router import Completion, Router


class ExtractionError(Exception):
    pass


class ExtractedData(BaseModel):
    name: str | None = None
    amount: float | None = None
    date: str | None = None
    currency: str | None = None

    @field_validator("name", mode="before")
    @classmethod
    def _clean_name(cls, value):
        if value is None:
            return None
        text = str(value).strip()
        if text.lower() in {"", "null", "none", "unknown", "n/a"}:
            return None
        return text

    @field_validator("amount", mode="before")
    @classmethod
    def _clean_amount(cls, value):
        if value is None or value == "":
            return None
        if isinstance(value, bool):
            raise ValueError("amount must be a number")
        if isinstance(value, (int, float)):
            return float(value)
        text = re.sub(r"[^\d.,\-]", "", str(value))
        if not text:
            raise ValueError(f"cannot read an amount from {value!r}")
        if "," in text and "." in text:
            text = text.replace(",", "")
        elif "," in text:
            whole, _, fraction = text.partition(",")
            if len(fraction) in (1, 2):
                text = f"{whole}.{fraction}"
            else:
                text = text.replace(",", "")
        return float(text)

    @field_validator("date", mode="before")
    @classmethod
    def _clean_date(cls, value):
        if value is None or value == "":
            return None
        if isinstance(value, datetime):
            return value.date().isoformat()
        if isinstance(value, date):
            return value.isoformat()
        if isinstance(value, (int, float)):
            raise ValueError("date must be a date string")
        text = re.sub(
            r"(\d+)(st|nd|rd|th)\b",
            r"\1",
            str(value).strip(),
            flags=re.IGNORECASE,
        )
        formats = (
            "%Y-%m-%d",
            "%d-%m-%Y",
            "%d/%m/%Y",
            "%Y/%m/%d",
            "%d %b %Y",
            "%d %B %Y",
            "%b %d, %Y",
            "%B %d, %Y",
            "%b %d %Y",
            "%B %d %Y",
            "%d %b",
            "%d %B",
        )
        for fmt in formats:
            try:
                parsed = datetime.strptime(text, fmt)
            except ValueError:
                continue
            if "%Y" not in fmt:
                parsed = parsed.replace(year=datetime.now().year)
            return parsed.date().isoformat()
        raise ValueError(f"cannot read a date from {value!r}; use YYYY-MM-DD")

    @field_validator("currency", mode="before")
    @classmethod
    def _clean_currency(cls, value):
        if value is None or value == "":
            return None
        aliases = {
            "₹": "INR",
            "rs": "INR",
            "rs.": "INR",
            "rupee": "INR",
            "rupees": "INR",
            "inr": "INR",
            "$": "USD",
            "dollar": "USD",
            "dollars": "USD",
            "usd": "USD",
            "€": "EUR",
            "euro": "EUR",
            "euros": "EUR",
            "eur": "EUR",
            "£": "GBP",
            "pound": "GBP",
            "pounds": "GBP",
            "gbp": "GBP",
            "¥": "JPY",
            "yen": "JPY",
            "jpy": "JPY",
        }
        text = str(value).strip()
        alias = aliases.get(text.lower())
        if alias:
            return alias
        if len(text) == 3 and text.isalpha():
            return text.upper()
        return text.upper()


@dataclass
class ExtractionResult:
    data: ExtractedData
    provider: str
    model: str
    latency_ms: int
    attempts: int


def parse_json_object(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        first_newline = cleaned.find("\n")
        if first_newline == -1:
            raise ValueError("response contained no JSON object")
        cleaned = cleaned[first_newline + 1 :]
        if cleaned.rstrip().endswith("```"):
            cleaned = cleaned.rstrip()[:-3]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("response contained no JSON object")
    value = json.loads(cleaned[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("response was not a JSON object")
    return value


class Extractor:
    def __init__(self, router: Router, temperature: float = 0.0):
        self.router = router
        self.temperature = temperature

    async def execute(self, text: str) -> ExtractionResult:
        completion = await self.router.complete(
            build_extract_messages(text), self.temperature
        )
        try:
            data = self._validate(completion.text)
        except Exception as exc:
            repair = await self.router.complete(
                build_extract_messages(
                    text, previous=completion.text, error=str(exc)
                ),
                self.temperature,
            )
            try:
                data = self._validate(repair.text)
            except Exception as repair_exc:
                raise ExtractionError(
                    f"model did not return valid JSON: {repair_exc}"
                ) from repair_exc
            return ExtractionResult(
                data=data,
                provider=repair.provider,
                model=repair.model,
                latency_ms=completion.latency_ms + repair.latency_ms,
                attempts=2,
            )
        return ExtractionResult(
            data=data,
            provider=completion.provider,
            model=completion.model,
            latency_ms=completion.latency_ms,
            attempts=1,
        )

    @staticmethod
    def _validate(raw: str) -> ExtractedData:
        return ExtractedData.model_validate(parse_json_object(raw))
