"""Prompts used by the chat and extraction endpoints."""

from datetime import date

CHAT_SYSTEM = (
    "You are a helpful assistant behind a small LLM API. "
    "Answer clearly and concisely in plain text. "
    "The client renders your answer as-is, so avoid markdown tables."
)

EXTRACT_SYSTEM = """You extract structured data from messy text.
Return ONLY a JSON object with exactly these keys:
- name: the person's name, or null
- amount: the numeric amount, or null
- date: the date in YYYY-MM-DD format, or null
- currency: ISO 4217 code such as INR, USD, EUR, or null
Do not add explanations, markdown, or code fences."""


def build_extract_messages(
    text: str,
    previous: str | None = None,
    error: str | None = None,
) -> list[dict]:
    system = (
        f"{EXTRACT_SYSTEM}\nToday's date is {date.today().isoformat()}. "
        "If the text gives a day and month without a year, use the most "
        "recent past occurrence."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": text},
    ]
    if previous is not None:
        clipped_error = (error or "invalid JSON")[:300]
        messages.append({"role": "assistant", "content": previous})
        messages.append(
            {
                "role": "user",
                "content": (
                    "That response was not valid for the required schema "
                    f"({clipped_error}). Return ONLY the corrected JSON object."
                ),
            }
        )
    return messages
