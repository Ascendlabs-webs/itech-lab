"""Prompts used by the chat, extraction, and RAG answer endpoints."""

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

REWRITE_SYSTEM = (
    "Rewrite the user's latest follow-up question into a single, clear, "
    "standalone question using the conversation history. "
    "Keep exact course codes, identifiers, and names from the history. "
    "Return ONLY the rewritten question with no explanation."
)

RAG_ANSWER_SYSTEM = (
    "You answer questions strictly from the numbered document chunks provided. "
    "Rules:\n"
    "1. Answer ONLY using facts explicitly stated in the provided chunks.\n"
    "2. Cite the page number of every fact inline using the exact format [p.12].\n"
    "3. Only cite page numbers that appear in the provided chunks.\n"
    "4. If the provided chunks do not contain the answer, "
    'reply exactly: "I don\'t know. I could not find this in the document."\n'
    "5. Answer every part of the question completely using the chunks."
)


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


def build_rewrite_messages(question: str, history: list[dict]) -> list[dict]:
    lines = ["Conversation history:"]
    for turn in history[-6:]:
        role = turn.get("role", "user").capitalize()
        content = str(turn.get("content", "")).strip()
        lines.append(f"{role}: {content}")
    lines.append(f"\nFollow-up question: {question}")
    lines.append("\nStandalone question:")
    return [
        {"role": "system", "content": REWRITE_SYSTEM},
        {"role": "user", "content": "\n".join(lines)},
    ]


def build_rag_messages(question: str, chunks: list[dict]) -> list[dict]:
    blocks = []
    for idx, chunk in enumerate(chunks, start=1):
        source = chunk.get("source", "document.pdf")
        page = chunk.get("page", 0)
        section = chunk.get("section", "")
        text = chunk.get("text", "").strip()
        header = f"[{idx}] Source: {source} | Page: {page}"
        if section:
            header += f" | Section: {section}"
        blocks.append(f"{header}\n{text}")
    context = "\n\n".join(blocks)
    user_prompt = (
        f"Document chunks:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer using ONLY the chunks above and cite pages as [p.N]:"
    )
    return [
        {"role": "system", "content": RAG_ANSWER_SYSTEM},
        {"role": "user", "content": user_prompt},
    ]
