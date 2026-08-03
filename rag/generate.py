"""Grounded answer generation over retrieved CSB report chunks.

The prompt is deliberately restrictive. In a process safety context a fluent
answer that is not in the source material is worse than no answer at all, so
the model is told to refuse rather than fill gaps, and every claim has to
carry the bracket number of the chunk it came from.
"""

import os
import re
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from rag.retrieve import format_context, search

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# Try the best model first and fall back when it is rate-limited or retired,
# so a demo does not die the moment a daily quota runs out.
#
# The second field is whether the model accepts thinking_budget=0. Gemini 3.6
# rejects the parameter outright, and 3.5-flash-lite accepts it only at
# default settings -- left thinking, one trivial call took 142 seconds, which
# is unusable in an interactive app. Measured, not assumed: see the probe
# results in the README.
MODEL_CHAIN = [
    ("gemini-3.5-flash", True),        # ~0.9s
    ("gemini-3.1-flash-lite", True),   # ~1.5s
    ("gemini-3.6-flash", False),       # ~2.5s, thinking cannot be disabled
]

SYSTEM_PROMPT = """You are a research assistant over U.S. Chemical Safety Board \
(CSB) incident investigation reports.

Rules:
1. Answer ONLY from the numbered sources provided. Use no outside knowledge.
2. Cite the source number in brackets after every claim, like [2].
3. If the sources do not contain the answer, say exactly what is missing. Do \
not guess, and do not fill gaps from general chemistry knowledge.
4. Quote the report's own wording for causes and findings rather than \
paraphrasing them into something stronger or weaker.
5. Be concise. Prefer a short direct answer over a summary of everything \
retrieved.

You are not a safety authority. Never present an answer as a safety \
determination, a recommendation for a real process, or a substitute for \
engineering judgment."""

USER_TEMPLATE = """Sources:

{context}

Question: {question}

Answer using only the sources above, citing each claim with its bracket number."""


def get_api_key() -> str:
    # The key lives in .env as GEMINI_API; accept the more common spellings
    # too so a fresh clone does not fail on a variable name.
    for name in ("GEMINI_API", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        key = os.getenv(name)
        if key:
            return key.strip()
    raise RuntimeError(
        "No Gemini key found. Set GEMINI_API in .env (or GEMINI_API_KEY)."
    )


_client: genai.Client | None = None


def get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=get_api_key())
    return _client


def _should_try_next_model(exc: Exception) -> bool:
    """Rate limits and retired models mean move on; anything else is a bug."""
    text = str(exc).lower()
    return (
        "429" in text or "resource_exhausted" in text or "quota" in text
        or "404" in text or "not_found" in text or "no longer available" in text
    )


def generate(question: str, hits: list[dict], temperature: float = 0.1) -> dict:
    """Answer a question from retrieved chunks. Returns answer plus model used."""
    if not hits:
        return {
            "answer": "No relevant passages were found in the indexed reports.",
            "model": None,
        }

    prompt = USER_TEMPLATE.format(
        context=format_context(hits), question=question
    )

    last_error: Exception | None = None
    for model, can_disable_thinking in MODEL_CHAIN:
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=temperature,
            # The reasoning here is retrieval-bounded, so thinking tokens buy
            # little and cost a lot of latency in an interactive app.
            thinking_config=(
                types.ThinkingConfig(thinking_budget=0)
                if can_disable_thinking else None
            ),
        )
        try:
            response = get_client().models.generate_content(
                model=model, contents=prompt, config=config
            )
            return {"answer": (response.text or "").strip(), "model": model}
        except Exception as exc:  # noqa: BLE001 - surfaced to the caller below
            last_error = exc
            if not _should_try_next_model(exc):
                raise
    raise RuntimeError(f"All models exhausted or rate-limited: {last_error}")


def cited_indices(answer: str, n_sources: int) -> set[int]:
    """Bracket numbers the answer actually used, ignoring invented ones.

    Handles both "[1]" and the grouped "[1, 5]" form the model also produces;
    matching only the single form silently undercounts what was cited.
    """
    used: set[int] = set()
    for group in re.findall(r"\[([\d,\s]+)\]", answer):
        for number in re.findall(r"\d+", group):
            if 1 <= int(number) <= n_sources:
                used.add(int(number))
    return used


def answer_question(question: str, k: int = 6, **search_kwargs) -> dict:
    """Retrieve then generate. The single entry point for the UI and evals."""
    hits = search(question, k=k, **search_kwargs)
    result = generate(question, hits)
    used = cited_indices(result["answer"], len(hits))
    return {
        "question": question,
        "answer": result["answer"],
        "model": result["model"],
        "hits": hits,
        # Sources the model ignored are still shown, but flagged, so a reader
        # can tell what the answer rests on versus what merely matched.
        "cited": sorted(used),
    }
