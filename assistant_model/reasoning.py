"""Local reasoning / planning layer.

This is deliberately not a language model. It "thinks" in the limited,
auditable sense a local assistant can:

1. **Decompose** compound requests into atomic steps
   (``"который час и какая сегодня дата"`` -> two steps).
2. **Check each step** with the intent model / knowledge base before
   acting, so a free-form question is never chopped into fake commands.
3. **Verify** every step produced an answer; if any step fails, the
   whole plan is abandoned and the caller falls back (never a partial
   guess).
4. **Compose** step answers into one reply.

Everything runs locally, in pure standard library. Internet access is
handled by the caller's tools, not by this module.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

IsAtomic = Callable[[str], bool]

_CONNECTORS = (
    r",?\s*(?:а также|и)\s+",
    r",?\s*and\s+",
    r",?\s*(?:потом|затем|далее)\s+",
    r",?\s*then\s+",
    r",?\s*(?:сначала|first)\s+",
)

_SPLIT_RE = re.compile(
    r"(?:" + "|".join(f"(?:{_connector})" for _connector in _CONNECTORS) + r")",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PlanStep:
    text: str
    intent: str | None = None


@dataclass
class Thought:
    """Result of a planned, multi-step request."""

    answer: str
    steps: list[PlanStep] = field(default_factory=list)
    used: str = "local"  # local | knowledge | online | mixed | none


def split_steps(text: str, *, is_atomic: IsAtomic) -> list[str] | None:
    """Split a compound request into atomic steps, or ``None``.

    A split is only accepted when every resulting part is independently
    answerable (per ``is_atomic``); otherwise the text is treated as one
    free-form request and left to the caller.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    parts = [part.strip(" ?!.") for part in _SPLIT_RE.split(text.strip())]
    parts = [part for part in parts if part]
    if len(parts) < 2 or len(parts) > 5:
        return None
    if not all(is_atomic(part) for part in parts):
        return None
    return parts


def plan(text: str, *, is_atomic: IsAtomic, intent_of: Callable[[str], str | None] | None = None) -> list[PlanStep] | None:
    parts = split_steps(text, is_atomic=is_atomic)
    if parts is None:
        return None
    return [
        PlanStep(text=part, intent=intent_of(part) if intent_of else None)
        for part in parts
    ]


def compose(answers: list[str], lang: str = "ru") -> str:
    """Compose step answers into a single numbered reply."""
    numbered = "\n".join(f"{index}. {answer}" for index, answer in enumerate(answers, 1))
    if len(answers) == 1:
        return answers[0]
    return f"Вот что я нашёл:\n{numbered}" if lang == "ru" else f"Here is what I found:\n{numbered}"


def think(
    text: str,
    *,
    lang: str = "ru",
    is_atomic: IsAtomic,
    answer_step: Callable[[str], str | None],
    intent_of: Callable[[str], str | None] | None = None,
) -> Thought | None:
    """Plan and execute a compound request; return ``None`` if not plannable.

    Every step must be answered by ``answer_step``; a single failure
    discards the whole plan instead of producing a partial answer.
    """
    steps = plan(text, is_atomic=is_atomic, intent_of=intent_of)
    if not steps:
        return None
    answers: list[str] = []
    for step in steps:
        answer = answer_step(step.text)
        if not answer:
            return None
        answers.append(answer)
    return Thought(answer=compose(answers, lang), steps=steps, used="mixed")


def looks_like_factual_question(text: str) -> bool:
    """True for short wh-questions the knowledge base / web can answer."""
    if not isinstance(text, str) or not text.strip():
        return False
    if len(text.split()) > 10:
        return False
    lowered = text.strip().lower()
    triggers = (
        "что такое", "кто такой", "кто такая", "кто это", "когда", "где находится",
        "почему", "какая столица", "какой столица", "что это", "кто это",
        "what is", "who is", "when did", "where is", "why ", "capital of",
    )
    return any(trigger in lowered for trigger in triggers)


def iter_questions(texts: Iterable[str]) -> Iterable[str]:
    yield from (text for text in texts if looks_like_factual_question(text))
