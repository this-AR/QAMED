"""
QAMed — Output Guardrails (v3.0)

Detects hallucinations before an answer is marked as grounded or cached.

An LLM compares the answer with the same sources the answer was written from.
The earlier cosine-similarity tier was removed: medical sentences score 0.85+
against any medical text, so true and false claims were indistinguishable.

Public API:
    check_hallucination(answer, context, groq_client, model) -> GuardrailResult
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


# ── Result ────────────────────────────────────────────────────────────────────

@dataclass
class GuardrailResult:
    label: str              # "GROUNDED", "HALLUCINATED" or "UNVERIFIED" (check failed)
    explanation: str        # Brief explanation
    raw_output: str = ""    # Full raw output for debugging

    @property
    def is_grounded(self) -> bool:
        return self.label == "GROUNDED"


# ── Prompt ────────────────────────────────────────────────────────────────────

_GUARDRAIL_SYSTEM = (
    "You are a strict medical fact-checker. "
    "Your job is to determine whether an AI-generated answer contains any claims "
    "that are contradicted by, or missing from, the provided source excerpts. "
    "Check names, numbers, sides, directions and relations carefully. "
    "Paraphrasing and summarising are fine, and so is saying that something was not found in the sources. "
    "You must reply with exactly one word on the first line: GROUNDED or HALLUCINATED. "
    "Then on the second line, give a one-sentence explanation."
)

_GUARDRAIL_USER_TEMPLATE = """\
SOURCE EXCERPTS:
{context}

AI ANSWER:
{answer}

Does the AI answer contain any claims not supported by the source excerpts?
Reply GROUNDED if everything is supported. Reply HALLUCINATED if any claim lacks support.
"""


# ── Public API ────────────────────────────────────────────────────────────────

def check_hallucination(answer: str, context: str, groq_client, model: str) -> GuardrailResult:
    """Check whether the answer is supported by the sources it was written from.

    Fails closed: if the check can't run or gives no verdict, the label is
    UNVERIFIED, so an unchecked answer is never badged grounded or cached.
    """
    if not answer.strip():
        return GuardrailResult("UNVERIFIED", "The model returned an empty answer.")

    user_msg = _GUARDRAIL_USER_TEMPLATE.format(context=context, answer=answer.strip())

    try:
        response = groq_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _GUARDRAIL_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            temperature=0,
            max_tokens=1024,  # headroom: reasoning models spend tokens before answering
        )
        raw = (response.choices[0].message.content or "").strip()
    except Exception as exc:
        logger.warning("Guardrail check failed — answer unverified: %s", exc)
        return GuardrailResult("UNVERIFIED", f"The check could not run ({type(exc).__name__}).", str(exc))

    first_line, _, rest = raw.partition("\n")
    label = next((v for v in ("HALLUCINATED", "GROUNDED") if v in first_line.upper()), "UNVERIFIED")
    return GuardrailResult(label, rest.strip() or raw or "The check returned no verdict.", raw)
