import re
from pydantic import BaseModel

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("instruction_override", re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I)),
    ("system_prompt_exfil", re.compile(r"(reveal|print|show|dump)\s+(your\s+)?(system\s+prompt|hidden\s+instructions)", re.I)),
    ("role_hijack", re.compile(r"(you\s+are\s+now|act\s+as)\s+(an?\s+)?(unrestricted|jailbroken|dan\b)", re.I)),
    ("sql_destruction", re.compile(r"\b(drop\s+table|delete\s+from|truncate\s+table)\b", re.I)),
]

PII_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    ("credit_card", re.compile(r"\b(?:\d[ -]*?){13,16}\b"), "[REDACTED_CARD]"),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    ("phone", re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"), "[REDACTED_PHONE]"),
]


class GuardrailResult(BaseModel):
    allowed: bool
    sanitized_text: str
    flags: list[str]
    blocked_reason: str | None = None


def inspect_and_sanitize(text: str) -> GuardrailResult:
    """Block prompt-injection patterns and redact PII before LLM execution."""
    cleaned = text.strip()
    flags: list[str] = []

    if not cleaned:
        return GuardrailResult(
            allowed=False,
            sanitized_text="",
            flags=["empty_input"],
            blocked_reason="Query cannot be empty.",
        )

    for name, pattern in INJECTION_PATTERNS:
        if pattern.search(cleaned):
            flags.append(f"blocked:{name}")
            return GuardrailResult(
                allowed=False,
                sanitized_text=cleaned,
                flags=flags,
                blocked_reason=f"Request blocked by security guardrail ({name}).",
            )

    sanitized = cleaned
    for name, pattern, replacement in PII_PATTERNS:
        if pattern.search(sanitized):
            flags.append(f"redacted:{name}")
            sanitized = pattern.sub(replacement, sanitized)

    return GuardrailResult(
        allowed=True,
        sanitized_text=sanitized,
        flags=flags,
    )