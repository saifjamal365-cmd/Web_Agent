"""The agent's open question, read for the call (`question_of`): the words to say, and its choices. The words come
from the agent; the talker says them in the person's language, without changing them (webagent/talker/worker.py)."""
from __future__ import annotations

import re

from webagent.voice import spoken_question

_ITEM = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+(.+)$")
# Choices written in the question: "(Single / Married)", "Single, Married or Divorced?", "options: a, b, c"
_CHOICES_PAREN = re.compile(r"[(\[]([^()\[\]]{3,200})[)\]]")
_CHOICES_AFTER = re.compile(r"(?:options?|choices?|choose|pick|one of|الخيارات|اختر|اختار)\s*(?:are|is)?\s*[:：]?\s*(.{3,200}?)[.?؟]?\s*$",
                            re.I | re.M)
# "(dd/mm/yyyy)", "(text, required)": how to write it, not choices
_FORMAT = re.compile(r"^(dd|mm|yyyy|yy|hh|ss|text|date|time|number|required|يوم|شهر|سنة)$", re.I)
_SPLIT = re.compile(r"\s*(?:/|\||,|،|\bor\b|\bأو\b|\bاو\b)\s*", re.I)


def _choices(text: str) -> list[str]:
    for rx in (_CHOICES_PAREN, _CHOICES_AFTER):
        for m in rx.finditer(text or ""):
            parts = [p.strip(" .?؟\"'") for p in _SPLIT.split(m.group(1)) if p.strip(" .?؟\"'")]
            # Two to eight short words, none of them a hint like "e.g." or "optional"
            if 2 <= len(parts) <= 8 and all(len(p) <= 40 and not re.search(r"e\.g|optional|اختياري|example", p, re.I)
                                           for p in parts) and not all(_FORMAT.match(p) for p in parts):
                return parts
    return []


def question_of(pending: dict) -> dict:
    """`pending` (db.pending_interaction) as {"say", "choices"}. A form field's own choices win over words in the
    question; a question with a list of three or more fields (a whole form at once) has none."""
    text = pending.get("message") or ""
    action = pending.get("action") or {}
    slot = next((s for s in action.get("form") or [] if s.get("field") == action.get("field")), None) or {}
    choices = slot.get("choices") or []
    fields = [line for line in text.splitlines() if _ITEM.match(line)]
    if not choices and slot.get("type") in (None, "choice") and len(fields) < 3:
        choices = _choices(text)
    return {"say": _one_line(spoken_question(text), 400), "choices": choices}


def _one_line(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


_AR_PLAIN = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي",
                           **{chr(0x660 + i): str(i) for i in range(10)}, **{chr(0x6F0 + i): str(i) for i in range(10)}})
_TASHKEEL = re.compile(r"[ً-ْـ]")


def _plain(text: str) -> str:
    return _TASHKEEL.sub("", (text or "").translate(_AR_PLAIN)).lower()
