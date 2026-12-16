"""Whether the person's words name a form's English option in Arabic (`same_choice`, used by graph.py)."""
from __future__ import annotations

import re

from webagent.task_view import _plain

# A form's English options as Saudi callers say them (local 9 Dec: "عازب" for "Single" was refused three times and
# the job failed)
CHOICE_WORDS = {
    "single": ("عازب", "أعزب", "اعزب", "عزباء", "سنقل", "مو متزوج", "ما تزوجت"),
    "married": ("متزوج", "متزوجة", "متزوجه", "مزوج"),
    "divorced": ("مطلق", "مطلقة", "مطلقه", "منفصل"),
    "widowed": ("أرمل", "ارمل", "أرملة", "ارملة", "ارمله"),
    "male": ("ذكر", "رجل", "ولد"),
    "female": ("أنثى", "انثى", "امرأة", "امراة", "بنت"),
    "yes": ("نعم", "ايه", "إيه", "ايوه", "أيوه", "أكيد", "اكيد"),
    "no": ("لا", "لأ", "ابد"),
    "prefer not to say": ("أفضل عدم", "افضل عدم", "ما ابي اقول", "ما أبي أقول", "بدون ذكر", "ما ودي"),
}


def same_choice(option: str, words: str) -> bool:
    """The caller's words name this option in Arabic ("عازب" is "Single")."""
    said = _plain(words)
    return any(re.search(r"(?<!\w)" + re.escape(_plain(w)) + r"(?!\w)", said)
               for w in CHOICE_WORDS.get((option or "").strip().lower(), ()))
