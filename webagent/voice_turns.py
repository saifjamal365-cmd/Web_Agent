"""Siri's rules for a turn of the call, in plain code (reports/Siri voice agent architecture.md, steps 2-4).

Step 2, one clear command per turn. Siri rewrites a follow-up ("no, the other one", "I mean Sara") into one clean
request before anything acts (Apple's 5IDER and ReALM work), and "cancel" is a typed outcome, never words typed
into a field. `command(words, question)` gives exactly one of:

    cancel | wait | continue | yes | no | ask_back | pick (a choice by its place or its name) |
    correction (a new value for the open question) | change (a new value for a field already filled) | answer

Step 3, hearing. `pick_choice` matches what was heard against the form's real options, by place ("the second one",
"الثاني") or by spelling ("marid" -> "Married"); a close but not exact match is read back as "Did you mean X?".
`reply_language` chooses the reply's language in code: a turn of three words or fewer keeps the call's language,
and emails, links and numbers do not count.

Step 4, speaking. `say_value` writes a value the way it should be heard (a phone in digit groups, an email with
"at" and "dot", riyals in words). `for_people` takes tool names, tags and code out of any line a person sees or
hears.
"""
from __future__ import annotations

import difflib
import re

# ---------------------------------------------------------------- step 2: one command per turn

CANCEL = re.compile(r"^\W*(?:(?:cancel|stop|forget it|never ?mind|leave it|drop it)\b|"
                    r"(?:ألغ|الغ|إلغاء|الغاء|خلاص(?! (?:ارسل|أرسل|كمل))|لا بس|ما ابي|ما أبي|مابي|انس|خلها|وقف|اوقف|أوقف))",
                    re.I)
WAIT = re.compile(r"^\W*(wait|hold on|hang on|one (?:moment|sec(?:ond)?)|انتظر|استنى|استنا|لحظة|لحظه|ثواني|شوي)\b", re.I)
CONTINUE = re.compile(r"^\W*(continue|go on|carry on|keep going|resume|استمر|كمل|كملي|واصل)\b", re.I)
YES = re.compile(r"^\W*(yes|yeah|yep|sure|ok(?:ay)?|correct|right|exactly|go ahead|نعم|ايوه|أيوه|ايه|إيه|اي|أكيد|اكيد|"
                 r"صح|صحيح|مضبوط|بالضبط|تمام|زين|ماشي|اوكي|يب)\W*$", re.I)
NO = re.compile(r"^\W*(no|nope|wrong|not right|لا|لأ|غلط|خطأ|خطا|مو صحيح|مب صحيح)\W*$", re.I)
ASK_BACK = re.compile(r"[?؟]\s*$|^\W*(what|how|why|when|where|which|can you|could you|repeat|say (?:it )?again|sorry\??$|"
                      r"وش|ايش|إيش|شو|كيف|ليش|متى|وين|عيد|كرر|ما فهمت|ما سمعت)\b", re.I)
# "no, 078...", "I mean Sara", "actually it's 4", "لا، أربعة", "أقصد سارة", "قصدي", "بل", "not 40, 4"
CORRECTION = re.compile(r"^\W*(?:(?:no|nope|sorry|oops|لا|لأ|عفوا|آسف|اسف)\W+(?:(?:i mean|i meant|it'?s|it is|make it|"
                        r"أقصد|اقصد|قصدي|يعني|هو|خله|خليه)\W+)?|i mean\W+|i meant\W+|actually\W+(?:it'?s\W+)?|"
                        r"أقصد\W+|اقصد\W+|قصدي\W+|بل\W+|not\W+\S+(?:\W+\S+)?\W*[,،]\W*)(?P<value>.+)$", re.I | re.S)
# "change my email to x", "غير الايميل إلى x", "my name is actually x"
CHANGE = re.compile(r"^\W*(?:change|update|fix|correct|غير|غيّر|عدل|عدّل|بدل|بدّل)\W+(?:my\W+|the\W+)?(?P<field>.{2,40}?)\W+"
                    r"(?:to|into|إلى|الى|ل|يصير|ليصير|ليكون)\W+(?P<value>.+)$", re.I | re.S)
ORDINALS = {"first": 0, "1st": 0, "one": 0, "second": 1, "2nd": 1, "two": 1, "third": 2, "3rd": 2, "three": 2,
            "fourth": 3, "4th": 3, "four": 3, "fifth": 4, "5th": 4, "five": 4,
            "الأول": 0, "الاول": 0, "الأولى": 0, "الاولى": 0, "أول": 0, "اول": 0, "واحد": 0,
            "الثاني": 1, "الثانية": 1, "الثانيه": 1, "ثاني": 1, "اثنين": 1,
            "الثالث": 2, "الثالثة": 2, "الثالثه": 2, "ثالث": 2, "ثلاثة": 2,
            "الرابع": 3, "الرابعة": 3, "الرابعه": 3, "رابع": 3, "الخامس": 4, "الخامسة": 4, "خامس": 4}
_TYPE_WORDS = (("email", re.compile(r"e-?mail|بريد|ايميل|اميل", re.I)),
               ("phone", re.compile(r"phone|mobile|number|جوال|هاتف|موبايل|رقم", re.I)),
               ("date", re.compile(r"date|birth|تاريخ|ميلاد", re.I)))
LAST = re.compile(r"\b(last|الأخير|الاخير|الأخيرة|الاخيرة|آخر|اخر)\b", re.I)


def _plain(text: str) -> str:
    from webagent.task_view import _plain as plain
    return plain(text)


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


def pick_choice(words: str, choices: list[str]) -> tuple[str, bool]:
    """(the option meant, sure). By place: "the second one" / "الثاني" -> choices[1] (sure). By name: an option
    written in the words (sure), or one close in spelling (not sure: read it back as "Did you mean X?").
    ("", False) when none fits."""
    if not choices:
        return "", False
    t = _plain(words)
    for ch in choices:
        if _plain(ch) and re.search(r"(?<!\w)" + re.escape(_plain(ch)) + r"(?!\w)", t):
            return ch, True
    said_in_arabic = [ch for ch in choices if same_choice(ch, words)]
    if len(said_in_arabic) == 1:
        return said_in_arabic[0], True
    if LAST.search(t) and len(_plain(words).split()) <= 4:
        return choices[-1], True
    tokens = re.findall(r"\w+", t)
    if len(tokens) <= 4:
        for w in tokens:
            i = ORDINALS.get(w, ORDINALS.get(_plain(w)))
            if i is None:
                i = next((v for k, v in ORDINALS.items() if _plain(k) == w), None)
            if i is not None and i < len(choices) and (len(tokens) > 1 or w not in ("one", "two", "three", "four",
                                                                                     "five", "واحد", "اثنين")):
                return choices[i], True
    best, score = "", 0.0
    for ch in choices:
        for w in tokens or [t]:
            r = difflib.SequenceMatcher(None, w, _plain(ch)).ratio()
            if r > score:
                best, score = ch, r
    if score >= 0.75:
        return best, False
    return "", False


def command(words: str, question: dict | None = None, form: list[dict] | None = None) -> dict:
    """One typed command for the caller's turn (see the module's docstring): {"cmd", "value"?, "field"?, "sure"?}."""
    w = (words or "").strip()
    if not w:
        return {"cmd": "none"}
    if CANCEL.match(w):
        return {"cmd": "cancel"}
    if WAIT.match(w):
        return {"cmd": "wait"}
    if CONTINUE.match(w):
        return {"cmd": "continue"}
    choices = (question or {}).get("choices") or []
    if choices:   # "Yes" is an answer when the question's own choices are Yes / No
        ch, sure = pick_choice(w, choices)
        if ch and sure:
            return {"cmd": "pick", "value": ch, "sure": True}
    if YES.match(w):
        return {"cmd": "yes"}
    if NO.match(w):
        return {"cmd": "no"}
    m = CHANGE.match(w)
    if m and form:
        want = _plain(m.group("field"))
        kind = next((k for k, rx in _TYPE_WORDS if rx.search(want)), "")
        for s in form:
            f = _plain(s["field"])
            if want and (want in f or f in want or difflib.SequenceMatcher(None, want, f).ratio() >= 0.7
                         or (kind and s.get("type") == kind)):
                return {"cmd": "change", "field": s["field"], "value": m.group("value").strip(" .،")}
    if choices:
        ch, sure = pick_choice(w, choices)
        if ch:
            return {"cmd": "pick", "value": ch, "sure": sure}
    m = CORRECTION.match(w)
    if m and re.search(r"\w", m.group("value")):
        return {"cmd": "correction", "value": m.group("value").strip(" .،")}
    if ASK_BACK.search(w):
        return {"cmd": "ask_back"}
    return {"cmd": "answer", "value": w}


# ---------------------------------------------------------------- step 3: the reply's language, chosen in code

_NOT_LANGUAGE = re.compile(r"\S+@\S+|https?://\S+|www\.\S+|\d[\d\s\-+().]*")


def reply_language(words: str, current: str = "ar") -> str:
    """"ar" or "en" for the reply to this turn. Saudi Arabic unless the caller speaks English; a short turn
    (three words or fewer: "ok", "yes", a name) keeps the call's language; emails, links and numbers do not count."""
    t = _NOT_LANGUAGE.sub(" ", words or "")
    if len(t.split()) <= 3:
        return current or "ar"
    ar = len(re.findall(r"[؀-ۿ]", t))
    en = len(re.findall(r"[A-Za-z]", t))
    if ar == en == 0:
        return current or "ar"
    return "ar" if ar >= en else "en"


# ---------------------------------------------------------------- step 4: speaking

_EN_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
              "November", "December")
_AR_MONTHS = ("يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر",
              "ديسمبر")
_AR_DIGITS ="صفر واحد اثنين ثلاثة أربعة خمسة ستة سبعة ثمانية تسعة".split()


def _digit_groups(digits: str) -> list[str]:
    if len(digits) == 10:                       # Saudi mobile 05X XXX XXXX
        return [digits[:3], digits[3:6], digits[6:]]
    if len(digits) == 12 and digits.startswith("966"):
        return [digits[:3], digits[3:5], digits[5:8], digits[8:]]
    return [digits[i:i + 3] for i in range(0, len(digits), 3)]


def say_value(value: str, kind: str = "", arabic: bool = False) -> str:
    """The value as it should be said aloud: a phone digit by digit in groups, an email with "at" and "dot",
    "SAR 150" as "150 riyals"."""
    v = (value or "").strip()
    d = re.fullmatch(r"(\d{1,2})\s*[/.\-]\s*(\d{1,2})\s*[/.\-]\s*(\d{4})|(\d{4})\s*[/.\-]\s*(\d{1,2})\s*[/.\-]\s*(\d{1,2})", v)
    if d and (kind in ("", "date")):
        # Local 9 Dec: "21/2/2004" was read back as numbers. Say it as a date (day first, as Saudi forms write it).
        day, month, year = (d.group(1), d.group(2), d.group(3)) if d.group(1) else (d.group(6), d.group(5), d.group(4))
        if 1 <= int(month) <= 12 and 1 <= int(day) <= 31:
            names = _AR_MONTHS if arabic else _EN_MONTHS
            return f"{int(day)} {names[int(month) - 1]} {year}"
    if kind == "phone" or (re.fullmatch(r"\+?[\d\s\-]{7,16}", v) and kind in ("", "number") and len(re.sub(r"\D", "", v)) >= 7):
        digits = re.sub(r"\D", "", v)
        if arabic:
            return "، ".join(" ".join(_AR_DIGITS[int(d)] for d in g) for g in _digit_groups(digits))
        return ", ".join(" ".join(g) for g in _digit_groups(digits))
    if kind == "email" or re.fullmatch(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}", v):
        user, _, host = v.partition("@")
        dot = " دوت " if arabic else " dot "
        at = " آت " if arabic else " at "
        return re.sub(r"\s+", " ", user.replace(".", dot) + at + host.replace(".", dot)).strip()
    m =re.fullmatch(r"(?:SAR|SR|ر\.?س\.?)\s*([\d,.]+)|([\d,.]+)\s*(?:SAR|SR|ر\.?س\.?|riyals?|ريال)", v, re.I)
    if m:
        n = m.group(1) or m.group(2)
        return f"{n} ريال" if arabic else f"{n} riyals"
    return v


# Names of the talker's tools and other machine words: never said or shown to a person
TOOL_WORDS = re.compile(r"\b(task_status|start_task|tell_agent|approve_step|decline_step|pause_task|resume_task|"
                        r"stop_task|check_step|switch_language|ask_user|fill_form|read_page|go_to|find_in_page|function_call|tool_call)\b"
                        r"(\s*\([^)]{0,200}\))?", re.I)
_TAGS = re.compile(r"<\s*(action|tool|data|call)\b[^>]*>.*?(<\\?/\s*\1\s*>|$)|<[^<>]{0,200}>|\{[^{}]{0,800}\}|"
                   r"```.*?(```|$)", re.S | re.I)


def for_people(text: str) -> str:
    """The text without tool names, tags, JSON or code: what a person may hear or see."""
    t = _TAGS.sub(" ", text or "")
    t = TOOL_WORDS.sub(" ", t)
    t = re.sub(r"[ \t]+([,.،؛;:!?؟])", r"\1", t)
    return re.sub(r"\s{2,}", " ", t).strip()
