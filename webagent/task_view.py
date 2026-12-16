"""The task store: one truth about a job for the chat and the voice call.

The voice talker is a second model beside the web agent. When it rebuilt the job from its own memory it lost the
thread (8 Dec: it asked for a link already pasted in the chat, made up an answer to the agent's question, and said
"done" for a job that had failed). Here plain code reads the job from the database and gives one picture of it:

    view(task)        the job now: its state, finished vs succeeded, the agent's question (its type and choices),
                      the answers so far (spoken or typed), and a version that changes whenever anything changes
    news(view, seen)  what changed since the voice last looked, each item with a priority:
                      "now" (say it at once), "idle" (say it when nobody talks) or "silent" (screen only)
    check_answer(q, text)
                      a plain check of an answer against the question's type (an email needs an @, a date a number)

The talker only reads this. It never decides what is true about the job.
"""
from __future__ import annotations

import re
import threading

from webagent.store import db

# The job's state, in words the voice can use. "finished" and "succeeded" are kept apart: a job that ended is not
# always a job that worked (the HF forum write-up on voice + task agents; our 8 Dec "done" for a failed form).
STATES = {
    "queued": "waiting_to_start",
    "running": "working",
    "paused": "paused",
    "waiting_user": "waiting_for_answer",
    "waiting_approval": "waiting_for_approval",
    "done": "succeeded",
    "partial": "partly_succeeded",
    "failed": "failed",
    "cancelled": "cancelled",
}

_HEARD = re.compile(r"\s*\(The voice assistant understood:.*?\)\s*$", re.S)
_ITEM = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+(.+)$")

# Question types, from the words of the agent's question (the agent asks in free text).
_EMAIL = re.compile(r"e-?mail|بريد|ايميل|إيميل|الإلكتروني|الالكتروني", re.I)
_DATE = re.compile(r"\bdate\b|birth|born|\bdob\b|تاريخ|ميلاد|مواليد", re.I)
_PHONE = re.compile(r"phone|mobile|whats ?app|رقم (?:ال)?(?:جوال|هاتف|موبايل|تلفون)|جوالك|هاتفك|موبايلك", re.I)
_NUMBER = re.compile(r"\bhow (?:many|much|old)\b|\bage\b|\bnumber of\b|\byears? of\b|كم عمر|عمرك|عدد|كم سنة|سنوات", re.I)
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


def question_type(text: str) -> tuple[str, list[str]]:
    """("email" | "date" | "phone" | "number" | "choice" | "text" | "list", choices) for the agent's question.
    A question with a list of three or more fields (a whole form at once) is "list": no single check fits it."""
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    if sum(1 for ln in lines if _ITEM.match(ln)) >= 3:
        return "list", []
    choices = _choices(text)
    if choices:
        return "choice", choices
    if _EMAIL.search(text or ""):
        return "email", []
    if _PHONE.search(text or ""):
        return "phone", []
    if _DATE.search(text or ""):
        return "date", []
    if _NUMBER.search(text or ""):
        return "number", []
    return "text", []


_DIGIT_WORDS = re.compile(r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
                          r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|"
                          r"eighty|ninety|hundred|thousand)\b|صفر|واحد|اثن|ثنين|ثلاث|اربع|أربع|خمس|ست|سبع|ثمان|تسع|"
                          r"عشر|مية|مئة|الف|ألف|[٠-٩]", re.I)
_MONTHS = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b|يناير|فبراير|مارس|ابريل|أبريل|مايو|"
                     r"يونيو|يوليو|اغسطس|أغسطس|سبتمبر|اكتوبر|أكتوبر|نوفمبر|ديسمبر|محرم|صفر|ربيع|جماد|رجب|شعبان|"
                     r"رمضان|شوال|القعدة|الحجة", re.I)
_SKIP = re.compile(r"^\W*(skip|none|no|n/?a|prefer not|later|cancel|stop|تخطى|تخطي|لا|ما عندي|ما ابي|مابي|بعدين|خلها|"
                   r"الغ|ألغ)\b", re.I)


# A yes/no question, and a yes/no answer (user 16 Dec: "تحتاج أوقف البحث ... عن عدد سكان جدة؟" counted as a number
# question because of "عدد", so "نعم، صحيح" was refused).
_YESNO_Q = re.compile(r"^\W*(هل|تبي|تبغى|تبغا|تريد|تحتاج|تحب|ودك|تقصد|أوقف|اوقف|نوقف|أكمل|اكمل|نكمل|أضيف|اضيف|نضيف|"
                      r"(do|does|did|should|shall|would|will|can|could|is|are|may|want)\b)", re.I)
_YESNO_A = re.compile(r"^\W*(yes|yeah|yep|no|nope|sure|ok(ay)?|correct|right|نعم|ايه|إيه|ايوه|أيوه|اي|أكيد|اكيد|"
                      r"صح|صحيح|تمام|لا|لأ|طيب)\b", re.I)


def check_answer(question: dict | None, text: str) -> str:
    """"" when `text` can answer `question`, else a short reason in plain words. Only clear mistakes are caught (an
    email with no "@" or "at", a date or phone number with no number in it); the agent checks the rest itself, so a
    real answer is never blocked. Skipping or saying no is always an answer."""
    if not question or question.get("kind") != "question":
        return ""
    t = (text or "").strip()
    if not t or _SKIP.match(t):
        return ""
    if _YESNO_A.match(t) and not question.get("field") and _YESNO_Q.match(question.get("say") or ""):
        return ""
    kind = question.get("type")
    if kind == "email" and not (re.search(r"@|\bat\b|آت|ات |أت ", t, re.I) or re.search(r"\S+\.\S+", t)):
        return "an email needs the part with \"at\" (like name at gmail dot com)"
    if kind == "phone" and not (re.search(r"\d", t) or _DIGIT_WORDS.search(t)):
        return "a phone number needs its digits"
    if kind == "date" and not (re.search(r"\d", t) or _DIGIT_WORDS.search(t) or _MONTHS.search(t)):
        return "a date needs a day, a month or a year"
    if kind == "number" and not (re.search(r"\d", t) or _DIGIT_WORDS.search(t)):
        return "this question needs a number"
    return ""


# ---------------------------------------------------------------- the value heard, read back before it is used

# Answers that must be exact are read back and pass only after a yes (research: names, emails, numbers and dates are
# "high precision"; confirm before any write). Local 8 Dec: "أربعة" (4 years) was heard as "أربعون" (40) and typed.
READ_BACK = {"email", "phone", "number", "date"}

_AR_PLAIN = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي",
                           **{chr(0x660 + i): str(i) for i in range(10)}, **{chr(0x6F0 + i): str(i) for i in range(10)}})
_TASHKEEL = re.compile(r"[ً-ْـ]")
_UNITS = {"صفر": 0, "واحد": 1, "وحده": 1, "احد": 1, "اثنين": 2, "اثنان": 2, "ثنين": 2, "اثنتين": 2, "اثنتان": 2,
          "ثلاث": 3, "ثلاثه": 3, "اربع": 4, "اربعه": 4, "خمس": 5, "خمسه": 5, "ست": 6, "سته": 6, "سبع": 7, "سبعه": 7,
          "ثمان": 8, "ثماني": 8, "ثمانيه": 8, "تسع": 9, "تسعه": 9, "عشر": 10, "عشره": 10,
          "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
          "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
          "seventeen": 17, "eighteen": 18, "nineteen": 19,
          # Saudi forms of 11-19
          "حدعش": 11, "احدعش": 11, "اطنعش": 12, "ثنعش": 12, "ثلطعش": 13, "اربعطعش": 14, "خمسطعش": 15, "ستطعش": 16,
          "سبعطعش": 17, "ثمنطعش": 18, "تسعطعش": 19}
_TENS = {"عشرين": 20, "عشرون": 20, "ثلاثين": 30, "ثلاثون": 30, "اربعين": 40, "اربعون": 40, "خمسين": 50, "خمسون": 50,
         "ستين": 60, "ستون": 60, "سبعين": 70, "سبعون": 70, "ثمانين": 80, "ثمانون": 80, "تسعين": 90, "تسعون": 90,
         "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_HUNDREDS = {"ميه": 100, "مائه": 100, "مئه": 100, "hundred": 100, "ميتين": 200, "مئتين": 200, "مائتين": 200}
_THOUSANDS = {"الف": 1000, "thousand": 1000, "الفين": 2000}


def _plain(text: str) -> str:
    return _TASHKEEL.sub("", (text or "").translate(_AR_PLAIN)).lower()


def spoken_number(text: str) -> str:
    """The number in what was said, as digits: "أربعة" -> "4", "واحد وعشرين" -> "21", "forty two" -> "42", "4 سنوات"
    -> "4". "" when no number was said."""
    t = _plain(text)
    digits = re.findall(r"\d+(?:[.,]\d+)?", t)
    if digits:
        return digits[0].replace(",", ".")
    words = [w[1:] if w.startswith("و") and (w[1:] in _UNITS or w[1:] in _TENS or w[1:] in _HUNDREDS or w[1:] in _THOUSANDS)
             else w for w in re.findall(r"[a-z]+|[ء-ي]+", t)]
    total, current, found, i = 0, 0, False, 0
    while i < len(words):
        w = words[i]
        if w in _UNITS:
            n = _UNITS[w]
            if 0 < n < 10 and i + 1 < len(words) and words[i + 1] in ("عشر", "عشره"):   # "ثلاث عشر" = 13
                n, i = n + 10, i + 1
            current += n
            found = True
        elif w in _TENS:
            current += _TENS[w]
            found = True
        elif w in _HUNDREDS:
            current = (current or 1) * 100 if _HUNDREDS[w] == 100 else current + 200
            found = True
        elif w in _THOUSANDS:
            total += (current or 1) * _THOUSANDS[w] if _THOUSANDS[w] == 1000 else 2000
            current, found = 0, True
        i += 1
    return str(total + current) if found else ""


def heard_value(question: dict | None, words: str) -> str:
    """The value in what the caller said, as it will be typed: "saif at gmail dot com" -> "saif@gmail.com",
    "أربعة" -> "4". The words themselves when nothing better is found."""
    words = (words or "").strip().strip("‫‬").strip()
    kind = (question or {}).get("type")
    if kind == "email":
        found = re.search(r"[^@\s:]+@[^@\s]+\.[A-Za-z]{2,}", words)
        if found:
            return found.group(0).rstrip(".").lower()
        from webagent.agent.graph import spoken_email
        tail = re.split(r"[:：]|\bis\b|هو|هي", words)[-1]
        return spoken_email(tail) or spoken_email(words) or words.rstrip(".")
    if kind in ("number", "phone"):
        if kind == "phone":
            digits = re.sub(r"\D", "", _plain(words))
            return digits or spoken_number(words) or words.rstrip(".")
        return spoken_number(words) or words.rstrip(".")
    if kind == "date":
        found = re.search(r"\d{1,4}\s*[/.\-]\s*\d{1,2}\s*[/.\-]\s*\d{1,4}", _plain(words))
        return re.sub(r"\s+", "", found.group(0)) if found else words.rstrip(".")
    return words.rstrip(".")


YES = re.compile(r"^\W*(yes|yeah|yep|correct|right|exactly|sure|ok(ay)?|confirm(ed)?|"
                 r"نعم|ايوه|ايه|اي|اكيد|صح|صحيح|مضبوط|بالضبط|تمام|زين|ماشي|اوكي|يب|هيه)\b[\W\s]*"
                 r"((yes|that'?s (it|right|correct)|صح|صحيح|كذا|هو|هذا هو|بالضبط|تمام))?\W*$", re.I)
NO = re.compile(r"^\W*(no|nope|wrong|not (right|correct)|لا|لأ|غلط|خطا|مو صحيح|مب صحيح|مو كذا|لا مو|غير صحيح)\b", re.I)


def reply_to_read_back(words: str) -> str:
    """"yes", "no" or "" (other words: a correction, or something else) for an answer to "I heard X, right?"."""
    t = _plain(words).strip()
    if YES.match(t):
        return "yes"
    if NO.match(t):
        rest = NO.sub("", t, count=1).strip(" ,،.!؟?")
        return "no" if not re.search(r"\w", rest) else ""   # "لا، أربعة" is a correction: the new value counts
    return ""


# ---------------------------------------------------------------- questions said aloud

# The page's narrator says a new question aloud the moment the agent asks it (the talker cannot talk first: the
# voice package only answers the caller). Kept here, so the talker knows the caller already heard it and does not
# ask it a second time.
_said_aloud: dict[str, set[int]] = {}
_lock = threading.Lock()


def mark_said_aloud(task_id: str, interaction_id: int | None) -> None:
    if not interaction_id:
        return
    with _lock:
        _said_aloud.setdefault(task_id, set()).add(int(interaction_id))
        if len(_said_aloud) > 500:
            for k in list(_said_aloud)[:100]:
                _said_aloud.pop(k, None)


def said_aloud(task_id: str, interaction_id: int | None) -> bool:
    with _lock:
        return bool(interaction_id) and int(interaction_id) in _said_aloud.get(task_id, set())


# ---------------------------------------------------------------- the view

def _one_line(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def answers(steps: list[dict], spoken: set[str] | None = None) -> list[dict]:
    """The person's answers to the agent's questions in this job, oldest first: {n, question, answer, how}. `how`
    is "spoken" when the call passed it on (`spoken` holds those texts), else "typed"."""
    out = []
    for s in steps:
        res = str(s.get("result") or "")
        if s.get("tool") == "ask_user" and res.startswith("The person answered:"):
            raw = res.split(":", 1)[1].strip()
            said = _HEARD.sub("", raw).strip()
            how = "spoken" if (spoken and (raw in spoken or said in spoken)) or _HEARD.search(raw) else "typed"
            out.append({"n": int(s.get("n") or 0), "question": _one_line((s.get("args") or {}).get("question"), 200),
                        "answer": _one_line(said, 200), "how": how})
    return out


def typed_lines(steps: list[dict]) -> list[dict]:
    """What the person told the agent while it worked (not answers to a question): {n, text}."""
    return [{"n": int(s.get("n") or 0), "text": _one_line(s.get("result"), 240)}
            for s in steps if s.get("tool") == "person" and not str(s.get("result") or "").startswith("The person took over")]


def question_of(task_id: str, pending: dict | None) -> dict | None:
    """The agent's open question or approval, as a fixed object: its id, kind, the words to say, its type and
    choices. The words come from the agent; the talker says them in the call's language, without changing them."""
    if not pending:
        return None
    from webagent.voice import spoken_question
    text = pending.get("message") or ""
    q: dict = {"id": int(pending["id"]), "kind": pending["kind"]}
    if pending["kind"] == "question":
        kind, choices = question_type(text)
        action = pending.get("action") or {}
        slot = next((s for s in action.get("form") or [] if s.get("field") == action.get("field")), None)
        if slot:
            # The field's own type wins over words in the question (local 8 Dec: a birthday question was taken as
            # a phone number); a choice group gives its real options
            q["field"] = slot["field"]
            kind = slot.get("type") or kind
            choices = slot.get("choices") or (choices if kind == "choice" else [])
            if kind == "choice" and not choices:
                kind = "text"
        q.update(say=_one_line(spoken_question(text), 400), type=kind)
        if choices:
            q["choices"] = choices
    else:
        what = (pending.get("action") or {}).get("what") or text
        q.update(say=_one_line(what, 300))
    q["already_said_aloud"] = said_aloud(task_id, q["id"])
    return q


def form_of(pending: dict | None) -> list[dict] | None:
    """The form's fields with Siri's statuses, as the agent saw them when it asked: {field, status, value?}. Fields
    with "success" are filled: the voice never asks for them."""
    slots = ((pending or {}).get("action") or {}).get("form")
    if not slots:
        return None
    return [{k: (_one_line(v, 80) if k == "value" else v) for k, v in s.items()
             if k in ("field", "status", "value", "type")} for s in slots]


def version(task: dict, n_steps: int, pending: dict | None) -> str:
    """Changes whenever the job does: a new step, a new status, a new or answered question, a pause."""
    return f"{n_steps}.{task.get('status')}.{pending['id'] if pending else 0}.{int(bool(task.get('paused') or task.get('pause_requested')))}"


def view(task: dict, spoken: set[str] | None = None) -> dict:
    """The job now, for the voice and the chat (see the module's docstring)."""
    from webagent.charts import without_charts
    steps = db.get_steps(task["id"])
    final = task["status"] in db.FINAL
    pending = None if final else db.pending_interaction(task["id"])
    state = STATES.get(task["status"], task["status"])
    if (task.get("paused") or task.get("pause_requested")) and not final:
        state = "paused"
    out: dict = {
        "id": task["id"],
        "version": version(task, len(steps), pending),
        "request": _one_line(task.get("request"), 300),
        "state": state,
        "finished": final,
        "succeeded": task["status"] == "done",
        "partly_done": task["status"] == "partial",
        "steps": len(steps),
        "question": question_of(task["id"], pending),
        "answers": answers(steps, spoken),
        "form": form_of(pending),
        "told_while_working": typed_lines(steps),
    }
    if final:
        out["result"] = _one_line(without_charts(task.get("answer")) or task.get("error") or "", 900)
        if task["status"] in ("partial", "failed") and task.get("error") and task.get("answer"):
            out["missing"] = _one_line(task["error"], 300)
    return out


# ---------------------------------------------------------------- news since the voice last looked

def news(v: dict, seen: dict | None) -> list[dict]:
    """What changed since `seen` (the last view the voice was given), newest last, each {priority, what}:
    "now" for what the caller must hear at once (a new question, the end of the job, a typed answer that settles a
    question), "idle" for useful progress, "silent" for what only the screen needs."""
    if not seen or seen.get("id") != v["id"]:
        return []   # a new job for the voice: the whole view is new, nothing to list
    out: list[dict] = []
    if seen.get("version") == v["version"]:
        return out
    old_answers = {a["n"] for a in seen.get("answers", [])}
    for a in v["answers"]:
        if a["n"] not in old_answers:
            out.append({"priority": "now" if a["how"] == "typed" else "idle",
                        "what": (f"The caller typed in the chat: \"{a['answer']}\" (answer to: {a['question']}). Do not "
                                 "ask for it again." if a["how"] == "typed" else
                                 f"The caller's spoken answer went to the agent: \"{a['answer']}\" (answer to: "
                                 f"{a['question']}).")})
    old_lines = {x["n"] for x in seen.get("told_while_working", [])}
    for x in v["told_while_working"]:
        if x["n"] not in old_lines:
            out.append({"priority": "now", "what": f"The caller wrote to the agent in the chat: \"{x['text']}\"."})
    q, old_q = v.get("question"), seen.get("question")
    if q and (not old_q or old_q.get("id") != q["id"]):
        out.append({"priority": "now", "what": ("The agent asks: " if q["kind"] == "question" else
                                                "The agent waits for approval of: ") + q["say"]})
    if v["finished"] and not seen.get("finished"):
        out.append({"priority": "now", "what": f"The job {v['state']}: " + (v.get("result") or "")[:300]
                    + (f" Missing: {v['missing']}" if v.get("missing") else "")})
    elif v["state"] != seen.get("state") and v["state"] in ("paused", "working") and not q:
        out.append({"priority": "silent", "what": f"The job is {v['state'].replace('_', ' ')} now."})
    if v["steps"] > seen.get("steps", 0) and not out:
        out.append({"priority": "idle", "what": f"The agent took {v['steps'] - seen.get('steps', 0)} more step(s)."})
    return out
