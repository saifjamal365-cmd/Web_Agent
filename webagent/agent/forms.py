"""Forms as questions, for an agentic form filler (user 9 Dec: "this deterministic approach is not approved").

After four failed tries on one Google Form, the old way was clear: the agent saw the form as a list of boxes with
short names (e5, e36), had to pick the right box itself, and code rules refused its steps when they looked wrong
(the rules then blocked each other). Now:

- questions(snap): the form in page order, one entry per QUESTION: its words, kind (text, one choice, several
  choices, date, ...), options, the "Other" box as part of its question, whether it is required, and its answer now.
- render(qs): that list as text, shown to the model above the page.
- answer(browser, question, value): the model says which question and what answer, in words ("Master's Degree",
  "Other: food", "Loneliness; Language barrier"). The MODEL decides what the person meant; this code only finds the
  question and clicks or types. A value that is not an option comes back as a clear message with the options.
"""
from __future__ import annotations

import re

OTHER_NAME = re.compile(r"^\s*(other|other response|your answer|رد آخر|أخرى|اخرى|غير ذلك)\s*[:：]?\s*$", re.I)
GENERIC_NAME = re.compile(r"^\s*(your answer|long answer text|short answer text|إجابتك|اجابتك|إجابتك الطويلة|"
                          r"نص الإجابة القصيرة|نص الإجابة الطويلة)\s*$", re.I)
TEXT_ROLES = ("input:text", "input:email", "input:tel", "input:number", "input:date", "input:url", "input:time",
              "input:datetime-local", "input:month", "input:", "textarea", "textbox")
CHOICE = ("radio", "input:radio", "checkbox", "input:checkbox")
KIND_OF_INPUT = {"email": "email", "tel": "phone", "number": "number", "date": "date", "time": "time", "url": "link"}


def label_of(e: dict) -> str:
    """A field's question: its group, else its name, else (for a box named only "Your answer") its card's title."""
    label = str(e.get("group") or e.get("name") or "").strip()
    if GENERIC_NAME.match(label) and str(e.get("in_item") or "").strip():
        return str(e["in_item"]).strip()
    return label


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[\s*:：؟?.]+$", "", str(text or ""))).strip().lower()


def questions(snap) -> list[dict]:
    """The form's questions in page order: {n, q, kind, options, required, answer, refs, other_ref}."""
    refs = getattr(snap, "refs", None) or {}
    items = sorted(refs.items(), key=lambda kv: (kv[1].get("y", 0) or 0, int(kv[0][1:]) if kv[0][1:].isdigit() else 0))
    out: dict[str, dict] = {}
    for ref, e in items:
        role = str(e.get("role") or "")
        if e.get("disabled") or role == "input:password" or role in ("input:file", "input:hidden", "input:submit",
                                                                     "input:button", "input:search"):
            continue
        if role in CHOICE and e.get("group"):
            label = str(e["group"]).strip()
            q = out.setdefault(label, {"q": label, "kind": "one" if "radio" in role else "several", "options": [],
                                       "refs": {}, "answer": [], "other_ref": "", "y": e.get("y", 0)})
            name = str(e.get("name") or "").strip()
            if not name or OTHER_NAME.match(name):   # Google Forms' "Other" choice has no name of its own
                q["other_choice"] = ref
                if e.get("checked"):
                    q["answer"].append("Other")
            elif name:
                q["options"].append(name)
                q["refs"][name] = ref
                if e.get("checked"):
                    q["answer"].append(name)
            continue
        if role.startswith(TEXT_ROLES) or role == "select":
            group = str(e.get("in_group") or "").strip()
            if group and group in out and (OTHER_NAME.match(str(e.get("name") or "")) or not e.get("name")):
                out[group]["other_ref"] = ref          # the "Other" box of a choice question
                if str(e.get("value") or "").strip():
                    out[group]["other"] = str(e["value"]).strip()
                continue
            label = str(e.get("name") or "").strip()
            if GENERIC_NAME.match(label) and str(e.get("in_item") or "").strip():
                label = str(e["in_item"]).strip()   # local 9 Dec: a long-text question showed as "إجابتك" (Your answer)
            if len(label) < 2 or OTHER_NAME.match(label):
                continue
            kind = "pick" if role == "select" else KIND_OF_INPUT.get(str(e.get("type") or role.split(":", 1)[-1]), "text")
            if role.startswith("textarea"):
                kind = "long text"
            q = out.setdefault(label, {"q": label, "kind": kind, "options": list(e.get("options") or []), "refs": {},
                                       "answer": [], "other_ref": "", "y": e.get("y", 0), "box": ref})
            if str(e.get("value") or "").strip():
                q["answer"] = [str(e["value"]).strip()]
    qs = sorted(out.values(), key=lambda q: q["y"] or 0)
    for i, q in enumerate(qs, 1):
        q["n"] = i
        q["required"] = q["q"].rstrip().endswith("*")
        if q.get("other") and ("Other" in q["answer"] or q["kind"] not in ("one", "several")):
            q["answer"] = [a for a in q["answer"] if a != "Other"] + [f"Other: {q['other']}"]
    return qs


FORM_SITE = re.compile(r"(?:/forms?/|forms\.gle/|typeform\.com|jotform\.com|surveymonkey\.com|forms\.office\.com|"
                       r"microsoft\.com/forms)", re.I)
FORM_TASK = re.compile(r"\bforms?\b|\bfill\b|apply|application|register|sign ?up|booking|\bbook (a|an|the)\b|survey|"
                       r"contact (form|us)|subscribe|questionnaire|استبيان|استمارة|نموذج|سجل|سجّل|احجز|عبي|عبّي|املأ|"
                       r"تعبئة", re.I)


def is_form(qs: list[dict], url: str = "", task: str = "") -> bool:
    """A form to fill with the person: two questions or more, on a form site or in a task that fills something.
    Local 9 Dec: Amazon's price slider and Wikipedia's map buttons were taken as a form, and the form view and rules
    changed how normal pages were handled."""
    return len(qs) >= 2 and bool(FORM_SITE.search(url or "") or FORM_SITE.search(task or "")
                                 or FORM_TASK.search(task or ""))


def render(qs: list[dict], said: list[tuple[str, str]] | None = None) -> str:
    """The form for the model: numbered questions, kind, options and the answer now. `said` is the chat so far
    ((question asked, the person's answer), oldest first): an empty question the person already answered shows that
    answer (local 9 Dec: the agent asked 5 questions before ticking any, then asked them again, as the list still
    showed them empty)."""
    heard: dict[str, str] = {}
    for asked, reply in said or []:
        q = find(qs, re.split(r"\s*\(", asked)[0]) or find(qs, asked)
        if q is not None:
            heard[q["q"]] = reply
    lines = ["THE FORM (its questions in order; answer one with the answer tool: question = its words, "
             "value = the answer in words):"]
    for q in qs[:60]:
        kind = {"one": "choose ONE", "several": "choose ANY (separate them with ;)"}.get(q["kind"], q["kind"])
        opts = list(q["options"])
        if q["other_ref"] or q.get("other_choice"):
            opts.append('Other: <their words>')
        now = "; ".join(q["answer"]) if q["answer"] else "(empty)"
        if not q["answer"] and q["q"] in heard:
            now = f'(empty, but the person already answered "{heard[q["q"]][:80]}": put it in now, do not ask again)'
        lines.append(f"{q['n']}. {q['q']} [{kind}{': ' + ' | '.join(opts) if opts else ''}] = {now}")
    return "\n".join(lines)


def find(qs: list[dict], question: str) -> dict | None:
    """The question meant: its number, its words, or most of its words."""
    s = str(question or "").strip()
    if re.fullmatch(r"#?\d{1,3}\.?", s):
        n = int(re.sub(r"\D", "", s))
        return next((q for q in qs if q["n"] == n), None)
    key = _norm(s)
    exact = [q for q in qs if _norm(q["q"]) == key] or [q for q in qs if key and (key in _norm(q["q"]) or _norm(q["q"]) in key)]
    if len(exact) == 1:
        return exact[0]
    words = set(re.findall(r"\w{3,}", key))
    best = max(qs, key=lambda q: len(words & set(re.findall(r"\w{3,}", _norm(q["q"])))), default=None)
    if best and words and len(words & set(re.findall(r"\w{3,}", _norm(best["q"])))) / len(words) >= 0.6:
        return best
    return None


def answer(browser, question: str, value: str) -> str:
    """Put an answer into a question of the form on the page; says what the question holds now."""
    qs = questions(browser.snapshot())
    q = find(qs, question)
    if q is None:
        return (f'No question like "{question[:120]}" on the form. The questions: '
                + " | ".join(f"{x['n']}. {x['q'][:70]}" for x in qs[:40]))
    value = str(value or "").strip()
    other = re.match(r"^\s*(?:other|أخرى|اخرى|غير ذلك)\s*[:：-]\s*(.+)$", value, re.I | re.S)
    if q["kind"] in ("one", "several"):
        by_name = {_norm(o): o for o in q["options"]}
        other_choice = q.get("other_choice") or ""
        parts = [value] if q["kind"] == "one" or other else [p for p in re.split(r"\s*[;|]\s*|\s*,\s*", value) if p]
        if q["kind"] == "several" and _norm(value) in ("none", "nothing", "لا شيء", "ولا شي"):
            parts = []
        want, missing = [], []
        if q["kind"] == "several" and parts and not other:
            # Whole options are found in the value, longest first, so an option with commas inside ("Networking
            # Hardware (e.g., routers, switches)") is never cut (local 9 Dec: refused twice; the agent then hunted
            # refs with find_in_page for 17 steps). Only the words left over are "not an option".
            sep = lambda s: re.sub(r"\s*[;|,،]\s*", ",", _norm(s))
            rest = "," + sep(value) + ","
            for o in sorted(q["options"], key=len, reverse=True):
                key = "," + sep(o) + ","
                if key in rest:
                    want.append(o)
                    rest = rest.replace(key, ",", 1)
            want = [o for o in q["options"] if o in want]
            missing = [p for p in rest.split(",") if p.strip()]
            parts = []
        for p in parts:
            o = by_name.get(_norm(p))
            (want.append(o) if o else missing.append(p))
        if other and (other_choice or q["other_ref"]):
            want, missing = [], []
        if missing:
            return (f'"{"; ".join(missing)}" is not an option of question {q["n"]} ("{q["q"][:80]}"). Its options: '
                    + " | ".join(q["options"]) + (' | Other: <their words>' if other_choice or q["other_ref"] else "")
                    + ". Give the option the person meant, written exactly as here; if you are not sure what they "
                      "meant, ask them.")
        if q["kind"] == "one" and len(want) != 1 and not other:
            return f'Question {q["n"]} takes ONE option. Give one.'
        done = []
        for o in q["options"]:                      # untick what is no longer wanted (several choices)
            if q["kind"] == "several" and o in q["answer"] and o not in want:
                browser.click(q["refs"][o]); done.append(f"unticked {o}")
        for o in want:
            if o not in q["answer"]:
                browser.click(q["refs"][o]); done.append(f"ticked {o}")
        if other and other_choice and "Other" not in q["answer"] and not any(a.startswith("Other") for a in q["answer"]):
            browser.click(other_choice); done.append("ticked Other")
        if other and q["other_ref"]:
            browser.fill_form([{"ref": q["other_ref"], "value": other.group(1).strip()}])
            done.append(f'wrote "{other.group(1).strip()}" in Other')
    else:
        if q.get("options") and q["kind"] == "pick" and _norm(value) not in {_norm(o) for o in q["options"]}:
            return (f'"{value}" is not an option of question {q["n"]}. Its options: ' + " | ".join(q["options"]))
        browser.fill_form([{"ref": q["box"], "value": value}])
        done = [f'wrote "{value}"']
    now = next((x for x in questions(browser.snapshot()) if x["q"] == q["q"]), q)
    held = "; ".join(now["answer"]) if now["answer"] else "(empty)"
    return f'Question {q["n"]} ("{q["q"][:80]}"): {", ".join(done) or "already so"}. It now holds: {held}.'
