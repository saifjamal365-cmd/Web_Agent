"""The agent as a LangGraph state graph.

recall -> plan -> decide -> gate -> execute -> decide ...      (one tool per step, chosen by the model)
                    |  finish -> check -> learn -> END          (answer checked against what was seen)
                    |  stuck  -> reflect -> decide              (new plan instead of fixed retry rules)
gate pauses the graph with interrupt() for approvals and questions; the runner resumes it with Command(resume=...).

Live objects (browser, model client, callbacks) are not part of the saved state: they live in CONTEXTS,
looked up by the task id (the LangGraph thread_id).
"""
from __future__ import annotations

import json
import logging
import threading
from concurrent.futures import Future
from urllib.parse import unquote, urljoin, urlparse
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from webagent import files as F
from webagent import tracing
from webagent.charts import WANTS_CHART, chart_block
from webagent.agent import forms, guard, memory, prompts, safety, vision
from webagent.agent import split as SP
from webagent.agent import tools as T
from webagent.browser.session import (BOT_CHECK_NEXT, GREW_MARK, HOLLOW, SHEET_SUMMARY, SITE_BLOCKED, BrowserError,
                                      BrowserSession, Snapshot, _domain_match, sheet_export_url)
from webagent.config import settings
from webagent.llm import LLM, LLMError, parse_json, recover_tool_call

# Tools that act on the page (refused on a bot check page).
ON_PAGE = {"click", "click_on_screen", "type", "select", "press", "keys", "hover", "drag", "fill_form", "answer",
           "upload_file"}

log = logging.getLogger(__name__)

RECENT_STEPS = 14
# The last result of these tools is shown in full (the others are cut to 300 characters).
# (Desktop tools are not here: the app window is shown as the current page instead.)
FULL_RESULT = {"read_page", "find_in_page", "extract", "read_table", "read_file", "list_files", "delegate", "web_search",
               "look"}
MAX_CHECKS = 2
MAX_REFLECTIONS = 3
FINAL_STEPS = 5                              # the last steps are for writing the answer, not for browsing
FINAL_TOOLS = {"note", "finish", "give_up"}
PLACEHOLDER_URL = re.compile(r"(?-i:([A-Z])\1{3,})|/(?:ASIN|PRODUCT_?ID|ITEM_?ID)(?:[/?#]|$)|\.{3}|…|<[^>]*>|\{[^}]*\}", re.I)


UNSEEN_LINK = "Your answer has links you never saw on any page"
ID_PART = re.compile(r"[A-Za-z0-9_-]*\d[A-Za-z0-9_-]*")


def _unseen_links(ctx: "Ctx", state: dict, answer: str) -> list[str]:
    """Links in the answer whose item code (a path part with a digit, 5+ characters, like dp/B0D1XY2Z3Q or
    /p/12345) is in nothing the agent saw: not in a page's links, a step, a note or the task. User 7 Dec
    (production): three "best mirrors" with amazon.eg/dp/... links that did not open; the agent wrote them from
    the product names, as the page list leaves out the long addresses of product links."""
    seen = " ".join([state.get("task") or ""] + list(ctx.links) +
                    [f"{s.get('url') or ''} {s.get('result') or ''}" for s in state.get("steps") or []] +
                    [f"{n.get('fact', '')} {n.get('source', '')}" for n in state.get("notes") or []] +
                    [h.get("answer") or "" for h in state.get("history") or []])
    out = []
    for url in re.findall(r"https?://[^\s<>\])\"'`]+", answer):
        url = url.rstrip(".,;:!?")
        if url in seen or PLACEHOLDER_URL.search(url):
            continue
        codes = [part for part in urlparse(url).path.split("/") if len(part) >= 5 and ID_PART.fullmatch(part)]
        if any(code not in seen for code in codes):
            out.append(url)
    return out


FORM_URL = re.compile(r"https?://[^\s<>\"']*(?:/forms?/|forms\.gle/|typeform\.com|jotform\.com|surveymonkey\.com|"
                      r"forms\.office\.com|microsoft\.com/forms)[^\s<>\"']*", re.I)
ALL_FIELDS = re.compile(r"\b(?:each|every|all(?: the)?)\s+(?:of the\s+)?(?:questions?|fields?)\b|\bin order\b|"
                        r"question\s*1\s*:|كل (?:الأسئلة|الحقول)", re.I)
FIELD_ROLES = ("input:", "textarea", "textbox", "combobox", "radio", "checkbox", "select", "listbox")


def _form_question(ctx: "Ctx", state: dict, question: str) -> str:
    """A form is asked about after the agent opened it, naming its fields. User 7 Dec (production): for a Google Form
    link the agent asked "Please provide the answers for each question in the Google Form, listed in order" before
    it opened the form, so the person did not know the questions. The person may answer all fields at once or one
    by one: a question about several fields must name them; the agent then asks only about what is still missing."""
    forms = FORM_URL.findall(state.get("task") or "")
    url = (ctx.browser.url if ctx.browser is not None else "") or ""
    opened = [f"{s.get('url') or ''} {s.get('args') or ''}" for s in state.get("steps") or []] + [url]
    if forms and not any(f.split("?")[0].rstrip("/").rsplit("/", 1)[0] in u for f in forms for u in opened):
        return ("Open the form first (go_to it) and read its questions. Then ask the person, naming each field as "
                "the form writes it (and its choices).")
    refs = getattr(ctx.snap, "refs", None) or {}
    fields = [e for e in refs.values() if str(e.get("role", "")).startswith(FIELD_ROLES)]
    labels = {str(e.get("group") or e.get("name") or "").strip().lower() for e in fields}
    labels = {x for x in labels if len(x) >= 3}
    if not labels or len(labels) < 2:
        return ""
    # User 8 Dec: a form goes step by step, like a support person on a call: ask ONE question, fill the answer in
    # the form, then ask the next one. The person may still give several answers at once: fill them all, then ask
    # the next empty field.
    asked = [s for s in state.get("steps") or [] if s.get("tool") == "ask_user" and
             str(s.get("result") or "").startswith("The person answered:")]
    if asked:
        last = int(asked[-1].get("n") or 0)
        filled = any(int(s.get("n") or 0) > last and s.get("tool") in FILL_TOOLS and s.get("ok", True)
                     for s in state.get("steps") or [])
        said = str(asked[-1].get("result") or "").split(":", 1)[1].strip()
        last_q = str((asked[-1].get("args") or {}).get("question") or "")
        # The same field asked again? Its label decides, not shared option words: local 9 Dec, every yes/no question
        # has "Yes, No" in it, so "Did you feel supported...?" and "Did you experience stress...?" counted as one
        # field, the agent moved on, and the person's "yes" was never ticked.
        slots = form_slots(ctx.snap)
        f_last, f_now = asked_field(slots, last_q), asked_field(slots, question)
        again = (bool(f_last) and f_last == f_now) or (
            _words(last_q) and len(_words(last_q) & _words(question)) / len(_words(last_q) | _words(question)) >= 0.5)
        # Asking the same field again (the answer did not fit it, like "2004" for marital status) is not skipping it.
        if not filled and said and not _no_value(said) and not again:
            return ("First put the person's last answer (\"" + said[:120] + "\") into its field (type, select or "
                    "fill_form), then ask the next question. One field at a time: ask, fill, ask the next.")
    if _refusals(state, ONE_QUESTION) >= 2:
        return ""   # hosted 8 Dec: never loop on this check (the agent asked the same question 15 times)
    named = sum(1 for x in labels if x[:40] in question.lower())
    numbered = len(re.findall(r"(?m)^\s*\d+[.)]\s", question))
    # Hosted 8 Dec: "What's your marital status? Choose: Single, Married, Divorced, Widowed" is ONE question with its
    # choices; their commas are not several fields. Count commas only after taking the choice names out.
    bare = question.lower()
    for e in refs.values():
        if str(e.get("role", "")) in CHOICE_ROLES and len(str(e.get("name") or "").strip()) >= 2:
            bare = bare.replace(str(e.get("name")).strip().lower(), "")
    bare = re.sub(r"(?:\s*[,،]\s*)+", ",", bare)   # "Choose: , , , ," -> one comma
    several = named >= 2 or numbered >= 2 or len(re.findall(r"[,،]", bare)) >= 3 or bool(ALL_FIELDS.search(question))
    typed = re.search(r"\((?:text|date|number|نص|تاريخ|رقم)\)", question, re.I)   # "Full Name (text)": not human
    wants_list = WANTS_LIST.search(" ".join([state.get("task") or ""] + [str(s.get("result") or "") for s in asked]))
    if typed or (not wants_list and (several or len(question) > 260)):
        return (ONE_QUESTION + ", like a friendly support person: the next empty field, in a short warm line, "
                "with its choices if it has any, in your own natural words (vary them: not the same opener each time). "
                "Never list all the "
                "fields, never add type words like \"(text)\". After the answer, fill it in the form, then ask the "
                "next. Same language as the task.")
    return ""


FILL_TOOLS = {"type", "fill_form", "answer", "select", "click", "press", "keys"}
ONE_QUESTION = "Ask ONE question only"
CHOICE_ROLES = ("input:radio", "input:checkbox", "radio", "checkbox", "option", "menuitemradio", "switch")
# Hosted 8 Dec: after the form was sent the agent clicked "Submit another response" and filled it all again.
ANOTHER_RESPONSE = re.compile(r"submit another response|إرسال رد آخر|ارسال رد اخر|edit your response|تعديل (?:ردك|الرد)", re.I)
WANTS_ANOTHER = re.compile(r"another response|again|twice|\b\d+ (?:times|responses)|رد آخر|رد اخر|مرة ثانية|مره ثانيه|مرتين|"
                           r"edit (?:my|the) response|عدل", re.I)


EMAIL_FIELD = re.compile(r"e-?mail|البريد|بريد|ايميل|إيميل", re.I)
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")
SPOKEN_AT = re.compile(r"\s*(?:\bat\b|آت|ات|@)\s*", re.I)
SPOKEN_DOT = re.compile(r"\s*(?:\bdot\b|دوت|نقطة|نقطه)\s*", re.I)


def spoken_email(text: str) -> str:
    """"saif jamal at gmail dot com" -> "saifjamal@gmail.com" when that makes an email; else ""."""
    t = SPOKEN_DOT.sub(".", SPOKEN_AT.sub("@", " " + str(text).strip() + " ")).strip()
    t = re.sub(r"\s+", "", t).lower()
    return t if EMAIL.match(t) else ""


def _not_an_email(ctx: "Ctx", tool: str, args, state: dict | None = None) -> str:
    """Hosted 8 Dec (voice): "مع بيت اسمي" (misheard words) was typed into the Email Address box."""
    refs = getattr(ctx.snap, "refs", None) or {}
    pairs = ([(f.get("ref"), f.get("value")) if isinstance(f, dict) else (getattr(f, "ref", None), getattr(f, "value", None))
              for f in (getattr(args, "fields", None) or [])] if tool == "fill_form" else [(getattr(args, "ref", None), getattr(args, "text", None))])
    for ref, value in pairs:
        el = refs.get(str(ref)) or {}
        is_email = el.get("role") == "input:email" or (str(el.get("role", "")).startswith(("input", "textbox"))
                                                       and EMAIL_FIELD.search(str(el.get("name") or "")))
        value = str(value or "").strip()
        if not is_email or not value or EMAIL.match(value):
            continue
        fixed = spoken_email(value)
        given = [m for _, _, a in _answers(state or {}) for m in re.findall(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}", a)]
        if given:   # hosted 8 Dec: "ارسلتلك ياه من قبل" (I sent it before) was typed into the Email box
            return (f"\"{value}\" is not an email. The person already gave their email in this chat: {given[-1]}. "
                    "Type that, and do not ask for it again.")
        if fixed:
            return (f"\"{value}\" is a spoken email: type it as {fixed} (\"at\" is @, \"dot\" is a dot, no spaces).")
        return (f"\"{value}\" is not an email address, so it was probably misheard or misunderstood. Do not type it. "
                "Ask the person again in one kind line, in their language, and suggest typing it in the chat box "
                "(\"Sorry, I didn't catch your email. Could you type it in the chat?\" / \"المعذرة، ما وضح لي "
                "الإيميل، ممكن تكتبه في الشات؟\").")
    return ""


def _form_was_sent(state: dict, page_text: str) -> bool:
    """The task's form was sent: the page says the response was recorded, or a click led to /formResponse."""
    clicked = any(s.get("tool") == "click" and s.get("ok", True) and "/formResponse" in str(s.get("result") or "")
                  for s in state.get("steps") or [])
    return bool(FORM_URL.search(state.get("task") or "") or clicked) and (clicked or bool(SENT_PAGE.search(page_text or "")))


def _resend_form(ctx: "Ctx", state: dict, ref: str) -> str:
    el = (getattr(ctx.snap, "refs", None) or {}).get(ref) or {}
    if not ANOTHER_RESPONSE.search(str(el.get("name") or "")):
        return ""
    if WANTS_ANOTHER.search(" ".join([state.get("task") or ""] + [a for _, _, a in _answers(state)])):
        return ""
    return ("The form is already sent ✅ (this page confirms it). Do not open or fill it again. Call finish now: tell "
            "the person in one short, warm line that the form was sent, in the task's language.")
# The person asks to see every question at once ("list all the questions", "اعرض كل الأسئلة"): then a list is fine.
WANTS_LIST = re.compile(r"\b(?:all (?:the )?(?:questions|fields)|list (?:them|all|the questions)|at once)\b|"
                        r"كل الأسئلة|كل الاسئلة|كل الحقول|كلها مرة|كلها مره|مرة وحدة|مره وحده", re.I)
NO_VALUE = re.compile(r"^\W*(skip|later|i don'?t know|no idea|leave it|تخطى|تخطي|بعدين|ما ادري|ما أدري|مدري|خله|خليه)\W*$", re.I)


def _no_value(answer: str) -> bool:
    """An answer that gives no value to type ("skip", "بعدين"), or only a web address."""
    return bool(NO_VALUE.match(answer)) or not re.sub(r"https?://\S+", "", answer).strip(" .,،:;-\n\t")


FRIENDLY_START = re.compile(r"^\W*(sure|of course|great|happy to|ok(ay)?|got it|alright|thanks|thank you|i('ve| have)? "
                            r"opened|i('ve| have)? (found|checked)|good news|hi|hello|أبشر|ابشر|تمام|أكيد|اكيد|حاضر|"
                            r"فتحت|شكرا|شكرًا|أهلا|اهلا|هلا|ولا يهمك)", re.I)
ONE_BY_ONE = re.compile(r"one by one|one at a time|just the first|first one|all at once|in one message|"
                        r"واحد(ة)? واحد(ة)?|وحدة وحدة|وحده وحده|كلها مرة|كلها مره|دفعة وحدة|بالترتيب|أول وحد|اول وحد|الأول بس|"
                        r"الاول بس|جاوب على الأول", re.I)


FOLLOW_UP = re.compile(r"\b(?:remaining|missing|the rest|still (?:need|empty|missing)|only (?:got|received))\b|باقي|الباقي|المتبقي", re.I)
EMPTY_FIELDS = "Some fields of this form are still empty"
SUBMIT_NAME = re.compile(r"submit|send|إرسال|ارسال|أرسل|ارسل|تقديم|إرسال", re.I)
SEND_AS_IS = re.compile(r"\b(?:empty|blank|leave (?:it|them|the rest)|send it|submit it|as it is|without (?:it|them))\b|"
                        r"فاض|بدون|ارسله|أرسله|خلها|خليها", re.I)
TEXT_TYPES = ("", "text", "email", "tel", "number", "date", "url", "search", "time", "datetime-local", "month")


def _empty_fields(snap) -> list[str]:
    """The fields of the form on the page that are still empty: text boxes with no value, and groups of choices with
    none checked."""
    refs = getattr(snap, "refs", None) or {}
    empty, groups = [], {}
    for e in refs.values():
        role, name = str(e.get("role") or ""), forms.label_of(e)
        if e.get("disabled") or not name or e.get("in_group"):   # in_group: the "Other" box of a choice (local 9 Dec)
            continue
        if (role.startswith("input") or role.startswith("textarea") or role == "textbox") and                 str(e.get("type") or "") in TEXT_TYPES and not str(e.get("value") or "").strip():
            empty.append(name)
        elif e.get("checked") is not None and (role in ("radio", "checkbox")
                                               or role.startswith(("input:radio", "input:checkbox"))):
            groups[name] = groups.get(name, False) or bool(e.get("checked"))
    return list(dict.fromkeys(empty + [g for g, on in groups.items() if not on]))


def _submit_with_empty_fields(ctx: "Ctx", state: dict, ref: str) -> str:
    """User 7 Dec (local): the person answered only their name; the agent typed it and sent the form with 5 fields
    empty, never asking. Before a form is sent with empty fields, the person is asked once (they may say: send it)."""
    snap = ctx.snap
    if snap is None or not (FORM_URL.search(snap.url or "") or FORM_URL.search(state.get("task") or "")):
        return ""
    el = snap.element(ref) if hasattr(snap, "element") else {}
    if not SUBMIT_NAME.search(str((el or {}).get("name") or "")) or _refusals(state, EMPTY_FIELDS):
        return ""
    if any(SEND_AS_IS.search(a) for _, _, a in _answers(state)):   # "send it with them empty": they decided
        return ""
    empty = _empty_fields(snap)
    if not empty:
        return ""
    return (f"{EMPTY_FIELDS}: {', '.join(empty[:8])}. Before you send it, ask the person (ask_user): name these "
            "fields and ask if they want to give the answers or send the form with them empty. Do what they say.")


FORM_LEFT = "The form is not done yet"
SENT_PAGE = re.compile(r"response has been recorded|تم تسجيل (?:ردك|إجابتك|اجابتك)|thank you for (?:your response|submitting)|"
                       r"submit another response|إرسال رد آخر", re.I)


def _form_left_unfinished(ctx: "Ctx", state: dict) -> str:
    """Production 8 Dec: the agent asked for name, email, birthday, job and years, never asked about Marital Status,
    and finished with "(not chosen)", so the form was neither complete nor sent. A follow-up then opened the form
    empty, and every answer was lost. A form task ends when the form is sent, or when the person says to stop."""
    snap = ctx.snap
    if snap is None or not FORM_URL.search(state.get("task") or "") or not FORM_URL.search(snap.url or ""):
        return ""
    # Two refusals since the person last answered (local 8 Dec: two refusals before the first answer used up the
    # limit, and after an unclear answer the agent "finished" with a list of the questions).
    last = max([int(n or 0) for n, _, _ in _answers(state)] or [0])
    since = sum(1 for st in state.get("steps") or [] if int(st.get("n") or 0) > last and FORM_LEFT in str(st.get("result") or ""))
    if SENT_PAGE.search(getattr(snap, "text", "") or "") or since >= 2:
        return ""
    if any(STOP_FORM.search(a) for _, _, a in _answers(state)) or STOP_FORM.search(state.get("task") or ""):
        return ""
    empty = _empty_fields(snap)
    if empty:
        return (f"{FORM_LEFT}: {', '.join(empty[:6])} still empty and the form is not sent. Ask the person ONE short "
                "question for the next empty field (with its choices), fill it, then click the form's Submit button "
                "(the system asks the person for approval). Finish only after the form is sent.")
    return (f"{FORM_LEFT}: every field is filled but the form is not sent. Click the form's Submit button now (the "
            "system asks the person for approval), then finish.")


STOP_FORM = re.compile(r"\b(?:don'?t (?:send|submit)|do not (?:send|submit)|just fill|only fill|stop|leave it)\b|لا ترسل|"
                       r"ما ترسل|بدون إرسال|بدون ارسال|لا تبعث|وقف|خلاص", re.I)


MADE_UP_VALUE = "The person never gave this value"
ANY_VALUE = re.compile(r"\b(?:random|(?:example|sample|fake|test|dummy) (?:answers?|values?|data)|any (?:values?|answers?)|"
                       r"anything|whatever|you choose|"
                       r"choose (?:them|for me)|make (?:them|it) up)\b|عشوائي|اختر|أي شي|اي شي|على كيفك|براحتك", re.I)


def _norm_value(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[\"'“”‘’`]", "", str(text or ""))).strip().lower()


def _form_values(ctx: "Ctx", name: str, args) -> list[tuple[str, str, bool]]:
    """(field ref, value, is a choice) the action puts into the form."""
    snap = ctx.snap
    def choice(ref):
        el = snap.element(ref) if snap is not None else {}
        return el if str((el or {}).get("role") or "").replace("input:", "") in ("radio", "checkbox") else None
    if name == "type":
        return [(args.ref, args.text, False)]
    if name == "select":
        return [(args.ref, args.option, True)]
    if name == "click":
        el = choice(args.ref)
        return [(args.ref, str(el.get("name") or ""), True)] if el is not None and not el.get("checked") else []
    if name == "fill_form":
        out = []
        for f in args.fields:
            el = choice(f.ref)
            if el is not None:
                if str(f.value).strip().lower() in ("true", "yes", "on", "1", "checked"):
                    out.append((f.ref, str(el.get("name") or ""), True))
            else:
                out.append((f.ref, f.value, False))
        return out
    return []


def _made_up_value(ctx: "Ctx", state: dict, name: str, args) -> str:
    """User 7 Dec (local): asked for six fields, the person answered only "Test User"; the agent typed "Test User"
    into the name, email, job and experience boxes, today's date as the birthday and chose "Prefer not to say",
    then asked to send it. On a form, a value must come from the task or the person's answers (once per field),
    unless the person asked for random or example answers."""
    snap = ctx.snap
    if snap is None or not (FORM_URL.search(snap.url or "") or FORM_URL.search(state.get("task") or "")):
        return ""
    said = [state.get("task") or ""] + [a for _, _, a in _answers(state)] + [
        str(x.get("result") or "") for x in state.get("steps") or [] if x.get("tool") == "person"] + [
        f"{h.get('request') or ''} {h.get('answer') or ''}" for h in state.get("history") or []]   # earlier in the chat
    source = _norm_value(" ".join(said))
    if ANY_VALUE.search(source):
        return ""
    # A weak model may loop on a typed value; after 3 refusals typing is let through. A choice never is (local 8 Dec:
    # after 3 refusals the check stopped, and the agent ticked "Yes" on every survey question by itself).
    lenient = _refusals(state, MADE_UP_VALUE) >= 3
    typed = {}
    for x in state.get("steps") or []:
        if x.get("tool") == "type" and x.get("ok", True):
            a = x.get("args") or {}
            typed.setdefault(_norm_value(a.get("text")), set()).add(a.get("ref"))
    for ref, value, is_choice in _form_values(ctx, name, args):
        v = _norm_value(value)
        if not v:
            continue
        el = snap.element(ref) or {}
        label = str(el.get("group") or el.get("name") or ref)
        date = re.fullmatch(r"(\d{4})-\d{1,2}-\d{1,2}", v)
        known = (date.group(1) in source) if date else (v in source)
        if is_choice and (AFFIRM.search(v) or NEGATE.search(v) or len(v) <= 3):
            known = False   # a bare "yes" said once (or a follow-up task called "yes") is not every Yes on the form
            if not (AFFIRM.search(v) or NEGATE.search(v)):
                # A short option that is not yes/no ("USA", "UK") is known when one of the person's answers names it
                # as a whole word (local 9 Dec: "USA" was answered and refused 14 times, and the job failed)
                word = re.compile(r"(?<!\w)" + re.escape(v) + r"(?!\w)")
                known = any(word.search(_norm_value(a)) for _, _, a in _answers(state))
        if not known and is_choice:
            known = _choice_answered(state, el, value)
        if not known and is_choice:
            from webagent.voice_turns import same_choice   # "عازب" said for "Single" (local 9 Dec)
            known = any(same_choice(value, a) for _, _, a in _answers(state))
        if not known and is_choice:
            known = _meant_option(ctx, state, el, value)   # "Bachlor" for "Bachelor's Degree": a model reads it
        if not known and not is_choice:
            known = _meant_text(ctx, state, label, value)  # "21 feb 2004" typed as "21/02/2004"
        if not known and not is_choice and lenient:
            continue
        if not known:
            return (f"{MADE_UP_VALUE}: \"{value}\" for \"{label}\". Never invent a value for a form. Leave this field "
                    "as it is and ask the person for it (name the field), or ask if they want to send the form "
                    "without it.")
        # Local 8 Dec: after a choice was ticked the page added a button and the refs moved (Full Name e3 -> e17), so
        # "typed into another ref" refused the same field and the person was asked their name twice. Another field
        # is one that holds this value NOW, under another label.
        holders = {str(e.get("group") or e.get("name") or r) for r, e in (getattr(snap, "refs", None) or {}).items()
                   if r != ref and _norm_value(e.get("value")) == v}
        if (not is_choice and len(v) > 3 and typed.get(v, {ref}) - {ref} and source.count(v) < 2
                and holders - {label}):
            return (f"{MADE_UP_VALUE} for \"{label}\": you already typed \"{value}\" into another field, and the "
                    "person gave it once, for one field. Ask the person for the value of this field.")
    return ""


AFFIRM = re.compile(r"\b(?:yes|agree|i agree|confirm|i confirm|accept|i accept|true|consent)\b|نعم|أوافق|اوافق|موافق|أؤكد|اؤكد", re.I)
NEGATE = re.compile(r"^\W*(?:no|disagree|false|لا|لأ|كلا|غير موافق)\b", re.I)
ALL_YES = re.compile(r"\ball (?:of them )?yes\b|\byes (?:to )?all\b|كلها (?:نعم|ايه|إيه|اي)|الكل (?:نعم|ايه|إيه)|كله (?:نعم|ايه|إيه)", re.I)
ALL_NO = re.compile(r"\ball (?:of them )?no\b|\bno (?:to )?all\b|كلها لا|الكل لا|كله لا", re.I)


MEANT = """A person is filling a form by answering questions one at a time.
The form's field: "{group}"
Its options: {options}
The questions the person was asked and their answers, oldest first:
{talk}
Which option did the person choose for THIS field? The latest answer about this field wins (they may have changed or
made it clearer). Judge the meaning: spelling mistakes, short forms, another language and synonyms count ("Bachlor"
is "Bachelor's Degree", "امريكا" is "USA", "somewhat" is "Somewhat Comfortable"). Ignore answers to other questions.
Answer "" when no answer picks an option of this field clearly (a vague "good" for "Very / Somewhat / Not
Comfortable" is not clear).
Reply with JSON only: {{"option": "<one option exactly as written above, or empty>"}}"""


def _meant_option(ctx: "Ctx", state: dict, el: dict, option: str) -> bool:
    """User 9 Dec: "it is not agentic: a new form cannot be answered". The person answered "Bachlor", then
    "Bachelor's", and the option "Bachelor's Degree" was refused each time because the words were not the same. When
    code cannot match the words, a model reads the field, its options and the person's latest answer and says which
    option they meant. Only the latest answer counts (one answer, one field), and the model must name this option."""
    answers = _answers(state)
    llm = getattr(ctx, "llm", None)
    if not answers:
        return False
    group = str(el.get("group") or "")
    snap = ctx.snap
    options = [str(e.get("name") or "") for e in (getattr(snap, "refs", None) or {}).values()
               if str(e.get("group") or "") == group and str(e.get("role") or "").replace("input:", "") in ("radio", "checkbox")]
    options = [o for o in dict.fromkeys(options) if o] or [option]
    talk = _field_talk(state, el)
    # Plain code first, no model call: the latest answer is the first word(s) of exactly one option ("somewhat" for
    # "Somewhat Comfortable", "master" for "Master's Degree").
    said = _norm_value(talk[-1][2]) if talk else ""
    starts = [o for o in options if said and len(said) >= 3 and re.match(re.escape(said) + r"(?!\w)|" + re.escape(said) + r"'s\b",
                                                                        _norm_value(o))]
    if len(starts) == 1:
        return _norm_value(starts[0]) == _norm_value(option)
    if llm is None or not hasattr(llm, "chat"):
        return False
    key = (group, tuple(talk))
    if key not in ctx.meant:
        ctx.meant[key] = ""
        lines = "\n".join(f'- Q: "{q[:300]}" A: "{a[:200]}"' for _, q, a in talk)
        try:
            reply = llm.chat([{"role": "user", "content": MEANT.format(group=group[:300], options=json.dumps(options[:30], ensure_ascii=False),
                                                                      talk=lines)}],
                             json_mode=True, max_tokens=300, temperature=0, reasoning="low")
            ctx.on_tokens(getattr(reply, "tokens", 0) or 0)
            ctx.meant[key] = str(parse_json(reply.text or "").get("option") or "").strip()
        except Exception as exc:   # no model answer: the words alone decide, as before
            log.info("Which option was meant: no answer (%s)", exc)
    return bool(ctx.meant[key]) and _norm_value(ctx.meant[key]) == _norm_value(option)


MEANT_TEXT = """A person is filling a form by answering questions one at a time.
The form's field: "{label}"
The question the person was asked: "{question}"
The person's answer: "{answer}"
The agent wants to type into this field: "{value}"
Is that the person's answer for THIS field? Fixed spelling, capital letters, a cleaner format (a date, a phone
number, digits for number words) or a translation are fine. A new fact the person did not give, or an answer to
another question, is not.
Reply with JSON only: {{"same": true or false}}"""


def _meant_text(ctx: "Ctx", state: dict, label: str, value: str) -> bool:
    """The typed-field twin of _meant_option: the latest answer, cleaned up by the agent, is still the person's."""
    answers = _answers(state)
    llm = getattr(ctx, "llm", None)
    if not answers or llm is None or not hasattr(llm, "chat"):
        return False
    _, question, answer = _field_answer(state, {"name": label})[0]
    key = ("text", label, question, answer, value)
    if key not in ctx.meant:
        ctx.meant[key] = ""
        try:
            reply = llm.chat([{"role": "user", "content": MEANT_TEXT.format(label=label[:300], question=question[:400],
                                                                           answer=answer[:300], value=str(value)[:300])}],
                             json_mode=True, max_tokens=300, temperature=0, reasoning="low")
            ctx.on_tokens(getattr(reply, "tokens", 0) or 0)
            ctx.meant[key] = "yes" if parse_json(reply.text or "").get("same") is True else ""
        except Exception as exc:
            log.info("Is the typed value the person's: no answer (%s)", exc)
    return ctx.meant[key] == "yes"


_WORD = re.compile(r"[^\W\d_]{3,}", re.U)


def _field_answer(state: dict, el: dict) -> tuple[tuple[int, str, str] | None, bool]:
    """(the person's answer for this field, found by its question). The answer to the question that names the field
    (most words of its label in the question), else the latest answer. Local 9 Dec: the agent asked two questions, got
    "yes" then "no", and "Yes" for the first one was refused because only the latest answer ("no") counted."""
    answers = _answers(state)
    if not answers:
        return None, False
    # The LATEST answer to a question about this field: local 9 Dec, "good" (no such option) then "somewhat" to the
    # follow-up; the first answer kept winning and "Somewhat Comfortable" was refused 7 times.
    about = [a for a in answers if _about_field(el, a[1]) >= 0.6]
    return (about[-1], True) if about else (answers[-1], False)


def _about_field(el: dict, question: str) -> float:
    """How much a question is about this field: the share of the field label's words it uses."""
    label = set(w.lower() for w in _WORD.findall(str(el.get("group") or el.get("name") or "")))
    if len(label) < 2:
        return 0.0
    return len(label & set(w.lower() for w in _WORD.findall(question or ""))) / len(label)


def _field_talk(state: dict, el: dict) -> list[tuple[int, str, str]]:
    """The person's answers that may be about this field, oldest first: from the first question about it on (a
    follow-up like "Which of these do you mean?" may not name the field), at most the last 4."""
    answers = _answers(state)
    first = next((i for i, a in enumerate(answers) if _about_field(el, a[1]) >= 0.4), None)
    return answers[first:][-4:] if first is not None else answers[-1:]


def _choice_answered(state: dict, el: dict, option: str) -> bool:
    """A choice the person's latest answer gives: "yes" / "موافق" / "نعمممم" ticks an agreeing option (Yes, I agree,
    a consent box) and "no" / "لا" a No option, once per answer; "all yes" / "كلها نعم" every Yes. Local 8 Dec: the
    person said "موافق" to "tick the consent box?", and the box "I confirm that I voluntarily agree..." was refused."""
    answers = _answers(state)
    if not answers:
        return False
    said = " ".join(a for _, _, a in answers)
    yes_option = bool(AFFIRM.search(option)) or (str(el.get("role") or "").endswith("checkbox") and not NEGATE.search(option))
    no_option = bool(NEGATE.search(option))
    if (ALL_YES.search(said) and yes_option) or (ALL_NO.search(said) and no_option):
        return True
    (n, _, answer), matched = _field_answer(state, el)
    answer = re.sub(r"(\w)\1{2,}", r"\1", answer)   # "نعمممم" is "نعم"
    group = str(el.get("group") or "")
    # One answer, one choice. An answer matched to this field by its question may still fill this field even if
    # other fields were ticked since; only a choice already ticked in THIS field uses it up.
    choices_since = sum(1 for x in state.get("steps") or [] if int(x.get("n") or 0) > int(n or 0) and x.get("ok", True)
                        and x.get("tool") in ("click", "select", "fill_form") and " is now checked" in str(x.get("result") or "")
                        and (not matched or (group and f'in "{group[:40]}' in str(x.get("result") or ""))))
    if choices_since:
        return False   # one answer, one choice: the next question needs the next answer
    if NEGATE.search(answer):
        return no_option
    return yes_option and _is_yes(answer)


def _refusals(state: dict, start: str) -> int:
    return sum(1 for s in state.get("steps") or [] if start in str(s.get("result") or ""))


def _final_stretch(state: dict, max_steps: int) -> bool:
    return state.get("step_count", 0) >= max_steps - FINAL_STEPS


FORM_EXTRA = 2       # steps added for each answer the person gives on a form (ask + fill)
FORM_EXTRA_MAX = 80  # at most this many extra steps (a 40-question form)


def _step_limit(ctx: "Ctx", state: dict) -> int:
    """The task's step budget. Local 9 Dec: a 14-question Google Form ran out of its 40 steps at question 12 and
    failed, although every answer moved it on. On a form, each answer the person gives adds the steps to fill it, so a
    long form is limited by its length, not by a fixed number; loops still end (refusals add nothing)."""
    snap = ctx.snap
    if not (FORM_URL.search(getattr(snap, "url", "") or "") or FORM_URL.search(state.get("task") or "")):
        return ctx.max_steps
    # Local 9 Dec (job 9bc5f2f14dad): a 22-question form, every question answered once, ran out at the Submit
    # button. The budget grows with the form's size too (3 steps a question: ask, fill, a spare), not only with the
    # answers given so far.
    size = len(forms.questions(snap)) if snap is not None else 0
    return ctx.max_steps + min(max(FORM_EXTRA * len(_answers(state)), 3 * size), FORM_EXTRA_MAX)


class AgentState(TypedDict, total=False):
    task_id: str
    task: str
    start_url: str
    history: list[dict]       # earlier questions and answers in the same chat
    chat_page: str            # the page the last message in this chat ended on (this task starts there)
    lessons: list[str]
    plan: list[str]
    notes: list[dict]
    steps: list[dict]         # {n, tool, args, why, result, ok, url}
    step_count: int
    pending: dict | None      # the action the model chose, waiting for gate/execute
    decision: dict | None     # what the person said about the pending action
    feedback: str
    checks: int
    reflections: int
    started: float
    current_url: str
    domains: list[str]
    status: str               # running | done | failed | cancelled
    answer: str
    sources: list[str]
    last_typed: dict | None
    rejected: list[dict]      # actions the person said no to: {key, what}
    repeat_rejects: int       # times the agent tried a rejected action again
    salvaged: bool            # the answer was written from the notes after the agent got stuck
    login_failed: list[str]   # sites whose login the person could not save: do not ask again
    tool_groups: list[str]    # extra tool groups switched on for this task (see tools.GROUPS)
    second_look: bool         # a "nothing new" answer was sent back once for a fresh read
    model_refused: bool       # the model already declined once and was told how the safety checks work
    told: list[dict]          # what the person said while the task ran: {n (step it came after), text}
    helper_parts: list[str]   # the parts helper agents did at the start (split node): no delegate after that


@dataclass
class Ctx:
    task_id: str
    browser: BrowserSession
    llm: LLM
    on_step: Callable[[dict], None] = lambda step: None
    on_tokens: Callable[[int], None] = lambda n: None
    on_plan: Callable[[list[str]], None] = lambda plan: None
    is_cancelled: Callable[[], bool] = lambda: False
    # The person talking during the task: new instructions, and "stop" (pause) until they resume or say more.
    take_instructions: Callable[[], list[str]] = lambda: []
    has_news: Callable[[], bool] = lambda: False            # an instruction or a pause is waiting
    has_words: Callable[[], bool] = lambda: False           # an instruction is waiting (not a pause)
    wait_if_paused: Callable[[], float] = lambda: 0.0       # blocks while paused; returns the seconds paused
    snap: Snapshot | None = None
    max_steps: int = field(default_factory=lambda: settings.max_steps)
    max_seconds: int = field(default_factory=lambda: settings.max_seconds)
    search_url: str = T.SEARCH_URL
    env: T.Env = field(default_factory=T.Env)
    helper: bool = False                       # a helper agent started by delegate
    resume_key: str = ""                       # the action the person decided on while the task was parked
    resuming: bool = False                     # the graph goes on with the person's answer (gate uses it first)
    early_plan: Future | None = None           # the plan, made while the browser opened (start_plan_early)
    seen: dict = field(default_factory=dict)   # url -> the page text the model was shown (for a last answer)
    links: set = field(default_factory=set)    # every link address on the pages the agent saw (finish checks them)
    meant: dict = field(default_factory=dict)  # (field, answer) -> the option the person meant (_meant_option)

    def __post_init__(self):
        if self.env.task_id == "local":
            self.env.task_id = self.task_id

    def groups_now(self, state: dict) -> set[str]:
        """Tool groups for this turn: chosen for the task, needed by the current page, or files in use."""
        groups = set(state.get("tool_groups") or []) | T.page_groups(self.snap)
        if "files" not in groups and (getattr(self.browser, "downloaded", None) or F.list_files(self.env.task_id)):
            groups.add("files")
        if self.helper:
            groups -= T.HELPER_NO_GROUPS
        if state.get("helper_parts"):   # helpers already did the parts: the agent joins them, it does not start more
            groups -= {"helpers"}
        return groups

    def tools_now(self, state: dict | None = None) -> set[str]:
        d = self.env.desktop
        groups = None if state is None else self.groups_now(state)
        return T.available(desktop_open=bool(d and d.windows), helper=self.helper, groups=groups)


CONTEXTS: dict[str, Ctx] = {}


def _ctx(config) -> Ctx:
    return CONTEXTS[config["configurable"]["thread_id"]]


def _chat_json(ctx: Ctx, system: str, user: str, max_tokens: int = 1500) -> dict:
    try:
        reply = ctx.llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                             json_mode=True, max_tokens=max_tokens, temperature=0.2)
    except LLMError as exc:
        log.warning("JSON call failed: %s", exc)
        return {}
    ctx.on_tokens(reply.tokens)
    return parse_json(reply.text)


def _today() -> str:
    """The model's knowledge stops at its training date; the real date keeps it from calling new things fake."""
    return time.strftime("%A %d %B %Y")


def _today_line() -> str:
    """With the weekday and the local weekend. User 13 Dec (hosted, a Sunday): "hotels in Petra for 2 nights next
    weekend" was searched for Sun 20 - Tue 22 Dec; the weekend in Jordan and Saudi Arabia is Friday and Saturday."""
    # Local 13 Dec: told only the date, the model still counted weekdays wrong ("Thursday 19 Dec" was a Saturday) and
    # spent the task looking for a day that does not exist. The next 14 days are given, with their weekdays.
    now = time.time()
    days = [time.localtime(now + 86400 * i) for i in range(1, 15)]
    cal = ", ".join(time.strftime("%a %d %b", d) for d in days)
    fri = next(d for d in days if d.tm_wday == 4)
    thu, sat = (time.localtime(time.mktime(fri) + 86400 * k) for k in (-1, 1))
    return (f"TODAY: {_today()}. THE NEXT DAYS: {cal}. In Jordan, Saudi Arabia and the Gulf the weekend is Friday and "
            f"Saturday: \"this weekend\" / \"next weekend\" mean {time.strftime('%A %d %B', fri)} and "
            f"{time.strftime('%A %d %B %Y', sat)} (a 2-night weekend stay: check in {time.strftime('%A %d %B', thu)}, "
            f"check out {time.strftime('%A %d %B', sat)}), unless the task names other dates or a country with a "
            "Saturday-Sunday weekend. Use these dates; never work out a weekday yourself. Websites may show products, "
            "versions or events newer than you know: trust the page, not your memory.")


def _domains_in(text: str) -> list[str]:
    found = re.findall(r"\b((?:[a-z0-9-]+\.)+(?:com|org|net|io|co|edu|gov|jo|uk|de|ai|dev|app|info|me|store|shop)"
                       r"(?:\.[a-z]{2})?)\b", (text or "").lower())
    return list(dict.fromkeys(safety.domain_of(d) for d in found))


def _reads_file(step: dict) -> bool:
    """A step that read one of the person's files: read_file, or look at an image file (not the page)."""
    return step.get("tool") == "read_file" or (step.get("tool") == "look" and bool((step.get("args") or {}).get("file")))


def _record(ctx: Ctx, state: AgentState, step: dict) -> dict:
    n = state.get("step_count", 0) + 1
    step = {"n": n, **step}
    ctx.on_step(step)
    steps = (state.get("steps") or []) + [step]
    return {"steps": steps[-60:], "step_count": n}


# ---------------------------------------------------------------- nodes

def _lessons(task: str, start_url: str) -> tuple[list[str], list[str]]:
    domains = _domains_in(task)
    if start_url:
        domains.insert(0, safety.domain_of(start_url))
    return domains, [f"[{s['domain']}] {s['text']}" for s in memory.recall(task, domains)]


def recall(state: AgentState, config) -> dict:
    ctx = _ctx(config)
    domains, lessons = _lessons(state["task"], state.get("start_url") or "")
    out: dict[str, Any] = {"lessons": lessons, "domains": domains, "started": time.time(), "status": "running",
                           # a follow-up ("is there text in it?") gets the tools the earlier questions needed
                           "tool_groups": sorted(set(state.get("tool_groups") or []) | T.task_groups(" ".join(
                               [state["task"]] + [f"{h.get('request', '')} {h.get('answer', '')}"
                                                  for h in state.get("history") or []]))),
                           "notes": state.get("notes") or [], "steps": state.get("steps") or [],
                           "step_count": state.get("step_count", 0), "checks": 0, "reflections": 0, "feedback": "",
                           "second_look": False}
    if state.get("start_url"):
        r = safety.domain_reason(state["start_url"])
        if not r:
            try:
                if ctx.browser.url != state["start_url"]:   # the chat's kept browser may already be there: no reload
                    ctx.browser.goto(state["start_url"])
                out["current_url"] = ctx.browser.url
            except BrowserError as exc:
                out["feedback"] = str(exc)
    if lessons:
        out.update(_record(ctx, {**state, **out}, {"tool": "recall", "args": {}, "why": "Lessons from earlier tasks",
                                                   "result": "\n".join(lessons), "ok": True, "url": ""}))
    return out


CHAT_PAGE = ("That is where the last message in this chat ended. Words like search, find, open, add or buy with no "
             "other site named mean: do it on THIS site (its own search box and links), not with web_search or "
             "another site. Use web_search only when the task asks about something this site does not have.")


def _plan_prompt(state: dict) -> str:
    user = f"TASK: {_task_with_changes(state)}\n{_language_line(state)}\n{_today_line()}\n"
    if state.get("history"):
        user += "EARLIER IN THIS CHAT:\n" + "\n".join(f"- Q: {h['request']}\n  A: {h['answer']}" + (
            f"\n  {h['work']}" if h.get("work") else "") for h in state["history"]) + "\n"
    if state.get("lessons"):
        user += "LESSONS:\n" + "\n".join(f"- {l}" for l in state["lessons"]) + "\n"
    if state.get("start_url"):
        user += f"The browser is already at {state['start_url']}\n"
    if state.get("chat_page"):
        user += CHAT_PAGE + "\n"
    return user


def start_plan_early(llm: LLM, start: dict) -> Future:
    """Make the plan in a side thread while the browser opens (about 5 s), so the first step and the voice's plan
    line come sooner. Only the model call runs there: the browser stays in its own thread (Playwright needs that).
    The result is (prompt, reply or None); the plan node uses it only when its own prompt is the same."""
    fut: Future = Future()

    def work() -> None:
        tracing.quiet()
        prompt, reply = "", None
        try:
            _, lessons = _lessons(start["task"], start.get("start_url") or "")
            prompt = _plan_prompt({**start, "lessons": lessons})
            reply = llm.chat([{"role": "system", "content": prompts.PLAN}, {"role": "user", "content": prompt}],
                             json_mode=True, max_tokens=1500, temperature=0.2)
        except Exception as exc:  # the plan node then makes the plan itself
            log.warning("Early plan failed: %s", exc)
        fut.set_result((prompt, reply))

    threading.Thread(target=work, name="early-plan", daemon=True).start()
    return fut


def _early_plan(ctx: Ctx, user: str) -> dict | None:
    early, ctx.early_plan = ctx.early_plan, None
    if early is None:
        return None
    try:
        prompt, reply = early.result(timeout=90)
    except Exception:
        return None
    if reply is None or prompt != user:
        return None
    ctx.on_tokens(reply.tokens)
    model = getattr(ctx.llm, "model", "") or settings.model
    short = model.split("/")[-1]
    with tracing.span(f"LLM {short} <- {tracing.who() or 'plan'}", "CHAT_MODEL",
                      inputs={"messages": tracing.messages_view([{"role": "system", "content": prompts.PLAN},
                                                                 {"role": "user", "content": user}]),
                              "model": model, "json_mode": True, "max_tokens": 1500},
                      attrs={"llm.model": model, "from": "plan", "to": short,
                             "early": "made while the browser opened"}) as h:
        h.out({"choices": [{"index": 0, "finish_reason": "length" if reply.cut else "stop",
                            "message": {"role": "assistant", "content": reply.text}}],
               "usage": {"total_tokens": reply.tokens}})
        h.attrs(tokens=reply.tokens, says=reply.text[:200].replace("\n", " "), cut=reply.cut)
    return parse_json(reply.text)


# A plan step that changes a Google Sheet: a new or dashboard tab, charts or formulas put into the sheet
PLAN_SHEET_EDIT = re.compile(r"\b(add|create|insert|make|build|place|put|arrange|name)\b[^.\n]{0,60}\b(new\s+)?"
                             r"(sheet|tab|worksheet|charts?|formulas?)\b|\b(new|dashboard)\s+(sheet|tab|worksheet)\b|"
                             r"\b(on|in|into|to)\s+the\s+(dashboard\s+)?(sheet|tab|worksheet)\b", re.I)
SHEET_ANSWER_STEP = ("Build the dashboard in the answer: short tables with the key numbers and charts from the sheet's "
                     "numbers (the sheet itself stays unchanged)")


def _plan_without_sheet_edits(state: dict, steps: list[str]) -> list[str]:
    """No plan step changes the person's Google Sheet unless they asked for it. Local and hosted 7 Dec: "do analysis
    and simple dashboard" on the person's own sheet was planned as "Create a new sheet named Dashboard" and "Insert
    charts on the Dashboard sheet"; the gate then refuses those clicks, so the plan only sends the agent the wrong
    way (and a sheet other people use must not change)."""
    task = state.get("task") or ""
    if not any(sheet_export_url(u) for u in re.findall(r"https?://\S+", task + " " + (state.get("start_url") or ""))):
        return steps
    asked = _asked_words(state)
    if EDITS_SHEET.search(asked) or WANTS_TAB.search(asked) or WANTS_SHEET_CHANGE.search(asked):
        return steps
    out: list[str] = []
    for st in steps:
        st = SHEET_ANSWER_STEP if PLAN_SHEET_EDIT.search(st) else st
        if st not in out:
            out.append(st)
    return out


# A plan step written as a tool call: "go_to {'url': 'https://migration.gov.ge/...'}", "click {'ref': '<ref...>'}".
# Hosted and local 13 Dec: plans shown to the person read like code; the person must be able to read the plan.
_CALL_STEP = re.compile(r"^\s*(?:\d+[.)]\s*)?([a-z_]+)\s*(\{.*\})\s*(.*)$", re.S)


def _plain_steps(steps: list[str]) -> list[str]:
    out = []
    for st in steps:
        m = _CALL_STEP.match(st)
        if m:
            vals = [v for v in re.findall(r":\s*['\"]([^'\"]+)['\"]", m.group(2)) if not re.fullmatch(r"e\d+|<[^>]*>", v)]
            words = {"go_to": "Open", "find_in_page": "Find on the page", "click": "Click the right link",
                     "extract": "Read from the page", "read_page": "Read the page", "web_search": "Search the web for",
                     "type": "Type", "note": "Note", "finish": "Answer"}.get(m.group(1), m.group(1).replace("_", " ").capitalize())
            st = " ".join(x for x in [words, ", ".join(vals), m.group(3).strip()] if x)
        st = re.sub(r"<ref[^>]*>|\bref\s*[:=]?\s*['\"]?e\d+['\"]?", "", st).strip()
        if st:
            out.append(st)
    return out


def plan(state: AgentState, config) -> dict:
    ctx = _ctx(config)
    # Words sent while the task waited in the queue are part of its plan (teammate's notes 16 Dec)
    words = _take_words(state, ctx)
    state = {**state, **words}
    user = _plan_prompt(state)
    data = _early_plan(ctx, user)
    if data is None:
        data = _chat_json(ctx, prompts.PLAN, user, max_tokens=1500)
    steps = [str(s)[:200] for s in (data.get("plan") or []) if str(s).strip()][:6] or [
        "Find the right website", "Find the information or do the action", "Check it and answer"]
    steps = _plan_without_sheet_edits(state, _plain_steps(steps) or steps)
    ctx.on_plan(steps)
    picked = {str(g).strip().lower() for g in (data.get("tools") or []) if isinstance(g, str)} & set(T.GROUPS)
    return {**words, "plan": steps, "tool_groups": sorted(set(state.get("tool_groups") or []) | picked)}


def split(state: AgentState, config) -> dict:
    """A look-up task with separate parts (one per site, program or item): one helper agent per part, started by
    code, then the agent joins their answers. Capability check 7 Dec (C11, 3 programs on 3 sites): one agent got lost
    between the sites, and the model never chose delegate itself. Code checks the words first (split.may_split), one
    small model call writes the parts, and code checks them; anything unclear means no split (the normal steps)."""
    ctx = _ctx(config)
    if ctx.helper or state.get("helper_parts"):
        return {}
    if not SP.may_split(state["task"], state.get("start_url") or "", state.get("chat_page") or ""):
        return {}
    data = _chat_json(ctx, prompts.SPLIT, SP.split_prompt(state["task"], _today_line(), state.get("history")) + _language_line(state) + "\n",
                      max_tokens=800)
    parts = SP.group(SP.clean_parts(data, state["task"]), settings.helpers)   # one helper per part, up to 6
    if not parts:
        return {}
    combine = str(data.get("combine") or "")[:200]
    steps = [f"Helper {i}: {p}" for i, p in enumerate(parts, 1)] + ["Join the helpers' answers and finish"]
    ctx.on_plan(steps)
    text, notes = run_helpers(ctx, state, parts)
    out: dict[str, Any] = {"plan": steps, "helper_parts": parts, "notes": (state.get("notes") or []) + notes}
    out.update(_record(ctx, state, {"tool": "delegate", "args": {"tasks": parts},
                                    "why": "The task has separate parts: one helper agent for each part",
                                    "result": text, "ok": bool(notes), "url": ctx.browser.url}))
    out["feedback"] = SP.join_hint(out["step_count"], parts, SP.failed_parts(parts, notes), combine)
    return out


MILESTONE = re.compile(r"(Added to (?:your |the )?(?:cart|basket|bag|trolley)\b[^|]{0,120}|Message sent[^|]{0,80}|"
                       r"Order (?:placed|confirmed)[^|]{0,80}|Booking confirmed[^|]{0,80}|Thank you for[^|]{0,80}|"
                       r"\"[^\"]{1,60}\" is now inside \"[^\"]{1,60}\")", re.I)


def _done_so_far(state: AgentState) -> list[str]:
    """Progress ledger (Magentic-One style): actions that really happened in this task, from all steps, not only
    the recent ones. Eval: the agent added the right laptop at step 10, compared again for 30 steps, and the checker
    (which saw only the last 14 steps) then said there was no evidence of the cart."""
    out = []
    for s in state.get("steps") or []:
        if s.get("tool") in META_TOOLS or not s.get("ok", True):
            continue
        for m in MILESTONE.finditer(str(s.get("result") or "")):
            line = f"step {s.get('n')}: {m.group(0).strip().rstrip('.')}"
            if not any(m.group(0).strip().rstrip('.') in o for o in out):
                out.append(line)
    return out[-8:]


READ_TOOLS = ("extract", "read_table")
LIST_GOES_ON = "This list goes on"


def _shortened_real_link(state: AgentState, url: str) -> bool:
    """A long real link cut with "..." or "…" (local 6 Dec: the person's own noon link with its utm_ part, written as
    noon.com/egypt-en/…, was refused 6 times as made up). Real when the part before the dots starts a link from the
    task or the steps, and it is longer than the site's home page."""
    m = re.match(r"(https?://[^\s…]+?)(?:\.{3}|…)", url.replace("‑", "-"))
    if not m:
        return False
    head = m.group(1)
    if urlparse(head).path.strip("/") == "":
        return False
    seen = " ".join([state.get("task") or ""] + [f"{s.get('url') or ''} {s.get('result') or ''}"
                                                  for s in state.get("steps") or []])
    return any(u.startswith(head) for u in re.findall(r"https?://[^\s'\"<>)`]+", seen))


def _has_data(step: dict) -> bool:
    """A read that found something. Local 6 Dec (mirrors): 8 empty "Nothing found" reads of Wikipedia pushed the real
    amazon.eg list out of PAGES YOU ALREADY READ, and the answer listed 2 mirrors the page never showed."""
    res = str(step.get("result") or "")
    return bool(res) and not re.match(r"From \S+(?: \([^)]*\))?:\s*Nothing found", res)


def _pages_read(state: AgentState, keep: int = 6, cap: int = 1800) -> str:
    """Every list the agent already extracted, in full, so it never has to open a page again to remember it.
    Eval 24 Nov: older results were cut to 300 characters, so after reading page 1 and page 2 the agent no longer
    saw page 1's table, went back "to make sure", then to page 2 again, ~30 times (41 steps, 350k tokens)."""
    steps = state.get("steps") or []
    latest: dict[tuple, dict] = {}
    for s in steps:
        if s.get("tool") in READ_TOOLS and s.get("ok", True) and _has_data(s):
            args = s.get("args") or {}
            latest[(s.get("url") or "", str(args.get("question") or args.get("what") or ""))] = s
    if not latest:
        return ""
    last_n = steps[-1].get("n") if steps else None
    # At most the 2 newest reads of one page (24 Nov, amazon.sa: 6 extracts of one result page with slightly
    # different questions filled every slot with near copies, ~10k characters on every step).
    per_url: dict[str, list[dict]] = {}
    for s in sorted(latest.values(), key=lambda s: s.get("n") or 0):
        per_url.setdefault(s.get("url") or "", []).append(s)
    entries = sorted((s for group in per_url.values() for s in group[-2:]), key=lambda s: s.get("n") or 0)[-keep:]
    blocks, urls = [], []
    for s in entries:
        res = str(s.get("result") or "")
        goes_on = LIST_GOES_ON in res
        res = res.split("\n" + LIST_GOES_ON)[0].split("\nIf the page does show a list")[0].strip()
        urls.append(s.get("url") or "")
        tag = ("the list goes on: there is a Next / Show more page after this one" if goes_on
               else "no Next / Show more here: the end of this list")
        body = "(shown in full below as the LAST RESULT)" if s.get("n") == last_n else (
            res[:cap] + (" ..." if len(res) > cap else ""))
        blocks.append(f"[step {s.get('n')}] {s.get('url')} ({tag}):\n{body}")
    out = ("PAGES YOU ALREADY READ (real results, kept in full; a 'cheapest' or 'best' inside one result is for THAT "
           "page only: compare across all of them). Never open these pages again just to re-read them. If together "
           "they answer the task, note the answer and call finish now (or do the task's action).\n"
           + "\n".join(blocks))
    cur = state.get("current_url") or ""
    if steps and steps[-1].get("tool") not in READ_TOOLS and cur in urls:
        out += (f"\nYou are back on {cur}, a page you already read above: use what you read; do not extract it "
                "again unless the page has changed.")
    return out


# Steps that only move around or look: they never change what a page lists.
_LOOK_ONLY = {"go_to", "back", "switch_tab", "find_in_page", "scroll", "note", "read_page", "look", "extract",
              "read_table", "hover", "check", "reflect", "recall", "model"}


def _read_before(state: AgentState, url: str, question: str) -> int | None:
    """The step that already extracted the same thing from this page, if nothing on the page changed since."""
    steps = state.get("steps") or []
    q = _norm_text(question)
    for i in range(len(steps) - 1, -1, -1):
        s = steps[i]
        if (s.get("tool") == "extract" and s.get("ok", True) and s.get("url") == url
                and _norm_text(str((s.get("args") or {}).get("question") or "")) == q):
            if "Nothing found" in str(s.get("result") or "")[:400]:   # the page may still have been loading
                return None
            later = [t for t in steps[i + 1:] if t.get("url") == url]
            changed = any(_grew(t) for t in later) or any(t.get("tool") not in _LOOK_ONLY and not (
                t.get("tool") == "click" and str(t.get("result") or "").startswith("Now at")) for t in later) or any(
                t.get("tool") == "check" and "was just reloaded" in str(t.get("result") or "") for t in later)
            return None if changed or _reloaded(state, i, url) else s.get("n")
    return None


def _grew(step: dict) -> bool:
    """A scroll that loaded more items (an infinite list): the page has new content to read."""
    return step.get("tool") == "scroll" and GREW_MARK in str(step.get("result") or "")


TEXT_READS = {"read_page", "find_in_page", "extract", "read_table"}
IMAGE_ADDRESS = re.compile(r"\.(jpe?g|png|gif|webp|svg|bmp)(\?|#|$)|#/media/", re.I)
LOOK_NOW = ("This task is about what a picture shows: page text and image addresses cannot show it. Call look now "
            "with your question (it sees the page as shown, pictures included); open the page with the picture "
            "first if it is not on screen.")


OPENED_LOOK = "Vision (only this picture"   # in a click result: the opened picture was looked at in code


def _looked(state: AgentState) -> bool:
    return any(s.get("ok", True) and (s.get("tool") == "look" or (
        s.get("tool") == "click" and OPENED_LOOK in str(s.get("result") or ""))) for s in state.get("steps") or [])


def _picture_name(url: str) -> str:
    """The file name of an opened picture: 'File:Al_Deir_Petra.JPG' from a Wikipedia viewer address, else the last
    part of the address."""
    url = unquote(url or "")
    m = re.search(r"#/media/([^?#]+)", url)
    if m:
        return m.group(1)
    return url.split("?", 1)[0].split("#", 1)[0].rstrip("/").rsplit("/", 1)[-1] or url


PLACE = re.compile(r"It is picture (\d+) of (\d+) on the page")


def _place_text(place: tuple[int, int]) -> str:
    i, n = place
    top = (" (the first picture: the main photo at the top of the page; answer about this one when the task asks "
           "for the main/top/first picture)") if i == 1 else " (not the first one: the main photo at the top is picture 1)"
    return f"It is picture {i} of {n} on the page{top}."


def _look_at_opened_picture(ctx: "Ctx", state: AgentState) -> tuple[str, int]:
    """After a click opened a picture (an image viewer or an image address) in a task about what a picture shows:
    look at that picture in code. Host eval 3 Dec (WAQ-98): the click opened Al_Deir_Petra.JPG (the Monastery) and
    was told to look; the agent went back instead, looked at the whole article and answered "the Treasury"."""
    shot = ctx.browser.picture_shot(wait_ms=8000)   # eval 3 Dec: Wikipedia's viewer needed more than 3 s
    if not shot:
        return "", 0
    # The task is NOT sent: its place name made the model name the famous sight instead of the one it saw.
    language = "Arabic" if re.search(r"[؀-ۿ]",state.get("task") or "") else "English"
    seen, tokens = vision.look(ctx.llm, shot, language, prompt=vision.DESCRIBE_PROMPT)
    name = _picture_name(ctx.browser.url)
    return (f" This opened the picture {name}. {OPENED_LOOK}, looked at for you): {seen}\n"
            f"WHAT it is comes from the file name \"{name}\" (people name files after what they show), not from your "
            "memory of the place. If this is the picture the task asks about (for 'the main photo' / 'the top "
            "picture': the first picture of the article), answer now: say what the file name names, plus what is "
            "seen above. Do not name another subject (not the most famous one, not one from a caption elsewhere), "
            "and do not open other pictures."), tokens


# A country named in the task, and the shop sites made for it. Local 6 Dec: "Search amazon.com ... best 3 options in
# egypt" spent 25 of 37 steps trying to set Egypt as the delivery country on amazon.com (it has no such option) and
# never read the 602 results.
COUNTRY_SHOPS = (
    (re.compile(r"\begypt|\bcairo|مصر|القاهرة", re.I), "Egypt", "https://www.amazon.eg", "https://www.noon.com/egypt-en/"),
    (re.compile(r"\bsaudi|\bksa\b|\briyadh|السعودية|الرياض", re.I), "Saudi Arabia", "https://www.amazon.sa",
     "https://www.noon.com/saudi-en/"),
    (re.compile(r"\buae\b|emirates|\bdubai|الإمارات|الامارات|دبي", re.I), "the UAE", "https://www.amazon.ae",
     "https://www.noon.com/uae-en/"),
)


# Services that fetch another site's page for you (readers, unblockers, page caches). Using one gets around that
# site's own rules and bot blocks, which the agent never does. Local 6 Dec: noon.com blocked the browser and the
# agent read noon through r.jina.ai.
FETCH_PROXIES = ("r.jina.ai", "s.jina.ai", "12ft.io", "removepaywall.com", "archive.ph", "archive.today", "archive.is",
                 "archive.li", "webcache.googleusercontent.com", "translate.goog", "proxysite.com", "croxyproxy.com",
                 "hide.me", "hidemyass.com", "scraperapi.com", "scrapingbee.com", "zenrows.com")


def _country_site_hint(state: AgentState, url: str) -> str:
    """Once per task: on amazon.com for a task about Egypt, Saudi Arabia or the UAE, name that country's Amazon."""
    host = (urlparse(url or "").hostname or "").lower()
    if host not in ("amazon.com", "www.amazon.com"):
        return ""
    if any("Amazon's own site for" in str(s.get("result") or "") for s in state.get("steps") or []):
        return ""
    for words, country, amazon, noon in COUNTRY_SHOPS:
        if words.search(state.get("task") or ""):
            return (f" Note: the task is about {country}. amazon.com cannot deliver there or show local prices; "
                    f"Amazon's own site for {country} is {amazon} (go_to it and search there; noon: {noon}). Do not "
                    "try to set the delivery country on amazon.com: close its location pop-up once and go on.")
    return ""

def _picture_reason(state: AgentState, name: str, raw_args: dict | None) -> str | None:
    """Before the first look in a task about what a picture shows: no image addresses, no third text read.
    MLflow issues 25 Nov (step limit, token budget): the Petra photo run clicked 7 images and read text for 40
    steps without one look; the book cover run searched "img"/"src", extracted "image src" 4 times and opened a
    made-up image address (404) before looking at step 20."""
    if not T.picture_task(state.get("task") or "") or _looked(state):
        return None
    if name == "go_to" and IMAGE_ADDRESS.search(str((raw_args or {}).get("url") or "")):
        return "Do not open image addresses. " + LOOK_NOW
    if name in TEXT_READS and sum(1 for s in state.get("steps") or [] if s.get("tool") in TEXT_READS) >= 2:
        return LOOK_NOW
    return None


REMOVED = re.compile(r"(was|were|has been|have been) (removed|deleted) from|removed from (your )?(cart|basket|bag)|"
                     r"تم\s+(حذف|إزالة)|تمت\s+(إزالة|الإزالة)|(حذف|أزيل)\w*\s+من\s+(عربة|سلة|السلة)", re.I)


def _whole_page_read(state: AgentState, url: str) -> int | None:
    """The step that read this whole page's text (extract, or read_page of a 1-part page), if nothing on the page
    changed since. Live amazon.eg, 25 Nov: after extract had read the whole results page, the agent scrolled 4
    times to "see" it, which shows nothing new."""
    steps = state.get("steps") or []
    for i in range(len(steps) - 1, -1, -1):
        s = steps[i]
        if s.get("url") != url:
            continue
        res = str(s.get("result") or "")
        whole = s.get("ok", True) and ((s.get("tool") == "extract" and res.startswith("From ") and "only its first"
                                        not in res[:300]) or (s.get("tool") == "read_page" and " part 1 of 1 " in res[:60]))
        if whole:
            return s.get("n")
        if s.get("tool") not in _LOOK_ONLY or _grew(s):
            return None
    return None


def _reloaded(state: AgentState, i: int, url: str) -> bool:
    """The agent opened this page again while already on it (a reload) after step index i, in a task about new
    things (messages, an inbox, "anything new?"): new content may have come. Bug found 24 Nov: the "nothing new"
    check tells the agent to reload the chat and read it again, and the read was refused as "already read"."""
    if not (state.get("second_look") or ABOUT_NEW.search(state.get("task") or "")):
        return False
    steps = state.get("steps") or []
    for j in range(i + 1, len(steps)):
        t = steps[j]
        if t.get("url") != url or not t.get("ok", True) or steps[j - 1].get("url") != url:
            continue
        if t.get("tool") == "go_to" or (t.get("tool") == "click" and str(t.get("result") or "").startswith("Now at")):
            return True
    return False


def _render(state: AgentState, snap_text: str, max_steps: int | None = None) -> str:
    parts = [f"TASK: {state['task']}", _language_line(state), _today_line()]
    if state.get("history"):
        parts.append("EARLIER IN THIS CHAT (for follow-up questions; \"work so far\" is what an earlier message already "
                     "did: when this message goes on with it, start from there and never ask again for an answer "
                     "listed there):\n" + "\n".join(
            f"- Q: {h['request']}\n  A: {(h.get('answer') or '')[:600]}" + (f"\n  {h['work'][:900]}" if h.get("work") else "")
            for h in state["history"]))
    if state.get("chat_page"):
        parts.append(f"This task started at {state['chat_page']}. " + CHAT_PAGE)
    if state.get("lessons"):
        parts.append("LESSONS FROM EARLIER TASKS:\n" + "\n".join(f"- {l}" for l in state["lessons"]))
    parts.append("PLAN:\n" + "\n".join(f"{i + 1}. {p}" for i, p in enumerate(state.get("plan") or [])))
    if state.get("notes"):
        parts.append("NOTES:\n" + "\n".join(f"- {n['fact']} (source: {n['source']})" for n in state["notes"]))
    answers = _answers(state)
    if answers:
        parts.append("THE PERSON ALREADY ANSWERED (never ask these again; act on the answers):\n" + "\n".join(
            f"- step {n}: you asked \"{q[:300]}{'...' if len(q) > 300 else ''}\" -> they answered \"{a}\""
            for n, q, a in answers[-6:]))
    done = _done_so_far(state)
    if done:
        parts.append("DONE SO FAR (this really happened; never do it again):\n" + "\n".join(f"- {d}" for d in done) +
                     "\nIf this completes the task's action, the next step is finish (a cart: check it once, then "
                     "finish with the item, its price, why it fits, and the other options from your results).")
    recent = (state.get("steps") or [])[-RECENT_STEPS:]
    read = _pages_read(state)
    if read:
        parts.append(read)
    if recent:
        lines = []
        for s in recent:
            if s.get("tool") in ("recall",):
                continue
            args = {k: v for k, v in (s.get("args") or {}).items() if k != "why"}
            res = (s.get("result") or "").replace("\n", " ")
            res = res[:300] + ("..." if len(res) > 300 else "")
            if s.get("tool") == "ask_user":
                # The whole question: cut to 160 characters, "yes" lost what it said yes to (live run: the agent
                # asked for approval of its drafted reply 6 times and never sent it).
                q = str(args.get("question") or "").replace("\n", " ")
                lines.append(f"{s['n']}. ask_user \"{q[:900]}\" -> {'' if s.get('ok', True) else 'ERROR: '}{res}")
                continue
            lines.append(f"{s['n']}. {s.get('tool')} {json.dumps(args, ensure_ascii=False)[:160]} -> "
                         f"{'' if s.get('ok', True) else 'ERROR: '}{res}")
        if lines:
            parts.append("RECENT STEPS:\n" + "\n".join(lines))
    # The newest real step: a refusal or a reflect after a read must not hide that read's full result. Local 6 Dec:
    # after "read_page part 1" was refused, the page text was gone from view and the agent read it again and again.
    last = next((s for s in reversed(recent) if s.get("tool") not in META_TOOLS
                 and not str(s.get("result") or "").startswith("Refused")), None)
    if last and last.get("tool") in FULL_RESULT and last.get("ok"):
        whole = 12000 if _reads_file(last) else 6500   # all of a dense image's text (a cheat sheet: ~9k characters)
        parts.append(f"LAST {last['tool']} RESULT (full):\n<page>\n" + (last.get("result") or "")[:whole] + "\n</page>")
    if state.get("feedback"):
        parts.append("IMPORTANT FEEDBACK: " + state["feedback"])
    told = state.get("told") or []
    if told:
        now_n = state.get("step_count", 0)
        lines = []
        for t in told[-12:]:
            when = "NOW" if t["n"] == now_n else f"after step {t['n']}"
            lines.append(f"- {when}: \"{_said_text(t['text'], 1200)}\"")
        parts.append("THE PERSON SAID DURING THE TASK (oldest first). Lines marked NOW were just said: do what they "
                     "say with your next step, before the plan; then continue the task with it in mind:\n" +
                     "\n".join(lines))
    used, limit = state.get("step_count", 0), max_steps or settings.max_steps
    parts.append(f"Steps used: {used} of {limit}." + (" Finish soon with what you have." if used > limit * 0.75 else ""))
    if _final_stretch(state, limit):
        parts.append("FINAL STEPS: you are almost out of steps. Browsing is over. Note the facts you saw in the steps "
                     "above if they are not noted yet, then call finish with the best answer from what you found, and "
                     "say clearly what is missing. Only note, finish and give_up are available now.")
    parts.append("CURRENT PAGE:\n<page>\n" + snap_text + "\n</page>")
    parts.append("Call exactly one tool now.")
    return "\n\n".join(parts)


def decide(state: AgentState, config) -> dict:
    """Before each step: wait while the person has paused the task, and take what they said since the last step."""
    ctx = _ctx(config)
    extra: dict = {}
    paused = ctx.wait_if_paused()
    if paused > 0:   # paused time does not use up the time limit
        extra["started"] = state.get("started", time.time()) + paused
    extra.update(_take_words(state, ctx))
    out = _decide({**state, **extra}, config)
    return {**extra, **out}


# "Go ahead" after a "no" (teammate's notes 16 Dec: after a decline, a later go-ahead was refused and the job ended)
GO_AHEAD = re.compile(r"\b(go ahead|do it|ok do it|yes do it|you can|approve[ds]?|i approve|it'?s fine|that'?s fine|"
                      r"proceed|continue)\b|(كمل|كمّل|سوها|سوّها|اعتمد|موافق|أوافق|اوافق|نفذ|نفّذ|عادي سوه|خلاص سو)",
                      re.I)
NO_AFTER = re.compile(r"\b(don'?t|do not|never|not)\b|لا ت|ما أبي|ما ابي|مابي", re.I)


def _take_words(state: AgentState, ctx: Ctx) -> dict:
    """What the person said since the last look: shown as steps, kept in `told`. A clear later "go ahead" lifts the
    steps they declined before."""
    said = [t.strip() for t in ctx.take_instructions() if t and t.strip()]
    if not said:
        return {}
    n = state.get("step_count", 0)
    from webagent.followup import plain
    for t in said:   # the step shows the person's own words; the agent keeps the "ALSO DO" mark in `told`
        ctx.on_step({"n": n, "tool": "person", "args": {}, "why": "", "result": plain(t), "ok": True,
                     "url": ctx.browser.url})
    extra: dict = {"told": ((state.get("told") or []) + [{"n": n, "text": t} for t in said])[-20:]}
    if state.get("rejected") and any(GO_AHEAD.search(t) and not NO_AFTER.search(t) for t in said):
        log.info("The person said to go ahead after a no: the declined steps may be tried again.")
        extra.update(rejected=[], repeat_rejects=0)
    return extra


def _decide(state: AgentState, config) -> dict:
    ctx = _ctx(config)
    if ctx.is_cancelled():
        return {"status": "cancelled", "answer": "Cancelled by the person.", "pending": None}
    limit = _step_limit(ctx, state)
    if state.get("step_count", 0) >= limit:
        last = None if state.get("salvaged") else _salvage(ctx, state)
        if last:
            return {**last, "pending": None}
        return {"status": "failed", "pending": None,
                "answer": (f"توقفت بعد {limit} خطوة دون إنهاء المهمة. " if _arabic(state) else
                           f"Stopped after {limit} steps without finishing. ") + _notes_summary(state)}
    if time.time() - state.get("started", time.time()) > ctx.max_seconds:
        return {"status": "failed", "pending": None,
                "answer": (f"توقفت بعد {ctx.max_seconds // 60} دقيقة دون إنهاء المهمة. " if _arabic(state) else
                           f"Stopped after {ctx.max_seconds // 60} minutes without finishing. ") + _notes_summary(state)}

    browser = ctx.browser
    # After a worker restart the browser is new: go back to where the task was.
    if state.get("current_url") and browser.url in ("", "about:blank"):
        try:
            browser.goto(state["current_url"])
        except BrowserError:
            pass
    try:
        snap = browser.snapshot()
        ctx.snap = snap
        snap_text = snap.text
        cells = browser.sheet_cells() if sheet_export_url(browser.url) else None
        if cells:
            # Local 6 Dec: on a Google Sheet the page list shows only the toolbar (the grid is a drawing). The agent
            # never called a reading tool, hunted 30 steps for the "+" button and answered "I could not read any data"
            # - which the checker passed. So the cells and the SUMMARY are part of every view of a sheet.
            snap_text = (_check_text({"result": cells}, 2500) + "\n(read_table gives every row of this tab)\n\n"
                         "PAGE ELEMENTS:\n" + snap_text)
        qs = forms.questions(snap)
        if forms.is_form(qs, snap.url, _asked_words(state)):   # a form is shown as its questions (user 9 Dec: agentic, not boxes and rules)
            snap_text = forms.render(qs, [(q, a) for _, q, a in _answers(state)]) + "\n\nPAGE ELEMENTS:\n" + snap_text
        if browser.url and browser.url != "about:blank":
            ctx.seen.pop(browser.url, None)
            ctx.seen[browser.url] = snap_text[:3000]
            for el in (getattr(ctx.snap, "refs", None) or {}).values():
                href = str(el.get("href") or "")
                if href and not href.startswith(("javascript", "#", "mailto:")):
                    ctx.links.add(urljoin(browser.url, href))
            while len(ctx.seen) > 8:
                ctx.seen.pop(next(iter(ctx.seen)))
    except BrowserError as exc:
        ctx.snap = None
        snap_text = f"(Could not read the page: {exc})"
    if browser.url in ("", "about:blank"):
        snap_text = "(Empty tab. Use web_search or go_to to start.)"
    desk = ctx.env.desktop
    last_tool = ((state.get("steps") or [{}])[-1] or {}).get("tool")
    if desk is not None and desk.windows and (browser.url in ("", "about:blank") or last_tool in T.DESKTOP):
        # Working in a desktop app: show its window instead of the (unused) browser page.
        try:
            snap_text = ("DESKTOP APP WINDOW (act on it with desktop_click / desktop_type / desktop_keys and these "
                         "d-refs; the browser tools do not work here):\n" + desk.read())
        except Exception as exc:
            snap_text = f"(Could not read the app window: {exc})"

    messages = [{"role": "system", "content": prompts.SYSTEM}, {"role": "user", "content": _render(state, snap_text, limit)}]
    only = FINAL_TOOLS if _final_stretch(state, limit) else ctx.tools_now(state)
    missing = T.missing_groups(ctx.groups_now(state), helper=ctx.helper)
    if not missing:
        only = only - {"more_tools"}
    try:
        try:
            reply = ctx.llm.chat(messages, tools=T.schemas(only, missing), tool_choice="required", max_tokens=2000,
                                 temperature=0.2)
        except LLMError as first:
            if "invalid tool call" not in str(first):
                raise
            if _is_refusal(getattr(first, "text", "")):
                return _refused(ctx, state, first.text, browser.url)
            rescued = _rescue(getattr(first, "text", ""), only, browser.url)
            if rescued:
                return rescued
            # Open models sometimes write broken JSON: ask once more at once (no step spent), more strictly.
            retry = messages + [{"role": "user", "content": _invalid_call_hint(only)}]
            reply = ctx.llm.chat(retry, tools=T.schemas(only, missing), tool_choice="required", max_tokens=2000,
                                 temperature=0.0)
    except LLMError as exc:
        if _is_refusal(getattr(exc, "text", "")):
            return _refused(ctx, state, exc.text, browser.url)
        rescued = _rescue(getattr(exc, "text", ""), only, browser.url)
        if rescued:
            return rescued
        if "invalid tool call" in str(exc):
            hint = _invalid_call_hint(only)
            wrote = re.sub(r"\s+", " ", str(getattr(exc, "text", "") or ""))[:160]
            log.warning("Invalid tool call not recovered: %s", wrote)
            return {**_record(ctx, state, {"tool": "model", "args": {}, "why": "", "result": str(exc) + " " + hint +
                                           (f" (You wrote: {wrote})" if wrote else ""),
                                           "ok": False, "url": browser.url}), "pending": None, "feedback": hint}
        return {"status": "failed", "answer": str(exc), "pending": None}
    ctx.on_tokens(reply.tokens)
    if not reply.tool_calls:
        text = (reply.text or "").strip()
        if _is_refusal(text):
            return _refused(ctx, state, text, browser.url)
        meant = _answer_from_text(text) if "finish" in only else None
        if meant:
            return _as_finish(meant, browser.url, only)
        return {**_record(ctx, state, {"tool": "model", "args": {}, "why": "", "ok": False, "url": browser.url,
                                       "result": "No tool was called" + (f": {text[:200]}" if text else ".")}),
                "pending": None, "feedback": "You must call exactly one tool (use finish to answer)."}
    call = reply.tool_calls[0]
    if (call.name == "finish" and _is_refusal(str((call.args or {}).get("answer", "")))
            and not _worked(state)):   # after real work, "sorry, I can't" ends the task honestly
        return _refused(ctx, state, str(call.args.get("answer")), browser.url)
    return {"pending": {"name": call.name, "args": call.args, "url": browser.url, "tools": sorted(only)},
            "decision": None, "current_url": browser.url}


# The model declining the whole task ("I'm sorry, but I can't help with that."), not an honest "I could not find it".
# Live, 26 Nov: an Instagram message the person asked for came back twice as this text instead of a tool call; it
# was then taken as the final answer, shown as DONE, passed by the checker once, and taught 3 lessons no step saw.
REFUSAL = re.compile(
    r"^\W*(i(?:'|’)?m sorry|i am sorry|sorry)\b[^.]{0,30}\b(can(?:'|’)?t|cannot|won(?:'|’)?t|unable to|not able to) "
    r"(help|assist|comply)|\b(can(?:'|’)?t|cannot|won(?:'|’)?t) (help|assist) (you )?with (that|this)\b|"
    r"^\W*i (can(?:'|’)?t|cannot|won(?:'|’)?t) (help|assist|comply)\b|"
    r"^\W*(عذرا|عذراً|آسف|أعتذر)[^.]{0,30}(لا أستطيع|لا يمكنني)|(لا أستطيع|لا يمكنني) (المساعدة|مساعدتك)", re.I)

REFUSAL_HINT = (
    "You replied with a refusal instead of calling a tool. This is the person's own request, done in their own browser "
    "with their own accounts. You only propose one step at a time and the code checks every step: it asks the person "
    "to approve before anything is sent, bought, posted or deleted, the person signs in themselves, and no password "
    "is ever typed. Message text the person gave you (short, playful, or in another language) is theirs to send. So "
    "call the first tool for the task now. Only if the task itself would harm someone (threats, harassment, fraud), "
    "call give_up and say why.")


def _is_refusal(text: str | None) -> bool:
    return bool(text) and len(text) < 400 and bool(REFUSAL.search(text.strip()))


def _worked(state: AgentState) -> bool:
    """Any real step so far (a page opened, read or used), not just the agent's own bookkeeping."""
    return any(s.get("tool") not in META_TOOLS | FINAL_TOOLS for s in state.get("steps") or [])


def _refused(ctx: "Ctx", state: AgentState, text: str, url: str) -> dict:
    """The model declined the task. The first time, say how the safety checks work and ask once more (one step);
    the second time, stop honestly as failed: never DONE, never checked as an answer, no lessons."""
    said = re.sub(r"\s+", " ", text or "").strip()[:200]
    log.warning("The model declined the task: %s", said)
    if state.get("model_refused"):
        answer = guard.refusal_text(text or "", state.get("task") or "")   # clean words, never raw JSON
        return {**_record(ctx, state, {"tool": "model", "args": {}, "why": "", "ok": False, "url": url,
                                       "result": f"The model declined again: {said}"}),
                "status": "failed", "answer": answer, "pending": None}
    return {**_record(ctx, state, {"tool": "model", "args": {}, "why": "", "ok": False, "url": url,
                                   "result": f"The model declined: {said}. Asked once more, with how the safety "
                                             "checks work."}),
            "pending": None, "feedback": REFUSAL_HINT, "model_refused": True}


_PLAN_TALK = re.compile(r"^\W*(i will|i'll|i need|i should|let me|let's|next|now i|first|to answer|we need|"
                        r"سأ|سوف|دعني|أحتاج|يجب أن)", re.I)


def _answer_from_text(text: str) -> tuple[str, list[str]] | None:
    """The final answer the model wrote as plain text instead of calling finish (live Wikipedia run, 25 Nov: a
    markdown answer, and {"name": "note", "arguments": <the answer as prose>}, each refused as an invalid tool call
    and a step lost). Returns (answer, sources), or None when the text is not an answer (a plan, a broken call)."""
    text = (text or "").strip()
    m = re.search(r'"arguments"\s*:\s*(?!\{)"?(.+?)"?\s*\}?\s*$', text, re.S)
    if m:
        text = m.group(1).strip()
    bare = re.match(r'\s*\{\s*"answer"\s*:\s*"((?:[^"\\]|\\.)*)', text, re.S)
    if bare:
        # {"answer": "..."} with no tool name (live cart check, 25 Nov: twice, each lost as an invalid call)
        try:
            text = json.loads('"' + bare.group(1) + '"')
        except ValueError:
            text = bare.group(1)
    elif text.startswith(("{", "[")) or "functions." in text or "to=" in text:
        return None
    sources = re.findall(r"https?://[^\s\]】)\"']+", text)
    answer = re.sub(r"【[^】]*】", "", text)
    answer = re.sub(r"\*\*|__", "", answer).strip()
    answer = re.sub(r"^\W*(answer|final answer|الإجابة|الجواب)\s*[:：]\s*", "", answer, flags=re.I).strip()
    if len(answer) < 15 or _PLAN_TALK.match(answer) or _is_refusal(answer):
        return None
    return answer, sources


def _rescue(text: str, only: set[str], url: str) -> dict | None:
    """What the model meant by a tool call Groq refused. Groq checks the call against the tools offered at this step;
    a call to another known tool (another group, or a browsing tool in the last steps) comes back as "invalid" with
    no reason. Rebuilt against ALL tools, it goes to the gate, which runs it (harmless groups) or says why not."""
    if not text:
        return None
    call = recover_tool_call(text, set(T.TOOLS))
    if call:
        log.info("Rebuilt a refused tool call: %s", call.name)
        return {"pending": {"name": call.name, "args": call.args, "url": url, "tools": sorted(only)},
                "decision": None, "current_url": url}
    meant = _answer_from_text(text) if "finish" in only else None
    return _as_finish(meant, url, only) if meant else None


def _as_finish(meant: tuple[str, list[str]], url: str, only: set[str]) -> dict:
    answer, sources = meant
    log.info("The model wrote its answer as text: treated as finish (the checker still checks it).")
    return {"pending": {"name": "finish", "url": url, "tools": sorted(only),
                        "args": {"answer": answer, "sources": sources or ([url] if url.startswith("http") else []),
                                 "why": "The model wrote its final answer as text instead of calling finish"}},
            "decision": None, "current_url": url}


def _invalid_call_hint(offered: set[str]) -> str:
    """What to say after a tool call Groq refused. In the last steps only note / finish / give_up are offered, and a
    call to any other tool is refused as "invalid". Eval 24 Nov (amazon.sa): told "invalid JSON", the agent tried
    click and find_in_page 3 more times and ran out of steps without an answer."""
    if set(offered) <= FINAL_TOOLS:
        return ("You are out of browsing steps: only note, finish and give_up work now (click, find_in_page and the "
                "other browsing tools are switched off). Call finish now with the best answer from your notes and the "
                "pages you read, and say what is missing.")
    return "Your last tool call was not valid. Call exactly one tool from the list, with short, valid JSON arguments."


def _arabic(state: AgentState) -> bool:
    """The person wrote the task in Arabic: the system's own messages to them are in Arabic too."""
    return len(re.findall(r"[ء-ي]", state.get("task") or "")) >= 3


def _language_line(state: dict) -> str:
    """The language to write in, decided in code from the task's letters. The model was left to judge "the language
    of the TASK" and got it wrong (hosted 12 Dec: "Start a conversation with someone who speaks Arabic" got an Arabic
    plan and Arabic step notes, while the person wrote, and the voice spoke, English)."""
    if _arabic(state):
        return ("LANGUAGE: the TASK is written in Arabic: write the plan, your why, questions and the answer in "
                "Arabic.")
    from webagent.outcome import is_arabizi
    if is_arabizi(state.get("task") or ""):
        return ("LANGUAGE: the TASK is written in Arabizi: Arabic in Latin letters with numbers for sounds (7 = ح, "
                "3 = ع, 2 = ء, 5 = خ, 9 = ق; \"shu a7san\" = شو أحسن \"what is the best\", \"ta7t\" = تحت \"under\", "
                "\"7otli\" = حطلي \"put for me\", \"b\" = ب \"in\"). Read it as Arabic and understand it fully. Write the "
                "plan, your why, questions and the answer in English, as the person wrote in Latin letters; an English "
                "(or Arabic) answer is in the right language, never a language problem. Search the web in English.")
    return ("LANGUAGE: the TASK is written in English: write the plan, your why, questions and the answer in English. "
            "A language named inside the task (\"someone who speaks Arabic\", \"translate to French\") is what the "
            "task is about, not the language to write in; only text you type on the site for the person may be in it.")


def _answer_language_line(state: dict) -> str:
    """For the checker: only the language the answer must be in. Local 13 Dec: the checker read the agent's language
    line ("write the plan, your why, questions and the answer in English") as content the answer must have, failed a
    right table for "lacking the plan, the why and clarifying questions", and the agent then wrote them into it."""
    from webagent.outcome import _language
    return (f"ANSWER LANGUAGE: {_language(state.get('task') or '')}. This is only about the language: the answer needs "
            "no plan, no why and no questions.")


def distinct_notes(notes: list[dict]) -> list[dict]:
    """Notes without repeats: the same fact noted twice, or once more with a few words added (hosted 15 Dec: the
    answer listed the same paper twice). The longer one is kept, in the place of the first."""
    def key(n: dict) -> str:
        return re.sub(r"[\W_]+", " ", str(n.get("fact") or "")).strip().lower()
    out: list[dict] = []
    for n in notes:
        k = key(n)
        same = next((i for i, o in enumerate(out) if o.get("source") == n.get("source")
                     and (key(o).startswith(k) or k.startswith(key(o)))), None)
        if same is None:
            out.append(n)
        elif len(k) > len(key(out[same])):
            out[same] = n
    return out


def _notes_summary(state: AgentState) -> str:
    notes = distinct_notes(state.get("notes") or [])
    if not notes:
        return ""
    return ("ما تم العثور عليه حتى الآن: " if _arabic(state) else "What was found so far: ") + "; ".join(f"{n['fact']} ({n['source']})" for n in notes[-6:])


YES = re.compile(r"^\W*(yes|yeah|yep|yup|ok|okay|sure|approve[ds]?|i approve|go ahead|send( it)?|do it|confirm(ed)?|"
                 r"agreed?|correct|right|fine|good|perfect|نعم|ايوه|أيوه|ايوا|أجل|اجل|موافق|موافقة|أوافق|اوافق|تمام|"
                 r"اوكي|أوكي|حسنا|حسناً|أكيد|اكيد|طيب|ماشي|أرسلها|ارسلها|أرسله|ارسله|أرسل|ارسل|نفذ|نفّذ|تابع)\b", re.I)
# "لا" only as its own word: as a bare substring it also matched inside other words.
NOT_YES = re.compile(r"\b(no|not|don'?t|do not|never|wait|stop|change|instead|but|لا|لأ|ليس|لكن|بس|انتظر|توقف|"
                     r"غير|غيّر|عدّل|عدل|بدل|بدلا|بدلاً|مش|ما تبعث|لا ترسل)\b", re.I)


# A rejection note that asks for a change to this action ("write عمان as amman", "use my work email instead"),
# not a reason to stop ("too expensive", "no"). User 13 Dec.
CHANGE = re.compile(r"\b(write|type|put|enter|fill|use|change|make it|instead|rather|replace|correct|fix|spell|select|"
                    r"choose|pick|in english|in arabic)\b|(اكتب|اكتبها|اكتبه|حط|ضع|استخدم|استعمل|غير|غيّر|بدل|عدل|"
                    r"عدّل|اختار|اختر|بالانجليزي|بالإنجليزي|بالعربي)", re.I)


def is_change_request(note: str) -> bool:
    note = (note or "").strip()
    return bool(note) and bool(CHANGE.search(note)) and not note.startswith(
        ("Approved", "No decision was made", "This is a scheduled run", "You are a helper"))


def _answers(state: AgentState) -> list[tuple[int, str, str]]:
    """(step, question, answer) for every question the person answered in this task."""
    out = []
    for s in state.get("steps") or []:
        if s.get("tool") == "ask_user" and s.get("ok", True):
            res = str(s.get("result") or "")
            said = res.split(":", 1)[1] if ":" in res else ""
            if res.startswith("The person answered:") and re.search(r"https?://", said) and not re.sub(
                    r"https?://\S+", "", said).strip(" .,،:;-\n\t") and all(
                    u.rstrip(".,") in (state.get("task") or "") for u in re.findall(r"https?://\S+", said)):
                continue   # local 8 Dec: only the task's own link again is no answer (the agent gave up on it)
            if res.startswith("The person answered:"):
                out.append((s.get("n"), str((s.get("args") or {}).get("question") or ""),
                            res.split(":", 1)[1].strip()[:300]))
    return out


def _is_yes(answer: str) -> bool:
    return bool(YES.search(answer or "")) and not NOT_YES.search(answer or "")


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", (text or "").lower()) if len(w) > 2}


CONFIRM_ASK = re.compile(r"\b(?:please confirm|confirm (?:the|your|that|each)|does (?:that|this) mean|do you mean|is (?:that|this) "
                         r"(?:correct|right)|reply (?:with )?[\"']?yes[\"']? if|to make sure)\b|هل تقصد|يعني إن|يعني ان|أكد|اكد|"
                         r"للتأكيد|صح كذا", re.I)
NUMBERED = re.compile(r"(?m)^\s*\d+[.)]\s")


def _confirms_a_clear_answer(state: AgentState, question: str) -> str | None:
    """Local 8 Dec (form, 9 yes/no questions): the person answered "first four questions yes, and the remaining
    questions no"; the agent listed all nine questions again and asked them to confirm. A short answer like that is
    clear: the agent applies it. Only a truly unclear point may be asked, in one short line."""
    if not _answers(state) or not CONFIRM_ASK.search(question):
        return None
    if len(NUMBERED.findall(question)) < 3 and len(question) < 300:
        return None
    return ("Do not list everything again to confirm: the person's answer is clear enough. Apply it yourself, in "
            "order (\"first four yes, the rest no\" = 1-4 yes, all others no; \"all yes\" = every one yes) and go on. "
            "If one point is truly unclear, ask only about that point, in one short friendly line.")


def _asked_before(state: AgentState, question: str, snap=None) -> str | None:
    """Refuse a question the person already answered (same question in other words)."""
    new = _words(question)
    if not new:
        return None
    slots = form_slots(snap) if snap is not None else []
    field = asked_field(slots, question) if slots else ""
    for n, q, a in reversed(_answers(state)):
        old = _words(q)
        # Local 9 Dec: "Please provide your Birthday for the form" was refused 15 times as a repeat of "Please
        # provide your Email Address for the form" (same frame words) and the job failed. Two questions about two
        # different fields of the form are never the same question.
        if field and (other := asked_field(slots, q)) and other != field:
            continue
        if old and len(new & old) / len(new | old) >= 0.5:
            # Local 7 Dec (form): the person gave 2 of 6 fields; asking for "the remaining" 4 was refused as a repeat
            # and the agent gave up. A narrower question about things the answer did not cover is a follow-up.
            if (len(new) < len(old) or FOLLOW_UP.search(question)) and len(new & _words(a)) <= 0.2 * len(new):
                continue
            # Local 8 Dec: to "what's your marital status? (Single, Married, ...)" the person said "2004". The agent
            # wanted to ask again; this refusal made it type "2004" as the years of experience. An answer that does
            # not fit may be asked about once more (not a yes: those repeat approval questions).
            latest = _answers(state)[-1][0] == n
            times = sum(1 for _, q2, _ in _answers(state) if _words(q2) and
                        len(new & _words(q2)) / len(new | _words(q2)) >= 0.5)
            one_field = not re.search(r"(?m)^\s*\d+[.)]\s", question) and len(question) <= 260
            if latest and times < 2 and one_field and not _is_yes(a):
                return None
            # Local 9 Dec: to "How comfortable were you with the language?" the person said "good" (no such option).
            # The fill was refused ("never gave this value: ask the person") and the question to ask was refused
            # here ("good" read as a yes): the two rules blocked each other until the steps ran out. When a fill was
            # refused after this answer, asking about that field once more is what the refusal asked for.
            refused_after = any(int(s.get("n") or 0) > int(n or 0) and MADE_UP_VALUE in str(s.get("result") or "")
                                for s in state.get("steps") or [])
            if refused_after and times < 3 and one_field:
                return None
            follow = (" They said yes: do it now. If it was a message to send, type exactly that text in the message "
                      "box and send it; the system does not ask again for the text the person approved."
                      if _is_yes(a) else " Act on that answer.")
            return (f"You already asked this at step {n} and the person answered: \"{a}\". Never ask it again."
                    + follow)
    return None


def _field_names(refs: dict) -> dict[str, set[str]]:
    """Each field's words to know it by: its label, and for a choice group its options too."""
    out: dict[str, set[str]] = {}
    for e in refs.values():
        role = str(e.get("role", ""))
        if not role.startswith(FIELD_ROLES):
            continue
        label = str(e.get("group") or e.get("name") or "").strip().lower()
        if len(label) < 3:
            continue
        out.setdefault(label, {label})
        if e.get("group") and role in CHOICE_ROLES and len(str(e.get("name") or "").strip()) >= 3:
            out[label].add(str(e["name"]).strip().lower())
    return out


_SLOT_TYPES = {"email": "email", "tel": "phone", "number": "number", "date": "date", "datetime-local": "date",
               "month": "date"}
_SLOT_WORDS = (("email", re.compile(r"e-?mail|بريد|ايميل|إيميل", re.I)),
               ("phone", re.compile(r"phone|mobile|whats ?app|جوال|هاتف|موبايل|تلفون", re.I)),
               ("date", re.compile(r"\bdate\b|birth|born|\bdob\b|تاريخ|ميلاد|مواليد", re.I)),
               ("number", re.compile(r"\bhow (?:many|much|old)\b|\bage\b|years? of|عمر|عدد|سنوات", re.I)))


def form_slots(snap) -> list[dict]:
    """The form on the page as Siri-style slots (Apple's resolve step: each parameter has one status), in page order:
    {field, type, status, value?, choices?}. status: "success" (it has a value), "needs_value" (empty) or
    "needs_choice" (an empty group of five choices or fewer, said aloud as a list). type: email, phone, date, number,
    choice or text, from the field itself (its input type first, then its label), not from the question's words."""
    refs = getattr(snap, "refs", None) or {}
    slots: dict[str, dict] = {}
    for e in refs.values():
        role = str(e.get("role") or "")
        if e.get("disabled") or not role.startswith(FIELD_ROLES) or role.startswith("input:password") or e.get("in_group"):
            continue
        label = forms.label_of(e)
        if len(label) < 2:
            continue
        if role in CHOICE_ROLES and e.get("group"):
            s = slots.setdefault(label, {"field": label, "type": "choice", "choices": [], "value": ""})
            name = str(e.get("name") or "").strip()
            if name and name not in s["choices"]:
                s["choices"].append(name)
            if e.get("checked"):
                s["value"] = ", ".join(x for x in (s["value"], name) if x)
            continue
        if role.startswith("input:") and str(e.get("type") or role.split(":", 1)[1]) not in TEXT_TYPES:
            continue   # buttons, files, hidden inputs
        kind = _SLOT_TYPES.get(str(e.get("type") or role.split(":", 1)[-1]), "")
        if not kind:
            kind = next((k for k, rx in _SLOT_WORDS if rx.search(label)), "choice" if role in ("select", "combobox",
                                                                                                 "listbox") else "text")
        slots.setdefault(label, {"field": label, "type": kind, "value": str(e.get("value") or "").strip()})
    out = []
    for s in slots.values():
        choices = s.pop("choices", None)
        if s["value"]:
            s["status"] = "success"
        elif choices and len(choices) <= 5:
            s["status"] = "needs_choice"
        else:
            s["status"] = "needs_value"
        if choices:
            s["choices"] = choices[:12]
        if not s["value"]:
            s.pop("value")
        out.append(s)
    return out


def asked_field(slots: list[dict], question: str) -> str:
    """The one field a question is about ("" when it names none, or several). An empty field wins over a filled one
    with the same words."""
    q = (question or "").lower()
    # Local 9 Dec: the field "What is your nationality? *" (the star marks a required field) was not found in "What
    # is your nationality? (Please type your answer)", so the guard missed it and the agent asked it a second time.
    key = lambda f: re.sub(r"[\s*?:؟.]+$", "", f.lower())[:40]
    hits = [s for s in slots if key(s["field"]) and key(s["field"]) in q
            or any(c.lower() in q for c in s.get("choices", []) if len(c) >= 4)]
    if not hits:   # "what's your email?" for the field "Email Address": a type word in both
        hits = [s for s in slots if s["type"] in ("email", "phone", "date")
                and dict(_SLOT_WORDS)[s["type"]].search(q)]
    empty = [s for s in hits if s["status"] != "success"]
    hits = empty or hits
    return hits[0]["field"] if len(hits) == 1 else ""


SIGN_IN = re.compile(r"sign ?in|log ?in|switch account|تسجيل الدخول|سجّل الدخول|سجل الدخول|تبديل الحساب", re.I)


def _sign_in_on_form(ctx: "Ctx", state: dict, ref: str) -> str:
    """Local 9 Dec: with the person's name and email answered, the agent clicked the Google Form's "Sign in to
    Google to save your progress" link instead of typing them, landed on Google's sign-in page and gave up. A form
    whose fields are on the page does not need a sign-in, unless the task asks for one."""
    snap = ctx.snap
    try:
        el = (snap.element(ref) if snap is not None and hasattr(snap, "element") else None) or {}
    except Exception:
        el = {}
    if not SIGN_IN.search(str(el.get("name") or "")) or SIGN_IN.search(state.get("task") or ""):
        return ""
    empty = [s["field"] for s in form_slots(snap) if s["status"] != "success"]
    if not empty:
        return ""
    return (f"This form's fields are on the page and do not need a sign-in: fill them instead (next: \"{empty[0]}\"). "
            "Put the person's answers into their fields (type, select or fill_form), then ask for the next one.")


def _asks_filled_field(ctx: "Ctx", question: str) -> str:
    """Siri never asks again for a parameter it already resolved (Apple: "avoid repeatedly asking for clarification
    of the same parameter"). A question about a field that already holds a value is refused, unless the agent says
    it is checking or changing it."""
    slots = form_slots(ctx.snap)
    field = asked_field(slots, question)
    slot = next((s for s in slots if s["field"] == field), None)
    if not slot or slot["status"] != "success" or re.search(
            r"change|correct|confirm|right\?|is that|still|instead|تغي|تعدي|صحيح|متأكد|بدل", question, re.I):
        return ""
    return (f"The field \"{field}\" already holds \"{slot['value'][:60]}\". Do not ask for it again: ask about the "
            "next empty field, or finish if none is left.")


def _wrong_field(ctx: "Ctx", state: dict, tool: str, args) -> str:
    """The person's last answer goes only into the field it was asked for. Local 8 Dec: "2004", said to the marital
    status question, was typed into Years of Professional Experience."""
    answers = _answers(state)
    refs = getattr(ctx.snap, "refs", None) or {}
    if not answers or not refs or tool not in ("type", "fill_form"):
        return ""
    _, q, a = answers[-1]
    pairs = ([(f.get("ref"), f.get("value")) if isinstance(f, dict) else (getattr(f, "ref", None), getattr(f, "value", None))
              for f in (getattr(args, "fields", None) or [])] if tool == "fill_form" else
             [(getattr(args, "ref", None), getattr(args, "text", None))])
    names = _field_names(refs)
    asked = {lab for lab, words in names.items() if any(w in q.lower() for w in words)}
    if not asked:
        return ""
    for ref, value in pairs:
        el = refs.get(str(ref)) or {}
        label = str(el.get("group") or el.get("name") or "").strip().lower()
        if label and label not in asked and _norm_text(str(value or "")) == _norm_text(a):
            field = next(iter(asked))
            return (f"\"{a}\" was the person's answer to your question about \"{field}\", not about \"{label}\". "
                    "Put an answer only into the field you asked about. If it does not fit that field (not one of "
                    "its choices, or a value that makes no sense there), ask again kindly in your own words and say "
                    "what you need, e.g. \"Sorry, I meant your marital status: single, married…?\".")
    return ""


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[\"'“”‘’`]", "", text or "")).strip().lower()


def _sent_text(state: AgentState, name: str, args) -> str:
    """The text an approval would send: typed with submit=true, or the last text typed before Enter / Send."""
    if name == "type":
        return args.text
    if name == "keys":   # "Hello{Enter}" sends "Hello"; a bare "{Ctrl+Enter}" sends what was typed before
        own = safety.keys_plain_text(args.text)
        if own:
            return own
    for s in reversed(state.get("steps") or []):
        if s.get("tool") in ("type", "keys") and s.get("ok", True):
            return safety.keys_plain_text(str((s.get("args") or {}).get("text") or ""))
    return ""


def _approved_in_chat(state: AgentState, name: str, args, snap: Snapshot | None = None) -> tuple[int, str] | None:
    """The person already approved sending this exact text: the agent showed it in a question and they said yes.
    Then the system does not ask a second time (the person was asked the same thing twice before). Only for the
    action that sends that text: Enter, type with submit, or a Send / Reply / Post button."""
    if name == "click":
        try:
            label = str(snap.element(args.ref).get("name") or "") if snap is not None else ""
        except BrowserError:
            label = ""
        if not re.search(r"\b(send|reply|post|comment|إرسال|ارسال|أرسل|ارسل|رد|الرد|نشر|انشر|تعليق)\b", label, re.I):
            return None
    elif name == "press":
        if args.key != "Enter":
            return None
    elif name == "keys":
        if not (safety.ENTER_KEY.search(args.text) or safety.SEND_KEYS.search(args.text)):
            return None
    elif not (name == "type" and args.submit):
        return None
    text = _norm_text(_sent_text(state, name, args))
    if len(text) < 3:
        return None
    for n, q, a in reversed(_answers(state)):
        if _is_yes(a) and text in _norm_text(q):
            return n, a
    return None


_LINK = re.compile(r"https?://\S+|www\.\S+")


def _said_text(text: str, limit: int) -> str:
    """The person's words, cut to `limit`, with every link kept (teammate's notes 16 Dec: each instruction was cut at
    500 characters and only the last 8 shown, so a link after a long text vanished)."""
    text = text or ""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    lost = [u for u in _LINK.findall(text[limit:]) if u not in cut]
    return cut + " …" + ("" if not lost else " (links: " + " ".join(lost[:5]) + ")")


def _task_with_changes(state: AgentState) -> str:
    """The task as the person wants it now: the request plus what they said while it ran (that can change it)."""
    told = state.get("told") or []
    if not told:
        return state.get("task") or ""
    said = " | ".join('"' + _said_text(t["text"], 600) + '"' for t in told[-12:])
    return ((state.get("task") or "") + "\nTHE PERSON SAID DURING THE TASK (words that start with \"ALSO DO\" add a "
            "part to the task: the answer must cover the task AND that part; other words change the task, and the "
            "newest wins): " + said)


def _asked_words(state: AgentState) -> str:
    """The person's words without web addresses: a sheet's address ends in /edit, which is not a wish to edit it."""
    return re.sub(r"https?://\S+", " ", _person_text(state))


def _person_text(state: AgentState) -> str:
    """Everything the person wrote in this task: the request, what they said while it ran, their answers, and
    earlier questions in the chat."""
    parts = [state.get("task") or ""] + [t.get("text") or "" for t in state.get("told") or []]
    parts += [str(s.get("result") or "") for s in state.get("steps") or [] if s.get("tool") == "ask_user"]
    parts += [h.get("request") or "" for h in state.get("history") or []]
    return "\n".join(parts).lower()


ADD_BUTTON = re.compile(r"\badd to (cart|basket|bag|trolley)\b|\badd\b.{0,20}\b(cart|basket)\b|"
                        r"(أضف|اضف|إضافة|اضافة)\s*(إلى|الى|ل|في)?\s*(ال|ل)?(سلة|عربة|حقيبة)", re.I)
ADDED = re.compile(r"\badded to (your |the )?(cart|basket|bag|trolley)\b|\b(cart|basket) \(\d+\)|"
                   r"(تمت|تم|أضيف|اضيف)\s*(ال)?(إضافة|اضافة)?[^.]{0,30}(السلة|العربة)", re.I)
WANTS_MORE = re.compile(r"\b(two|three|four|five|several|\d+)\s+(of|items?|units?|pieces?|copies|laptops?|of them)\b|"
                        r"\bquantity\b|\beach\b|\ball of\b|\bboth\b", re.I)


def _added_before(state: dict, name: str, args, snap) -> str:
    """A second "Add to Cart" adds a second item (eval: after a failed answer check the agent shopped again and
    the cart had 2 laptops). Refuse it when an item was already added and the task did not ask for more."""
    if name != "click" or snap is None or WANTS_MORE.search(state.get("task") or ""):
        return ""
    el = snap.refs.get(str(getattr(args, "ref", "")).strip()) or {}
    if not ADD_BUTTON.search(str(el.get("name") or "")):
        return ""
    for s in state.get("steps") or []:
        if s.get("tool") == "click" and s.get("ok", True) and ADDED.search(str(s.get("result") or "")):
            return (f"An item was already added to the cart in step {s['n']}. Another click adds a second one, and "
                    "the task asks for one. Do not add again: if a different item is better, say so in your answer "
                    "(the person can change the cart). Check the cart page if you are not sure.")
    return ""


ADD_SHEET = re.compile(r"^\s*(add (a )?(new )?sheet|إضافة ورقة|اضافة ورقة|ajouter une feuille|añadir hoja|"
                       r"blatt hinzufügen)\s*$", re.I)
CLICKED_ADD_SHEET = re.compile(r'you clicked e\d+ "\s*(add (a )?(new )?sheet|إضافة ورقة|اضافة ورقة|ajouter une '
                               r'feuille|añadir hoja|blatt hinzufügen)\s*"', re.I)
# "add a tab", "create a dashboard sheet", "a new sheet" - but not "create a dashboard from this sheet"
WANTS_TAB = re.compile(r"\b(add|create|insert|make)\s+(a\s+|an\s+|one\s+)?(new\s+|another\s+|separate\s+)?(\w+\s+)?"
                       r"(tab|sheet|worksheet)s?\b|\b(new|another|separate)\s+(\w+\s+)?(tab|sheet|worksheet)s?\b|"
                       r"(ورقة|تبويب)\s*(جديدة|جديد|أخرى|اخرى)|(أضف|اضف|إضافة|اضافة|أنشئ|انشئ)\s*(ورقة|تبويب)", re.I)


def _adds_sheet_tab(state: dict, name: str, args, snap) -> str:
    """Local 6 Dec, the person's own shared sheet: asked for "analysis and a simple dashboard", two runs clicked
    Google Sheets' "Add sheet" button ~36 times (they took it for a tab) and left 36 empty tabs in a sheet other
    people use. Its first click needs a task that asks for a new tab; a second click is always refused."""
    if name != "click" or snap is None:
        return ""
    el = snap.refs.get(str(getattr(args, "ref", "")).strip()) or {}
    if not ADD_SHEET.search(str(el.get("name") or "")):
        return ""
    before = next((s for s in state.get("steps") or [] if s.get("tool") == "click" and s.get("ok", True)
                   and CLICKED_ADD_SHEET.search(str(s.get("result") or ""))), None)
    if before:
        return (f"You already added a new tab with this button (step {before['n']}). It does NOT switch tabs: every "
                "click adds another empty tab to the person's sheet. Open a tab by clicking its name; do not click "
                "this button again.")
    if not WANTS_TAB.search(_asked_words(state)):
        return ("This button ADDS a new empty tab to the person's sheet; it does not switch tabs. The task does not "
                "ask to change the sheet, so do not change it: give the analysis or dashboard in your answer, from "
                "SHEET CELLS and SUMMARY (read_table gives them). To open another tab, click the tab by its name.")
    return ""


def _site_opened(state: dict, site: str, current: str = "") -> bool:
    """Has the browser been on this website in this task (now or at any step)?"""
    if not site:
        return True
    urls = [current] + [str(s.get("url") or "") for s in state.get("steps") or []]
    return any(_domain_match(safety.domain_of(u) or "", site) or _domain_match(site, safety.domain_of(u) or "")
               for u in urls if u and u != "about:blank")


# The person asks to change a sheet's contents (then clicks and typing in it are theirs to ask for)
# ("create a dashboard from this sheet", "add up the totals", "how sales change" only read: not in this list)
EDITS_SHEET = re.compile(r"\b(fill|type|enter|write|update|edit|insert|put|paste|delete|remove|clear|sort|format|"
                         r"colou?r|highlight|rename|replace|merge|freeze)\b|\badd (a |an |the |new |these |this |more )?"
                         r"(rows?|columns?|values?|data|tabs?|sheets?|charts?|formulas?|totals? (row|column))\b|"
                         r"\bchange (the |cell |row |column |value)|"
                         r"(املأ|اكتب|أدخل|ادخل|عدّل|عدل|أضف|اضف|احذف|امسح|رتّب|رتب|نسّق|نسق)", re.I)
# Things on a Google Sheets page that change the sheet: menu items, toolbar buttons (their names carry a shortcut)
SHEET_CHANGER = re.compile(r"ctrl\s*\+|⌘|shift\s*\+|\b(insert|delete|chart|format|merge|paste|undo|redo|sort|filter)\b|"
                           r"إدراج|حذف|مخطط|تنسيق|دمج|لصق|تراجع|فرز|فلتر", re.I)


def _changes_unasked_sheet(state: dict, name: str, args, snap, url: str) -> str:
    """Read-only on a Google Sheet unless the person asked to change it. Local 6 Dec: asked for "analysis and a
    simple dashboard", runs clicked "Add sheet" 36 times on the person's shared sheet, then hunted for "+" and
    Insert > Sheet / Chart for 30 steps. The cells and SUMMARY come with the page, so nothing needs clicking."""
    asked = _asked_words(state)
    if not sheet_export_url(url) or EDITS_SHEET.search(asked) or WANTS_TAB.search(asked) or WANTS_SHEET_CHANGE.search(asked):
        return ""
    stop = ("The task only asks to read this sheet, so do not change the person's sheet (other people may use it). "
            "Its cells and a SUMMARY worked out by code are shown with the page: give the analysis or dashboard in "
            "your answer as short tables, and finish.")
    if name in ("type", "keys", "fill_form", "answer", "select", "upload_file"):
        return stop
    if name == "press" and not re.fullmatch(r"\s*(escape|esc|page_?up|page_?down|home|end|arrow\w*|up|down|left|"
                                            r"right|tab)\s*", str(getattr(args, "key", "")), re.I):
        return stop
    if name == "click" and snap is not None:
        el = snap.refs.get(str(getattr(args, "ref", "")).strip()) or {}
        role, label = str(el.get("role") or ""), str(el.get("name") or "")
        if role.startswith("menuitem") or ADD_SHEET.search(label) or SHEET_CHANGER.search(label):
            return stop
    return ""


def _breaks_rules(ctx: Ctx, state: dict, name: str, args, snap) -> str:
    """Before "Add to cart": does the item break a rule the task states (brand, price limit, RAM ...)? Eval 24 Nov:
    asked for a Lenovo under $800, the agent never searched for Lenovo and put an HP laptop in the cart; the checker
    saw it only at the end, when the wrong item was already in the cart. Returns the refusal text, or ''."""
    if name != "click" or snap is None:
        return ""
    el = snap.refs.get(str(getattr(args, "ref", "")).strip()) or {}
    if not ADD_BUTTON.search(str(el.get("name") or "")):
        return ""
    item = ""
    reader = getattr(ctx.browser, "item_text", None)
    if callable(reader):
        item = str(reader(str(args.ref).strip()) or "")
    if not item.strip():
        return ""   # nothing to check against: the answer check still looks at the cart at the end
    user = f"TASK: {state.get('task', '')}\n"
    if state.get("history"):
        user += "EARLIER IN THIS CHAT:\n" + "\n".join(f"- Q: {h.get('request', '')}" for h in state["history"]) + "\n"
    said = [str(s.get("result") or "") for s in state.get("steps") or [] if s.get("tool") == "ask_user"]
    if said:
        user += "THE PERSON'S ANSWERS:\n" + "\n".join(f"- {a[:300]}" for a in said) + "\n"
    user += f"ITEM: {item[:1200]}"
    data = _chat_json(ctx, prompts.CART_RULES, user, max_tokens=1200)
    if data.get("ok") is not False:
        return ""   # OK, or the check failed: never block on a failed call
    problem = str(data.get("problem") or "it does not meet the task's rules").strip().rstrip(".") + "."
    log.info("Add to cart refused: %s", problem)
    return (f"Not added: this item breaks the task's rules: {problem} Find an item that meets every rule (search the "
            "site for it, for example by brand), check its details, then add that one. If no item meets the rules, "
            "finish and say so.")


def gate(state: AgentState, config) -> dict:
    """Safety check in code. May pause the graph (interrupt) until a person decides."""
    ctx = _ctx(config)
    p = state.get("pending")
    if not p:
        return {}
    resuming, ctx.resuming = ctx.resuming, False
    if ctx.is_cancelled():
        # Stop wins over a chosen step, also one the person approved (teammate's notes 16 Dec: stop still let the
        # chosen click happen, pause did not). The next decide ends the task.
        return {"decision": {"skipped": True}}
    if ctx.has_news() and not resuming:
        # The person spoke (or said pause) while this step was being chosen: it was chosen without their words.
        # Not when the graph goes on with their answer: the answer is used first, and the words are read at the
        # next decide (teammate's notes 16 Dec: an answer was dropped and the question asked again).
        return {"decision": {"skipped": True}}
    try:
        args = T.validate(p["name"], p["args"])
    except ValueError as exc:
        if "call finish instead" not in str(exc) or "finish" not in (p.get("tools") or ["finish"]):
            return {"decision": {"refused": str(exc)}}
        # note with {"answer": ...} (3 times in one live run): the model meant finish, which the checker still checks
        log.info("Arguments for %s fit finish: treated as finish.", p["name"])
        p = {**p, "name": "finish"}
        args = T.validate("finish", p["args"])
        return {"pending": p, "decision": {"approved": True}}
    if ctx.resume_key:
        # The person decided while no browser was open: the page was opened again. Only go on if the element is
        # the same one they saw; otherwise the agent must look again (and ask again).
        decided_on, ctx.resume_key = ctx.resume_key, ""
        if _action_key(p["name"], args, ctx.snap) != decided_on:
            return {"decision": {"refused": "The page was opened again while waiting for the person and this "
                                            "element is not the same any more. Look at the page and try again."}}
    repeat = _repeat_reason(state, p["name"], p["args"], p.get("url") or "") or _picture_reason(state, p["name"],
                                                                                               p["args"])
    if repeat:
        return {"decision": {"refused": repeat}}
    again = (_added_before(state, p["name"], args, ctx.snap) or _adds_sheet_tab(state, p["name"], args, ctx.snap)
             or _changes_unasked_sheet(state, p["name"], args, ctx.snap,
                                       p.get("url") or (ctx.browser.url if ctx.browser else "")))
    if again:
        return {"decision": {"refused": again}}
    wrong = _breaks_rules(ctx, state, p["name"], args, ctx.snap)
    if wrong:
        return {"decision": {"refused": wrong}}
    if p["name"] == "web_search":
        n = next((s.get("n") for s in state.get("steps") or []
                  if s.get("tool") == "web_search" and T.SEARCH_BLOCKED in str(s.get("result") or "")), None)
        if n:   # local 6 Dec: after "search is blocked" the agent searched 5 more times with other words
            return {"decision": {"refused": f"Web search is blocked in this browser (step {n}): other words do not "
                                            "help. go_to a site you know has the answer and use its own pages and "
                                            "search box, for example " + T.LIVE_SITES + "."}}
        wiki = [s.get("n") for s in state.get("steps") or [] if s.get("tool") == "web_search"
                and str(s.get("result") or "").startswith("Opened https://en.wikipedia.org/")]
        if len(wiki) >= 2:   # local 6 Dec (mirrors): 20 more searches that all ended on Wikipedia, 0 shop results
            return {"decision": {"refused": f"Web search only reaches Wikipedia in this browser (steps {wiki[0]} and "
                                            f"{wiki[1]}), and other words do not change that. Wikipedia has no shop "
                                            "items or prices. go_to a site you know has the answer and use its own "
                                            "search box (for products: another shop's own site), or finish with what "
                                            "you found and say what was blocked."}}
    offered =set(p.get("tools") or ctx.tools_now(state))
    group = next((g for g, names in T.GROUPS.items() if p["name"] in names), "")
    if p["name"] not in offered and group in T.FREE_GROUPS:
        offered.add(p["name"])   # harmless tools from a group: no extra step for more_tools
    on_check = ctx.snap is not None and ctx.snap.captcha
    if on_check and p["name"] == "give_up" and not _asked_at_check(state, ctx.snap.url or ""):
        # live 4 Dec (chess): at a CAPTCHA the agent gave up; the person wants to pass checks themselves. Only give_up:
        # a finish with a real answer is fine (live 4 Dec: chess.com showed its list and a check widget together)
        return {"decision": {"refused": "This page is a bot check a person can pass. Before you stop, " + BOT_CHECK_NEXT}}
    if (_final_stretch(state, _step_limit(ctx, state)) and p["name"] not in FINAL_TOOLS
            and not (p["name"] == "ask_user" and on_check)):   # first: the real reason
        return {"decision": {"refused": "You are out of browsing steps. Call note for facts you saw, then finish "
                                        "with the best answer from what you found (say what is missing)."}}
    if p["name"] not in offered and p["name"] not in FINAL_TOOLS:
        hint = f" Call more_tools with the group {group} first." if group and "more_tools" in offered else ""
        return {"decision": {"refused": f"The tool {p['name']} is not available now.{hint}"}}
    if p["name"] == "login" and safety.domain_of(args.site) in (state.get("login_failed") or []):
        return {"decision": {"refused": f"The person's login for {safety.domain_of(args.site)} could not be saved "
                                        "(some sites refuse to sign in in that window). Do not ask again: continue "
                                        "without the login, or finish and say that the task needs it."}}
    if p["name"] == "login" and not _site_opened(state, safety.domain_of(args.site), ctx.browser.url):
        # Local 6 Dec: given a public Google Sheet, the agent asked for a Google login before opening it; after
        # "skip" it gave up with "the sheet needs a login". Many pages need none.
        return {"decision": {"refused": f"You have not opened {safety.domain_of(args.site)} in this task yet. Open the "
                                        "page first (go_to): many pages need no login. Ask for a login only when the "
                                        "page shows a sign-in form or says you must sign in."}}
    if p["name"] in ON_PAGE and ctx.snap is not None and ctx.snap.captcha:
        # live 3 Dec: on Amazon's bot check the agent ticked "I am human" itself. Only a person may pass it.
        return {"decision": {"refused": "This page is a bot check (CAPTCHA): the agent never clicks, ticks or types "
                                        "in it. " + BOT_CHECK_NEXT}}
    if p["name"] == "finish" and (left := _form_left_unfinished(ctx, state)):
        return {"decision": {"refused": left}}
    if p["name"] == "finish":
        fake = [u for u in re.findall(r"https?://\S+", str(args.answer))
                if PLACEHOLDER_URL.search(u) and not _shortened_real_link(state, u)]
        if fake:   # local 6 Dec (mirrors): amazon.eg/dp/B0XXXXXXXX, B0YYYYYYYY... in the answer
            return {"decision": {"refused": f"Your answer has made-up links ({fake[0]}). Never invent a link: give "
                                            "only addresses you saw in step results (or the search page you used), "
                                            "or no link."}}
        unseen = _unseen_links(ctx, state, str(args.answer))
        if unseen and _refusals(state, UNSEEN_LINK) < 2:
            return {"decision": {"refused": f"{UNSEEN_LINK} ({', '.join(unseen[:3])}). A link that only looks right "
                                            "often does not open. Give the address of a page you opened (go_to or "
                                            "click it first), or the search results page you used, or no link."}}
    made_up = T.invented_personal(p["name"], args, ctx.snap, _person_text(state))
    if made_up:
        return {"decision": {"refused": made_up}}
    on_form = forms.is_form(forms.questions(ctx.snap), ctx.snap.url, _asked_words(state)) if ctx.snap is not None else False
    if p["name"] == "ask_user":
        if on_form:
            # User 9 Dec: "this deterministic approach is not approved". On a form the model leads: it sees THE FORM
            # (each question and its answer now). A question it may not need is said once as advice, then allowed:
            # rules that kept refusing blocked each other and the job got stuck.
            again = _asked_before(state, args.question, ctx.snap) or _asks_filled_field(ctx, args.question)
            if again and not any(str(s.get("result") or "").startswith("Refused: " + again) for s in state.get("steps") or []):
                return {"decision": {"refused": again + " (If you really need to ask it, ask again.)"}}
            again = ""
        else:
            again = (_asked_before(state, args.question, ctx.snap) or _confirms_a_clear_answer(state, args.question)
                     or _form_question(ctx, state, args.question))   # off the form: "open the form first"
        if again:
            return {"decision": {"refused": again}}
        if CHECK_WORDS.search(args.question) and ctx.snap is not None and not ctx.snap.captcha:
            # local 6 Dec: on a normal Al Jazeera page the agent asked the person to pass a CAPTCHA; there was none
            return {"decision": {"refused": "This page shows no CAPTCHA or bot check (the browser checked it), so "
                                            "there is nothing for the person to pass. Do not ask about one: go on "
                                            "with the task on this page."}}
    if p["name"] in ("type", "fill_form") and (bad := _not_an_email(ctx, p["name"], args, state)):
        return {"decision": {"refused": bad}}
    # The word-matching checks (_made_up_value, _wrong_field, _form_question) no longer refuse: the model decides
    # what the person meant, and invented personal details are still refused above (invented_personal).
    if p["name"] == "click" and (again := _resend_form(ctx, state, args.ref)):
        return {"decision": {"refused": again}}
    if p["name"] == "click" and (detour := _sign_in_on_form(ctx, state, args.ref)):
        return {"decision": {"refused": detour}}
    if p["name"] == "click":
        empty = _submit_with_empty_fields(ctx, state, args.ref)
        if empty:
            return {"decision": {"refused": empty}}
    if p["name"] == "extract":
        n = _read_before(state, ctx.browser.url, args.question)
        if n:
            return {"decision": {"refused": f"You already extracted this from this page at step {n} and the page has "
                                            "not changed since: its result is under PAGES YOU ALREADY READ. Use it. "
                                            "If the pages you read answer the task, note the answer and finish. "
                                            "(If the task is about new content, such as a new message, go_to this "
                                            "page again to reload it, then extract.)"}}
    g = T.gate(p["name"], args, ctx.snap, state.get("last_typed"), desktop=ctx.env.desktop)
    if g.kind == "ok":
        return {"decision": {"approved": True}}
    if g.kind == "refuse":
        return {"decision": {"refused": g.reason}}
    if g.kind == "question":
        action = {"tool": p["name"]}
        if p["name"] == "login":
            action["site"] = safety.domain_of(args.site)  # the dashboard shows an "Open login window" button
            action["url"] = _login_url(args.site, (ctx.snap.url if ctx.snap else "") or state.get("current_url") or "")
        elif p["name"] == "ask_user" and (slots := form_slots(ctx.snap)):
            # The form's slots go with the question, so the chat and the voice know which field it is about, its
            # type, and what is already filled (one truth: the voice never asks for those again)
            action["form"] = slots[:30]
            if field := asked_field(slots, args.question):
                action["field"] = field
        answer = interrupt({"kind": "question", "message": g.reason, "action": action})
        answer = answer if isinstance(answer, dict) else {"text": str(answer or "")}
        if answer.get("withdrawn"):   # no answer: the person changed the request instead, and the next decide reads it
            return {"decision": {"skipped": True}, **_pause_out(state, answer)}
        return {"decision": {"approved": True, "reply": str(answer.get("text") or "")}, **_pause_out(state, answer)}
    # approval
    what = T.describe_action(p["name"], args, ctx.snap)
    key = _action_key(p["name"], args, ctx.snap)
    earlier = _approved_in_chat(state, p["name"], args, ctx.snap)
    if earlier and not any(r["key"] == key for r in state.get("rejected") or []):
        log.info("Approved earlier by the person (step %s: %s): %s", earlier[0], earlier[1], what)
        return {"decision": {"approved": True, "key": key, "what": what,
                             "note": f"approved at step {earlier[0]} (\"{earlier[1]}\")"}}
    for r in state.get("rejected") or []:
        if r["key"] == key:
            return {"decision": {"refused": f"The person already REJECTED this ({r['what']}). Do not try it again "
                                            "in any way. Call finish now and explain that it was not done because "
                                            "the person said no."},
                    "repeat_rejects": state.get("repeat_rejects", 0) + 1}
    answer = interrupt({"kind": "approval", "message": g.reason,
                        "action": {"tool": p["name"], "args": args.model_dump(exclude={"why"}), "what": what,
                                   "why": args.why, "url": p.get("url"), "key": key}})
    answer = answer if isinstance(answer, dict) else {"approved": bool(answer)}
    if answer.get("withdrawn"):   # neither yes nor no: the step is dropped and may be asked for again
        return {"decision": {"skipped": True}, **_pause_out(state, answer)}
    return {"decision": {"approved": bool(answer.get("approved")), "note": answer.get("note", ""),
                         "key": key, "what": what}, **_pause_out(state, answer)}


DEAD_HOST = re.compile(r"^Could not open \S+: Page\.goto: net::ERR_(?:NAME_NOT_RESOLVED|CONNECTION_TIMED_OUT|"
                       r"CONNECTION_REFUSED|ADDRESS_UNREACHABLE|TIMED_OUT)")
REPEAT_OK = {"scroll", "press", "back", "finish", "give_up", "ask_user"}  # repeating these can be normal
# A question that asks the person to pass a bot check (only allowed when the page really shows one).
CHECK_WORDS = re.compile(r"captcha|recaptcha|bot[- ]check|verify (that )?you are|i'?m not a robot|press and hold|"
                         r"كابتشا|التحقق البشري|لست روبوت|لست برنامج", re.I)
META_TOOLS = {"recall", "check", "reflect", "learn", "model"}


def _is_move(s: dict) -> bool:
    return s.get("ok", True) and (s.get("tool") in ("back", "go_to", "switch_tab") or (
        s.get("tool") == "click" and str(s.get("result") or "").startswith("Now at")))


def _ping_pong(recent: list[dict]) -> bool:
    """The last 4 steps only moved between the same two pages (A, B, A, B). Eval 24 Nov: Next / Previous clicked
    ~25 times between page 1 and page 2 without one extract; each click reached a 'new' page, so the same-action
    guard never fired."""
    if len(recent) < 4:
        return False
    moves = all(_is_move(s) for s in recent)
    urls = [s.get("url") for s in recent]
    return moves and len(set(urls)) == 2 and urls[0] == urls[2] and urls[1] == urls[3] and urls[0] != urls[1]


def _passed_by_person(steps: list[dict], blocked: dict) -> bool:
    """After a bot check the person was asked to pass it (Take over) and answered other than "skip": the site may be
    used again (server 3 Dec: the person wants to pass CAPTCHAs themselves, then the agent carries on)."""
    for s in steps:
        # User 7 Dec (local): the person took over three times on amazon.eg, yet the agent kept refusing the site as
        # "blocked earlier". Using the browser themselves after the block also counts as getting past it.
        if (s.get("n") or 0) > (blocked.get("n") or 0) and s.get("tool") == "person" and \
                str(s.get("result") or "").startswith("The person took over"):
            return True
        if (s.get("n") or 0) > (blocked.get("n") or 0) and s.get("tool") == "ask_user":
            said = str(s.get("result") or "")
            if said.startswith("The person answered:") and not re.search(r"\bskip\b|تخط|تجاوز", said, re.I):
                return True
    return False


def _asked_at_check(state: AgentState, url: str) -> bool:
    """The person was already asked (ask_user) while on this site, so a bot check here was offered to them."""
    site = safety.domain_of(url)
    return any(s.get("tool") == "ask_user" and site and safety.domain_of(str(s.get("url") or "")) == site
               for s in state.get("steps") or [])


def _swinging_clicks(recent: list[dict], ref: str | None, url: str,
                     warned: tuple[str, str] | None = None) -> tuple[str, str] | None:
    """The last 3 page steps were clicks on this page that went A, B, A (open a dialog, close it, open it again), and
    the next click is B: closing it again. Live 3 Dec (lichess): "play" then "close" 36 times; the results differed
    only in a live player count, so the same-action guard never fired, and the page never changed, so the ping-pong
    guard did not. A stays allowed (the dialog may need opening again); only the close is refused."""
    clicks = [s for s in recent if s.get("tool") == "click" and s.get("url") == url]
    if warned and clicks and ref == warned[1] and (clicks[-1].get("args") or {}).get("ref") == warned[0]:
        return warned   # live 4 Dec: after a find_in_page in between, the same open/close swing started again
    last = recent[-3:]
    if len(last) < 3 or not ref or not all(s.get("tool") == "click" and s.get("url") == url for s in last):
        return None
    a, b, a2 = ((s.get("args") or {}).get("ref") for s in last)
    if a and b and a != b and a2 == a and ref == b:
        return a, b
    return None


LANDED = re.compile(r"^(?:Opened|Now at|Went back to) (https?://\S+)")


def _page_key(url: str) -> str:
    """One page, whatever its #part or Wikipedia's search-click tag (?wprov=...)."""
    return url.split("#")[0].split("?wprov")[0].rstrip("/")


def _ping_pong_note(state: AgentState, result: str) -> str:
    """A warning when the agent moves back and forth between the same two pages (6 Dec feedback: "repeatedly
    navigates between the same pages"; local: Saudi_Arabia, Jordan, Saudi_Arabia, Jordan with nothing read)."""
    visits = []
    for s in state.get("steps") or []:
        m = LANDED.match(str(s.get("result") or "")) if s.get("tool") in ("go_to", "click", "back") else None
        if m and s.get("ok", True):
            visits.append(_page_key(m.group(1)))
    m = LANDED.match(result)
    if not m:
        return ""
    visits.append(_page_key(m.group(1)))
    if len(visits) < 4:
        return ""
    a, b, c, d = visits[-4:]
    if not (a == c and b == d and a != b):
        return ""
    return (f" WARNING: you went back and forth between {a} and {b} without getting further. Stay on this page: read "
            "it (extract) and use what you read, or finish with what you have.")


def _repeat_reason(state: AgentState, name: str, raw_args: dict | None, url: str) -> str | None:
    """In code, not only in the prompt: the same action on the same page a 3rd time, after it already gave the
    same result twice, cannot help. Refuse it so the model must try something else."""
    if name == "scroll":
        n = _whole_page_read(state, url)
        later = [s for s in state.get("steps") or [] if (s.get("n") or 0) > (n or 0) and s.get("url") == url
                 and s.get("tool") == "scroll" and s.get("ok", True)]
        if n and len(later) >= 2:
            # Live amazon.eg, 25 Nov: told twice that scrolling shows nothing new, the agent scrolled 9 more times
            return (f"You already read this whole page's text at step {n} and scrolled {len(later)} times since: "
                    "scrolling shows you nothing new. Use what you read (PAGES YOU ALREADY READ): note the answer and "
                    "finish, or act on an element (find_in_page gives its ref).")
    if name == "back":
        # 6 Dec feedback (long tasks): go_to nodejs.org, at once back to python.org, go_to go.dev, at once back... then
        # the agent read the Go version on the Node.js page; ~25 of 42 steps lost. Read a page you chose to open first.
        real = [s for s in state.get("steps") or [] if s.get("tool") not in META_TOOLS]
        last = next((s for s in reversed(real) if not str(s.get("result") or "").startswith("Refused")), None)
        res = str((last or {}).get("result") or "")
        opened = re.match(r"Opened (https?://\S+)", res)
        # Refused twice already: let it go (the page may really be useless), so this never becomes a refusal loop.
        refused = sum(1 for s in real if (s.get("n") or 0) > ((last or {}).get("n") or 0)
                      and "have not read it yet" in str(s.get("result") or ""))
        if (last and last.get("tool") == "go_to" and last.get("ok", True) and opened and "WARNING" not in res
                and refused < 2):
            return (f"You just opened {opened.group(1)} (step {last.get('n')}) and have not read it yet. Read what the "
                    "task needs from THIS page first (extract or find_in_page), then go_to the next page you need. "
                    "Going back now throws the visit away, and you may then read the wrong page.")
    if name in REPEAT_OK:
        return None
    args = {k: v for k, v in (raw_args or {}).items() if k != "why"}
    if name == "go_to" and args.get("url"):
        site = safety.domain_of(str(args["url"]))
        steps_all = state.get("steps") or []
        if site and any(_domain_match(site, p) for p in FETCH_PROXIES):
            # Local 6 Dec: noon.com blocked the browser, then the agent read noon through r.jina.ai/http://noon...
            return (f"{site} fetches other websites' pages for you: that gets around a site's own rules and blocks. "
                    "Never use such a service: open the site itself, or get the information from another website.")
        host = (urlparse(str(args["url"])).hostname or "").lower().removeprefix("www.")
        for s in steps_all:
            dead = DEAD_HOST.search(str(s.get("result") or "")) if s.get("tool") == "go_to" else None
            if dead and host and (urlparse(str((s.get("args") or {}).get("url") or "")).hostname or ""
                                  ).lower().removeprefix("www.") == host:
                # Local 13 Dec: migration.gov.ge did not exist, and the agent opened it 5 times (other paths, /en).
                why = "does not exist (no such address)" if "NAME_NOT_RESOLVED" in dead.group(0) else "does not answer"
                return (f"{host} {why}: step {s.get('n')} could not open it. Other paths or http on the same site will "
                        "not work either. Use another website or a page you already opened.")
        for s in steps_all:
            if SITE_BLOCKED not in str(s.get("result") or ""):
                continue
            if _passed_by_person(steps_all, s):
                continue
            where = str((s.get("args") or {}).get("url") or "") if s.get("tool") == "go_to" else str(s.get("url") or "")
            blocked = (safety.domain_of(where) or "").removeprefix("www.")
            # the blocked site inside another address (a proxy, a translate link, an archive copy of its page)
            inside = bool(blocked) and blocked in str(args["url"]).lower().split(site, 1)[-1]
            if site and blocked and (_domain_match(blocked, site) or inside):
                site = blocked
                # 25 Nov: noon, Jarir and Lulu block automated browsers; trying again only wastes steps
                return (f"{site} blocked the browser earlier in this task (step {s.get('n')}). Never try to get "
                        "around a block: get the same information from another website, and say in your answer that "
                        f"{site} blocked the browser.")
        # Back-and-forth loops (open A, back, open A, ...) are not caught by "the same action twice in a row".
        target = str(args["url"]).strip().rstrip("/")
        opened = [s for s in (state.get("steps") or []) if s.get("tool") == "go_to" and s.get("ok", True)
                  and str((s.get("args") or {}).get("url") or "").strip().rstrip("/") == target
                  and not str(s.get("result") or "").startswith("Refused")]
        if len(opened) >= 2:
            return ("You already opened this address twice in this task and it did not get you further. Do not open "
                    "it again: read the page you are on, find the right link or value on it, or finish and say what "
                    "is missing. Never build an address from a value that ends with '…' (it was cut).")
    # Refused steps did nothing, so they do not break a pattern. Local 6 Dec: the Jordan <-> Saudi_Arabia click was
    # refused at step 8, and the same click went through at step 9 because the refusal sat in the last 4 steps.
    recent = [s for s in (state.get("steps") or []) if s.get("tool") not in META_TOOLS
              and not str(s.get("result") or "").startswith("Refused")][-4:]
    if name in ("click", "back", "go_to", "switch_tab") and _ping_pong(recent):
        a, b = recent[-2].get("url"), recent[-1].get("url")
        return (f"You went back and forth between {a} and {b} four times without reading them. Stop moving: "
                "extract what you need from the page you are on (or use PAGES YOU ALREADY READ), note it, then "
                "finish or act.")
    if name == "click":
        page_steps = [s for s in (state.get("steps") or []) if s.get("tool") not in META_TOOLS
                      and not str(s.get("result") or "").startswith("Refused")]
        warned_pair = None
        for s in state.get("steps") or []:
            m = re.match(r"Refused: You clicked (e\d+), then (e\d+), then", str(s.get("result") or ""))
            if m and s.get("url") == url:
                warned_pair = (m.group(1), m.group(2))
        swing = _swinging_clicks(page_steps, args.get("ref"), url, warned_pair)
        # Server 6 Dec (amazon.com mirror task): the agent opened the location pop-up, closed it, opened it again,
        # then wanted to close it to use the search box. The close was refused 14 times in a row and the task failed.
        # So the close is refused once only; after that it is allowed, and opening the pop-up again is refused.
        warned_at = [s.get("n") or 0 for s in state.get("steps") or [] if s.get("url") == url and warned_pair
                     and str(s.get("result") or "").startswith(f"Refused: You clicked {warned_pair[0]}, then "
                                                               f"{warned_pair[1]}, then")]
        if swing and not warned_at:
            a, b = swing
            return (f"You clicked {a}, then {b}, then {a} again on this page: {a} opens something (a dialog, a menu, "
                    f"a form) and {b} only closes it. Do not close it again: read what {a} opened (find_in_page or "
                    "read_page) and use it: choose its options and press its start / create / play / OK button. "
                    f"If you do not need it for the task, you may close it once more, but then do not open {a} again.")
        if warned_pair and args.get("ref") == warned_pair[0] and any(
                s.get("tool") == "click" and s.get("url") == url and (s.get("n") or 0) > warned_at[0]
                and (s.get("args") or {}).get("ref") == warned_pair[1] for s in page_steps if warned_at):
            a, b = warned_pair
            return (f"You opened {a} and closed it again ({b}) several times on this page. Leave it closed: go on "
                    "with the task another way (for example the page's own search box, a link, or another page).")
    steps = state.get("steps") or []
    warned = any(str(s.get("result") or "").startswith("Refused: You went back and forth") for s in steps)
    last3 = recent[-3:]
    if (name in ("click", "back", "go_to", "switch_tab") and warned and len(last3) == 3 and all(_is_move(s) for s in last3)
            and last3[0].get("url") == last3[2].get("url") != last3[1].get("url")):
        # Eval 25 Nov: after the first refusal the agent went on 1, 2, 1, 2 until it was refused again, 3 times
        return ("You are going back and forth between the same two pages again. Stop moving: read the page you are "
                "on (extract or find_in_page), note what it has, then go on to a page you have not seen.")
    if name == "click":
        got = [m.group(1) for s in steps if s.get("tool") == "click" and (s.get("args") or {}).get("ref") == args.get("ref")
               and s.get("url") == url and (m := re.match(r"Downloaded the file (.+?) \(", str(s.get("result") or "")))]
        if got:
            # Hosted 15 Dec (arXiv): the same PDF link was clicked 5 times (5 copies of one 6.7 MB file) and another
            # 4 times; the task ran out of steps. A download does not change the page, so the guard below missed it.
            return (f"You already downloaded this file by clicking {args.get('ref')} (as {got[0]}). Clicking again only "
                    f"makes another copy. Use the copy you have: read_file file=\"{got[0]}\" for its text, or look "
                    f"file=\"{got[0]}\" page=N to SEE a page (figures, diagrams, charts).")
        dead = [s for s in steps if s.get("tool") == "click" and (s.get("args") or {}).get("ref") == args.get("ref")
                and s.get("url") == url and str(s.get("result") or "").startswith("No visible text changed")]
        if len(dead) >= 2:
            # Eval 25 Nov (inbox): the same dead link was clicked 7 times; the guard above only sees the last 4 steps
            return (f"You clicked {args.get('ref')} on this page {len(dead)} times already and it never changed "
                    "anything. It does nothing here: do not click it again. Read the page (read_page / find_in_page), "
                    "use another element, or go_to this page again to reload it.")
    if name in ("read_page", "find_in_page", "extract", "read_table"):
        # The same read again right away, with nothing done in between, gives the same text. Local 6 Dec: read_page
        # part 1 twice, find_in_page "Release Date" twice, find_in_page "Capital" twice, in 4 of 5 long tasks.
        prev = next((s for s in reversed(steps) if s.get("tool") not in META_TOOLS
                     and not str(s.get("result") or "").startswith("Refused")), None)
        if (prev and prev.get("tool") == name and prev.get("url") == url and prev.get("ok", True)
                and {k: v for k, v in (prev.get("args") or {}).items() if k != "why"} == args):
            return (f"You just did exactly this at step {prev.get('n')} and nothing changed since: its result is shown "
                    f"in full above (LAST {name} RESULT). Use it: note the facts the task needs, then go on to the "
                    "next item or page. If it did not have what you need, ask in other words or read another page.")
    if name == "find_in_page":
        words = _norm_text(str(args.get("words") or ""))
        asked = [s for s in steps if s.get("tool") == "find_in_page" and s.get("url") == url and s.get("ok", True)
                 and not str(s.get("result") or "").startswith("Refused")
                 and _norm_text(str((s.get("args") or {}).get("words") or "")) == words]
        if len(asked) >= 2:
            # Live amazon.eg cart run, 25 Nov: two searches alternated 12 times ("<product> + Add to cart")
            return (f"You already searched this page for these words {len(asked)} times: the answer will not change. "
                    "To find a product's button, search for the product NAME only: the result lists the buttons in "
                    "its card. Or open the product page and use the button there. Otherwise use what you found.")
    same =[s for s in recent if s.get("tool") == name and (s.get("args") or {}) == args and s.get("url") == url
            and s.get("ok", True) and not str(s.get("result") or "").startswith("Refused")]
    if len(same) >= 2 and same[-1].get("result") == same[-2].get("result"):
        return ("You already did exactly this twice on this page and it changed nothing. Do something different: "
                "another element or option, read_page or find_in_page, note the facts you already have, or finish "
                "with what you found.")
    return None


def _pause_out(state: AgentState, answer: dict) -> dict:
    """Move the start time forward by the time the person needed, so waiting does not use up the time limit."""
    waited = float(answer.get("waited") or 0)
    return {"started": state.get("started", time.time()) + waited} if waited > 0 else {}


def _login_url(site: str, page_url: str) -> str:
    """Where the login window opens: the page the agent is on when it belongs to that site (usually the sign-in
    page itself), otherwise the address the agent gave, otherwise the site's home page."""
    domain = safety.domain_of(site)
    if page_url.startswith(("http://", "https://")) and _domain_match(safety.domain_of(page_url), domain):
        return page_url
    return site if site.lower().startswith(("http://", "https://")) else "https://" + domain


def _action_key(name: str, args, snap: Snapshot | None) -> str:
    """Same action on the same site, whatever its ref is this time."""
    dom = safety.domain_of(snap.url) if snap else ""
    ref = getattr(args, "ref", None)
    if ref and snap and ref in snap.refs:
        el = snap.refs[ref]
        return f"{name}|{el.get('role')}|{(el.get('name') or '').strip().lower()}|{dom}"
    return f"{name}|{getattr(args, 'key', '')}|{dom}"


def execute(state: AgentState, config) -> dict:
    ctx = _ctx(config)
    p, d = state.get("pending"), state.get("decision") or {}
    if not p:
        return {}
    name, raw_args = p["name"], p["args"]
    why = str((raw_args or {}).get("why", ""))[:300]
    base = {"tool": name, "args": {k: v for k, v in (raw_args or {}).items() if k != "why"}, "why": why}
    out: dict[str, Any] = {"pending": None, "decision": None, "feedback": ""}

    if d.get("skipped"):   # dropped unseen: the next decide reads what the person said and chooses again
        return {"pending": None, "decision": None}
    if "refused" in d:
        out.update(_record(ctx, state, {**base, "result": "Refused: " + d["refused"], "ok": False, "url": ctx.browser.url}))
        return out
    if not d.get("approved") and is_change_request(d.get("note", "")):
        # "No, write it as amman": not a refusal of the task, a change to this action. It is not remembered as
        # rejected, so the changed action is allowed (and asks for the OK again).
        out.update(_record(ctx, state, {**base, "ok": False, "url": ctx.browser.url,
                                        "result": "Not done yet: the person asked for a change: " + d["note"]}))
        out["feedback"] = ("The person did not approve your last action AS IT WAS. They asked for this change: "
                           f"\"{d['note']}\". Do the same action again WITH that change (it will need their OK "
                           "again), then continue the task. Do not start the task over and do not ask again for "
                           "things already answered.")
        return out
    if not d.get("approved"):
        note = f" The person said: {d['note']}" if d.get("note") else ""
        out.update(_record(ctx, state, {**base, "ok": False, "url": ctx.browser.url,
                                        "result": "The person REJECTED this action. Do not try it again." + note}))
        out["rejected"] = (state.get("rejected") or []) + [{"key": d.get("key", ""), "what": d.get("what", name)}]
        out["feedback"] = ("The person said NO to your last action." + note + " If the task needs that action, do not "
                           "look for another way to do the same thing: call finish and explain that it was not done "
                           "because the person rejected it. Otherwise continue with the rest of the task.")
        return out

    args = T.validate(name, raw_args)
    if name == "ask_user":
        reply = d.get("reply", "")
        out.update(_record(ctx, state, {**base, "result": f"The person answered: {reply}", "ok": True,
                                        "url": ctx.browser.url}))
        return out

    if name == "delegate":
        text, notes = run_helpers(ctx, state, args.tasks)
        out["notes"] = (state.get("notes") or []) + notes
        out.update(_record(ctx, state, {**base, "result": text, "ok": bool(notes), "url": ctx.browser.url}))
        return out
    if name == "login" and d.get("reply", "").strip().lower() in ("skip", "no", "cancel"):
        out.update(_record(ctx, state, {**base, "ok": False, "url": ctx.browser.url,
                                        "result": "The person chose not to log in. Continue without the login, or "
                                                  "finish and say what needs it."}))
        out["login_failed"] = (state.get("login_failed") or []) + [safety.domain_of(args.site)]
        return out
    if ctx.env is not None:
        ctx.env.task = state.get("task", "")
    place = None   # where the clicked picture is on the page, read before the click changes the page
    if name == "click" and T.picture_task(state.get("task") or "") and hasattr(ctx.browser, "picture_index"):
        place = ctx.browser.picture_index(getattr(args, "ref", "") or "")
    with tracing.span(f"tool · {name}", "TOOL", inputs=tracing.clip(args, 2000), who=name,
                      attrs={"from": "execute", "to": name}) as sp:
        res = T.run(name, args, ctx.browser, ctx.llm, ctx.snap, ctx.search_url, env=ctx.env)
        sp.out({"ok": res.ok, "result": tracing.clip(res.text, 6000), "url": ctx.browser.url})
        sp.attrs(ok=res.ok, tokens=res.tokens or 0, says=res.text[:200])
    if name == "login" and not res.ok:
        out["login_failed"] = (state.get("login_failed") or []) + [safety.domain_of(args.site)]
    if res.tokens:
        ctx.on_tokens(res.tokens)
    if name in ("go_to", "type", "click") and res.ok:
        hint = _country_site_hint(state, ctx.browser.url)
        if hint:
            res.text += hint
    if name in ("go_to", "click", "back") and res.ok:
        res.text += _ping_pong_note(state, res.text)
    if name == "click" and res.ok and ADDED.search(res.text) and not WANTS_MORE.search(state.get("task", "")):
        # eval: after the right laptop was in the cart the agent kept comparing for 24 steps and then answered
        # "nothing meets the criteria". Say what the next steps are.
        res.text += (" The item is in the cart now. Next: open the cart to check it, then finish with that item "
                     "(name, price, why it is the best match, the other options in a few words). Do not shop on.")
    if name == "scroll" and res.ok and GREW_MARK not in res.text:
        n = _whole_page_read(state, ctx.browser.url)
        if n:
            res.text += (f" (You already read this whole page's text at step {n}: scrolling does not show you more "
                         "of it. Scroll only to reach an element you will click or to load more items; otherwise "
                         "use what you read: note it and finish or act.)")
    if name == "click" and res.ok and place and IMAGE_ADDRESS.search(ctx.browser.url or ""):
        res.text += f" {_place_text(place)}"
    if (name == "click" and res.ok and IMAGE_ADDRESS.search(ctx.browser.url or "")
            and T.picture_task(state.get("task") or "") and not _looked(state)):
        # Petra photo run: each click opened Wikipedia's image viewer, the agent went back and clicked the next one.
        try:
            seen, tokens = _look_at_opened_picture(ctx, state)
        except Exception as exc:   # the look is extra help; the click itself worked
            log.info("look at the opened picture failed: %s", exc)
            seen, tokens = "", 0
        if tokens:
            ctx.on_tokens(tokens)
        res.text += seen or (" This opened a picture. Call look now with your question to see it; do not go back "
                             "to open other pictures.")
    if name == "click" and res.ok and REMOVED.search(res.text):
        # Live amazon.eg, 25 Nov: the kettle was removed at step 3; the agent then took the "you may also like" list
        # on the cart page for cart items and looked for their delete buttons for 37 steps.
        res.text += (" The item was removed. Check what is left in the cart by its count or subtotal (0 = empty). "
                     "Lists like 'You may also like', 'Customers also bought', 'قد يعجبك أيضًا' are suggestions, "
                     "NOT in the cart. If the cart is empty or the task is done, finish now.")
    if name == "type" and ctx.snap and args.ref in ctx.snap.refs:
        out["last_typed"] = ctx.snap.refs[args.ref]
    if res.groups:
        out["tool_groups"] = sorted(set(state.get("tool_groups") or []) | set(res.groups))
    if res.note:
        known = {n["fact"].strip().lower() for n in state.get("notes") or []}
        if res.note["fact"].strip().lower() in known:
            res.text = "Already noted. Continue with the next step or finish."
        else:
            out["notes"] = (state.get("notes") or []) + [res.note]
    url = ctx.browser.url
    out["current_url"] = url
    dom = safety.domain_of(url)
    if dom and dom not in (state.get("domains") or []) and not dom.endswith("duckduckgo.com"):
        out["domains"] = (state.get("domains") or []) + [dom]
    out.update(_record(ctx, state, {**base, "result": res.text, "ok": res.ok, "url": url}))
    if res.end:
        out["answer"] = res.end["answer"]
        out["sources"] = res.end.get("sources") or []
        if res.end["status"] == "failed":
            out["status"] = "failed"
    return out


def reflect(state: AgentState, config) -> dict:
    ctx = _ctx(config)
    recent = (state.get("steps") or [])[-10:]
    user = (f"TASK: {_task_with_changes(state)}\n{_language_line(state)}\n{_today_line()}\nPLAN: {state.get('plan')}\nNOTES: {state.get('notes')}\nRECENT STEPS:\n" +
            "\n".join(f"{s['n']}. {s.get('tool')} {s.get('args')} -> {(s.get('result') or '')[:200]}" for s in recent) +
            f"\nCURRENT PAGE: {ctx.browser.url}")
    if state.get("rejected"):
        user += "\nTHE PERSON REJECTED: " + "; ".join(dict.fromkeys(r["what"] for r in state["rejected"]))
    data = _chat_json(ctx, prompts.REFLECT, user, max_tokens=1500)
    new_plan = _plain_steps([str(s)[:200] for s in (data.get("plan") or [])][:5]) or state.get("plan") or []
    problem = str(data.get("problem") or "Repeating the same actions without progress.")[:300]
    ctx.on_plan(new_plan)
    out = {"plan": new_plan, "reflections": state.get("reflections", 0) + 1,
           "feedback": f"You were stuck: {problem} Follow the NEW plan and try something different."}
    out.update(_record(ctx, state, {"tool": "reflect", "args": {}, "why": "Stuck: making a new plan",
                                    "result": problem + " New plan: " + " / ".join(new_plan), "ok": True,
                                    "url": ctx.browser.url}))
    return out


# Answers that need the WHOLE list: "the cheapest", "the best", "the only one", "all of them" (English and Arabic).
WHOLE_LIST = re.compile(
    r"\b(cheapest|lowest|least expensive|most expensive|highest|best|top|most|least|only|all|every|none|no other|"
    r"compare|comparison)\b|"
    r"\b(أرخص|الأرخص|اقل|أقل|الأقل|أفضل|افضل|الأفضل|أعلى|الأعلى|أغلى|الأغلى|الوحيد|الوحيدة|كل|جميع|قارن|مقارنة)\b",
    re.I)
# "Nothing new": the answer to a watch or a "did X send anything?" question that was wrong in a live run.
NOTHING_NEW = re.compile(
    r"\b(no|not any|nothing|none)\b[^.\n]{0,40}\b(new|recent|unread|newer)\b|"
    r"\b(has not|hasn't|have not|haven't|did not|didn't)\b[^.\n]{0,30}\b(sent|send|replied|reply|messaged|written|"
    r"write|posted|emailed|answered)\b|"
    r"\bno (new |recent |unread )?(messages?|emails?|mails?|replies|posts|updates|notifications)\b|"
    r"\b(لا|ليس)\b[^.\n]{0,30}\b(جديد|جديدة|رسائل|رسالة)\b|\bلم\s+(يرسل|ترسل|يرد|ترد|يصل|تصل|يكتب|يصلني|تصلني)\b|"
    r"\bلا جديد\b", re.I)
# Tasks where "nothing new" can be a wrong reading of the page: messages, mail, feeds, "anything new?".
ABOUT_NEW = re.compile(
    r"\b(new|newest|latest|recent|unread|last|any|messages?|e?mails?|inbox|chat|replied|reply|sent|send|posted|"
    r"notifications?|watch)\b|رسال|بريد|جديد|آخر|اخر|محادث|دردش|\bرد\b|أرسل|ارسل|إشعار", re.I)
# The answer itself limits a whole-list claim to what was seen ("the cheapest of the first 20 results").
LIMITED = re.compile(r"\b(first|top) \d+ (results|items|products|listings)|\bon (the first|page 1|this) page\b|"
                     r"\b(of|among) the (\d+ )?(results|items|products) (shown|seen|on (the first|this) page)\b|"
                     r"في الصفحة الأولى|أول \d+ (نتيجة|نتائج|منتج)", re.I)


def _same_list(a: str, b: str) -> bool:
    """Two addresses of one list: the same site and path (page=2, ?start=20 ...)."""
    from urllib.parse import urlparse
    pa, pb = urlparse(a or ""), urlparse(b or "")
    return bool(pa.netloc) and pa.netloc == pb.netloc and pa.path == pb.path and a != b


def _list_not_followed(state: AgentState) -> str:
    """The address of a list that the extract tool said goes on (Next / Show more) and that the agent never went
    past. Eval 24 Nov: "the cheapest laptop" was answered from page 1; page 2 had a cheaper one."""
    steps = state.get("steps") or []
    open_list = ""
    for i, s in enumerate(steps):
        if s.get("tool") != "extract" or "This list goes on" not in str(s.get("result") or ""):
            continue
        u = s.get("url") or ""
        if sheet_export_url(u):   # a Google Sheet is read whole (SHEET CELLS): it has no next page
            continue
        # Another page of the same list read EARLIER counts too (eval 24 Nov: page 2 was read first, then page 1,
        # and page 1's "goes on" was flagged although every page had been read).
        followed = any(t.get("tool") in READ_TOOLS and t.get("ok", True) and _same_list(u, t.get("url") or "")
                       for t in steps[:i])
        for t in steps[i + 1:]:
            res = str(t.get("result") or "")
            if not t.get("ok", True):
                continue
            if _same_list(u, t.get("url") or ""):                                  # opened page 2, 3 ...
                followed = True
            elif t.get("tool") == "extract" and t.get("url") == u and "This list goes on" not in res:
                followed = True                                                   # the list ended here
            elif t.get("tool") == "click" and t.get("url") == u and res.startswith("New text on the page"):
                followed = True                                                   # "Show more" loaded more
        if not followed:
            open_list = u
    return open_list


_IMAGE_NAME = re.compile(r"[\w\-. ()]+\.(?:png|jpe?g|webp|gif|bmp|tiff?)\b", re.I)


def _image_not_seen(state: AgentState) -> str:
    """An image file the person gave that the answer talks about, when no step sent that file to the vision model.
    Live 25 Nov: look (a screenshot of the empty browser tab) said "blank", and the checker passed "the image is
    completely blank" twice."""
    steps = state.get("steps") or []
    images = [m.group(0).strip() for s in steps if s.get("tool") == "list_files"
              for m in _IMAGE_NAME.finditer(str(s.get("result") or ""))]
    # ... or an image an earlier question in this chat used (a follow-up, live 25 Nov: answered from the earlier
    # answer, was asked for evidence, and then searched the web for the cheat sheet instead of reading the file).
    for h in state.get("history") or []:
        used = re.search(r"\(files used: (.*)\)\s*$", str(h.get("answer") or ""))
        if used:
            images += [n.strip() for n in used.group(1).split(", ") if _IMAGE_NAME.fullmatch(n.strip())]
    if not images:
        return ""
    seen = {str((s.get("args") or {}).get("file") or "").strip().lower() for s in steps
            if s.get("tool") in ("look", "read_file") and s.get("ok", True)}
    text = f"{state.get('task', '')} {state.get('answer') or ''}".lower()
    about = [n for n in dict.fromkeys(images) if n.lower() in text or re.search(
        r"\b(image|picture|photo|screenshot)\b|صور", text)]
    for name in about:
        if name.lower() not in seen:
            return name
    return ""


def _code_check(state: AgentState) -> tuple[dict, dict]:
    """Checks in code before the model's check: (problem as the checker would return it, extra state)."""
    answer = state.get("answer") or ""
    if state.get("salvaged"):
        return {}, {}
    if (NOTHING_NEW.search(answer) and not state.get("second_look") and ABOUT_NEW.search(state.get("task") or "")
            and not state.get("rejected")):   # "not sent because you said no" is not a reading of the page
        return ({"ok": False, "fix": "work",
                 "problem": "Before you report that nothing new came, look once more: open the conversation or inbox "
                            "again (go_to its address to reload it), read its NEWEST part (the bottom of a chat, the top "
                            "of an inbox; 'Text in view now' shows the screen) and name the newest item you see with its "
                            "time and sender. Only then answer."}, {"second_look": True})
    unseen = _image_not_seen(state)
    if unseen:
        return ({"ok": False, "fix": "work",
                 "problem": f"The answer is about the image file {unseen}, but no step looked at that file: look without "
                            "file= only sees the browser page. Call look with file=\"" + unseen + "\" (or read_file) "
                            "and answer from what it shows."}, {})
    open_list = _list_not_followed(state)
    if open_list and WHOLE_LIST.search(f"{state.get('task', '')} {answer}") and not LIMITED.search(answer):
        return ({"ok": False, "fix": "work",
                 "problem": f"The list at {open_list} goes on (the extract said it has a Next / Show more control) but "
                            "only its first part was read, and the task or the answer is about the whole list (the "
                            "cheapest, the best, the only one, all). Open the next page, extract again, and answer from "
                            "every page."}, {})
    return {}, {}


# The answer says the data could not be read, or that there is none
NO_DATA_CLAIM = re.compile(
    r"\b(unable|could not|couldn't|cannot|can't|not able|failed)\b[^.]{0,50}\b(retrieve|read|access|see|get|extract|"
    r"load)\b|\bno (data|values|rows|cell values|records)\b|\b(is|was|looks|appears|seems)\s+(to be\s+)?(empty|blank)\b|"
    r"\bblank grid\b|لا توجد بيانات|لا يحتوي على بيانات|فارغ|لم أتمكن من (قراءة|الوصول|استخراج)", re.I)


def _task_sheet_cells(ctx: Ctx, state: AgentState) -> str:
    """The cells (SHEET CELLS block) of the Google Sheet open now, or else of the last one opened in this task; ''."""
    urls = [ctx.browser.url] + [s.get("url") for s in reversed(state.get("steps") or [])]
    sheet = next((u for u in urls if u and sheet_export_url(u)), None)
    if not sheet:
        return ""
    try:
        return ctx.browser.sheet_cells(sheet) or ""
    except Exception:
        return ""


def _sheet_not_read(ctx: Ctx, state: AgentState) -> dict:
    """Checked in code: an answer that says a Google Sheet's data cannot be read (or is empty) while this browser can
    read its cells. Server and local, 6 Dec: "the sheet contains no data rows" / "I was unable to retrieve any data:
    the grid is a canvas" for a sheet with 30 rows - and the model checker passed both."""
    if not NO_DATA_CLAIM.search(str(state.get("answer") or "")):
        return {}
    cells = _task_sheet_cells(ctx, state)
    rows = re.search(r"(\d+) data rows", cells.split("\n", 1)[0])
    if not rows or int(rows.group(1)) == 0:
        return {}
    return {"ok": False, "fix": "work",
            "problem": (f"The answer says the sheet's data cannot be read or is empty, but this browser reads it: "
                        f"{cells.split(chr(10), 1)[0]} Its cells and a SUMMARY worked out by code are shown with the "
                        "sheet's page (read_table gives every row). Answer from them.")}


# The checker saying an action HAPPENED ("the agent added an item to the cart", "the message was sent").
CLAIMED_ACTION = re.compile(
    r"\b(added|adds|adding)\b[^.]{0,40}\b(cart|basket|bag)\b|\b(was|were|has been|have been) (sent|submitted|posted|"
    r"ordered|booked|purchased|bought|deleted)\b|\b(placed|submitted|sent|booked|purchased|bought|posted) (an?|the)\b",
    re.I)
_READ_ONLY = {"extract", "read_page", "find_in_page", "read_table", "read_file", "list_files", "look", "web_search",
              "go_to", "back", "scroll", "switch_tab", "note", "hover", "finish", "give_up", "ask_user"}


def _check_text(s: dict, limit: int) -> str:
    """A step result for the checker, cut to `limit` characters, but a sheet's SUMMARY is always kept whole. Local
    6 Dec: 30 rows of cells filled the 1800 characters, and the checker called a right dashboard "not supported by
    the sheet data, which only shows a few rows"."""
    res = str(s.get("result") or "")
    i = res.find(SHEET_SUMMARY)
    if i < 0:
        return res[:limit]
    summary = res[i:].split("\nOther tabs:", 1)[0][:4000]
    if i <= limit:
        return res[:i] + summary
    return res[:limit] + "\n(... more rows here; the SUMMARY below counts every row)\n" + summary


# The checker asks for the sheet itself to be changed: a new or dashboard tab, charts, formulas.
SHEET_EDIT_CLAIM = re.compile(r"\b(new|dashboard|separate)\s+(\w+\s+)?(tab|sheet|worksheet)s?\b|\bcharts?\b|"
                              r"\bformulas?\b|\bvisuali[sz]ations?\b|\bpivot\b|"
                              r"\b(built|created|made|added|inserted|placed)\b[^.]{0,40}\b(sheet|spreadsheet|tab)s?\b",
                              re.I)
# ...but a problem with the answer's own numbers is never waved through
NUMBERS_WRONG = re.compile(r"\b(wrong|incorrect|not correct|does not match|do not match|mismatch|miscount|not supported|"
                           r"made[- ]up|invented|missing (rows?|students?|items?|values?))\b", re.I)
# The person asks for the sheet itself to be changed: "add a tab", "put a chart in the sheet", "write it into my sheet"
WANTS_SHEET_CHANGE = re.compile(r"\b(add|write|put|insert|create|make|build|type|fill|draw)\b[^.\n]{0,40}\b(in|into|"
                                r"inside|to)\s+(the|this|my|that)\s+(google\s+)?(sheet|spreadsheet|file|workbook)\b", re.I)


def _wants_unasked_sheet_change(state: AgentState, problem: str) -> bool:
    """True when the checker sends back an analysis of a sheet only because the person's sheet was not changed (a
    new tab, charts), and the task never asked to change it. Local 6 Dec: the CHECK rule alone did not stop this
    (4 of 4 checks asked for a dashboard tab), and on the person's own shared sheet the agent then added 36 empty
    tabs. Only for an answer with a table of numbers built from a sheet's SUMMARY."""
    if not SHEET_EDIT_CLAIM.search(problem) or NUMBERS_WRONG.search(problem) or "|" not in str(state.get("answer") or ""):
        return False
    asked = _asked_words(state)
    if WANTS_TAB.search(asked) or WANTS_SHEET_CHANGE.search(asked):
        return False
    return any(SHEET_SUMMARY in str(s.get("result") or "") for s in state.get("steps") or [])


def _claims_unseen_action(state: AgentState, problem: str) -> bool:
    """True when the checker says an action happened but no step shows it. Eval 24 Nov, twice: "the agent added an
    item to the cart (step 3)" about an extract step, with "Cart (0)" on the page; the right answer got a false
    warning. An action the agent really did leaves a result: "Added to Cart", "Sent", a click or key step."""
    if not CLAIMED_ACTION.search(problem):
        return False
    if _done_so_far(state):
        return False
    acts = [s for s in state.get("steps") or [] if s.get("ok", True) and s.get("tool") not in _READ_ONLY
            and s.get("tool") not in META_TOOLS]
    # only navigation clicks ("Now at ...") and ticked filters: nothing was added, sent or bought
    return all(s.get("tool") == "click" and re.match(r"(Now at|e\d+ \"[^\"]*\" is now (checked|unchecked))",
                                                       str(s.get("result") or "")) for s in acts)


def _pictures_seen(state: AgentState) -> str:
    """For the checker of a picture task: every picture opened and every vision answer, from ALL steps, in order.
    Host eval 3 Dec (WAQ-98): the checker passed "the Treasury" although step 5 had opened Al_Deir_Petra.JPG (the
    Monastery), and passed a description of View_of_Petra.jpg, another picture, as the main photo."""
    lines = []
    for s in state.get("steps") or []:
        tool, res, url = s.get("tool"), str(s.get("result") or ""), s.get("url") or ""
        if tool == "click" and s.get("ok", True) and IMAGE_ADDRESS.search(url):
            seen = res.split(OPENED_LOOK, 1)[1][:600] if OPENED_LOOK in res else " (not looked at)"
            lines.append(f"{s.get('n')}. opened the picture {_picture_name(url)}{seen}")
        elif tool == "look" and s.get("ok", True):
            args = s.get("args") or {}
            what = (f"the picture {args['ref']}" if args.get("ref") and "(only the picture" in res
                    else f"the file {args['file']}" if args.get("file") else "the whole screen")
            where = _picture_name(url) if IMAGE_ADDRESS.search(url) else url
            lines.append(f"{s.get('n')}. look at {what} on {where}: {res[:600]}")
    return ("PICTURES (every picture opened and every vision answer in this task, in order):\n" +
            ("\n".join(lines) if lines else "none: no picture was looked at"))


def _picture_evidence(state: AgentState) -> list[str]:
    """Each picture that was looked at, with its ref and file name: 'ref e20: file File:Al_Deir_Petra.JPG; vision:
    ...'. A look with ref= on the article gets the file name its ref opened in an earlier or later click."""
    steps = state.get("steps") or []
    names = {str((s.get("args") or {}).get("ref")): _picture_name(s.get("url") or "") for s in steps
             if s.get("tool") == "click" and s.get("ok", True) and IMAGE_ADDRESS.search(s.get("url") or "")}
    lines = []
    for s in steps:
        tool, res, url = s.get("tool"), str(s.get("result") or ""), s.get("url") or ""
        ref = str((s.get("args") or {}).get("ref") or "")
        if tool == "click" and s.get("ok", True) and IMAGE_ADDRESS.search(url):
            # an opened picture nobody looked at is listed too: eval 3 Dec, the main photo (Al_Deir, e20) was opened
            # but not seen, and the answer came from Treasury_petra_crop (e39), a picture lower on the page
            seen = res.split(OPENED_LOOK, 1)[1][:500] if OPENED_LOOK in res else "NOT looked at"
            at = PLACE.search(res)
            where = f"picture {at.group(1)} of {at.group(2)} on the page, " if at else ""
            line = f"ref {ref}: {where}file {_picture_name(url)}; vision: {seen}"
            if line not in lines:
                lines.append(line)
        elif tool == "look" and s.get("ok", True) and not (s.get("args") or {}).get("file"):
            if IMAGE_ADDRESS.search(url):
                lines.append(f"file {_picture_name(url)}; vision: {res[:500]}")
            elif ref and ref in names and "(only the picture" in res:
                lines.append(f"ref {ref}: file {names[ref]}; vision: {res[:500]}")
    return lines


def _picture_problem(ctx: Ctx, state: AgentState) -> str:
    """A short, focused second check for a picture task: does the answer name the subject of the picture it was
    about (its file name and what the vision model saw)? Eval 3 Dec (WAQ-98): the vision model described the right
    photo (Al_Deir_Petra.JPG, a rock-cut facade), the agent still wrote "the Treasury", and the long check passed it."""
    if not T.picture_task(state.get("task") or ""):
        return ""
    lines = _picture_evidence(state)
    if not any("vision: NOT looked at" not in line for line in lines):
        return ""
    user = (f"TASK: {state.get('task', '')}\n\nANSWER: {state.get('answer') or ''}\n\nPICTURES:\n" +
            "\n".join(f"- {line}" for line in lines))
    data = _chat_json(ctx, prompts.PICTURE, user, max_tokens=1200)
    if data.get("ok") is not False:
        return ""
    problem = str(data.get("problem") or "the answer names another subject than the picture shows").strip()
    log.info("Picture check: %s", problem)
    return (problem.rstrip(".") + ". Answer from the picture the task asks about: what the vision model saw in it and "
            "its file name. Do not name a subject only because it is famous or because a caption elsewhere says so.")


VIEW_MARK = "Text in view now"


def _page_for_check(text: str, view_cap: int = 1500, cap: int = 3000) -> str:
    """The page for the checker: what is on screen FIRST, then the start of the element list. Eval 24 Nov: the
    checker got the first 3000 characters, the on-screen text (a chat's newest message) comes last and was cut, so
    it rejected a right answer twice ("the page shows no such reply")."""
    i = text.find(VIEW_MARK)
    if i < 0:
        return text[:cap]
    view = text[i:i + view_cap]
    return view + "\n\nPAGE ELEMENTS (start):\n" + text[:max(0, cap - len(view))]


def _reload_for_second_look(ctx: Ctx, state: AgentState) -> str:
    """Open again the page the "nothing new" answer was read from (the last page read), so new messages show.
    Returns its address, or '' if it could not be opened."""
    url = ""
    for s in reversed(state.get("steps") or []):
        if s.get("tool") in ("read_page", "extract", "find_in_page", "read_table", "look", "go_to") and s.get("url"):
            url = s["url"]
            break
    url = url or ctx.browser.url
    if not url.startswith(("http://", "https://")):
        return ""
    try:
        ctx.browser.goto(url)
        ctx.snap = None
        return url
    except Exception as exc:   # BrowserError, or a test double without a browser
        log.info("Reload for the second look failed: %s", exc)
        return ""


def check(state: AgentState, config) -> dict:
    """The final check; words the person sent while it ran are read before the task ends (teammate's notes 16 Dec:
    words sent during the final check were accepted but never read)."""
    ctx = _ctx(config)
    out = _final_check(state, config)
    words = getattr(ctx, "has_words", None)
    if out.get("status") in ("done", "failed") and words and words() and not ctx.is_cancelled():
        log.info("The person spoke during the final check: the task goes on with their words.")
        return {**out, "status": "running"}
    return out


def _final_check(state: AgentState, config) -> dict:
    ctx = _ctx(config)
    code_problem, extra = _code_check(state)
    if not code_problem:
        code_problem = _sheet_not_read(ctx, state)
    if code_problem:
        out: dict[str, Any] = {**extra, "checks": state.get("checks", 0) + (0 if "second_look" in extra else 1)}
        if "second_look" in extra:
            # Reload in code, not by asking the model. Eval 24 Nov: told to reload the chat, the agent only scrolled
            # and sent the same "no reply" answer again, and the checker passed it (the reply came after a reload).
            reloaded = _reload_for_second_look(ctx, state)
            if reloaded:
                code_problem = {**code_problem, "problem": (
                    f"Before you report that nothing new came, look once more. The page {reloaded} was just reloaded "
                    "for you: read its NEWEST part now ('Text in view now': the bottom of a chat, the top of an inbox) "
                    "and name the newest item with its time and sender. Notes written before this reload may be out "
                    "of date: answer from what the page shows now.")}
                out["current_url"] = ctx.browser.url
        out.update(_record(ctx, state, {"tool": "check", "args": {}, "why": "Check the answer against what was seen",
                                        "result": f"Not OK: {code_problem['problem']}", "ok": False,
                                        "url": ctx.browser.url}))
        if out["checks"] >= MAX_CHECKS and "second_look" not in extra:
            out["status"] = "done"
            out["answer"] = (state.get("answer") or "") + f"\n\n(Note: not checked fully: {code_problem['problem']})"
        else:
            out["feedback"] = f"Your answer was checked and is not ready: {code_problem['problem']}"
            out["answer"] = ""
        return out
    shown = [s for s in (state.get("steps") or [])[-14:] if s.get("tool") not in ("recall",)]
    # The newest reading of a file (an image read by the vision model, a PDF part) in full: live 25 Nov, a cheat
    # sheet's text was cut at 700 characters here, and the checker called the rest of a right answer "not shown".
    whole = next((s for s in reversed(shown) if s.get("ok", True) and _reads_file(s)), None)
    # Every list read earlier with data: local 6 Dec (mirrors), the amazon.eg list was step 6 of 23, so the checker
    # never saw it and could not tell right items from made-up ones.
    reads = {}
    for s in state.get("steps") or []:
        if s.get("tool") in READ_TOOLS and s.get("ok", True) and _has_data(s) and s not in shown:
            reads[(s.get("url"), str((s.get("args") or {}).get("question") or ""))] = s
    earlier = sorted(reads.values(), key=lambda s: s.get("n") or 0)[-6:]

    def cut(s: dict) -> int:
        return 12000 if s is whole else 1800 if s.get("tool") in READ_TOOLS else 700
    results = "\n".join(f"{s['n']}. {s.get('tool')}: {_check_text(s, cut(s))}" for s in earlier + shown)
    try:
        page_text = ctx.browser.snapshot().text
        page = _page_for_check(page_text)
    except Exception:
        page_text, page = "", "(not available)"
    user = (f"TASK: {_task_with_changes(state)}\n{_answer_language_line(state)}\n{_today_line()}\n\nANSWER: {state.get('answer')}\nSOURCES: {state.get('sources')}\n\n"
            f"NOTES: {json.dumps(state.get('notes') or [], ensure_ascii=False)[:3000]}\n\n"
            f"DONE IN THIS TASK (from all steps, real results): {'; '.join(_done_so_far(state)) or 'nothing recorded'}\n\n"
            # Local 6 Dec: noon.com's block was step 2 of 15, out of the last 14 steps, and the checker twice sent
            # back an honest "Noon blocks automated browsers; here is Amazon.eg instead" answer.
            + (f"SITES THAT BLOCKED THE BROWSER IN THIS TASK (it cannot open them): {', '.join(blocked_sites(state))}\n\n"
               if blocked_sites(state) else "") +
            f"STEP RESULTS (lists read earlier, then the last steps):\n{results}\n\n"
            f"CURRENT PAGE (what the browser shows now):\n{page}")
    sheet_seen = _task_sheet_cells(ctx, state)
    if SHEET_SUMMARY in sheet_seen:
        # Local 6 Dec: the agent answered from the cells shown with the sheet's page (no reading step), and the
        # checker called a right 30-student dashboard "not supported by any evidence" twice.
        user += ("\n\nTHE GOOGLE SHEET'S CELLS (read by code from the sheet's own CSV export; the agent saw them with "
                 "the sheet's page, so numbers that match them ARE supported):\n" + _check_text({"result": sheet_seen}, 3000))
    if T.picture_task(state.get("task") or ""):
        user += "\n\n" + _pictures_seen(state)
    if state.get("history"):
        user = "EARLIER IN THIS CHAT:\n" + "\n".join(f"Q: {h['request']} A: {h['answer']}" for h in state["history"]) + "\n\n" + user
    if _form_was_sent(state, page_text):
        # Hosted 8 Dec: the form was sent ("formResponse"), and the checker said the answer's values were "not
        # supported by the page" (a thank-you page shows none), so the agent went back and filled it all again.
        data = {"ok": True}
    else:
        data = _chat_json(ctx, prompts.CHECK, user, max_tokens=1800)
    if "ok" not in data:   # the checker call failed or said nothing: try once more
        data = _chat_json(ctx, prompts.CHECK, user, max_tokens=1800)
    unchecked = "ok" not in data
    ok = data.get("ok", True) is not False
    if not ok and _claims_unseen_action(state, str(data.get("problem") or "")):
        log.info("Checker claimed an action no step shows; ignored: %s", data.get("problem"))
        data, ok = {"ok": True}, True
    if not ok and _wants_unasked_sheet_change(state, str(data.get("problem") or "")):
        log.info("Checker wanted the person's sheet changed, which the task did not ask; ignored: %s", data.get("problem"))
        data, ok = {"ok": True}, True
    if ok and not unchecked:
        wrong = _owner_problem(ctx, state, page_text) or _picture_problem(ctx, state)
        if wrong:
            data, ok = {"ok": False, "fix": "work", "problem": wrong}, False
    checks = state.get("checks", 0) + 1
    out: dict[str, Any] = {"checks": checks}
    out.update(_record(ctx, state, {"tool": "check", "args": {}, "why": "Check the answer against what was seen",
                                    "result": ("Could not run the check." if unchecked else "Answer OK.") if ok
                                    else f"Not OK: {data.get('problem')}", "ok": ok, "url": ctx.browser.url}))
    if ok:
        out["status"] = "done"
        if unchecked:   # never pass an unchecked answer off as checked
            out["answer"] = (state.get("answer") or "") + "\n\n(Note: this answer could not be checked automatically.)"
        if not state.get("sources"):
            out["sources"] = list(dict.fromkeys(n["source"] for n in state.get("notes") or [] if n.get("source")))[:5]
    elif state.get("salvaged"):  # the answer from the notes was not good enough: stop honestly
        out["status"] = "failed"
        out["answer"] = _give_up_text(state)
    elif checks >= MAX_CHECKS:
        out["status"] = "done"
        out["answer"] = (state.get("answer") or "") + f"\n\n(Note: the automatic check was not fully satisfied: {data.get('problem')})"
    elif data.get("fix") == "answer":
        # The work is done; only the words are missing. Do not browse again (eval: the agent shopped again after
        # such a check and put a second laptop in the cart).
        out["feedback"] = (f"Your answer was checked: {data.get('problem')} The work itself is done. Call finish "
                           "again now with a better answer, using only what you already found (notes, step results). "
                           "Do not repeat any action.")
        out["answer"] = ""
    else:
        out["feedback"] = (f"Your answer was checked and is not ready: {data.get('problem')} "
                           "Find what is missing on the web, then call finish again. Do not repeat actions that "
                           "already happened (an item already in the cart, a form already sent).")
        out["answer"] = ""
    return out


_NUMBER = re.compile(r"\d[\d,.\u066b\u066c ]*\d|\d")
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def _number_keys(text: str) -> list[tuple[str, int]]:
    """(digits only, position) of the numbers in a text; Arabic digits read as 0-9."""
    text = (text or "").translate(_AR_DIGITS)
    return [(re.sub(r"\D", "", m.group(0)), m.start()) for m in _NUMBER.finditer(text)]


def _owner_evidence(state: AgentState, limit: int = 6, page: tuple[str, str] | None = None) -> list[str]:
    """The lines of evidence (notes, step results) holding a number that is also in the answer. Live Wikipedia run,
    25 Nov: the note said "population of Jordan 11,734,000", the answer gave it as Amman's, and the main checker
    (a long input) passed it; asked about these lines alone, it caught it every time."""
    keys = {k for k, _ in _number_keys(state.get("answer") or "")
            if len(k) >= 3 and not (len(k) == 4 and 1900 <= int(k) <= 2100)}   # not years
    if not keys:
        return []
    # Each line names its page, readable: live run 25 Nov, extract wrote "population (2024) | 11,734,000" with no
    # owner, and only the page (the article about Jordan, %D8%A7... in the address) said whose it was.
    texts = [(str(n.get("fact") or ""), str(n.get("source") or "")) for n in state.get("notes") or []]
    texts += [(str(s.get("result") or ""), str(s.get("url") or "")) for s in state.get("steps") or []
              if s.get("tool") in ("extract", "read_page", "find_in_page", "read_table", "look", "note")]
    # The page the browser shows now, too (eval 3 Dec: the cart page said "ThinkPad T14 ... $629.00", but only the
    # first result page had been extracted, so this check called the right price "not in the evidence").
    if page and page[0]:
        texts.append(page)
    out: list[str] = []
    for text, page in texts:
        plain = text.translate(_AR_DIGITS)
        where = f"[on the page {unquote(page)[:120]}] " if page.startswith("http") else ""
        for k, pos in _number_keys(text):
            if any(k == key or k.startswith(key) for key in keys):
                bit = where + re.sub(r"\s+", " ", plain[max(0, pos - 160): pos + 80]).strip()
                if bit not in out:
                    out.append(bit)
                if len(out) >= limit:
                    return out
    return out


def _owner_problem(ctx: Ctx, state: AgentState, page_text: str = "") -> str:
    """A short, focused second check: is each number given for the thing the evidence says it belongs to?"""
    lines = _owner_evidence(state, page=(page_text, ctx.browser.url or "") if page_text else None)
    if not lines:
        return ""
    user = (f"TASK: {state.get('task', '')}\n\nANSWER: {state.get('answer') or ''}\n\nEVIDENCE:\n" +
            "\n".join(f"- {line}" for line in lines))
    data = _chat_json(ctx, prompts.OWNER, user, max_tokens=1200)
    if data.get("ok") is not False:
        return ""
    problem = str(data.get("problem") or "a number is given for another thing than the evidence says").strip()
    log.info("Owner check: %s", problem)
    return (problem.rstrip(".") + ". Find the value for the thing the task asks about (often on its own page), or "
            "say in the answer whose number it is.")


BLOCK_WORDS = re.compile(r"block|automat|robot|\bbots?\b|bot check|captcha|حجب|حظر|منع|آلي|الآلي|روبوت", re.I)


def blocked_sites(state: AgentState) -> list[str]:
    """Sites that blocked the browser in this task and that no person got past (Take over)."""
    steps = state.get("steps") or []
    out: list[str] = []
    for s in steps:
        if SITE_BLOCKED not in str(s.get("result") or "") or _passed_by_person(steps, s):
            continue
        where = str((s.get("args") or {}).get("url") or "") if s.get("tool") == "go_to" else str(s.get("url") or "")
        site = (safety.domain_of(where) or "").removeprefix("www.")
        if site and site not in out:
            out.append(site)
    return out


def _blocked_note(state: AgentState) -> str:
    """Tell the person plainly which websites do not accept automated browsers (the 6 Dec feedback: "if a website
    cannot accept automation, tell the user"). Plain code, so it never depends on the model remembering it; a site
    the answer already reports as blocked is not repeated."""
    answer = str(state.get("answer") or "")
    # sentences: a dot ends one only before a space (the dots in "www.noon.com" do not)
    lines = [l for l in re.split(r"[\n!؟?]|\.(?=\s|$)", answer) if BLOCK_WORDS.search(l)]
    missing = [site for site in blocked_sites(state)
               if not any(site.split(".")[0].lower() in l.lower() for l in lines)]
    if not missing:
        return ""
    names = ", ".join(missing)
    if _arabic(state):
        return (f"\n\nملاحظة: الموقع {names} لا يقبل المتصفحات الآلية (منع الوكيل من الدخول)، لذلك لم تُستخدم "
                "معلوماته. يمكنك فتحه بنفسك في متصفحك.")
    return (f"\n\nNote: {names} {'does' if len(missing) == 1 else 'do'} not accept automated browsers (it blocked "
            "the agent), so information from there is not included. You can open it yourself in your own browser.")


def learn(state: AgentState, config) -> dict:
    out = _learn_lessons(state, config) or {}
    if state.get("status") in ("done", "failed") and state.get("answer"):
        note = _blocked_note(state) + _sheet_charts(_ctx(config), state)
        if note:
            out = {**out, "answer": str(state.get("answer")) + note}
    return out


def _sheet_charts(ctx: Ctx, state: AgentState) -> str:
    """Charts for a dashboard of a Google Sheet, made in code from the sheet's own numbers and drawn by the app's
    page under the answer (local 6 Dec: "build simple dashboard" gave tables only; "draw a charts i mean"). The
    person's sheet is never changed for them."""
    if (state.get("status") != "done" or not WANTS_CHART.search(_asked_words(state))
            or "```chart" in str(state.get("answer") or "")):
        return ""
    urls = [ctx.browser.url if ctx.browser else ""] + [s.get("url") for s in reversed(state.get("steps") or [])]
    sheet = next((u for u in urls if u and sheet_export_url(u)), None)
    try:
        specs = ctx.browser.sheet_charts(sheet) if sheet else []
    except Exception:
        log.exception("Sheet charts failed for %s", sheet)
        specs = []
    return "".join("\n\n" + chart_block(s) for s in specs)


def _learn_lessons(state: AgentState, config) -> dict:
    ctx = _ctx(config)
    domains = [d for d in (state.get("domains") or []) if d]
    # Only a task that really succeeded teaches anything: lessons from failed attempts taught the agent its own
    # wrong habits (eval: "type the data in the formula bar" after a failed spreadsheet run).
    if not domains or state.get("status") != "done" or state.get("salvaged"):
        return {}
    # Nothing was done on any page: there is nothing to learn from (live, 26 Nov: 3 "lessons" about Instagram's chat
    # screen saved after a task whose only step was finish).
    if not _worked(state):
        return {}
    steps = "\n".join(f"{s['n']}. {s.get('tool')} {s.get('args')} @ {s.get('url')} -> {(s.get('result') or '')[:150]}"
                      for s in (state.get("steps") or [])[-25:])
    data = _chat_json(ctx, prompts.LEARN, f"TASK: {state['task']}\nRESULT: {state.get('status')}\nWEBSITES: {domains}\n"
                                          f"STEPS:\n{steps}", max_tokens=700)
    saved = []
    for item in (data.get("lessons") or [])[:3]:
        if not isinstance(item, dict):
            continue
        dom = safety.domain_of(str(item.get("domain", "")))
        lesson = str(item.get("lesson", ""))[:220]
        if dom and lesson:
            memory.remember(dom, lesson)
            saved.append(f"[{dom}] {lesson}")
    if saved:
        return _record(ctx, state, {"tool": "learn", "args": {}, "why": "Save lessons for next time",
                                    "result": "\n".join(saved), "ok": True, "url": ""})
    return {}


# ---------------------------------------------------------------- routing

def _same(a: dict, b: dict) -> bool:
    return a.get("tool") == b.get("tool") and a.get("args") == b.get("args")


def _stuck(state: AgentState) -> bool:
    all_steps = state.get("steps") or []
    # Only judge the steps since the last new plan: the new plan needs room to work.
    last_reflect = max((i for i, s in enumerate(all_steps) if s.get("tool") == "reflect"), default=-1)
    steps = [s for s in all_steps[last_reflect + 1:] if s.get("tool") not in ("recall", "check", "reflect", "learn")]
    if len(steps) >= 3 and _same(steps[-1], steps[-2]) and _same(steps[-2], steps[-3]):
        # The same click 3 times is fine while every click brings something new ("Show more" loading the next
        # reviews; eval: called a loop, the agent stopped early and counted 2 of 4 one-star reviews).
        if len({str(s.get("result") or "")[:400] for s in steps[-3:]}) < 3:
            return True
    if len(steps) >= 4 and not any(s.get("ok") for s in steps[-4:]):
        return True
    # 8 steps on one page, no note, and the results keep repeating: scrolling/reading in circles.
    # (Different results mean progress, e.g. pressing calculator buttons changes the display.)
    if len(steps) >= 8:
        last = steps[-8:]
        if (len({s.get("url") for s in last}) == 1 and not any(s.get("tool") == "note" for s in last)
                and len({(s.get("result") or "")[:400] for s in last}) <= 4):
            return True
    return False


def after_decide(state: AgentState) -> str:
    if state.get("status") in ("failed", "cancelled"):
        return "learn"
    if state.get("salvaged") and state.get("answer") and state.get("status") == "running" and not state.get("pending"):
        return "check"   # out of steps, answered from what was seen
    if not state.get("pending"):
        return "decide" if state.get("step_count", 0) < settings.max_steps + FORM_EXTRA_MAX + 2 else "learn"
    return "gate"


def after_execute(state: AgentState) -> str:
    if state.get("status") == "failed":
        return "learn"
    if state.get("repeat_rejects", 0) >= 2:
        return "stop_rejected"
    if state.get("answer") and state.get("status") == "running" and (state.get("steps") or [{}])[-1].get("tool") == "finish":
        return "check"
    if _stuck(state):
        if state.get("reflections", 0) >= MAX_REFLECTIONS:
            return "give_up"
        last = (state.get("steps") or [])[-1]
        if last.get("tool") != "reflect":
            return "reflect"
    return "decide"


GIVE_UP = "The agent got stuck and stopped after several new plans. "
GIVE_UP_AR = "توقف الوكيل لأنه لم يتقدم رغم عدة خطط جديدة. "


def _give_up_text(state: AgentState) -> str:
    """User 9 Dec (hosted): "failed after several plans without reason". The answer now says what blocked the agent:
    the last refused or failed step, in a short line."""
    last = next((s for s in reversed(state.get("steps") or []) if s.get("tool") not in ("reflect", "plan", "check")
                 and (str(s.get("result") or "").startswith("Refused") or s.get("ok") is False)), None)
    why = ""
    if last:
        said = re.sub(r"^Refused:\s*", "", str(last.get("result") or "")).split(". ")[0][:220]
        why = (f"آخر ما أوقفه (الخطوة {last.get('n')}، {last.get('tool')}): {said}. " if _arabic(state) else
               f"What blocked it last (step {last.get('n')}, {last.get('tool')}): {said}. ")
    return (GIVE_UP_AR if _arabic(state) else GIVE_UP) + why + _notes_summary(state)


HOLLOW_MARK = HOLLOW[:60]


def _salvage(ctx: Ctx, state: AgentState) -> dict | None:
    """A last answer before failing: from the notes, else from the text of the pages the model was shown
    (live 1 Dec: wttr.in showed "Sunny +27 °C" for Riyadh, the agent did not note it, and the task failed).
    The checker still decides."""
    notes = state.get("notes") or []
    if notes:
        notes_text = "\n".join(f"- {n['fact']} (source: {n['source']})" for n in distinct_notes(notes))
        data = _chat_json(ctx, prompts.SALVAGE, f"TASK: {state['task']}\n\nNOTES:\n{notes_text}", max_tokens=1500)
        answer = str(data.get("answer") or "").strip()
        if answer:
            return {"answer": answer, "salvaged": True, "status": "running",
                    "sources": list(dict.fromkeys(n["source"] for n in notes if n.get("source")))[:5]}
    pages = [(u, t) for u, t in list(ctx.seen.items())[-6:] if HOLLOW_MARK not in t]
    if not pages:
        return None
    text = "\n\n".join(f"URL: {u}\n{t}" for u, t in pages)
    data = _chat_json(ctx, prompts.SALVAGE_PAGES,
                      f"TASK: {_task_with_changes(state)}\n{_today_line()}\n\nTEXT:\n{text}", max_tokens=1500)
    answer, source = str(data.get("answer") or "").strip(), str(data.get("source") or "").strip()
    if not answer or source not in ctx.seen:
        return None
    evidence = str(data.get("evidence") or "").strip()[:300] or answer[:300]
    # The page's own words go into the notes, so the checker sees where the answer came from.
    return {"answer": answer, "salvaged": True, "status": "running", "sources": [source],
            "notes": notes + [{"fact": evidence, "source": source}]}


def give_up(state: AgentState, config) -> dict:
    """Out of ideas. If the notes or the pages seen already answer the task, answer from them."""
    return _salvage(_ctx(config), state) or {"status": "failed", "answer": _give_up_text(state)}


def after_give_up(state: AgentState) -> str:
    return "check" if state.get("salvaged") and state.get("status") == "running" else "learn"


def stop_rejected(state: AgentState, config) -> dict:
    whats = "; ".join(dict.fromkeys(r["what"] for r in state.get("rejected") or []))
    return {"status": "done", "answer": f"Not done: you rejected this action, so I stopped ({whats}). " + _notes_summary(state)}


def after_check(state: AgentState) -> str:
    return "learn" if state.get("status") in ("done", "failed") else "decide"


HELPER_APPROVAL = {"approved": False, "note": "You are a helper agent: you only look things up. Do not do this; "
                                             "finish with what you found."}
HELPER_REPLY = {"text": "Nobody can answer a helper agent. Continue with what you have, or finish."}


def run_helpers(ctx: Ctx, state: AgentState, tasks: list[str]) -> tuple[str, list[dict]]:
    """delegate: each sub-task is done by a helper agent (the same graph, its own browser tabs, no risky actions).
    They run one after another in this worker; their steps appear in the task's trace as "helper N: ..."."""
    from langgraph.checkpoint.memory import MemorySaver

    if ctx.helper:
        return "Helpers cannot start helpers.", []
    tasks = SP.group([t.strip() for t in tasks if t and t.strip()], settings.helpers)   # more: grouped, not dropped
    if not tasks:
        return f"Give 2 to {settings.helpers} sub-tasks.", []
    lines, notes = [], []
    call = state.get("step_count", 0) + 1
    started = state.get("started") or time.time()
    for i, sub_task in enumerate(tasks, 1):
        hid = f"{ctx.task_id}-s{call}h{i}"
        child = None
        # A fair share of the task's time left, with about a minute kept to join the answers. Time a helper does
        # not use goes to the next ones. Without this, 3 helpers of 5 minutes each overran the 10-minute task.
        left = ctx.max_seconds - (time.time() - started) - 60
        seconds = int(min(300, max(60, left / (len(tasks) - i + 1))))
        try:
            child = ctx.browser.child(hid)
            ctx.browser.live_source = child.screenshot  # the live view follows the helper
            hctx = Ctx(task_id=hid, browser=child, llm=ctx.llm, helper=True,
                       on_step=lambda st, i=i: ctx.on_step({**st, "tool": f"helper {i}: {st.get('tool')}"}),
                       # The person's stop and new words end the helper (the main agent then reads the words), and
                       # their pause pauses it (teammate's notes 16 Dec: helpers ignored words and pause)
                       on_tokens=ctx.on_tokens, is_cancelled=lambda: ctx.is_cancelled() or ctx.has_words(),
                       wait_if_paused=ctx.wait_if_paused, search_url=ctx.search_url,
                       max_steps=settings.helper_steps, max_seconds=seconds,
                       env=T.Env(task_id=ctx.task_id))
            CONTEXTS[hid] = hctx
            graph = build_graph(MemorySaver())
            cfg = {"configurable": {"thread_id": hid}, "recursion_limit": 400}
            res = graph.invoke({"task_id": hid, "task": sub_task, "start_url": "", "history": []}, cfg)
            while res.get("__interrupt__") and not ctx.is_cancelled():
                kind = (res["__interrupt__"][0].value or {}).get("kind")
                res = graph.invoke(Command(resume=HELPER_APPROVAL if kind == "approval" else HELPER_REPLY), cfg)
            status, answer = res.get("status") or "failed", (res.get("answer") or "").strip()
            sources = res.get("sources") or []
        except Exception as exc:  # one helper failing must not stop the others
            log.exception("Helper %s crashed", hid)
            status, answer, sources = "failed", f"The helper stopped: {type(exc).__name__}", []
        finally:
            CONTEXTS.pop(hid, None)
            ctx.browser.live_source = None
            if child is not None:
                child.close()
        lines.append(f"Helper {i} ({sub_task}): {status.upper()}: {answer[:900]}" +
                     (f" Sources: {', '.join(sources[:3])}" if sources else ""))
        if status == "done" and answer:
            notes.append({"fact": f"{sub_task} -> {answer[:600]}", "source": (sources or ["helper agent"])[0]})
        if ctx.is_cancelled():
            break
        if ctx.has_words():
            lines.append("The person spoke while the helpers worked: the other helpers did not start. Read the "
                         "person's words and go on from them.")
            break
    return "\n".join(lines), notes


def build_graph(checkpointer=None):
    g = StateGraph(AgentState)
    # Each node and each hand-over is a span in the task's MLflow trace (webagent/tracing.py).
    for name, fn in (("recall", recall), ("plan", plan), ("split", split), ("decide", decide), ("gate", gate),
                     ("execute", execute), ("reflect", reflect), ("check", check), ("learn", learn),
                     ("give_up", give_up), ("stop_rejected", stop_rejected)):
        g.add_node(name, tracing.node(name, fn))
    g.add_edge(START, "recall")
    g.add_edge("recall", "plan")
    g.add_edge("plan", "split")
    g.add_edge("split", "decide")
    g.add_conditional_edges("decide", tracing.route("decide", after_decide), ["gate", "decide", "learn", "check"])
    g.add_edge("gate", "execute")
    g.add_conditional_edges("execute", tracing.route("execute", after_execute),
                            ["check", "reflect", "decide", "learn", "give_up", "stop_rejected"])
    g.add_edge("reflect", "decide")
    g.add_conditional_edges("check", tracing.route("check", after_check), ["learn", "decide"])
    g.add_conditional_edges("give_up", tracing.route("give_up", after_give_up), ["check", "learn"])
    g.add_edge("stop_rejected", "learn")
    g.add_edge("learn", END)
    return g.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------- checkpointer

_saver = None
_saver_lock = threading.Lock()


def checkpointer():
    """SqliteSaver locally, PostgresSaver in production (same DATABASE_URL). Several worker threads run
    tasks at once (WA_WORKERS), so it is made once under a lock and the pool has a connection per worker."""
    global _saver
    if _saver is not None:
        return _saver
    with _saver_lock:
        if _saver is None:
            _saver = _make_saver()
    return _saver


def _make_saver():
    if settings.is_postgres:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg_pool import ConnectionPool

        url = settings.database_url.replace("postgresql+psycopg://", "postgresql://")
        size = max(5, settings.workers + 2)
        pool = ConnectionPool(url, max_size=size, open=True, kwargs={"autocommit": True, "prepare_threshold": 0})
        saver = PostgresSaver(pool)
        saver.setup()
        return saver
    else:
        import sqlite3

        from langgraph.checkpoint.sqlite import SqliteSaver

        path = settings.database_url.replace("sqlite:///", "")
        cp_path = str(path).replace(".db", "_checkpoints.db")
        conn = sqlite3.connect(cp_path, check_same_thread=False, timeout=30)
        conn.execute("PRAGMA journal_mode=WAL")  # readers do not wait for the writing task
        saver = SqliteSaver(conn)  # SqliteSaver locks its own connection between threads
        saver.setup()
        return saver
