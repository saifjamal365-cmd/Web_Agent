"""Is a new message for the job that runs now, or a new job? Decided in code, the same way for the chat box and the
voice call (user 16 Dec: "if a new task comes it drops the whole plan and restarts the Edge browser").

    classify(text, running_request) -> "change" | "new" | "unclear"

"change": words for the running job ("write Amman in English", "the cheaper one", "and Jeddah too", "go back"). It
          goes to that job as an instruction: the job keeps its plan, its notes and its browser.
"new":    clearly another job ("new task: ...", another site named with no change words, a long request that shares
          nothing with the running one).
"unclear": neither is clear. Nothing is stopped: the person is asked "add it to the running job, or start a new one?".
"""
import re

from webagent import voice

# Words that ask for another job.
NEW_WORDS = re.compile(
    r"\b(new (task|job|search|question|request)|another (task|job|thing|question|request|search)|something else|"
    r"(a )?different (task|job|thing|question)|forget (it|that|this|about)|never ?mind|start over|start again|"
    r"separate (task|job))\b|"
    r"(مهمة جديدة|مهمه جديده|طلب جديد|شغلة جديدة|شغله جديده|شي ثاني|شيء ثاني|شي جديد|سؤال ثاني|سؤال جديد|"
    r"انس |انسى|خلنا من|خلك من|غير الموضوع|موضوع ثاني|موضوع جديد|ابدأ من جديد|ابدا من جديد)", re.I)

# "Stop it and search for X": stop the job, then a job of its own (user 16 Dec call: "أبيك توقف وتدور على Lenovo
# laptops على Amazon" was read as unclear, and "stop that and find ..." as a change). Only with more words after it.
STOP_THEN = re.compile(
    r"\b(stop|cancel|quit|drop|leave)\b.{0,25}?\b(and|then)\b.{6,}|"
    r"(توقف|وقف|اوقف|أوقف|وقّف|بطل|اترك|الغ|ألغ|خلاص)\S*\s+.{0,25}?(و|ثم |بعدين )\S*.{6,}", re.I | re.S)

# Words that change or add to the job that runs now.
CHANGE_WORDS = re.compile(
    r"\b(write|type|put|enter|fill|use|change|make it|instead|rather|replace|correct|fix|spell|select|choose|pick|"
    r"in english|in arabic|go back|back to|next page|previous|scroll|click|press|open (it|that|this|the)|"
    r"also|too|as well|plus|add|include|skip|remove|only|cheaper|cheapest|first one|second one|third one|"
    r"last one|other one|that one|this one|\w+ one|the same|compare|sort|filter|more details|tell me more|continue|"
    r"keep going|go on|carry on|wait|hold on|stop)\b|"
    r"(اكتب|اكتبها|اكتبه|حط|ضع|استخدم|استعمل|غير|غيّر|بدل|عدل|عدّل|اختار|اختر|بالانجليزي|بالإنجليزي|بالعربي|"
    r"ارجع|رجع|الصفحة|اضغط|افتح|كمان|بعد|زيد|ضيف|أضف|اضف|شيل|احذف|بس |فقط|الأرخص|الارخص|الأول|الاول|الثاني|"
    r"الثالث|الأخير|الاخير|نفس|هذا|هذي|هذه|ذاك|قارن|رتب|فلتر|تفاصيل|كمل|استمر|واصل|انتظر|استنى|وقف)", re.I)

# The person's own details for the running job (a form): never a job of their own.
DETAILS = re.compile(r"\bmy (full )?(name|email|e-mail|phone|mobile|number|address|birthday|birth date|job|title|city)\b|"
                     r"\bi am \d+|\bi'?m \d+|[\w.+-]+@[\w-]+\.[\w.]+|(\+?\d[\d\s-]{7,}\d)|"
                     r"(اسمي|ايميلي|إيميلي|بريدي|رقمي|جوالي|عنواني|وظيفتي|عمري|مدينتي|تاريخ ميلادي)", re.I)

# "and Jeddah?", "و جدة؟", "then the price": a short follow-up joined to the running job.
JOINED = re.compile(r"^\W*((ok|okay|so|well|then|طيب|تمام|زين|اوكي|أوكي|يلا)\W+)?"
                    r"((and|also|plus|what about|how about)\b|وش عن|وبعدين|ثم|و\S)", re.I)

# A site or a web address named in the text.
SITE = re.compile(r"https?://[^\s]+|www\.[^\s]+|\b[a-z0-9-]+\.(com|net|org|sa|eg|jo|io|co|gov|edu|ai)(\.[a-z]{2})?\b",
                  re.I)

_SMALL = set("""
the a an and or of to in on at for with from by is are be am me my i you your it its this that these those please
can could would will want need like know tell show find get give let lets now just what whats how which who where
when about some any all there here then than so well into out up do does did have has had not no yes ok okay
و في من على عن الى الي مع هل وش ايش شو طيب تمام زين يلا اوكي ابي ابغي ابغا اعرف لي لك ممكن لو سمحت الحين الان يا تكفي كذا عشان انا
انت حق عند كل ثم او ولا اذا وين كيف ليش متي كم
""".split())


def main_words(text: str) -> set[str]:
    """The text's main words: plain letters, "ال" taken off, small words left out."""
    out = set()
    for w in voice._norm(SITE.sub(" ", text or "")).split():
        if len(w) > 4 and w[:2] == "ال":
            w = w[2:]
        if w in _SMALL or (len(w) < 3 and not w.isdigit()):
            continue
        out.add(w)
    return out


def _sites(text: str) -> set[str]:
    out = set()
    for m in SITE.finditer(text or ""):
        host = re.sub(r"^https?://", "", m.group(0).lower()).split("/")[0]
        out.add(host.removeprefix("www."))
    return out


def _shares(a: set[str], b: set[str]) -> bool:
    """A main word in both, or two long words with the same first four letters (Riyadh / Riyadh's)."""
    return bool(a & b) or any(len(x) >= 5 and len(y) >= 5 and x[:4] == y[:4] for x in a for y in b)


def classify(text: str, running_request: str) -> str:
    text = (text or "").strip()
    if not text:
        return "unclear"
    if not (running_request or "").strip():
        return "new"
    if NEW_WORDS.search(text) or (STOP_THEN.search(text) and not re.search(r"كمل|continue|resume|later|بعدين|wait", text, re.I)):
        return "new"
    if DETAILS.search(text):
        return "change"   # a name, an email or a phone for the running job (an email is no other site)
    words, job = main_words(text), main_words(running_request)
    changes = bool(CHANGE_WORDS.search(text))
    other_site = bool(_sites(text) - _sites(running_request))
    if other_site:
        # "use amazon.sa instead" changes the job; "open noon.com and find a phone" is another job
        return "change" if changes and len(words) <= 6 else "new"
    if _shares(words, job) or (JOINED.search(text) and len(words) <= 3):
        return "change"
    if changes:
        # "the cheaper one" changes the job; "find the cheapest flight to Dubai" may be a job of its own: ask
        return "change" if len(words) <= 4 else "unclear"
    if len(words) <= 1:
        return "change"   # "Jeddah?": one word is not a job of its own
    if len(words) >= 4:
        return "new"      # a whole request that shares nothing with the running job
    return "unclear"


# Words the person chose to ADD to the running job ("Add to it"): a second part of the same job, never a new task
# that replaces the first (user 16 Dec: the gold price was added to the Jeddah job, and the check then said the
# answer gave Jeddah "instead of the gold price, which is the current request").
ADD_PREFIX = "ALSO DO (as well as the task, not instead of it): "


def plain(text: str) -> str:
    """The person's own words, without the mark (what the chat, the steps and the voice show)."""
    text = HINT.sub("", (text or "").strip()).strip()
    return text[len(ADD_PREFIX):].strip() if text.startswith(ADD_PREFIX) else text


# "طيب، وجدة؟" is "OK, and Jeddah?": in Arabic "و" joins the next word, and the agent opened the city Oujda instead
# (user 16 Dec, the chat box; the voice had this hint already).
_AR_WORD = re.compile(r"[ء-ي]+")
HINT = re.compile(r"\s*\(A short follow-up: in .*?\)\s*$", re.S)


def and_hint(text: str) -> str:
    """A note for a short Arabic follow-up whose word starts with "و" ("and"), else ""."""
    if len(main_words(text)) > 3:
        return ""
    joined = [w for w in _AR_WORD.findall(text or "") if len(w) >= 4 and w[0] == "و" and w not in _SMALL]
    if not joined:
        return ""
    w = joined[0]
    return (f"\n(A short follow-up: in \"{w}\" the \"و\" most likely means \"and\", so it is \"{w[1:]}\". Do the same "
            f"as the task for it, as well.)")


def as_addition(text: str) -> str:
    text = (text or "").strip()
    return text if text.startswith(ADD_PREFIX) else ADD_PREFIX + text


def ask_text(arabic: bool, running_request: str) -> str:
    """The one question when it is not clear."""
    job = re.sub(r"\s+", " ", running_request or "").strip()
    job = job if len(job) <= 80 else job[:79].rstrip() + "…"
    if arabic:
        return f"فيه مهمة شغالة الحين: «{job}». أضيف كلامك لها، ولا أوقفها وأبدأ مهمة جديدة؟"
    return f"A job is running now: \"{job}\". Add this to it, or stop it and start a new job?"
