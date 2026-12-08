"""Small talk gets a friendly reply at once: no browser, no plan, no check.

User 8 Dec: "good boy" after an exchange-rate answer ran the whole agent (7 steps, 29,975 tokens), and its check
then judged "Thank you!" against the old task ("the answer does not include the USD to JOD rate"). A message made
only of a greeting, thanks, praise, a goodbye or "how are you" is not a web job: it is answered here.
Anything else in the message ("thanks, now find flights to Cairo") is a job and runs as before.
"""
from __future__ import annotations

import re

_KINDS: dict[str, list[str]] = {
    "thanks": [
        r"thanks?", r"thank you( (so|very) much)?", r"thanks a lot", r"many thanks", r"thx", r"ty", r"tysm",
        r"cheers", r"appreciate it", r"much appreciated",
        r"شكرا( جزيلا| لك| لكم)?", r"شكرن", r"مشكور(ين|ه)?", r"يعطيك العافيه", r"الله يعطيك العافيه",
        r"جزاك الله خير(ا)?", r"تسلم( ايدك| يدك)?", r"ثانكس", r"ميرسي",
    ],
    "praise": [
        r"good (boy|girl|bot|job|work)", r"great( job| work)?", r"well done", r"nice( one| job| work)?",
        r"perfect", r"awesome", r"excellent", r"amazing", r"cool", r"brilliant", r"good", r"very good",
        r"you are (the best|great|awesome|amazing)", r"you'?re (the best|great|awesome|amazing)", r"love it",
        r"ممتاز", r"احسنت", r"كفو", r"كفوو+", r"شاطر", r"رائع", r"جميل", r"حلو", r"عاش", r"عاشت ايدك", r"يا سلام",
        r"زين", r"والله زين", r"بطل",
    ],
    "greet": [
        r"hi+", r"hello+", r"hey+( there)?", r"hiya", r"yo", r"good (morning|afternoon|evening)",
        r"السلام عليكم( ورحمه الله( وبركاته)?)?", r"سلام", r"مرحبا", r"مرحبتين", r"هلا+( والله)?", r"اهلا+( وسهلا)?",
        r"هاي", r"صباح الخير", r"مساء الخير", r"صباح النور", r"مساء النور",
    ],
    "how": [
        r"how are you( doing)?( today)?", r"how'?s it going", r"what'?s up", r"sup",
        r"كيف ?حالك", r"كيفك", r"شلونك", r"كيف الحال", r"علومك", r"وش ?اخبارك", r"اخبارك",
    ],
    "bye": [
        r"bye+", r"goodbye", r"see you( later| soon)?", r"good ?night", r"take care",
        r"مع السلامه", r"باي", r"الله معك", r"تصبح على خير", r"في امان الله",
    ],
}
_FILL = r"(?:and|so|very|really|much|so much|bro|man|dude|buddy|sir|my friend|agent|bot|و|يا|يا صديقي|حبيبي|اخوي|يالغالي|الغالي)"
_PHRASE = "|".join(f"(?:{p})" for ps in _KINDS.values() for p in ps)
_WHOLE = re.compile(rf"^(?:(?:و?(?:{_PHRASE})|{_FILL})\s*)+$", re.I)   # "شكرا وكفو": و joins the word
_PART = {k: re.compile(rf"(?:^|\s)و?(?:{'|'.join(f'(?:{p})' for p in ps)})(?=\s|$)", re.I) for k, ps in _KINDS.items()}

_REPLIES = {
    "thanks": ("You're very welcome! 😊 Happy to help. Just tell me whenever you need something else.",
               "العفو، تحت أمرك دايمًا! 😊 إذا احتجت أي شي ثاني قولي."),
    "praise": ("Thank you, that's kind of you! 😊 I'm glad it helped. What would you like me to do next?",
               "تسلم، كلامك يفرّح! 😊 سعيد إنها فادتك. وش تبيني أسوي لك بعدها؟"),
    "greet": ("Hi there! 👋 How can I help you today? I can search the web, compare prices, read pages and files, "
              "or fill a form for you.",
              "هلا والله! 👋 كيف أقدر أخدمك اليوم؟ أقدر أبحث لك، أقارن أسعار، أقرأ صفحات وملفات، أو أعبّي نموذج عنك."),
    "how": ("I'm doing great, thanks for asking! 😊 How can I help you today?",
            "الحمد لله تمام، الله يسلمك! 😊 كيف أقدر أخدمك اليوم؟"),
    "bye": ("Goodbye, and take care! 👋 I'm here whenever you need me.",
            "مع السلامة، في أمان الله! 👋 موجود متى ما احتجتني."),
}
# "ok", "sure", "yes" are not here: after "Want me to add it to your cart?" they are a job, and the agent reads the chat.
_ORDER = ("thanks", "how", "greet", "praise", "bye")   # "good morning" is a greeting, "good boy" praise
_AR = re.compile(r"[؀-ۿ]")


def _plain(text: str) -> str:
    t = (text or "").lower()
    t = re.sub(r"[إأآا]", "ا", t).replace("ة", "ه").replace("ى", "ي")
    t = re.sub(r"[ً-ْـ]", "", t)               # Arabic marks and the stretch line
    t = re.sub(r"[^\w\s']", " ", t)                            # emoji, punctuation
    return re.sub(r"\s+", " ", t.replace("_", " ")).strip()


def reply(text: str) -> str | None:
    """A friendly answer when the message is only small talk, else None (a real job)."""
    if not text or len(text) > 80 or "\n" in text.strip() or re.search(r"https?://|www\.", text):
        return None
    t = _plain(text)
    if not t or not _WHOLE.match(t):
        return None
    kind = next((k for k in _ORDER if _PART[k].search(t)), None)
    if kind is None:
        return None
    en, ar = _REPLIES[kind]
    return ar if _AR.search(text) else en
