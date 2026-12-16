"""What a voice and the chat box share: text a person can hear (no links, no date patterns, no long lists), the
letters of a text without their spelling variants, and when the chat box's "yes" may approve a step. The call itself
is webagent/talker."""
from __future__ import annotations

import re


def is_arabic(text: str) -> bool:
    return len(re.findall(r"[؀-ۿ]", text or "")) >= 2


def _norm(text: str) -> str:
    t = re.sub(r"[ً-ْـ]", "", (text or "").lower())   # Arabic short vowels and the stretch mark
    t = t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ة", "ه").replace("ى", "ي")
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", t)).strip()


# ---------------------------------------------------------------- text a person can hear

_MD_LINK = re.compile(r"\[([^\]\n]{1,120})\]\((?:https?://|www\.)[^\s)]+\)")
_URL = re.compile(r"(?:https?://|www\.)\S+|\b(?:[a-z0-9-]+\.)+(?:com|net|org|sa|eg|ae|jo|io|co|uk|gov|edu|info|me|ly|gl)"
                  r"(?:/\S*)", re.I)
_LINK_WORD = re.compile(r"(?:\b(?:links?|url|source|sources|address)|رابط|الرابط|روابط|المصدر|المصادر)\s*[:：]\s*(?=[,.،؛;)\]]|$)",
                        re.I | re.M)
# A date or time pattern a form shows ("(YYYY-MM-DD)", "mm/dd/yyyy", "HH:MM"): hosted 12 Dec, the voice read it out
# letter by letter. It stays on the screen; the person just says the date and the agent writes it in that form.
_FORMAT_HINT = re.compile(r"\s*\(?\b(?:[ymd]{1,4}[-/.][ymd]{1,4}[-/.][ymd]{1,4}|hh:mm(?::ss)?(?:\s*[ap]m)?)\b\)?", re.I)


def speakable(text: str) -> str:
    """Text a person can hear: a link [label](address) keeps only its label; bare addresses go (a voice that reads
    "h t t p s colon slash slash..." helps nobody: the links stay on the screen); empty "Link:" leftovers go too;
    date and time patterns like "(YYYY-MM-DD)" go (they are for the screen, not the ear)."""
    t = _FORMAT_HINT.sub("", text or "")
    t = _MD_LINK.sub(r"\1", t)
    t = _URL.sub("", t)
    t = _LINK_WORD.sub("", t)
    t = re.sub(r"\(\s*\)|\[\s*\]", "", t)
    t = re.sub(r"[ \t]+([,.،؛;:!?؟])", r"\1", t)
    t = re.sub(r"([.,،؛;])(?:\s*\1)+", r"\1", t)
    return re.sub(r"[ \t]{2,}", " ", t).strip()


_ITEM = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+(.+)$")


def spoken_question(text: str) -> str:
    """The agent's question as a person would say it on the phone. A list of 3 or more items (a form's fields) is
    never read out whole (user 8 Dec): its first line, how many there are, and the first one only."""
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    items = [m.group(1).strip() for ln in lines if (m := _ITEM.match(ln))]
    if len(items) < 3:
        return speakable(text)
    intro = next((speakable(ln) for ln in lines if not _ITEM.match(ln)), "")
    if intro.rstrip().endswith((":", "：")):   # "Sure! I opened the form. It asks 6 things:" -> "Sure! I opened the form."
        parts = re.split(r"(?<=[.!?؟،,])\s+", intro.rstrip(" :："))
        intro = " ".join(parts[:-1]) if len(parts) > 1 else ""
    first = re.sub(r"\s*\((?:text|date[^)]*)\)", "", speakable(items[0]))
    if is_arabic(text):
        more = f"فيه {len(items)} أسئلة. نبدأ بالأول: {first}؟ وتقدر تعطيني الإجابات وحدة وحدة."
    else:
        more = f"There are {len(items)} questions. Let's start with the first one: {first}? You can answer one by one."
    return (intro.rstrip(" ,،") + " " + more) if intro else more


# ---------------------------------------------------------------- a yes typed in the chat box

YES = re.compile(r"\b(yes|yeah|yep|approve|approved|go ahead|do it|send it|confirm|ok(ay)?|sure)\b|"
                 r"(نعم|أيوه|ايوه|ايوا|أيوا|\bاه\b|\bآه\b|اكيد|أكيد|موافق|وافق|ابعث|إبعث|ارسل|أرسل|اعتمد|كمل|تمام|يلا)", re.I)
NO = re.compile(r"\b(no|nope|don'?t|do not|stop|cancel|wait)\b|(\bلا\b|\bلأ\b|\bمش\b|بلاش|وقف|استنى|الغي|إلغ)", re.I)
MONEY = re.compile(r"\b(buy|purchase|pay|payment|checkout|check out|place (the )?order|order now|subscribe|donate|"
                   r"transfer|card)\b|(شراء|اشتر|ادفع|دفع|إتمام الطلب|اتمام الطلب|اطلب|الدفع|بطاقة|تحويل|اشتراك)", re.I)


def voice_approval_problem(heard: str, pending: dict | None) -> str:
    """Why a "yes" in words must not approve this action ("" = it may). Purchases always need the Approve button."""
    if not pending or pending.get("kind") != "approval":
        return "nothing is waiting for approval"
    what = " ".join(str(x) for x in (pending.get("message"), (pending.get("action") or {}).get("what"),
                                    (pending.get("action") or {}).get("tool")) if x)
    if MONEY.search(what):
        return "money"
    if NO.search(heard) or not YES.search(heard):
        return "not a clear yes"
    return ""
