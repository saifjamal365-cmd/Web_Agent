"""Done, partly done or failed: what a finished job really achieved (user 9 Dec: "done when it retrieved what was
asked, failed when the agent could not complete or could not retrieve something"; then "what if the response has
some information that makes sense?" -> a third status).

The agent ends a job with `finish` even when its answer is "I could not find the price" or "the site needs a
login", and the job was shown as Done. Here a model reads the request and the final answer and classifies it:

    done     every part of the request was retrieved or completed
    partial  useful information was found or part of the work was done, but at least one part is missing
    failed   nothing useful was found or done (site down, blocked, login needed, no real answer)

with one short reason in the request's language. When no model can be asked (no key, an error, a test's fake model),
plain code looks for clear "could not" words instead.
"""
from __future__ import annotations

import logging
import re

log = logging.getLogger(__name__)

OUTCOMES = ("done", "partial", "failed")

PROMPT = """You classify the result of a web agent's job.
The person asked:
<request>
{request}
</request>
The agent's final answer:
<answer>
{answer}
</answer>
Reply with JSON only: {{"outcome": "done" or "partial" or "failed", "reason": "..."}}
- "done": the answer gives everything the request asked for (the facts were retrieved, or the action was completed,
  like a form sent or a message posted). A short answer is fine if it is complete.
- "partial": the answer gives real, useful information or part of the work was done, but at least one part of the
  request is missing (one of two prices not found, a list shorter than asked, a form filled but not sent).
- "failed": nothing useful for the request: the agent could not open, find, read, reach, log in or finish, and
  gives no real part of what was asked (only an apology, an error, or advice to do it yourself).
- A friendly reply to small talk ("hi", "thanks") is "done".
- reason: one short sentence, written in {language} only. For partial and failed say what is missing; for done
  say what was delivered. No links."""

# Local 9 Dec: reasons came back in Spanish and Chinese for English requests ("in the language of the request" was
# not enough). The language is now named, and a reason in another script is dropped.
FOREIGN = re.compile(r"[぀-ヿ㐀-鿿가-힯Ѐ-ӿ]")


# Arabizi: Arabic written in Latin letters with numbers for sounds (7 = ح, 3 = ع, 2 = ء, 5 = خ, 9 = ق): "shu a7san
# laptop ta7t 500 JD". User 13 Dec (hosted): an English answer to "7otli awwal 2 b table" was judged "Partly done:
# the response is in English instead of Arabic". The person wrote in Latin letters: an English answer is right.
_ARABIZI_WORD = re.compile(r"(?<![\w])(?:[a-z]*[a-z][23579][a-z]+|[23579][a-z]{2,})(?![\w])", re.I)


def is_arabizi(text: str) -> bool:
    t = text or ""
    if re.search(r"[؀-ۿ]", t):
        return False
    words = _ARABIZI_WORD.findall(t)
    # two such words, or one that starts with a sound number or has 7 inside ("7otli awwal 2 b table", "a7san");
    # "b2b", "p2p", "w3schools" alone are English
    return len(words) >= 2 or any(re.match(r"[3579]", w) or "7" in w for w in words)


def _language(text: str) -> str:
    if re.search(r"[؀-ۿ]", text or ""):
        return "Arabic"
    if is_arabizi(text):
        return ("English (the request is Arabizi: Arabic written in Latin letters, so an answer in English, or in "
                "Arabic, is in the right language: never call that a language problem)")
    return "English"


# Clear "could not" words, for when no model can be asked
NOT_DONE = re.compile(
    r"\b(couldn'?t|could not|can'?t|cannot|unable to|was not able|wasn'?t able|failed to|did not find|didn'?t find|"
    r"no (?:results?|information|data) (?:was |were )?found|not (?:available|accessible)|requires? (?:you to )?(?:log|sign) ?in|"
    r"blocked|access denied|i'?m sorry, but)\b|"
    r"لم أتمكن|لم استطع|لم أستطع|ما قدرت|ما لقيت|ما حصلت|تعذر|تعذّر|لا يمكنني|لم أجد|غير متاح|يتطلب تسجيل الدخول|للأسف",
    re.I)
_SENTENCES = re.compile(r"[^.!?؟\n]+[.!?؟]?")


def by_words(answer: str) -> dict:
    """The fallback. "could not" words with no other real content: failed; with other sentences that carry facts
    (a number, or a longer line): partial; no such words: done."""
    m = NOT_DONE.search(answer or "")
    if not m:
        return {"outcome": "done", "reason": ""}
    reason = _sentence_with(answer, m.start())
    useful = [s for s in (x.strip() for x in _SENTENCES.findall(answer))
              if s and not NOT_DONE.search(s) and (re.search(r"\d", s) or len(s.split()) >= 6)]
    return {"outcome": "partial" if useful else "failed", "reason": reason}


def _sentence_with(text: str, at: int) -> str:
    start = max(text.rfind(".", 0, at), text.rfind("\n", 0, at), text.rfind("؟", 0, at), text.rfind("!", 0, at)) + 1
    ends = [i for i in (text.find(".", at), text.find("\n", at), text.find("؟", at)) if i != -1]
    end = min(ends) + 1 if ends else len(text)
    return re.sub(r"\s+", " ", text[start:end]).strip()[:240]


def classify(request: str, answer: str, llm=None) -> dict:
    """{"outcome": "done" | "partial" | "failed", "reason": str} for a job that ended with an answer."""
    from webagent.charts import without_charts
    answer = without_charts(answer or "").strip()
    if not answer:
        return {"outcome": "failed", "reason": "The agent gave no answer."}
    if llm is not None:
        try:
            from webagent.llm import parse_json
            reply = llm.chat([{"role": "user", "content": PROMPT.format(language=_language(request), request=(request or "")[:2000],
                                                                         answer=answer[:4000])}],
                             json_mode=True, max_tokens=400, temperature=0, reasoning="low")
            got = parse_json(reply.text or "")
            outcome = str(got.get("outcome") or "").strip().lower()
            if outcome in OUTCOMES:
                reason = str(got.get("reason") or "").strip()[:300]
                if _language(reason) != _language(request) or FOREIGN.search(reason):
                    reason = by_words(answer)["reason"] if outcome != "done" else ""   # never a reason in a language the person did not use
                return {"outcome": outcome, "reason": reason}
        except Exception as exc:   # a classifier problem never changes a job: the words decide instead
            log.info("Outcome: the model could not classify, using the words: %s", exc)
    return by_words(answer)
