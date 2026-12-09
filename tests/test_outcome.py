"""Done, partly done or failed (user 9 Dec): Done only when everything asked for was retrieved or completed;
Partly done when useful facts came back but a part is missing; Failed when nothing useful did."""
from types import SimpleNamespace

from webagent import outcome, task_view
from webagent.store import db


class FakeLLM:
    def __init__(self, text: str):
        self.text, self.calls = text, []

    def chat(self, messages, **kw):
        self.calls.append((messages, kw))
        return SimpleNamespace(text=self.text)


def test_the_model_decides_and_gives_a_reason():
    llm = FakeLLM('{"outcome": "partial", "reason": "The price of the second phone was not found."}')
    got = outcome.classify("Compare the prices of iPhone 17 and Galaxy S26", "iPhone 17: 3,999 SAR. Galaxy S26: "
                           "I could not open the store page.", llm)
    assert got == {"outcome": "partial", "reason": "The price of the second phone was not found."}
    assert llm.calls[0][1]["json_mode"] is True
    assert "partial" in llm.calls[0][0][0]["content"]
    done = outcome.classify("Capital of Australia?", "Canberra.", FakeLLM('{"outcome": "done", "reason": "Found."}'))
    assert done["outcome"] == "done"
    failed = outcome.classify("x", "Sorry.", FakeLLM('{"outcome": "failed", "reason": "The site was down."}'))
    assert failed["outcome"] == "failed"


def test_without_a_model_clear_words_decide():
    assert outcome.classify("weather in Riyadh", "It is 24°C and sunny in Riyadh.")["outcome"] == "done"
    got = outcome.classify("price of X", "I'm sorry, but I couldn't find the price on the site.")
    assert got["outcome"] == "failed" and "couldn't find" in got["reason"]
    assert outcome.classify("سعر الذهب", "للأسف ما قدرت أفتح الموقع.")["outcome"] == "failed"
    assert outcome.classify("x", "")["outcome"] == "failed"


def test_without_a_model_found_facts_with_a_gap_are_partly_done():
    got = outcome.classify("prices on Apple and Amazon", "Apple sells the iPhone 17 Pro Max for 5,099 SAR. "
                           "I couldn't open the Amazon page because it was blocked.")
    assert got["outcome"] == "partial" and "Amazon" in got["reason"]
    ar = outcome.classify("سعر الآيفون في أبل وأمازون", "سعر الآيفون في أبل 5099 ريال. للأسف ما قدرت أفتح أمازون.")
    assert ar["outcome"] == "partial"


def test_a_broken_model_reply_falls_back_to_the_words():
    assert outcome.classify("x", "Done: the form was sent.", FakeLLM("not json"))["outcome"] == "done"
    assert outcome.classify("x", "I was unable to log in.", FakeLLM('{"outcome": "maybe"}'))["outcome"] == "failed"


def test_partly_done_is_a_final_state_the_voice_knows():
    assert "partial" in db.FINAL
    assert task_view.STATES["partial"] == "partly_succeeded"
    v = {"id": "j1", "version": "v2", "answers": [], "finished": True, "state": "partly_succeeded", "result": "Apple: 5,099 SAR.", "missing": "The Amazon price.",
         "steps": 3, "told_while_working": [], "question": None}
    said = task_view.news(v, {"id": "j1", "version": "v1", "finished": False, "steps": 3})
    assert said[0]["priority"] == "now" and "Missing: The Amazon price." in said[0]["what"]


def test_the_reason_is_in_the_persons_language_never_another():
    """Local 9 Dec: reasons came back in Chinese and Spanish for English requests."""
    from webagent import outcome

    class Fake:
        def __init__(self, text):
            self.text, self.prompts = text, []
        def chat(self, messages, **kw):
            self.prompts.append(messages[0]["content"])
            return type("R", (), {"text": self.text})()
    llm = Fake('{"outcome": "failed", "reason": "提供的 Python 版本和发布日期不正确"}')
    got = outcome.classify("What is the latest Python version?", "I could not open python.org.", llm)
    assert got["outcome"] == "failed" and "提供" not in got["reason"]
    assert "written in English only" in llm.prompts[0]
    ar = Fake('{"outcome": "partial", "reason": "لم يذكر المصدر"}')
    assert outcome.classify("في أي سنة انضم الأردن للأمم المتحدة؟", "1955", ar)["reason"] == "لم يذكر المصدر"
    assert "written in Arabic only" in ar.prompts[0]
