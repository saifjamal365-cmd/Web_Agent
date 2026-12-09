"""click_on_screen: the vision model finds a point on a drawn page (canvas game) and the browser clicks it."""
import io
import json

from PIL import Image

from webagent.agent import vision
from webagent.agent import tools as T


class FakeReply:
    def __init__(self, text):
        self.text, self.tokens, self.cut = text, 10, False


class FakeLLM:
    """Answers each locate pass from a list, and records what it was asked."""
    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def chat(self, messages, **kw):
        self.asked.append(messages[0]["content"][0]["text"])
        return FakeReply(json.dumps(self.answers.pop(0)))


def _shot(w=1280, h=860):
    out = io.BytesIO()
    Image.new("RGB", (w, h), (250, 250, 250)).save(out, "JPEG")
    return out.getvalue()


def test_the_grid_keeps_the_size_and_a_zoom_is_bigger():
    data, w, h = vision._grid(_shot(), 100)
    assert (w, h) == (1280, 860)
    assert Image.open(io.BytesIO(data)).size == (1280, 860)
    _, zw, zh = vision._grid(_shot(), 40, (200, 100, 640, 540), zoom=1.5)
    assert (zw, zh) == (660, 660)


def test_locate_uses_the_zoomed_point_and_tells_the_model_the_part():
    llm = FakeLLM({"found": True, "x": 480, "y": 500, "what": "One Player"},
                  {"found": True, "x": 485, "y": 497, "what": "One Player button"})
    spot, tokens = vision.locate(llm, _shot(), "the One Player button", (1280, 860))
    assert spot == {"found": True, "x": 485, "y": 497, "what": "One Player button"}
    assert tokens == 20
    assert "ZOOMED PART" in llm.asked[1] and "page x 260 to 700" in llm.asked[1]


def test_a_zoomed_point_outside_the_part_is_not_trusted():
    llm = FakeLLM({"found": True, "x": 480, "y": 500}, {"found": True, "x": 50, "y": 50})
    spot, _ = vision.locate(llm, _shot(), "x", (1280, 860))
    assert (spot["x"], spot["y"]) == (480, 500)


def test_not_found_says_what_is_there_instead():
    llm = FakeLLM({"found": False, "what": "a big play button"})
    spot, _ = vision.locate(llm, _shot(), "the One Player button", (1280, 860))
    assert spot == {"found": False, "what": "a big play button"}


def test_a_point_off_the_screen_is_refused():
    llm = FakeLLM({"found": True, "x": 5000, "y": 10})
    spot, _ = vision.locate(llm, _shot(), "x", (1280, 860))
    assert spot["found"] is False


def test_the_tool_is_in_the_gestures_group_and_risky_words_need_approval():
    assert "click_on_screen" in T.TOOLS and "click_on_screen" in T.GROUPS["gestures"]
    assert T.gate("click_on_screen", T.ClickOnScreen(target="the Buy now button", why="t"), None).kind == "approval"
    assert T.gate("click_on_screen", T.ClickOnScreen(target="the middle square", why="t"), None).kind == "ok"


def test_a_retry_tells_the_model_where_the_missed_clicks_went():
    # user 9 Dec: the same question gave the same wrong point six times in a row
    llm = FakeLLM({"found": True, "x": 312, "y": 375}, {"found": True, "x": 312, "y": 375})
    vision.locate(llm, _shot(), "the middle left cell", (1280, 860), wrong=[(220, 360)])
    assert "WRONG" in llm.asked[0] and "(220, 360)" in llm.asked[0]
