"""Fixes from the persona test run (hosted and local, 13 Dec): dead sites, Arabizi, plain plans, weekend dates."""
from webagent.agent import graph, prompts
from webagent.outcome import _language, is_arabizi


def _go(url, result, n=1):
    return {"n": n, "tool": "go_to", "args": {"url": url}, "why": "", "result": result, "ok": False, "url": ""}


def test_a_site_that_does_not_exist_is_not_opened_again():
    gone = _go("https://migration.gov.ge/en", "Could not open https://migration.gov.ge/en: Page.goto: "
               "net::ERR_NAME_NOT_RESOLVED at https://migration.gov.ge/en", n=6)
    state = {"steps": [gone]}
    why = graph._repeat_reason(state, "go_to", {"url": "https://migration.gov.ge/en/visa-free-countries"}, "")
    assert why and "does not exist" in why and "another website" in why
    assert graph._repeat_reason(state, "go_to", {"url": "http://www.migration.gov.ge"}, "")
    # another host on the same domain still opens (mfa.gov.ge worked while migration.gov.ge did not)
    assert graph._repeat_reason(state, "go_to", {"url": "https://mfa.gov.ge/en"}, "") is None
    slow = _go("https://www.gov.ge", "Could not open https://www.gov.ge: Page.goto: net::ERR_CONNECTION_TIMED_OUT at x")
    assert "does not answer" in graph._repeat_reason({"steps": [slow]}, "go_to", {"url": "https://gov.ge/"}, "")


def test_arabizi_is_understood_and_english_answers_are_the_right_language():
    assert is_arabizi("shu a7san laptop la programming ta7t 500 JD")
    assert is_arabizi("7otli awwal 2 b table")
    for english in ["find AirPods Pro 2 price on amazon.sa", "w3schools python tutorial", "p2p apps", "Intel i5-8350U"]:
        assert not is_arabizi(english), english
    line = graph._language_line({"task": "7otli awwal 2 b table"})
    assert "Arabizi" in line and "never a language problem" in line
    assert "never call that a language problem" in _language("7otli awwal 2 b table")
    assert _language("وش ارخص حليب") == "Arabic" and _language("find milk") == "English"


def test_plan_steps_are_plain_words_not_tool_calls():
    got = graph._plain_steps(["go_to {'url': 'https://migration.gov.ge/en/visa-free-countries'}",
                              "find_in_page {'ref': 'e0', 'words': 'Jordan'}",
                              "click {'ref':'<ref_of_the_product_link_found>'}", "Open Booking.com and search Petra"])
    assert got == ["Open https://migration.gov.ge/en/visa-free-countries", "Find on the page Jordan",
                   "Click the right link", "Open Booking.com and search Petra"]
    assert all("{" not in s and "e0" not in s for s in got)
    assert "never as a tool call" in prompts.REFLECT and "never as a tool call" in prompts.PLAN


def test_today_has_the_weekday_and_the_local_weekend():
    line = graph._today_line()
    assert any(day in line for day in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"))
    assert "weekend is Friday and Saturday" in line


def test_a_local_currency_means_local_shops():
    assert "local currency" in prompts.PLAN and "general knowledge" in prompts.PLAN


def test_today_lists_the_next_days_and_the_coming_weekend_dates():
    import time
    line = graph._today_line()
    days = [time.localtime(time.time() + 86400 * i) for i in range(1, 15)]
    assert all(time.strftime("%a %d %b", d) in line for d in days)
    fri = next(d for d in days if d.tm_wday == 4)
    assert f"mean {time.strftime('%A %d %B', fri)}" in line and "never work out a weekday yourself" in line


def test_the_checker_gets_only_the_answer_language_not_plan_words():
    line = graph._answer_language_line({"task": "7otli awwal 2 b table"})
    assert line.startswith("ANSWER LANGUAGE: English") and "needs no plan" in line
    assert graph._answer_language_line({"task": "وش ارخص حليب"}).startswith("ANSWER LANGUAGE: Arabic")


def test_reflect_never_plans_from_memory():
    assert "Never plan to answer from memory" in prompts.REFLECT


def test_absence_on_a_page_is_not_an_answer():
    assert "NOT found on a page" in prompts.CHECK and "Not finding something is not a fact" in prompts.SYSTEM


def test_a_form_option_is_not_evidence_and_earlier_checks_count():
    assert "drop-down list" in prompts.CHECK and "earlier check in the steps" in prompts.CHECK
