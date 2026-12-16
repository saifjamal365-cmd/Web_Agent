"""What the call and the chat box share: text that can be heard, the agent's question as it is asked aloud and its
choices, the chat box's "yes", and Arabic words for a form's options. The call itself: tests/test_talker_*.py."""
from types import SimpleNamespace

from webagent import task_view
from webagent import voice as V


def test_the_language_of_a_text():
    assert V.is_arabic("ارجع للتاب اللي قبل") and not V.is_arabic("go back to the previous tab")


def test_a_yes_in_words_never_approves_paying_or_an_unclear_answer():
    buy = {"kind": "approval", "message": "Click 'Buy now'?", "action": {"tool": "click", "what": "Buy now"}}
    send = {"kind": "approval", "message": "Send the message to Omar?", "action": {"tool": "click", "what": "Send"}}
    assert V.voice_approval_problem("yes go ahead", buy) == "money"
    assert V.voice_approval_problem("نعم اشتري", {"kind": "approval", "message": "إتمام الطلب؟", "action": {}}) == "money"
    assert V.voice_approval_problem("maybe later", send) == "not a clear yes"
    assert V.voice_approval_problem("لا استنى", send) == "not a clear yes"
    assert V.voice_approval_problem("نعم ابعثها", send) == ""
    assert V.voice_approval_problem("yes", None) == "nothing is waiting for approval"


def test_the_choices_are_read_from_the_question():
    def choices(text):
        return task_view.question_of({"message": text})["choices"]
    assert choices("Marital status (Single / Married / Divorced)?") == ["Single", "Married", "Divorced"]
    assert choices("Date of birth (dd/mm/yyyy)?") == []   # a format, not choices
    assert choices("The form asks:\n1. Name (a / b)\n2. Email\n3. Phone") == []
    assert choices("What is your full name?") == []


def _form_snap():
    return SimpleNamespace(url="https://docs.google.com/forms/d/x/viewform", refs={
        "e1": {"role": "input:text", "name": "Full Name", "type": "text", "value": "Saif Ali"},
        "e2": {"role": "input:email", "name": "Email Address", "type": "email", "value": ""},
        "e3": {"role": "input:text", "name": "Date of Birth", "type": "text", "value": ""},
        "e4": {"role": "input:text", "name": "Mobile Number", "type": "text", "value": ""},
        "e5": {"role": "input:radio", "name": "Single", "group": "Marital Status", "checked": False},
        "e6": {"role": "input:radio", "name": "Married", "group": "Marital Status", "checked": False},
        "e7": {"role": "button", "name": "Submit"},
    })


def test_form_slots_have_siri_statuses_and_real_types():
    from webagent.agent.graph import form_slots
    slots = {s["field"]: s for s in form_slots(_form_snap())}
    assert set(slots) == {"Full Name", "Email Address", "Date of Birth", "Mobile Number", "Marital Status"}
    assert slots["Full Name"]["status"] == "success" and slots["Full Name"]["value"] == "Saif Ali"
    assert slots["Email Address"] == {"field": "Email Address", "type": "email", "status": "needs_value"}
    assert slots["Date of Birth"]["type"] == "date"          # 8 Dec: a birthday was taken as a phone number
    assert slots["Mobile Number"]["type"] == "phone"
    assert slots["Marital Status"]["status"] == "needs_choice"
    assert slots["Marital Status"]["choices"] == ["Single", "Married"]


def test_asked_field_names_the_one_field_a_question_is_about():
    from webagent.agent.graph import asked_field, form_slots
    slots = form_slots(_form_snap())
    assert asked_field(slots, "Great! What's your date of birth?") == "Date of Birth"
    assert asked_field(slots, "And your email?") == "Email Address"
    assert asked_field(slots, "Are you single or married?") == "Marital Status"
    assert asked_field(slots, "What do you think of the weather?") == ""


def test_a_filled_field_is_never_asked_again():
    from webagent.agent.graph import _asks_filled_field
    c = SimpleNamespace(snap=_form_snap())
    assert "already holds" in _asks_filled_field(c, "What's your full name?")
    assert _asks_filled_field(c, "Is Saif Ali your full name, or should I change it?") == ""
    assert _asks_filled_field(c, "What's your email address?") == ""


def test_the_choices_are_the_fields_not_the_words_of_the_question():
    from webagent.agent.graph import form_slots
    action = {"tool": "ask_user", "form": form_slots(_form_snap()), "field": "Date of Birth"}
    asked = task_view.question_of({"message": "When were you born (day / month)?", "action": action})
    assert asked == {"say": "When were you born (day / month)?", "choices": []}
    pick = task_view.question_of({"message": "Single or married?", "action": {**action, "field": "Marital Status"}})
    assert pick["choices"] == ["Single", "Married"]


def _bday_snap():
    return SimpleNamespace(url="https://docs.google.com/forms/d/e/x/viewform", refs={
        "e3": {"role": "input:text", "name": "Full Name", "type": "text", "value": "سيف الدين جمال"},
        "e4": {"role": "input:email", "name": "Email Address", "type": "email", "value": "safjamal@gmail.com"},
        "e5": {"role": "input:date", "name": "التاريخ", "group": "Birthday", "type": "date", "value": ""},
        "e6": {"role": "input:text", "name": "Job Title", "type": "text", "value": ""},
    })


def test_the_birthday_question_is_not_a_repeat_of_the_email_question():
    """Local 9 Dec: "Please provide your Birthday ... for the form" was refused 15 times as a repeat of "Please
    provide your Email Address for the form" and the job failed."""
    from webagent.agent import graph
    state = {"task": "https://docs.google.com/forms/d/e/x/viewform", "steps": [
        {"n": 3, "tool": "ask_user", "args": {"question": "Please provide your Full Name for the form:"},
         "result": "The person answered: سيف الدين جمال."},
        {"n": 4, "tool": "ask_user", "args": {"question": "Please provide your Email Address for the form:"},
         "result": "The person answered: safjamal@gmail.com"}]}
    bday = "Please provide your Birthday (date) for the form in YYYY-MM-DD format:"
    assert graph._asked_before(state, bday, _bday_snap()) is None
    assert "already asked" in str(graph._asked_before(state, "Please provide your Email Address for the form:",
                                                       _bday_snap()))


def test_arabic_choice_words_count_as_the_english_option():
    from webagent.voice_turns import same_choice
    assert same_choice("Single", "أنا أعزب") and same_choice("Single", "عازب.") and same_choice("Married", "متزوج")
    assert not same_choice("Married", "عازب")


def test_the_agent_may_tick_single_when_the_person_said_azib():
    from webagent.agent import graph
    snap = SimpleNamespace(url="https://docs.google.com/forms/d/e/x/viewform", refs={
        "e3": {"role": "input:radio", "name": "Single", "group": "Marital Status", "checked": False},
        "e4": {"role": "input:radio", "name": "Married", "group": "Marital Status", "checked": False}},
        element=lambda ref: snap.refs.get(ref))
    state = {"task": "https://docs.google.com/forms/d/e/x/viewform", "steps": [
        {"n": 32, "tool": "ask_user", "args": {"question": "ما هي حالتك الاجتماعية؟ اختر: Single, Married"},
         "result": "The person answered: عازب."}]}
    c = SimpleNamespace(snap=snap)
    assert graph._made_up_value(c, state, "click", SimpleNamespace(ref="e3")) == ""
    assert graph._made_up_value(c, state, "click", SimpleNamespace(ref="e4"))   # Married was never said


def test_a_form_does_not_send_the_agent_to_sign_in():
    from webagent.agent import graph
    refs = {"e2": {"role": "link", "name": "Sign in to Google to save your progress"},
            "e3": {"role": "input:text", "name": "Full Name", "type": "text", "value": ""},
            "e4": {"role": "input:email", "name": "Email Address", "type": "email", "value": ""}}
    snap = SimpleNamespace(url="https://docs.google.com/forms/d/e/x/viewform", refs=refs, element=refs.get)
    c = SimpleNamespace(snap=snap)
    state = {"task": "https://docs.google.com/forms/d/e/x/viewform"}
    assert "do not need a sign-in" in graph._sign_in_on_form(c, state, "e2")
    assert graph._sign_in_on_form(c, {"task": "sign in to my Google account"}, "e2") == ""
    assert graph._sign_in_on_form(c, state, "e3") == ""
