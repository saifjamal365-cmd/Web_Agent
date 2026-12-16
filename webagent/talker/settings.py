"""The voice library's settings as the Web Agent serves them (`load`), each only where the environment's own `T2V_*`
does not set it:

- **What the approved talker runs on**: the second look at a pause (a whole order does not wait out the silence), a
  quick yes over a read-back, the output guard's retries, warm connections, longer calls (a person watches a job for
  minutes without a word). The talker's effort is the library's own, medium, and so is Nearfield, on.
- **What this app gives it**: its Groq key, the agent's own Groq model to think with, join keys made once and kept in
  data/voice, its storage there, and the words that forms and web jobs use.
- **Who hears** is Groq's Whisper (user 16 Dec: "use just Groq for speech to text and text to speech"); ElevenLabs'
  Scribe only when it is chosen by name (WA_VOICE_HEAR=elevenlabs, or T2V_STT__PROVIDER), even if its key is set."""
from __future__ import annotations

import json
import os
import secrets
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from webagent import auth
from webagent.config import DATA, settings

if TYPE_CHECKING:
    from t2_agentic_voice import VoiceSettings

FOLDER: Path = DATA / "voice"

VOCABULARY: Final = (
    "Google Form", "Gmail", "Hotmail", "Outlook", "Yahoo", "at", "dot com", "Single", "Married", "Divorced",
    "Widowed", "AI Engineer", "Full Name", "Email Address", "Birthday", "Job Title", "Marital Status",
    "Years of Experience", "Submit", "أربعة", "أربعين", "أرسل", "جيميل", "هوتميل", "آت", "دوت كوم", "أعزب",
    "متزوج", "مطلق", "أرمل",
    # places people give in forms (hosted 12 Dec: "Amman" was heard as "a man")
    "Amman", "Irbid", "Zarqa", "Aqaba", "Madaba", "Jerash", "Karak", "Mafraq", "Jordan", "Riyadh", "Jeddah",
    "Mecca", "Medina", "Dammam", "Khobar", "Saudi Arabia", "عمّان", "إربد", "الزرقاء", "العقبة", "مادبا",
    "جرش", "الكرك", "المفرق", "الأردن", "الرياض", "جدة", "مكة", "المدينة", "الدمام", "الخبر", "السعودية")

# I would like, next, tomorrow, we want, you want, of, leave it, sir, look
DIALECT: Final = ("ودي", "الجاي", "بكرة", "نبي", "تبغى", "حقت", "خلها", "طويل العمر", "شوف")


def _set(*names: str) -> bool:
    """Whether the environment sets one of these `T2V_` settings itself."""
    return any(os.environ.get(f"T2V_{name}") for name in names)


def hearing_provider() -> str:
    """Who hears the person (the module's docstring)."""
    chosen = (os.environ.get("T2V_STT__PROVIDER") or os.environ.get("WA_VOICE_HEAR") or "groq").strip().lower()
    return "elevenlabs" if chosen == "elevenlabs" else "groq"


def _join() -> dict[str, Any]:
    """A join key made once and kept in data/voice (never printed)."""
    file = FOLDER / "join_keys.json"
    FOLDER.mkdir(parents=True, exist_ok=True)
    if not file.exists():
        file.write_text(json.dumps({"k1": secrets.token_urlsafe(48)}), encoding="utf-8")
        try:
            os.chmod(file, 0o600)
        except OSError:
            pass
    return {"keys_file": str(file), "current_kid": next(iter(json.loads(file.read_text(encoding="utf-8"))))}


def _ours() -> dict[str, dict[str, Any]]:
    """Every setting this app turns on, by its group."""
    return {
        "warmup": {"at_start": True, "at_join": True, "after_cancel": True},
        "turns": {"smart_turn_threads": 2, "early_at_stop": True, "second_look": True},
        "session": {"progress_beat_ms": 100, "early_over_reply": True},
        "guard": {"question_stop_drops_calls": True, "drop_stage_notes": True, "plain_speech": True,
                  "retry_claims": True, "retry_ids": True, "retries_per_turn": 2, "min_id_digits": 5},
        # A talker's tokens count its thinking too: at the library's 1,024 a longer answer was cut in the middle.
        "llm": {"max_requests_per_turn": 4, "retry_rejected": True, "reply_line_always": True, "switch_note": True,
                "max_output_tokens": 2048},
        "interruptions": {"answer_yes_over_question": True, "yes_over_read_back": True},
        # The call moves to the language it hears. Scribe says how sure it is of it in one request; Whisper does not,
        # so a long turn is sent a second time, unnamed.
        "stt": {"provider": hearing_provider(),
                "live_language": "hinted" if hearing_provider() == "elevenlabs" else "detected"},
        "tts": {"provider": "groq", "spoken_numbers": "by_register", "voice_by_script": True},
        "words": {"vocabulary": list(VOCABULARY), "dialect": list(DIALECT), "saudi_first": True,
                  "hold_reply_language": True},
        "limits": {"idle_s": 900.0, "max_call_s": 3600.0, "actions_per_caller_per_day": 500},
        "storage": {"var_dir": str(FOLDER)},
    }


def load() -> VoiceSettings:
    """The settings of the voice in this process."""
    from t2_agentic_voice import VoiceSettings

    values: dict[str, Any] = {group: {name: value for name, value in given.items()
                                      if not _set(group.upper(), f"{group}__{name}".upper())}
                              for group, given in _ours().items()}
    if not _set("ENV"):
        values["env"] = "prod" if auth.enabled() else "dev"
    if not _set("GROQ__API_KEY", "GROQ__API_KEY_FILE"):
        values["groq"] = {"api_key": settings.groq_api_key}
    if not _set("JOIN", "JOIN__KEYS", "JOIN__KEYS_FILE"):
        values["join"] = _join()
    if not _set("LLM__MODEL", "LLM__PROVIDER"):   # user 16 Dec: "Groq provider and same LLM"
        values["llm"] |= {"provider": "groq", "model": settings.model}
    if not _set("WORDS__FIXED_REGISTER", "WORDS__SAUDI_FIRST"):
        # Local 8 Dec: formal Arabic in the transcript made the call answer formally. Saudi people get Saudi Arabic.
        values["words"]["fixed_register"] = "saudi"
    return VoiceSettings.from_env(**values)


def describe(voice: VoiceSettings) -> dict[str, Any]:
    """What hears, thinks and speaks on a call, for /api/health."""
    voices = sorted({f"{voice.tts.provider}:{v.model}" for v in voice.tts.languages.values()})
    hear = "elevenlabs:scribe_v3" if voice.stt.provider == "elevenlabs" else f"{voice.stt.provider}:{voice.stt.model}"
    return {"hear": hear, "talk": f"{voice.llm.provider}:{voice.llm.model}", "speak": voices}
