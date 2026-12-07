"""All settings, read once from the environment (or a .env file next to the project).

Keys are never printed: use `describe()` for a safe summary.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def _load_dotenv() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()


def _env(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    if value is None and sys.platform == "win32" and name in _WINDOWS_USER_VARS:
        value = _windows_user_env(name)
    return default if value in (None, "") else value


def _csv(value: str) -> tuple:
    """ "a.com, @B.com" -> ("a.com", "b.com"): a comma list, lower case, a leading "@" dropped."""
    return tuple(x.strip().lower().lstrip("@") for x in value.split(",") if x.strip().strip("@"))


# Saved with [Environment]::SetEnvironmentVariable(..., "User") by the login scripts.
_WINDOWS_USER_VARS = {"GROQ_API_KEY"}


def _windows_user_env(name: str) -> str | None:
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            return winreg.QueryValueEx(key, name)[0]
    except OSError:
        return None


def _list(name: str) -> list[str]:
    return [d.strip().lower() for d in _env(name).split(",") if d.strip()]


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = field(default_factory=lambda: _env("GROQ_API_KEY"))
    model: str = field(default_factory=lambda: _env("WA_MODEL", "openai/gpt-oss-120b"))
    vision_model: str = field(default_factory=lambda: _env("WA_VISION_MODEL", "qwen/qwen3.8-27b"))
    # Voice (all on Groq): hear with Whisper, talk with a fast model, speak with Orpheus (Saudi Arabic / English).
    stt_model: str = field(default_factory=lambda: _env("WA_STT_MODEL", "whisper-large-v3-turbo"))
    talk_model: str = field(default_factory=lambda: _env("WA_TALK_MODEL", "openai/gpt-oss-120b"))
    tts_model_ar: str = field(default_factory=lambda: _env("WA_TTS_MODEL_AR", "canopylabs/orpheus-arabic-saudi"))
    tts_voice_ar: str = field(default_factory=lambda: _env("WA_TTS_VOICE_AR", "fahad"))
    tts_model_en: str = field(default_factory=lambda: _env("WA_TTS_MODEL_EN", "canopylabs/orpheus-v1-english"))
    tts_voice_en: str = field(default_factory=lambda: _env("WA_TTS_VOICE_EN", "troy"))
    # One line per spoken turn (heard, confidence, action, reply, time). Local file; "" turns it off.
    voice_log: str = field(default_factory=lambda: _env("WA_VOICE_LOG", (DATA / "voice.jsonl").as_posix()))
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL", f"sqlite:///{(DATA / 'webagent.db').as_posix()}"))
    redis_url: str = field(default_factory=lambda: _env("REDIS_URL", "redis://localhost:6379/0"))
    inline: bool = field(default_factory=lambda: _env("WA_INLINE", "0") == "1")
    # Tasks that run at the same time (each in its own browser). In inline mode: worker threads in the API process;
    # with Celery: the worker's --concurrency. Each browser needs about 300-500 MB of memory.
    workers: int = field(default_factory=lambda: max(1, int(_env("WA_WORKERS", "4"))))
    # Tasks one account may run at the same time, so one person never takes every browser (accounts on only).
    per_user: int = field(default_factory=lambda: max(1, int(_env("WA_PER_USER", "2"))))
    browser_channel: str = field(default_factory=lambda: _env("WA_BROWSER_CHANNEL", "msedge" if sys.platform == "win32" else "chromium"))
    headless: bool = field(default_factory=lambda: _env("WA_HEADLESS", "1") != "0")
    max_steps: int = field(default_factory=lambda: int(_env("WA_MAX_STEPS", "40")))
    max_seconds: int = field(default_factory=lambda: int(_env("WA_MAX_SECONDS", "600")))
    approval_timeout: int = field(default_factory=lambda: int(_env("WA_APPROVAL_TIMEOUT", "900")))
    # A task that waits longer than this for the person gives its browser back (other tasks can run) and
    # continues from its checkpoint when the person answers. 0 = never (wait in place, as before).
    park_after: int = field(default_factory=lambda: int(_env("WA_PARK_AFTER", "30")))
    allowed_domains: list[str] = field(default_factory=lambda: _list("WA_ALLOWED_DOMAINS"))
    blocked_domains: list[str] = field(default_factory=lambda: _list("WA_BLOCKED_DOMAINS"))
    tracing: bool = field(default_factory=lambda: _env("WA_TRACING", "1") != "0")
    mlflow_uri: str = field(default_factory=lambda: _env("MLFLOW_TRACKING_URI", f"sqlite:///{(DATA / 'mlflow.db').as_posix()}"))
    live_dir: Path = field(default_factory=lambda: Path(_env("WA_LIVE_DIR", str(DATA / "live"))))
    # The live picture is drawn this many times sharper than the page (1 to 2; 1 = as the page). The agent's own
    # screenshots do not change.
    live_scale: float = field(default_factory=lambda: float(_env("WA_LIVE_SCALE", "1.5")))
    port: int = field(default_factory=lambda: int(_env("WA_PORT", "8020")))
    # Windows desktop apps (UI Automation). On by default on Windows, only for the apps on this list.
    desktop: bool = field(default_factory=lambda: _env("WA_DESKTOP", "1" if sys.platform == "win32" else "0") == "1")
    desktop_apps: list[str] = field(default_factory=lambda: _list("WA_DESKTOP_APPS") or
                                    ["notepad", "calculator", "paint", "wordpad", "excel", "word"])
    helpers: int = field(default_factory=lambda: int(_env("WA_MAX_HELPERS", "6")))       # delegate: helper agents
    helper_steps: int = field(default_factory=lambda: int(_env("WA_HELPER_STEPS", "20")))
    # Optional: a Brave Search API key (free tier). Search sites block automated browsers more and more.
    brave_search_key: str = field(default_factory=lambda: _env("WA_BRAVE_SEARCH_KEY"))
    # The agent's Edge: a visible Edge window with its own profile where the person signs in themselves (works
    # for Google). Off = the agent uses its own hidden browser and saved logins (data/sessions).
    agent_edge: bool = field(default_factory=lambda: _env("WA_AGENT_EDGE", "0") == "1")
    # User accounts: each person signs in and sees only their own chats, tasks, files and saved logins.
    # Off by default on a PC (one person); docker-compose.yml turns it on for the server.
    accounts: bool = field(default_factory=lambda: _env("WA_ACCOUNTS", "0") == "1")
    session_days: int = field(default_factory=lambda: int(_env("WA_SESSION_DAYS", "30")))
    # Who may have an account (accounts on): only emails at these domains (comma list, a subdomain counts too).
    signup_domains: tuple = field(default_factory=lambda: _csv(_env("WA_SIGNUP_DOMAINS", "t2.sa")))
    # TESTING ONLY: sign in with the email alone, no password. Nothing checks that the email is yours, so anyone
    # who types a colleague's email gets that account (chats, files, saved logins). Turn it off for real use.
    email_only: bool = field(default_factory=lambda: _env("WA_EMAIL_ONLY", "0") == "1")
    agent_edge_port: int = field(default_factory=lambda: int(_env("WA_AGENT_EDGE_PORT", "9333")))
    agent_edge_profile: Path = field(default_factory=lambda: Path(_env(
        "WA_AGENT_EDGE_PROFILE", str(Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "WebAgent" / "edge-profile"))))

    def __post_init__(self) -> None:
        # The agent's Edge is ONE profile: with accounts every person's job would run signed in as whoever signed
        # in to Google there. Accounts use each person's own saved logins (take over) instead.
        object.__setattr__(self, "shared_edge_off", self.accounts and self.agent_edge)   # (a frozen dataclass)
        if self.shared_edge_off:
            object.__setattr__(self, "agent_edge", False)

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith("postgresql")

    def describe(self) -> dict:
        """Safe summary for /api/health and logs (no secrets)."""
        return {
            "model": self.model,
            "vision_model": self.vision_model,
            "voice": {"hear": self.stt_model, "talk": self.talk_model, "speak": [self.tts_model_ar, self.tts_model_en]},
            "groq_key": f"set ({len(self.groq_api_key)} chars)" if self.groq_api_key else "not set",
            "db_engine": "postgresql" if self.is_postgres else "sqlite",
            "queue_mode": f"inline ({self.workers} at once)" if self.inline else "redis + celery",
            "parallel": {"workers": self.workers, "per_account": self.per_user},
            "browser": "the agent's Edge window (your sign-ins)" if self.agent_edge else
                       f"{self.browser_channel} ({'headless' if self.headless else 'window'})",
            "agent_edge": self.agent_edge,
            "accounts": self.accounts,
            **({"agent_edge_off": "accounts are on: each person uses their own saved logins, not the shared Edge "
                                  "window"} if self.shared_edge_off else {}),
            # A visible login window can open on this computer (a PC); on a server people sign in by taking over.
            "login_window": sys.platform == "win32" or bool(os.environ.get("DISPLAY")),
            "max_steps": self.max_steps,
            "tracing": "mlflow" if self.tracing else "off",
            "desktop_apps": self.desktop_apps if self.desktop and sys.platform == "win32" else "off",
            "search": "Brave Search API (key set), then search sites" if self.brave_search_key else
                      "search sites (DuckDuckGo, Bing, Brave, Wikipedia)",
        }


settings = Settings()
DATA.mkdir(parents=True, exist_ok=True)
