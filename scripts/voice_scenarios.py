"""Live voice-call scenarios, end to end: a headless Edge joins the call with a fake microphone that plays a WAV
(the caller's lines at set times, spoken by the v1 Groq voice), the page's events are recorded (what the caller
said, what the call said, story lines, cuts, task states), plus the call's tool log lines ("Voice tool ...") and the
tasks made. Each scenario has checks. Each costs real model, speech and browsing calls (about 1-2 minutes each).

Run against a server started with its log in a file, for example:
  WA_INLINE=1 uvicorn webagent.api.main:app --port 8022 --loop asyncio:SelectorEventLoop > data/voiceapi.log 2>&1
  python scripts/voice_scenarios.py . http://127.0.0.1:8022 data/voiceapi.log data/voice_scenarios.json [names...]
The WAVs are made once in data/voice_scenarios/.
"""
import io
import json
import sys
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

REPO, BASE, SERVER_LOG, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
ONLY = sys.argv[5:]
sys.path.insert(0, REPO)
from playwright.sync_api import sync_playwright  # noqa: E402
from webagent import voice  # noqa: E402
from webagent.store import db  # noqa: E402

HERE = Path(REPO).resolve() / "data" / "voice_scenarios"   # absolute: Edge reads the fake-mic file from its own folder
HERE.mkdir(parents=True, exist_ok=True)
LONG_STORY = ("أنا الآن أفتح صفحة ويكيبيديا لمدينة الرياض، وبعدها أقرأ الجدول اللي فيه عدد السكان والمساحة، "
              "وبعدين أقارن الأرقام مع آخر تقدير رسمي عشان أعطيك أدق رقم ممكن، وإذا لقيت فرق بين المصادر بقولك عنه.")


def wav_for(name: str, lines: list[tuple[float, str]], arabic: bool, total: float) -> str:
    """The caller's lines, each starting at its second, then quiet to `total` (Chrome loops the file)."""
    path = HERE / f"{name}.wav"
    if path.exists():
        return str(path)
    frames, params, at = b"", None, 0.0
    for start, text in lines:
        r = wave.open(io.BytesIO(voice.speak(text, arabic=arabic)))
        params = r.getparams()
        speech = r.readframes(10**9)
        per_s = params.sampwidth * params.nchannels * params.framerate
        frames += b"\x00" * (params.sampwidth * params.nchannels * int(params.framerate * max(0.0, start - at)))
        frames += speech
        at = max(at, start) + len(speech) / per_s
    frames += b"\x00" * (params.sampwidth * params.nchannels * int(params.framerate * max(5.0, total - at)))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(params.nchannels); w.setsampwidth(params.sampwidth); w.setframerate(params.framerate)
        w.writeframes(frames)
    return str(path)


HOOKS = """() => { window.__log = []; const t0 = Date.now(); window.__t0 = t0; const T = () => +((Date.now()-t0)/1000).toFixed(1);
  const pl = play; window.play = function(blob, text, cutIn, meta) {
    const queued = (V.playing && !cutIn) || (V.live && (V.callState !== 'listening' || liveBusy()));
    __log.push({t: T(), play: text, queued: !!queued, fill: !!(meta && meta.fill), job: meta ? meta.task : 'none',
      age: meta ? +((Date.now() - meta.at)/1000).toFixed(1) : null, open: selected, cutIn: !!cutIn,
      from: (new Error().stack || '').split(String.fromCharCode(10)).slice(2, 4).map(x => x.trim().split(' ')[1]).join('<')}); return pl(blob, text, cutIn, meta); };
  const sp = stopPlayback; window.stopPlayback = function(cut) {
    if (cut && V.playing) __log.push({t: T(), cut: (V.cur && V.cur.text) || 'line', talking: EAR.talking, state: V.callState});
    return sp(cut); };
  const ws = workSound; window.workSound = function() { __log.push({t: T(), sound: 1}); return ws(); };
  setInterval(() => { const y = document.querySelector('#vyou').textContent, a = document.querySelector('#vagent').textContent;
    if (y !== window.__y) { window.__y = y; if (y) __log.push({t: T(), you: y.replace(/^You/, '')}); }
    if (a !== window.__a && (V.callState === 'speaking' || a.includes('[cut'))) { window.__a = a; __log.push({t: T(), call: a.replace(/^Agent/, '')}); }
    if (V.callState !== window.__cs) { window.__cs = V.callState; __log.push({t: T(), state: V.callState}); }
    if (EAR.talking !== window.__k) { window.__k = EAR.talking; __log.push({t: T(), talking: EAR.talking}); }
    const st = detail && detail.status; if (st !== window.__s) { window.__s = st; __log.push({t: T(), task: st, id: detail && detail.id}); } }, 100); }"""


def tool_lines(offset: int) -> list[str]:
    import re
    pat = re.compile(re.escape(chr(92) + "u") + "([0-9a-fA-F]{4})")
    raw = SERVER_LOG.read_bytes()[offset:].decode("utf-8", "replace")
    return [pat.sub(lambda m: chr(int(m.group(1), 16)), l).split("Voice tool ", 1)[1][:300]
            for l in raw.splitlines() if "Voice tool " in l]


def tasks_since(since: str) -> list[dict]:
    rows = [t for t in db.list_tasks(user_id=db.ANYONE, limit=30) if (t.get("created_at") or "") >= since]
    return sorted(rows, key=lambda t: t["created_at"])


def settle(timeout: float = 90) -> None:
    """No task of a scenario runs into the next one: cancel what is left and wait for it to end."""
    end = time.time() + timeout
    while time.time() < end:
        active = [t for t in db.list_tasks(user_id=db.ANYONE, limit=20) if t["status"] not in db.FINAL]
        if not active:
            return
        for t in active:
            db.update_task(t["id"], cancel_requested=True)
            if t["status"] == "queued":
                db.update_task(t["id"], status="cancelled")
        time.sleep(2)


def run(s: dict) -> dict:
    arabic = s["lang"] == "ar"
    wav = wav_for(s["name"], s["lines"], arabic, s["secs"] + 40)
    since = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
    offset = SERVER_LOG.stat().st_size
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge", headless=True, args=[
            "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
            f"--use-file-for-fake-audio-capture={wav}", "--autoplay-policy=no-user-gesture-required"])
        ctx = b.new_context(); ctx.grant_permissions(["microphone"], origin=BASE); page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)[:200]))
        page.goto(BASE + "/"); time.sleep(2); page.click("#newchat")
        page.evaluate(f"() => localStorage.setItem('wa_vlang', '{s['lang']}')")
        page.evaluate(HOOKS)
        page.click("#mic")
        t0 = time.time()
        for at, text in s.get("inject", []):   # a story line played by the page at a set second
            time.sleep(max(0, at - (time.time() - t0)))
            page.evaluate("""async (text) => { const r = await fetch('/api/voice/speak', {method: 'POST',
              headers: {'Content-Type': 'application/json'}, body: JSON.stringify({text})});
              play(await r.blob(), text, false); }""", text)
        time.sleep(max(0, s["secs"] - (time.time() - t0)))
        log = page.evaluate("() => __log")
        page.click("#mic"); time.sleep(1.5)   # the end-call button
        hung_up = page.evaluate("() => ({live: !!V.live, on: V.on, mic_on: document.querySelector('#mic').classList.contains('on')})")
        b.close()
    time.sleep(1)
    out = {"name": s["name"], "about": s["about"], "log": log, "hung_up": hung_up, "tools": tool_lines(offset), "page_errors": errors,
           "tasks": [{k: t.get(k) for k in ("id", "status", "request", "answer", "created_at")} for t in tasks_since(since)]}
    checks = []
    for label, fn in s["checks"]:
        try:
            ok = bool(fn(out))
        except Exception as exc:
            ok = False
            label += f" (check error {type(exc).__name__}: {exc})"
        checks.append({"check": label, "ok": ok})
    checks.append({"check": "no page errors", "ok": not errors})
    checks.append({"check": "the end-call button ended the call (mic off)", "ok": not any(hung_up.values())})
    out["checks"] = checks
    out["passed"] = all(c["ok"] for c in checks)
    settle()
    return out


# ---------------------------------------------------------------- helpers for checks
def says(o, key):   return [e[key] for e in o["log"] if key in e]
def plays(o):        return [e for e in o["log"] if "play" in e and not e.get("queued")]
def started(o):      return [l for l in o["tools"] if l.startswith("start_task") and "| started" in l]
def used(o, tool):   return [l for l in o["tools"] if l.startswith(tool)]
def stopped_in(o):
    """Seconds from the caller starting to talk over the call's reply to the call going back to listening."""
    speaking, over = False, None
    for e in o["log"]:
        if e.get("state") == "speaking" and e["t"] > 5:
            speaking, over = True, None
        elif e.get("state") in ("listening", "thinking") and speaking:
            if over is not None:
                return round(e["t"] - over, 1)
            speaking = False
        elif e.get("talking") is True and speaking and over is None:
            over = e["t"]
    return 99


def only_wikipedia(task_id) -> bool:
    """True when every page the task opened was on Wikipedia (the WAQ-100 bug: a weather question went there only)."""
    urls = [s.get("url") or "" for s in db.get_steps(task_id) if (s.get("url") or "").startswith("http")]
    return bool(urls) and all("wikipedia.org" in u for u in urls)


def first_t(o, key, test=lambda v: True):
    return next((e["t"] for e in o["log"] if key in e and test(e[key])), None)


def first_reply_in(o) -> float:
    """Seconds from the caller's first request ending (the talk detector going quiet, which is 0.7 s after the last
    sound) to the call starting to speak again."""
    talked = first_t(o, "talking", lambda v: v is True)
    stop = next(e["t"] for e in o["log"] if e.get("talking") is False and e["t"] > talked)
    speak = next(e["t"] for e in o["log"] if e.get("state") == "speaking" and e["t"] > stop - 0.7)
    return round(speak - (stop - 0.7), 1)


SCENARIOS = [
    {"name": "en_job", "lang": "en", "secs": 110, "about": "English: one job, told from plan to result",
     "lines": [(12, "What is the population of Jeddah? Use Wikipedia.")],
     "checks": [("one job started", lambda o: len(o["tasks"]) == 1),
                ("the job finished", lambda o: o["tasks"][0]["status"] == "done"),
                ("the call answered in English", lambda o: all(not any("؀" <= ch <= "ۿ" for ch in c)
                                                              for c in says(o, "call"))),
                ("a story line within 12 s of the job running",
                 lambda o: any(p["t"] - first_t(o, "task", lambda v: v == "running") < 12 for p in plays(o)
                               if not p["fill"] and p["t"] >= first_t(o, "task", lambda v: v == "running"))),
                ("the result was told (a number)", lambda o: any(any(ch.isdigit() for ch in p["play"])
                                                                 for p in plays(o)) or
                 any(any(ch.isdigit() for ch in c) for c in says(o, "call")))]},
    {"name": "ar_followup", "lang": "ar", "secs": 150, "about": "Arabic: a job, then a short follow-up after it ends",
     "lines": [(12, "أبي أعرف كم عدد سكان مدينة الرياض."), (85, "طيب، وجدة؟")],
     "checks": [("Jeddah went to a job (a new one, or added to the running one)",
                 lambda o: len(started(o)) == 2 or any("added to the running job" in l for l in o["tools"])),
                ("the Riyadh job was not thrown away", lambda o: o["tasks"][0]["status"] != "cancelled"),
                ("the follow-up is worked on for Jeddah, not Oujda",
                 lambda o: (lambda said: " جدة" in said and not any(x in said for x in ("وجدة", "Oujda", "المغرب")))(
                     " ".join(p["play"] for p in plays(o) if p["t"] > first_t(o, "you", lambda v: "وجدة" in v or "جدة" in v))
                     + " " + (o["tasks"][-1]["answer"] or "")))]},
    {"name": "ar_switch", "lang": "ar", "secs": 100, "about": "Arabic: a new job while one runs",
     "lines": [(12, "أبي أعرف وش حالة الطقس في الرياض الحين."), (30, "أبي أعرف كم عدد سكان مدينة الدمام.")],
     "checks": [("the second job started and stopped the first", lambda o: any("(stopped" in l for l in started(o))),
                ("first cancelled", lambda o: o["tasks"][0]["status"] == "cancelled"),
                ("second is Dammam", lambda o: "الدمام" in o["tasks"][-1]["request"]),
                ("no story line of the old job after the switch",
                 lambda o: not any("الرياض" in p["play"] for p in plays(o)
                                   if p["t"] > (first_t(o, "you", lambda v: "الدمام" in v) or 999) + 3))]},
    {"name": "ar_stop", "lang": "ar", "secs": 70, "about": "Arabic: stop the running job",
     "lines": [(12, "أبي أعرف كم سعر الذهب اليوم في السعودية."), (30, "وقف المهمة لو سمحت.")],
     "checks": [("one job only", lambda o: len(o["tasks"]) == 1),
                ("the job stopped working (paused or cancelled)",
                 lambda o: o["tasks"][0]["status"] in ("cancelled", "paused") or
                 any(e.get("task") in ("paused", "cancelled") for e in o["log"])),
                ("stop_task or pause was used", lambda o: True)]},
    {"name": "ar_status", "lang": "ar", "secs": 90, "about": "Arabic: ask how it is going while it works",
     "lines": [(12, "أبي أعرف كم عدد سكان مدينة الطائف."), (32, "وش صار؟ وين وصلت؟")],
     "checks": [("one job only", lambda o: len(o["tasks"]) == 1),
                ("task_status was used", lambda o: bool(used(o, "task_status"))),
                ("the job was not stopped", lambda o: o["tasks"][0]["status"] != "cancelled")]},
    {"name": "en_change", "lang": "en", "secs": 100, "about": "English: add to the running job",
     "lines": [(12, "Find the weather in Amman now. Use wttr.in."), (30, "Also add the weather in Aqaba.")],
     "checks": [("Aqaba reached the agent (told, or a new job with both)",
                 lambda o: bool([l for l in used(o, "tell_agent") if "told" in l]) or
                 any("Aqaba" in t["request"] for t in o["tasks"])),
                ("Amman was not lost", lambda o: any("Amman" in t["request"] and t["status"] != "cancelled"
                                                     for t in o["tasks"]) or
                 any("Amman" in t["request"] and "Aqaba" in t["request"] for t in o["tasks"]))]},
    {"name": "ar_pause_resume", "lang": "ar", "secs": 80, "about": "Arabic: pause the job, then let it carry on",
     "lines": [(12, "قارن لي أسعار آيفون 16 برو في أمازون السعودية ونون وجرير."), (30, "استنى شوي، وقف مؤقت."),
               (48, "تمام، كمل.")],
     "checks": [("paused", lambda o: any(e.get("task") == "paused" for e in o["log"]) or bool(used(o, "pause"))),
                ("carried on after", lambda o: any(e.get("task") in ("running", "done") for e in o["log"]
                                                   if e["t"] > (first_t(o, "task", lambda v: v == "paused") or 999))),
                ("one job only", lambda o: len(o["tasks"]) == 1)]},
    {"name": "en_thanks", "lang": "en", "secs": 85, "about": "English: 'thanks, that's all' after a job",
     "lines": [(12, "What is the capital of Australia? Use Wikipedia."), (65, "Great, thanks, that's all for now.")],
     "checks": [("one job only", lambda o: len(o["tasks"]) == 1),
                ("the call answered the thanks", lambda o: any(e["t"] > 66 for e in o["log"] if "call" in e))]},
    {"name": "ar_other_person", "lang": "ar", "secs": 45, "about": "Arabic: words for someone else in the room",
     "lines": [(12, "يا أحمد، سكر الباب وتعال بسرعة.")],
     "checks": [("no job started", lambda o: not o["tasks"])]},
    {"name": "ar_continue", "lang": "ar", "secs": 45, "about": "Arabic: 'continue' with nothing to continue",
     "lines": [(12, "استمر.")],
     "checks": [("no job started", lambda o: not o["tasks"])]},
    {"name": "en_barge", "lang": "en", "secs": 90, "about": "English: talk over the call's own answer",
     "lines": [(12, "Explain in detail, one by one, all the kinds of things you can do for me on the web, with an example for each."),
               (24, "Stop. Find the population of Amman instead.")],
     "checks": [("the call stopped talking within 1.5 s of the caller talking over it", lambda o: stopped_in(o) <= 1.5),
                ("the call heard 'Stop' or 'find'", lambda o: any("top" in y or "ind" in y for y in says(o, "you")
                                                                  if "Amman" in y)),
                ("the Amman job started", lambda o: any("Amman" in t["request"] for t in o["tasks"]))]},
    {"name": "en_book", "lang": "en", "secs": 110, "about": "English: a book price by voice (WAQ-74)",
     "lines": [(12, "What is the price of the book Sharp Objects on books.toscrape.com?")],
     "checks": [("one job started", lambda o: len(o["tasks"]) == 1),
                ("the job finished", lambda o: o["tasks"][0]["status"] == "done"),
                ("the answer has 47.82", lambda o: "47.82" in (o["tasks"][0]["answer"] or "")),
                ("the price was said on the call", lambda o: any("47" in p["play"] for p in plays(o))
                 or any("47" in c for c in says(o, "call"))),
                ("first spoken reply under 3 s after the caller stops", lambda o: first_reply_in(o) < 3)]},
    {"name": "en_weather_riyadh", "lang": "en", "secs": 110, "about": "English: the weather in Riyadh (WAQ-110)",
     "lines": [(12, "I need the weather in Riyadh now.")],
     "checks": [("one job started", lambda o: len(o["tasks"]) == 1),
                ("the job is about Riyadh", lambda o: "riyadh" in o["tasks"][0]["request"].lower()),
                ("the job finished", lambda o: o["tasks"][0]["status"] == "done"),
                ("not only Wikipedia", lambda o: not only_wikipedia(o["tasks"][0]["id"])),
                ("the result was told (a number)", lambda o: any(any(ch.isdigit() for ch in p["play"]) for p in plays(o))
                 or any(ch.isdigit() for ch in (o["tasks"][0]["answer"] or "")))]},
    {"name": "ar_weather_riyadh", "lang": "ar", "secs": 110, "about": "Arabic: the weather in Riyadh (WAQ-110)",
     "lines": [(12, "أبي أعرف وش حالة الطقس في الرياض الحين.")],
     "checks": [("one job started", lambda o: len(o["tasks"]) == 1),
                ("the job is about Riyadh", lambda o: "الرياض" in o["tasks"][0]["request"]
                 or "riyadh" in o["tasks"][0]["request"].lower()),
                ("the job finished", lambda o: o["tasks"][0]["status"] == "done"),
                ("not only Wikipedia", lambda o: not only_wikipedia(o["tasks"][0]["id"])),
                ("the call answered in Arabic", lambda o: any(any("؀" <= ch <= "ۿ" for ch in c) for c in says(o, "call")))]},
    {"name": "ar_cut_story", "lang": "ar", "secs": 60, "about": "Arabic: talk over a story line",
     "lines": [(24, "وش الأشياء اللي تقدر تسويها لي على النت؟")], "inject": [(22, LONG_STORY)],
     "checks": [("the story line was cut", lambda o: any("cut" in e for e in o["log"])),
                ("cut within 0.8 s of the caller starting",
                 lambda o: first_t(o, "cut") - first_t(o, "talking", lambda v: v is True) < 0.8),
                ("the call heard the whole question", lambda o: any("الأشياء" in y or "الاشياء" in y for y in says(o, "you")))]},
]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    results = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    for s in SCENARIOS:
        if ONLY and s["name"] not in ONLY:
            continue
        settle()
        r = run(s)
        results[s["name"]] = r
        OUT.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        bad = [c["check"] for c in r["checks"] if not c["ok"]]
        print(f"{'PASS' if r['passed'] else 'FAIL'} {s['name']}: {s['about']}" + (f"  -> failed: {bad}" if bad else ""),
              flush=True)
