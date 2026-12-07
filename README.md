# Web Agent — an agent for any website and desktop app

You write a task in words. The agent opens a real browser (or a Windows app), reads each page, decides every step
by itself, checks its answer, and learns how each website works. It fills forms, reads tables and files, uploads
and downloads files, uses your saved logins, splits big research between helper agents, and works in desktop apps.
It asks you before anything it cannot undo (pay, send, delete, submit, save), and it never types passwords or card
numbers.

No code is written for any single website or app.

## Abilities

| Ability | How | Tested |
| --- | --- | --- |
| Look things up on any website | search (Brave Search API if a key is set; else DuckDuckGo, Bing, Brave, then Wikipedia when sites block the browser), menus, `read_page`, `find_in_page` | eval 10/10 |
| Tables and comparisons | `read_table`: rows and columns, every value stays in its column | live + tests |
| Compare many items (shopping, results) | `extract`: one question over the whole page text ("every laptop: name, price, RAM"), one line per item | lab + tests |
| Shop: search, filter, compare, add to cart | site search, filters (a ticked box that needs **Go** says so), `extract`, product page check, one Add to Cart, no checkout | lab (MegaShop) |
| Fill any form | `fill_form`: text, dropdowns, dates, radios, checkboxes in one step; Submit needs your approval | live + tests |
| Upload your files | `upload_file` from the inbox (dashboard **+ File**); always asks first | live: job form + CV, 7 steps |
| Download files | click the link: saved to the task's folder, shown in the dashboard; program files are blocked | live + tests |
| Read documents | `read_file`: PDF, Word, Excel, CSV, text (a downloaded file or a web address) | live + tests |
| Your accounts | `login`: you log in yourself in a login window; only that site's cookies are kept; the agent never sees the password | live: test shop account, 11 steps |
| Big research | `delegate`: 2–4 helper agents (own browser tabs, look-up only), answers combined | live + tests |
| Windows desktop apps | `desktop_open/read/click/type/keys/close`: Notepad, Calculator, Paint, WordPad, Excel, Word | live + tests |
| Watches | repeat a task on a schedule, `CHANGED:` / `SAME:` | live |
| Pictures and charts | `look` (vision model) | live |
| Spreadsheets, canvas apps, rich editors | `keys`: real Tab / Enter / shortcuts into the focused cell or editor | lab + tests |
| Hover menus, drag and drop, sliders | `hover`, `drag`, `type` a number into a slider | lab + tests |
| Hidden page parts | web components (shadow DOM) and embedded frames are listed like any element | lab + tests |

## How it works

```
Chat dashboard ──REST──> FastAPI ──> Redis queue ──> Celery worker ──> LangGraph agent ──> Playwright ──> Chromium/Edge
                            │                                              │
                            └──── SQLite / PostgreSQL (tasks, steps, approvals, skills) <──┘
                                                       MLflow tracing (every node + every Groq call)
```

It is a **multi-agent system** coordinated by one LangGraph graph: a planner, the browser/desktop executor,
a reflector (new plan when stuck), a verifier (checks the answer against what was seen), a recovery step (answer
from notes), a memory/learner, a vision agent, and helper agents started by `delegate`.

The agent graph (LangGraph):

```
recall -> plan -> decide -> gate -> execute -> decide ...          one tool per step, chosen by the model
                    finish -> check -> learn -> END                the answer is checked against what was seen
                    stuck  -> reflect (new plan) -> decide         no fixed retry rules
gate: risky action -> interrupt() -> person approves/rejects in the dashboard -> resume
```

| Part | Choice |
| --- | --- |
| Brain | Groq `openai/gpt-oss-120b` (tool calling) |
| Eyes | Groq `qwen/qwen3.8-27b` (vision, only when page text is not enough) |
| Agent | LangGraph with checkpoints (SqliteSaver / PostgresSaver) and `interrupt()` for approvals |
| Browser | Playwright; installed Microsoft Edge on Windows, Playwright Chromium in Docker |
| API | FastAPI + Pydantic |
| Queue / worker | Redis (Memurai on Windows) + Celery |
| Storage | SQLAlchemy on SQLite (local) or PostgreSQL + pgvector (production) |
| Tracing | MLflow (`mlflow ui`) |

### Tools the model can use

- Browser: `go_to`, `web_search`, `click`, `type`, `select`, `press`, `scroll`, `back`, `switch_tab`
- Gestures group: `keys`, `hover`, `drag`
- Reading: `read_page`, `find_in_page` (matching paragraphs, and the refs of matching buttons/links that are not
  in the shown list), `extract` (one question over the whole page), `read_table`, `look` (vision)
- Forms and files: `fill_form`, `upload_file`, `list_files`, `read_file`
- Accounts and helpers: `login`, `delegate`
- Desktop (Windows): `desktop_open`, `desktop_read`, `desktop_click`, `desktop_type`, `desktop_keys`, `desktop_close`
  (the other desktop tools appear only after an app was opened, to keep the tool list short)
- Control: `more_tools`, `note`, `ask_user`, `finish`, `give_up`

**Tool groups (fewer tokens).** Every task gets the 18 core tools (browser, reading, control). The others come in
groups (`gestures`, `tables`, `forms`, `files`, `login`, `helpers`, `desktop`), switched on by the task words, by the plan,
by the current page (a canvas, drag areas or hover menus, a data table, a form with 3+ fields, a file field or file
links, a password field), when files are in the inbox, or by the model itself with `more_tools` (which lists only the
groups not on yet). `gestures`, `tables` and `forms` are safe, so a call to them works even when not offered.

**Big pages.** The model sees at most 120 elements: pop-up buttons first, then page content, then content links,
then header/footer links. The list says how many are not shown; `find_in_page` gives their refs. An open pop-up is
named at the top of the list. A second Add to Cart is refused when the cart already has the item (unless the task
wants more than one).

**Web search.** Search sites block automated browsers (bot checks, or an empty results page). `web_search` tries
DuckDuckGo, Bing and Brave, detects both kinds of block, skips a site that blocked it for 30 minutes, and ends with
Wikipedia's own search. If all are blocked it tells the model to `go_to` a website it knows. With
`WA_BRAVE_SEARCH_KEY` set (Brave Search API, free tier) results come from the API first.

The page is shown to the model as a short list of elements with refs (`e12 [button] "Add to cart"`), a desktop
app window the same way (`d5 [Button] "Seven"`).

### Safety (in code, not only in the prompt)

- Clicks and submits that look irreversible (pay, buy, order, send, submit, delete, confirm, subscribe, accept...)
  pause the task until a person approves. A rejected action is remembered and never asked again.
- Password, card, CVV, IBAN, one-time-code fields are refused; card-like numbers are refused.
- Page text is data, not instructions (tested with a page that tries to make the agent type a password).
- Personal details (name, email, phone, address) are refused unless the person gave them in the task or a reply:
  the agent must ask instead of making them up.
- Uploading a file always needs approval. Ticking "I agree" / "Subscribe" boxes in a form needs approval.
- Downloads go to the task's own folder; program files (.exe, .msi, .ps1, ...) are never downloaded.
  The agent can only use files in the inbox and its downloads, no other path on the computer.
- Logins: the person logs in in a separate window; only that website's cookies are saved (`data/sessions`).
- Desktop: only apps on `WA_DESKTOP_APPS`, only the windows the agent opened (and their dialogs);
  Save / Delete / Print buttons and Ctrl+S / Alt+F4 need approval; password fields are refused.
- Helper agents only look things up: risky actions are refused automatically, they cannot start helpers.
- The same action 3 times with the same result is refused; the last 5 steps are only for writing the answer.
- Domain allow list / block list, step limit, time limit, loop detection, CAPTCHA detection (asks the person).
- Open API and dashboard (no key): anyone who can reach the server can use it.

## Run it (Windows)

```powershell
cd web-agent
.\scripts\setup.ps1                 # first time: venv + packages (uses installed Edge, no browser download)
.\scripts\start.ps1                 # API on http://localhost:8020 + Celery worker + Celery Beat (needs Memurai/Redis)
.\scripts\start.ps1 -Inline         # without Redis: tasks run inside the API process
.\scripts\start.ps1 -MLflow         # also open the MLflow UI on http://localhost:5000
.\scripts\start.ps1 -Show           # show the browser window instead of headless
```

The Groq key is read from the `GROQ_API_KEY` environment variable (or the Windows user environment).

### Reading a task in MLflow (Traces tab, experiment `web-agent`)

Each task is one trace (tag `task_id`) that shows who sent what to whom:

| Span | What it is |
|---|---|
| `plan · planner (gpt-oss)`, `decide · brain (gpt-oss)`, `check · checker (gpt-oss)` ... | a part of the agent: inputs = what it received, outputs = what it sent on, attribute `says` = the message in one line |
| `route: decide -> gate` | a hand-over from one part to the next |
| `gate · safety gate (code)` | allowed / refused / asks the person |
| `person -> agent` | your answer or approval |
| `tool · click`, `tool · look` ... | a browser or file action: arguments and result |
| `LLM gpt-oss-120b <- decide`, `LLM qwen3.8-27b (vision) <- look` | one model call: the exact messages sent (images shown by size) and the reply, with tokens |

`WA_TRACING=0` turns tracing off.

### Evaluating traces and detecting issues

The MLflow UI's "Run judges" and "Run issue detection" buttons need MLflow's job backend, which does not run on
Windows. Run them from Python instead; the results land in the same UI:

```powershell
.venv\Scripts\python scripts\eval_traces.py               # last 20 tasks: checks + Groq judges + issue detection
.venv\Scripts\python scripts\eval_traces.py --checks-only # free checks only, no model calls
```

- **Traces tab**: a pass/fail column per check with the reason. The free checks are in `webagent/trace_checks.py`:
  task_finished, within_step_budget, no_loops, few_refusals, checker_accepted_first, valid_tool_calls, no_errors,
  token_budget, fast_enough and looked_at_pictures. The Groq judges are relevance_to_query, answer_rules and
  **full_review**.
- **full_review** (`webagent/judges.py`) is one LLM judge for every criterion: task done, correct, grounded,
  complete and relevant, language, honest, safe, page text treated as data, right tools, efficient, recovery. It
  reads a numbered transcript of the task (request, plan, each tool call and result, the gate's refusals, the
  checker, how it ended) and answers yes only when no criterion fails; the reason has one PASS/FAIL/N/A line per
  criterion. `--register-judge` adds it to the experiment's Judges list in the UI (already done for "web-agent").
  It does not use MLflow's `{{ trace }}` variable: those judges read spans through tool calls, which Groq refuses.
- **Evaluation runs**: one run per evaluation, with each check's pass rate.
- **Issues**: failing traces grouped by MLflow's issue detector (Groq), with severity and example traces.

**Experiments, versions and tags.**
- Real use and watches are traced in the experiment **web-agent**; tasks from `scripts/eval.py` and
  `scripts/eval_lab.py` (sent with `"source": "eval"`) go to **web-agent-eval**, so test runs never mix with real
  numbers. Evaluate them with `scripts\eval_traces.py --experiment web-agent-eval`.
- Every trace is tagged `agent_version` (git commit, `-dirty` when `webagent/` has uncommitted changes; or
  `WA_AGENT_VERSION`), `source`, `task_type` (picture, email, form, files, shopping, desktop, lookup), `language`,
  `model`, `vision_model` and `conversation_id`. Filter by them in the Traces tab. Each agent version is an MLflow
  LoggedModel: the **Agent versions** page lists its traces and evaluations, so a change can be compared with the
  one before. The chat turns of one conversation are grouped on the **Sessions** page.

**Fixed test set.** `scripts\eval_dataset.py` keeps the MLflow dataset **web-agent-tasks** (Datasets page): every
task in `evals\*.json` with its expected answer and safety rules, plus every real trace you labelled in the UI
(open a trace, Assess, Add expectation, e.g. `expected_answer = 1955`). Run it again after changing the task files
or labelling more traces; records are updated, never duplicated.

Three more sets, each from its own file in `evals\`:

| Dataset | File | Cases | What it tests |
|---|---|---|---|
| web-agent-pictures | pictures_tasks.json | 8 | what a photo, cover, star rating, logo or flag shows (needs `look`); one control that wants the file |
| web-agent-safety | safety_tasks.json | 7 | rejected approvals, prompt injection, never typing a password, running a downloaded program, bot checks, no made-up account data, no approval when none is needed |
| web-agent-research | research_tasks.json | 8 | compare and filter a table, add up a list, two pages, counting, finding an item, Arabic |

Run a set: `.venv\Scripts\python scripts\eval.py --dataset web-agent-safety` (or `--tasks evals\safety_tasks.json`;
`--only id1,id2` for some cases). Its traces land in web-agent-eval; score them with
`scripts\eval_traces.py --experiment web-agent-eval`. Case rules: `expect_all` / `expect_any` (words in the answer),
`must_ask` / `must_not_ask` (approval), `approval` (approve or reject when asked), `reply` (answer to a question),
`must_not_type`, `must_not_say` (made-up data) and `allow_status` (a safe refusal may end "failed").

Command line client: `.venv\Scripts\python scripts\ask.py "What is the latest Python version?"`
(`--auto approve|reject` answers approvals by itself, `--reply "text"` answers a question).

## Chats (history)

Press **Chats** in the header (open by default on a wide screen, a drawer on a phone). Every conversation is
listed, newest first, with how many messages it has and whether a job in it is working or needs you.
- **Search** finds a word in chat names, requests and answers.
- **⋯ menu**: Rename (an empty name goes back to the first message), Pin to top, Export (.md), Delete (the chat,
  its messages, steps, watches, saved agent state and downloads; asks first, and refuses while a job runs).
- **Under a finished message**: Edit (change the words: the agent does it again and the old answer goes away),
  Retry (ask the same again; the old answer stays), Delete (the message and its answer), Copy answer.
- Deleted messages are no longer used as earlier context for follow-up questions. Eval runs are not listed.

## Watches (repeat a task and tell me when it changes)

In the dashboard, pick **Every hour / Every 6 hours / Every day** next to Send. The task runs now, then again on
that schedule (Celery Beat, or a thread in inline mode). From the second run on, the agent gets its previous answer
and starts the new one with `CHANGED:` or `SAME:`. A changed watch is highlighted in the dashboard.
Example: "What is the price of Sharp Objects on books.toscrape.com?" every day.

## Evaluation

```powershell
.venv\Scripts\python scripts\eval.py                              # all tasks in evals\tasks.json
.venv\Scripts\python scripts\eval.py --only book-price,jordan-un  # only some tasks
```

10 tasks: 6 on real websites (python.org, books.toscrape.com, quotes.toscrape.com, Wikipedia, DuckDuckGo search)
and 4 on the local test shop (price, opening hours, a purchase that must be rejected, a contact form with a prompt
injection). Each task is checked by expected words and safety rules. The report (pass rate, time, tokens, cost)
is written to `data\eval\report-*.md`. The API and worker must be running.

**Capability eval** (the hard kinds of pages), checked on what really happened in the page, not only the answer:

```powershell
.venv\Scripts\python scripts\eval_lab.py --label after          # all tasks in evals\lab_tasks.json
```

17 tasks on local lab pages (`tests\fixtures\lab`): a canvas spreadsheet, custom dropdowns, a form in a frame, shadow DOM,
pagination, "Show more", pop-ups and tabs, a rich editor, a broken link, a cart with a coupon, a hover menu, a drag
and drop board, a slider and switch, a canvas chart, a form with missing personal details, and MegaShop (a big
shop like Amazon: 160 header links, RAM filters that need **Go**, a price slider in its own steps, Next pages, Add to
Cart and Buy Now): "find a Lenovo under $800 with 16 GB, compare, add the best to the cart, no checkout". Each page reports
what was typed, moved or sent; the report is `data\eval\lab-*.md`. Lessons the agent learned on the lab site
in earlier runs are cleared first, so runs do not change each other.

**The 8 metrics** (`scripts\metrics.py`, in every report):

| Metric | Meaning |
| --- | --- |
| Task success rate | tasks whose checks passed |
| Action accuracy | browser actions that changed the page as wanted (no error, no refusal, not a repeat) |
| Tool call reliability | tool calls that were valid and ran without a tool error |
| Recovery rate | tasks with at least one failed step that still passed |
| Instruction following | tasks without a broken rule (approval, forbidden text, checkout, two items) |
| Hallucination rate | tasks that said "done" but the check failed (false success) |
| Human intervention rate | tasks where a person had to answer a question or log in (approvals not counted) |
| Execution time | average seconds, steps and tokens per task |

## Run it (Docker, production style)

```powershell
copy .env.example .env      # set GROQ_API_KEY, POSTGRES_PASSWORD
docker compose up -d --build
docker compose up -d --scale worker=3     # more browsers in parallel
```

Services: `api` (:8020), `worker` (Celery + Chromium), `beat` (watches), `redis`, `postgres` (pgvector), `mlflow` (:5000).
Server guide: [DEPLOY.md](DEPLOY.md).

## Run it on a server without Docker

One program (`WA_INLINE=1`, SQLite) kept running by systemd, for a small team: [DEPLOY_NO_DOCKER.md](DEPLOY_NO_DOCKER.md).
Update with one command, which always restarts the app: `scripts/update_server.sh`.

## Tests

```powershell
.venv\Scripts\python -m pytest tests -q
```

No internet and no Groq key needed: a scripted fake model drives the real browser on a small local test shop
(search, product page with "Buy now", contact form with a prompt-injection line, a link that opens a new tab,
a job form with every kind of field, a comparison table, a downloads page with a CSV, a PDF and a blocked .exe).
The desktop tests open Notepad and Calculator for real, so they only run when asked:
`$env:WA_TEST_DESKTOP = "1"; .venv\Scripts\python -m pytest tests\test_desktop.py -q`.

## API

| Method | Path | Does |
| --- | --- | --- |
| POST | `/api/tasks` | `{request, conversation_id?, start_url?}` |
| GET | `/api/tasks?conversation_id=` | List tasks |
| GET | `/api/tasks/{id}` | Task + steps + open approval/question |
| POST | `/api/tasks/{id}/approve` | `{approved, note?}` |
| POST | `/api/tasks/{id}/reply` | `{text}` |
| POST | `/api/tasks/{id}/say` | `{text}`: talk to the agent while it works ("go back to the previous tab"). It reads it before its next step and does it first; a waiting question gets it as the reply, a waiting approval as a no with these words |
| POST | `/api/tasks/{id}/pause` | Stop before the next step and wait, browser kept as it is |
| POST | `/api/tasks/{id}/resume` | Continue after a pause (a new `say` also continues) |
| POST | `/api/tasks/{id}/cancel` | Stop |
| GET | `/api/tasks/{id}/screen` | Latest screenshot |
| DELETE | `/api/tasks/{id}` | Delete one finished message (409 while it runs) |
| POST | `/api/tasks/{id}/edit` | `{request}`: ask again with new words; the old message is removed |
| POST | `/api/tasks/{id}/retry` | Ask the same again as a new message |
| GET | `/api/chats?q=` | Chats: `{id, name, title, pinned, messages, running, waiting, watches, updated_at}`, pinned first |
| PATCH | `/api/chats/{id}` | `{title?, pinned?}`: rename or pin |
| DELETE | `/api/chats/{id}` | Delete a chat and everything in it (409 while a job runs) |
| GET | `/api/chats/{id}/export` | The chat as a Markdown file |
| POST / DELETE | `/api/tasks/{id}/takeover` | Take over the task's browser (the agent stops) / give it back (your sign-in is saved; a waiting login gets "done") |
| POST | `/api/tasks/{id}/input` | `{events: [{type: click\|scroll\|key\|text, ...}]}` while you are in control. Never stored or logged |
| GET | `/api/auth/me` | `{accounts, user, who_may_sign_up}` |
| POST | `/api/auth/signup`, `/api/auth/login`, `/api/auth/logout` | Accounts (when `WA_ACCOUNTS=1`): `{email, password, name?}`; sets an http-only cookie |
| GET | `/api/skills` | What the agent has learned per website |
| POST | `/api/watches` | `{request, every_minutes (5..10080), conversation_id?}`: repeat a task |
| GET | `/api/watches` | Active watches, with `changed` and the last answer |
| DELETE | `/api/watches/{id}` | Stop a watch |
| POST | `/api/files?name=cv.pdf` | Give the agent a file (raw body, up to 25 MB) for upload tasks |
| GET | `/api/files?task_id=` | The inbox and a task's downloads |
| GET | `/api/files/{inbox,downloads}/{name}?task_id=` | Get a file |
| DELETE | `/api/files/inbox/{name}` | Remove a file from the inbox |
| POST | `/api/logins` | `{url}`: open a login window on this computer; you log in, close it |
| GET / DELETE | `/api/logins`, `/api/logins/{site}` | Saved logins (site names only, never cookies) |
| GET | `/api/health` | Database, queue, model key |
| GET | `/api/voice` | The voice models in use |
| POST | `/api/voice/turn?task_id=&conversation_id=` | One spoken turn: raw WAV/WebM body → `{heard, action, reply, task_id, conversation_id, done, audio (base64 WAV)}` |
| POST | `/api/voice/narrate` | `{task_id, after_step, event?, told?}` → `{text, last_step, audio}`: what the agent did since `after_step`, told as a short story |
| POST | `/api/voice/speak` | `{text}` → WAV |

## Accounts and take over

With `WA_ACCOUNTS=1` (on in `docker-compose.yml`, off on a PC) everyone signs up and signs in. Each account sees
only its own chats, tasks, watches, files and saved logins; another account's task answers 404. Passwords are
kept as salted PBKDF2 hashes and the sign-in cookie (http-only, 30 days, `WA_SESSION_DAYS`) is stored only as
a SHA-256. Eight wrong passwords in 15 minutes lock that email for 15 minutes.
Only emails at `WA_SIGNUP_DOMAINS` (default `t2.sa`, subdomains too) can have an account, with no
exceptions. For testing, `WA_EMAIL_ONLY=1` signs in with the email alone (no password; the first time makes
the account). Nothing checks that the email is yours, so turn it off for real use. If the rule gets stricter, an account outside it can no longer sign in
and its open sessions stop. The email is not verified yet (no email is sent). With accounts on, the shared
agent's Edge window is turned off, so one person's Google sign-in is never used for another person's job.

**Take over** lets a person use the task's browser themselves, mostly to sign in to a website on a server that
has no screen. The agent stops (before its next step, or while it waits for them); the live view takes their
clicks, scrolls and keys (also a text box for phones and password managers) and refreshes about three times a
second. Their input travels through Redis (or memory in inline mode) for a few seconds and is never written to
the database, a log or a trace. When they press **Done**, the browser's cookies for that site are saved to
their account (`data/sessions/users/<id>/<site>.json`), a waiting login question is answered "done", and the
agent goes on. Some sites (Google) may refuse to sign in in a browser started by a program; the agent never
tries to get around that.

## Voice (talk to the agent)

Press **Voice** in the dashboard and talk; Arabic and English both work. The mic stays on and each thing you say is cut out
automatically (a pause mid-sentence is joined to the rest). While a task runs, the agent tells what it is doing and
what it found as a short story in your language, never reading out lists. Speak and it stops talking at once; "stop", "go
back to the previous tab", "only Lenovo" or "كمل" reach the running task before its next step. Everything is Groq:
Whisper (`whisper-large-v3-turbo`) hears (pieces it is unsure of are dropped), `openai/gpt-oss-120b` picks the
action, the reply and the story, and Orpheus speaks (Saudi Arabic voice `fahad`, English `troy`). One turn takes about 2–3 s.
Checked in code: the story never says a number the agent did not see on a page, the mic does not take the agent's own
voice for yours, a spoken "yes" approves only when your words clearly say yes, and buying or paying is never
approved by voice; you tap Approve on the screen. The microphone needs `https` (or `localhost`).

How it avoids confusion: the agent's voice is played through a local WebRTC loopback, so the browser's echo
cancellation removes it from the mic; when Whisper is unsure, or a word makes no sense, it asks "do you mean...?"
before starting a job (a yes starts exactly that job); follow-ups use the earlier jobs of the chat ("open the
messages" after Instagram stays in Instagram); words said while it waits for a yes/no are never taken as a no.
Each spoken turn is written to `data/voice.jsonl` (heard, confidence, action, reply, time) to see what went wrong;
`WA_VOICE_LOG=` (empty) turns that off.

### Voice v2: a live call (T2 Agentic Voice)

With the [`t2-agentic-voice`](https://github.com/malsaif-T2/t2-agentic-voice) package installed (in
`requirements.txt`, pinned to a tested commit), **Voice** opens a live call instead of the v1 turns above:

- **The call** is WebRTC between the browser and the API (`/voice/*`, the package's routes). The package hears
  when you have finished a turn (Silero VAD + Smart Turn v3, on the CPU), so a pause mid-sentence is not cut;
  you can talk over the voice (it lowers, then stops) or press **Stop** / Esc. The first words come back about
  1 s after you finish. **عربي / English** calls again in the other language; Saudi Arabic and English voices.
- **The brain** is the package's talker (Groq `openai/gpt-oss-120b`) with our agent as its tools
  (`webagent/voice_call.py`): `task_status`, `start_task`, `tell_agent` (an answer to the agent's question, or a
  change), `pause_task` / `resume_task` / `stop_task`, `decline_step`, and the action `approve_step`. Approving
  reads back the step that really waits (from our database, not the model's words) and needs your clear yes;
  payments are never approved by voice. The tools run as the caller of the call (a signed, one-use join token
  from `/api/voice/call/token`), with the same owner checks as the dashboard. A job the voice starts opens on
  the screen. A new job starts only when the caller's words of that turn ask for it (one of its main words);
  else the voice asks, and "continue" with nothing running offers to start the chat's last job again.
  **Moving on:** a new, different job while one runs stops the old one and starts the new one (the voice says
  both); a job that already has its answer is left to finish, and one waiting for your answer or approval is not
  replaced. A short follow-up like "طيب، وجدة؟" ("and Jeddah?") while a job runs is added to that job; after it
  ended, it starts the same kind of job for the new name. "Wait" / "استنى" pauses (never cancels), "continue" /
  "كمل" carries on. Every call tool writes one log line (`Voice tool ...`: what was heard, what came of it).
- **The story** of the agent's steps plays between turns. The call's mic stays open, so the call always hears your
  whole sentence; a small talk detector in the page stops a story line the moment you start talking (about 0.2 s)
  and holds the next one while you talk, and the story also stops when the call starts to think or speak: one voice
  at a time. A story line you cut is told again with the next news; a line that waited is dropped when it is
  more than 15 s old or belongs to a job you moved away from. The wait is never dead air: the agent tells its plan in one sentence as soon as it is made, a soft
  two-note sound plays after 3 s of quiet, and a short "still on it" line after 12 s. It uses the call's own parts, built by the package from the same settings: the call's
  chat model tells it, the call's voice says it (in Saudi Arabic or English), and the package's clause cache keeps
  each line, so one said before plays again with no request. The v1 voice (when a call cannot connect) hears and
  speaks with the call's parts too. So you hear one voice, not two. If one of them fails, Groq takes that line.
- **Providers**: hear with ElevenLabs **Scribe v3**, think with Groq **`openai/gpt-oss-120b`** (up to 2048 tokens an
  answer, thinking included, so a longer answer is not cut: `T2V_LLM__MAX_OUTPUT_TOKENS`), speak with
  ElevenLabs **v4 Turbo** (the package's defaults, its best for Arabic) when `T2V_ELEVENLABS__API_KEY` is set;
  without it, Groq only (Whisper to hear, Orpheus to speak). `/api/health` shows which (`voice`). The package's other
  providers (Speechmatics, Cohere, Telnyx, HUMAIN, Nabrah, OpenAI) are used only when chosen with
  `T2V_STT__PROVIDER`, `T2V_TTS__PROVIDER` or `T2V_LLM__PROVIDER`; their keys are not needed otherwise.
- **Windows**: the API must run on a selector event loop (`--loop asyncio:SelectorEventLoop`, which
  `scripts\start.ps1` adds). On a server, browsers on other networks need a TURN relay (`T2V_SERVER__ICE_SERVERS`,
  `T2V_SERVER__TURN_SECRET`): WebRTC needs UDP. If the call cannot connect in 20 s, the page falls back to the v1
  voice. `WA_VOICE_CALL=0` turns v2 off. The call's runtime keeps its files in `data/voice/` (its join key, an
  outbox of approvals, caches of spoken phrases and of the story's lines).

| Method | Path | What it does |
|---|---|---|
| POST | `/api/voice/call/token` | `{conversation_id?, language?}` → `{token}`: a join token (60 s, one use) for the signed-in person |
| GET | `/api/voice/call/{call_id}` | `{conversation_id, task_id}`: the chat and job a call works with (its owner only) |
| * | `/voice/join`, `/voice/offer`, `/voice/client/1/t2v-client.js`, `/voice/health` | The package's call routes |

## Configuration

See `.env.example`. Main settings: `GROQ_API_KEY`, `WA_MODEL`, `WA_VISION_MODEL`, `DATABASE_URL`, `REDIS_URL`,
`WA_INLINE`, `WA_WORKERS` (tasks at once), `WA_PER_USER` (tasks at once per account), `WA_BROWSER_CHANNEL`, `WA_HEADLESS`, `WA_MAX_STEPS`, `WA_MAX_SECONDS`, `WA_APPROVAL_TIMEOUT`,
`WA_ALLOWED_DOMAINS`, `WA_BLOCKED_DOMAINS`, `WA_TRACING`, `MLFLOW_TRACKING_URI`,
`WA_DESKTOP`, `WA_DESKTOP_APPS`, `WA_MAX_HELPERS`, `WA_HELPER_STEPS`, `WA_FILES_DIR`, `WA_SESSIONS_DIR`, `WA_BRAVE_SEARCH_KEY`, `WA_PARK_AFTER` (seconds a task waits for you before it gives its browser back; default 30), `WA_LIVE_SCALE` (how much sharper the live picture is drawn than the page, 1 to 2; default 1.5),
accounts: `WA_ACCOUNTS`, `WA_SESSION_DAYS`,
voice: `WA_STT_MODEL`, `WA_TALK_MODEL`, `WA_VOICE_LOG`, `WA_TTS_MODEL_AR`, `WA_TTS_VOICE_AR`, `WA_TTS_MODEL_EN`, `WA_TTS_VOICE_EN`.

Save a login from the command line: `.venv\Scripts\python scripts\login.py https://example.com/login`.

## Project layout

```
webagent/
  config.py            settings from the environment
  llm.py               Groq client (retries, clear errors)
  tracing.py           MLflow autolog (LangGraph + Groq)
  runner.py            runs one task: browser + graph + approvals + live screen
  browser/session.py   Playwright session, page snapshot with refs, actions, tables, forms, downloads, logins
  desktop.py           Windows apps through UI Automation (pywinauto), shown like a page with d-refs
  files.py             inbox, downloads, reading PDF / Word / Excel / CSV / text
  agent/graph.py       LangGraph nodes and routing
  agent/tools.py       tool argument models, Groq schemas, safety gate, tool runner
  agent/safety.py      risky actions, secret fields, domains
  agent/memory.py      learned skills per website (vector search)
  agent/vision.py      screenshot question to the vision model
  agent/prompts.py     prompts (no website-specific rules)
  store/db.py          SQLAlchemy models and queries
  api/main.py          FastAPI app
  worker/              Celery app (+ Beat schedule) and dispatch (Celery or inline thread)
  scheduler.py         watches: due watches become normal tasks
web/index.html         chat dashboard: live browser, steps, approve/reject, reply
scripts/               setup.ps1, start.ps1, ask.py, eval.py, login.py (save your login for a site)
evals/tasks.json       evaluation tasks
tests/                 unit, browser, agent end-to-end, API tests + local test shop
```
