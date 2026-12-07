# Deploying the web agent on a server without Docker

This guide runs the web agent on one Linux server as **one Python program**, with no Docker, Redis,
Celery or PostgreSQL. The program (FastAPI) shows the dashboard and also runs the tasks itself, several at
once in threads ("inline mode", `WA_INLINE=1`). `systemd` keeps it running: it starts the program when the
server boots, starts it again if it crashes, and restarts it after every update.

| Part | What it is | Reachable from |
|---|---|---|
| `web-agent` service (systemd) | FastAPI + the dashboard + the tasks (port 8020) | the internet, through HTTPS (Caddy) |
| `data/webagent.db` | SQLite: accounts, tasks, steps, approvals, skills | the server only |
| `data/files`, `data/sessions`, `data/live` | uploads and downloads, saved logins, live screenshots | the server only |
| `data/mlflow.db` | traces | your PC only, through an SSH tunnel |

**Which guide?** This one is for a small team: up to about 8 tasks at the same time. SQLite lets only one
task write at a time, so with many more browsers the tasks wait for each other. For many people, use
[DEPLOY.md](DEPLOY.md) (Docker + PostgreSQL + Redis + Celery).

Running on a server changes the same things as with Docker: no desktop tools, no "agent's Edge" window,
accounts on, website sign-in through **Take over**. See step 0 of [DEPLOY.md](DEPLOY.md).

## 1. Get a server

- Ubuntu 24.04 LTS. Its Python is 3.12, the version the project is tested with.
- At least **2 vCPU, 4 GB RAM, 20 GB disk** for 4 tasks at once. Each browser running at the same time needs
  about 0.5 GB RAM more (8 at once: 8 GB RAM).
- Optional, for HTTPS: a domain name with an **A record** pointing to the server's IP.

Log in from PowerShell on your PC:

```powershell
ssh root@SERVER_IP
```

## 2. Prepare the server (run on the server)

```bash
# updates + a normal user for the app
apt update && apt upgrade -y
adduser --disabled-password --gecos "" deploy
usermod -aG sudo deploy
mkdir -p /home/deploy/.ssh && cp ~/.ssh/authorized_keys /home/deploy/.ssh/ && chown -R deploy:deploy /home/deploy/.ssh

# firewall: only SSH and HTTPS are open
ufw allow OpenSSH
ufw allow 80
ufw allow 443
ufw --force enable

# Python, git (it installs the voice package) and libatomic1 (needed by Playwright's driver)
apt install -y python3 python3-venv python3-pip git libatomic1 curl
```

`deploy` needs a password for `sudo`. Give it one now (`passwd deploy`), or use your own admin user for the
`sudo` lines below.

Log out, then log in again as `deploy`:

```powershell
ssh deploy@SERVER_IP
```

## 3. Get the code

```bash
git clone https://github.com/saifjamal365-cmd/Web_Agent.git ~/webagent
cd ~/webagent
```

If the repository is private, use a GitHub **deploy key** (read-only) or `gh auth login`. Never paste a
personal token into a file in the repository.

## 4. Install the Python packages and the browser

```bash
cd ~/webagent
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

# the system libraries Chromium needs (this part needs sudo)
sudo .venv/bin/playwright install-deps chromium
# the browser itself, for the deploy user (WITHOUT sudo: it goes to ~/.cache/ms-playwright)
.venv/bin/playwright install chromium
```

The browser download sometimes drops ("server closed connection"). Run the last line again.

## 5. Secrets and settings: the `.env` file (on the server only)

```bash
cp .env.server.example .env
chmod 600 .env
nano .env
```

The example file is written for Docker. Change these lines (type the keys yourself; never send them in
chat, email or a commit):

```ini
GROQ_API_KEY=<your Groq key>
WA_BRAVE_SEARCH_KEY=<optional, recommended>
WA_BROWSER_CHANNEL=chromium
WA_HEADLESS=1
WA_DESKTOP=0
WA_AGENT_EDGE=0
# no Docker: the tasks run inside the app (no Redis, no Celery)
WA_INLINE=1
WA_WORKERS=4          # tasks at the same time (about 0.5 GB RAM each)
WA_PER_USER=2         # at most 2 tasks of one account at once
WA_MAX_HELPERS=6      # helper agents for a task with separate parts
# accounts: only t2 emails
WA_ACCOUNTS=1
WA_SIGNUP_DOMAINS=t2.sa
WA_EMAIL_ONLY=0
WA_TRACING=1
```

- Delete the `POSTGRES_PASSWORD` line: there is no PostgreSQL.
- Do not set `DATABASE_URL`, `REDIS_URL`, `MLFLOW_TRACKING_URI` or `WA_LIVE_DIR`. Without them everything
  is saved under `~/webagent/data/` (see the table at the top).
- Write each setting **once**. If a line is in the file twice, the first one wins, not the last one.

## 6. Try it once by hand

```bash
cd ~/webagent
.venv/bin/uvicorn webagent.api.main:app --host 127.0.0.1 --port 8020 --proxy-headers
```

In a second SSH window:

```bash
curl -s http://127.0.0.1:8020/api/health
```

It should show `"queue_mode": "inline (4 at once)"`, `"db_engine": "sqlite"` and
`"groq_key": "set (… chars)"`. It never prints the key itself. Stop the app with **Ctrl+C**.

## 7. Keep it running: the systemd service

The project has the service file: [deploy/web-agent.service](deploy/web-agent.service). It runs the app as
`deploy` from `/home/deploy/webagent`. If your user or folder is different, change `User=`,
`WorkingDirectory=` and `ExecStart=` in the copy.

```bash
sudo cp ~/webagent/deploy/web-agent.service /etc/systemd/system/web-agent.service
sudo systemctl daemon-reload
sudo systemctl enable --now web-agent     # start now and after every reboot
systemctl status web-agent                # "active (running)"
curl -s http://127.0.0.1:8020/api/health
```

The app reads `~/webagent/.env` itself. A setting given in the service file (`Environment=`) wins over the
same setting in `.env`.

## 8. HTTPS with Caddy (reverse proxy)

The app listens only on `127.0.0.1:8020`. Caddy puts it on the internet with a free certificate it renews by
itself.

```bash
sudo apt install -y caddy
sudo nano /etc/caddy/Caddyfile
```

The agent on its own domain:

```caddy
agent.example.com {
    encode gzip
    reverse_proxy 127.0.0.1:8020
}
```

Or under a path of an existing site (like `https://ds.t2.sa/web-agent/`). The dashboard uses relative
links, so it works there when Caddy removes the path before it passes the request on:

```caddy
ds.example.com {
    redir /web-agent /web-agent/
    handle_path /web-agent/* {
        reverse_proxy 127.0.0.1:8020
    }
}
```

```bash
sudo systemctl reload caddy
```

No domain? Don't open port 8020 to the internet. Reach the dashboard through an SSH tunnel instead, as with
MLflow in step 10.

## 9. Update to new code: one command

```bash
cd ~/webagent
scripts/update_server.sh
```

[scripts/update_server.sh](scripts/update_server.sh) does every step, in this order:

1. It stops if a task is running or waiting for a free browser (`/api/health`, `load`): a restart stops the
   browser in the middle of a task. Use `scripts/update_server.sh --force` to update anyway.
2. `git pull --ff-only` (the newest `main`).
3. `pip install -r requirements.txt` (new packages, if any).
4. `sudo systemctl restart web-agent`: **the new code runs only after this restart.** A `git pull` alone
   changes the files on disk, but the program in memory stays the old one.
5. It waits until `/api/health` answers and prints the old and the new commit.

So that the script (and the automatic deploy below) can restart the service without a password, allow only
that one command:

```bash
echo 'deploy ALL=(root) NOPASSWD: /usr/bin/systemctl restart web-agent' | sudo tee /etc/sudoers.d/web-agent
sudo chmod 440 /etc/sudoers.d/web-agent
sudo visudo -cf /etc/sudoers.d/web-agent     # must say "parsed OK"
```

**Automatic deploy from GitHub (optional).** `.github/workflows/ci.yml` deploys after the tests pass on
`main` when the repository has the secrets `DEPLOY_HOST`, `DEPLOY_USER` and `DEPLOY_SSH_KEY`. Its default
command uses Docker, so also add the secret `DEPLOY_COMMAND` with:

```bash
cd ~/webagent && scripts/update_server.sh
```

If tasks are running at that moment, the deploy job fails with "task(s) running or waiting". Run the job
again later from the **Actions** tab.

## 10. Day-to-day

| Task | Command (on the server, in `~/webagent`) |
|---|---|
| Is it running? | `systemctl status web-agent` |
| Logs (live) | `journalctl -u web-agent -f` |
| Last 100 log lines | `journalctl -u web-agent -n 100 --no-pager` |
| Update to the newest code | `scripts/update_server.sh` |
| Restart | `sudo systemctl restart web-agent` |
| Stop / start | `sudo systemctl stop web-agent` / `sudo systemctl start web-agent` |
| More tasks at once | change `WA_WORKERS` in `.env`, then `sudo systemctl restart web-agent` |
| Which code runs? | `git log --oneline -1`, and the service's start time in `systemctl status web-agent` |

**MLflow traces (private).** Start the MLflow page on the server only while you need it:

```bash
.venv/bin/mlflow ui --backend-store-uri sqlite:///$HOME/webagent/data/mlflow.db --host 127.0.0.1 --port 5000
```

Open an SSH tunnel from your PC, then open http://127.0.0.1:5000 (experiment **web-agent**, then
**Traces**):

```powershell
ssh -N -L 5000:127.0.0.1:5000 deploy@SERVER_IP
```

## 11. Backups

Everything is in `~/webagent/data/`. Copy the database safely while the app runs, then pack the rest:

```bash
cd ~/webagent
.venv/bin/python -c "import sqlite3,sys; sqlite3.connect('data/webagent.db').backup(sqlite3.connect(sys.argv[1]))" backup-$(date +%F).db
tar czf backup-files-$(date +%F).tgz data/files data/sessions data/mlflow.db
```

To restore: stop the service, put `backup-….db` back as `data/webagent.db`, unpack the `.tgz` in
`~/webagent`, and start the service. Keep backups private: they contain the saved logins.

## 12. Coming from Docker

If the server runs the app with Docker today, stop it first so port 8020 is free:

```bash
docker compose down        # the old data stays in Docker's volumes
```

This setup starts with an **empty** database: people create their accounts again, and old chats and saved
logins stay in the Docker volumes. Moving them over is a separate job.

## 13. Security checklist

- [ ] `.env` exists only on the server, with `chmod 600`. It is not in git.
- [ ] Accounts are on (`WA_ACCOUNTS=1`). Only `WA_SIGNUP_DOMAINS` emails can have an account. Set a spending
  limit on the Groq key (console.groq.com).
- [ ] HTTPS is on (step 8): sign-in cookies are sent only over HTTPS there, and the microphone needs it.
- [ ] Only ports 22, 80 and 443 are open (`sudo ufw status`). Port 8020 is not: the app listens on
  `127.0.0.1` only.
- [ ] `data/` is private: `chmod 700 ~/webagent/data` (it has the saved logins).
- [ ] The sudo rule allows only `systemctl restart web-agent`, nothing else.
- [ ] MLflow only through the SSH tunnel.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| The server still shows old behaviour after `git pull` | the program was not restarted: use `scripts/update_server.sh` |
| `systemctl status` shows "activating (auto-restart)" again and again | the app stops at start: `journalctl -u web-agent -n 50` (often no `GROQ_API_KEY` in `.env`) |
| "Executable doesn't exist at …/ms-playwright/…" | the browser was installed with `sudo`, or not at all: run `.venv/bin/playwright install chromium` as `deploy` |
| "Host system is missing dependencies" | `sudo .venv/bin/playwright install-deps chromium` |
| `pip install` fails on `t2-agentic-voice` | `git` is missing, or the server cannot reach GitHub |
| "database is locked" with many tasks | too many tasks at once for SQLite: lower `WA_WORKERS`, or move to [DEPLOY.md](DEPLOY.md) |
| `web_search` falls back to Wikipedia | search sites block the server IP: set `WA_BRAVE_SEARCH_KEY` |
| The page under `/web-agent` loads without style or data | Caddy does not remove the path: use `handle_path`, as in step 8 |
| `update_server.sh` asks for a password | the sudo rule of step 9 is missing |
