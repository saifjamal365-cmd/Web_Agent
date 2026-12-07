# Deploying the web agent on a server

This guide puts the whole system on one Linux server with Docker. **No Docker?** For a small team (up to
about 8 tasks at once), run it as one program with systemd instead: [DEPLOY_NO_DOCKER.md](DEPLOY_NO_DOCKER.md).

With Docker:

| Service | What it is | Reachable from |
|---|---|---|
| `api` | FastAPI + the dashboard (port 8020) | the internet, through HTTPS (Caddy) |
| `worker` | Celery + Playwright Chromium (runs the tasks) | inside the server only |
| `beat` | starts the watches (repeated tasks) every minute | inside the server only |
| `redis` | the task queue | inside the server only |
| `postgres` | tasks, steps, approvals, skills, checkpoints (pgvector) | inside the server only |
| `mlflow` | traces (port 5000) | your PC only, through an SSH tunnel |

All of it is already described in `Dockerfile` and `docker-compose.yml`. The steps below prepare the
server, add the secrets, and put HTTPS in front.

## 0. What changes on a server

- **No desktop tools.** Notepad, Calculator, Excel and the other desktop tools need Windows. On Linux they
  are off (`WA_DESKTOP=0` is the default there).
- **No "agent's Edge" window.** The server has no screen. Keep `WA_AGENT_EDGE=0`. The agent uses its own
  headless Chromium.
- **Accounts are on.** Everyone signs up and signs in; each person sees only their own chats, files and
  saved logins (`WA_ACCOUNTS=1`, set in `docker-compose.yml`).
- **People sign in to websites by taking over the live browser** (step 8). The server has no screen, so the
  "Open login window" button is not shown there.
- **Search sites block server IPs more often** than home IPs. Set a Brave Search API key (free tier)
  so `web_search` stays reliable.
- **Ship committed code only.** The server gets the code from GitHub. Review, commit and push the local
  changes first (the refusal fix, judges, evals…), or the server runs the older version.

## 1. Get a server

- Ubuntu 24.04 LTS (any provider: Hetzner, DigitalOcean, AWS Lightsail, Azure…).
- At least **2 vCPU, 4 GB RAM, 40 GB disk**. Each extra worker (one more browser running at the same time)
  needs about 1 GB more RAM.
- Optional, for HTTPS: a domain name with an **A record** pointing to the server's IP,
  for example `agent.example.com`.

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

# Docker (official script) and let "deploy" use it
curl -fsSL https://get.docker.com | sh
usermod -aG docker deploy
```

Log out, then log in again as `deploy`:

```powershell
ssh deploy@SERVER_IP
```

## 3. Get the code

```bash
git clone https://github.com/saifjamal365-cmd/Web_Agent.git webagent
cd webagent
```

If the repository is private, use a GitHub **deploy key** (read-only) or `gh auth login`. Never paste a
personal token into a file in the repository.

## 4. Secrets: the `.env` file (on the server only)

```bash
cp .env.example .env
chmod 600 .env
openssl rand -hex 24   # a value for POSTGRES_PASSWORD
nano .env
```

Set these lines in `.env` (type the keys yourself; never send them in chat, email or a commit):

```ini
GROQ_API_KEY=<your Groq key>
POSTGRES_PASSWORD=<the random value>
WA_BROWSER_CHANNEL=chromium
WA_HEADLESS=1
WA_DESKTOP=0
WA_AGENT_EDGE=0
WA_INLINE=0
WA_WORKERS=4          # browsers at the same time (about 0.5 GB RAM each)
WA_PER_USER=2         # at most 2 tasks of one account at once
# accounts: only t2 emails
WA_ACCOUNTS=1
WA_SIGNUP_DOMAINS=t2.sa
# testing only: sign in with the email alone, no password (anyone can type a colleague's email)
WA_EMAIL_ONLY=0
WA_BRAVE_SEARCH_KEY=<optional, recommended>
# optional limits
WA_MAX_STEPS=40
WA_MAX_SECONDS=600
WA_BLOCKED_DOMAINS=
```

Leave `DATABASE_URL`, `REDIS_URL` and `MLFLOW_TRACKING_URI` out: `docker-compose.yml` sets them for the
containers. Use the hex values from `openssl rand -hex`: `POSTGRES_PASSWORD` goes inside a URL, so it must
not contain `@`, `/` or `:`.

## 5. Keep files and logins between restarts (already in the project)

Nothing to do here: the project already has these two changes. Check that `git clone` got both:

- **`docker-compose.override.yml`** (Docker Compose loads it automatically). It keeps uploaded files,
  downloads and saved logins (`data/files`, `data/sessions`) in named volumes. They survive rebuilds, and the
  `api`, `worker` and `beat` containers all see the same files. Without it, `docker-compose.yml` keeps only
  the live screenshots.
- **`Dockerfile`** creates `data/files/inbox`, `data/files/downloads` and `data/sessions` owned by the user
  `agent`. A new volume copies its owner from that folder in the image. Without this, the folders would
  belong to root and uploads and saved logins would fail with "Permission denied".

## 6. Build and start

```bash
docker compose up -d --build        # first build takes a few minutes (Chromium download)
docker compose ps                   # all services "running"; api "healthy" after ~30 s
curl -s http://127.0.0.1:8020/api/health
```

`/api/health` should show `"db_engine": "postgresql"`, `"queue_mode": "redis + celery"`,
`"groq_key": "set (… chars)"`. It never prints the key itself.

## 7. HTTPS with Caddy (reverse proxy)

The API listens only on `127.0.0.1:8020`. Caddy puts it on the internet with a free certificate it renews by
itself.

```bash
sudo apt install -y caddy
sudo nano /etc/caddy/Caddyfile
```

```caddy
agent.example.com {
    encode gzip
    reverse_proxy 127.0.0.1:8020
}
```

```bash
sudo systemctl reload caddy
```

Open `https://agent.example.com`. The dashboard is open: it asks for no key, so anyone who has the address can use it.

No domain? Don't open port 8020 to the internet. Reach the dashboard through an SSH tunnel instead, as with
MLflow in step 9.

## 8. Logins (sites that need you signed in)

The agent never types passwords. When a task needs a login, the person signs in themselves:

1. The agent stops and asks for the login. The person presses **Take over** under the live browser.
2. The agent is stopped. The person clicks and types in the live picture (email, password, 2-step code).
   What they type goes straight to the browser: it is never stored, logged or traced, and the model never
   sees it.
3. They press **Done, give back control**. The sign-in is saved **for their account only**
   (`data/sessions/users/<account id>/`), and the agent goes on signed in. Later tasks are signed in too.

Take over also works at any other moment (a cookie banner, a choice only the person can make). Google may
still refuse to sign in in a browser that a program started ("This browser may not be secure"); that is
Google's choice and the agent does not try to get around it.

The old way still works for an admin: sign in on a PC and copy the saved cookies to the server
(with accounts on, put the file in `data/sessions/users/<account id>/`):

```powershell
.venv\Scripts\python scripts\login.py https://example.com/login
scp data\sessions\example.com.json deploy@SERVER_IP:~/
```

Then on the server:

```bash
docker compose cp ~/example.com.json worker:/app/data/sessions/example.com.json
rm ~/example.com.json
```

Saved logins are login cookies: treat them like passwords. Google sign-in (Gmail, Drive) usually refuses a
browser that a program started, so it may not work on the server at all.

## 9. MLflow traces (private)

MLflow is not exposed to the internet. Open an SSH tunnel from your PC:

```powershell
ssh -N -L 5000:127.0.0.1:5000 deploy@SERVER_IP
```

While it runs, open http://127.0.0.1:5000 on your PC: experiment **web-agent**, then **Traces**.

## 10. Day-to-day

| Task | Command (on the server, in `~/webagent`) |
|---|---|
| Logs | `docker compose logs -f worker` (or `api`, `beat`) |
| Check before a restart | `curl -s http://127.0.0.1:8020/api/tasks \| grep -o '"status":"[a-z_]*"' \| sort \| uniq -c` (none `queued`, `running`, `waiting_approval` or `waiting_user`) |
| Update to the newest code | `git pull && docker compose up -d --build` |
| More tasks at once | `docker compose up -d --scale worker=3` (about 1 GB RAM each) |
| Stop everything | `docker compose down` (data stays in the volumes) |
| Restart one service | `docker compose restart worker` |

Before updating or restarting, check that no task is running or waiting for approval: a restart stops the
browser in the middle of a task.

## 11. Backups

```bash
# database (tasks, skills, checkpoints)
docker compose exec -T postgres pg_dump -U webagent webagent | gzip > backup-$(date +%F).sql.gz
# restore
gunzip -c backup-YYYY-MM-DD.sql.gz | docker compose exec -T postgres psql -U webagent webagent
```

The `mlflow`, `files` and `sessions` volumes live under `/var/lib/docker/volumes/`. Back them up together
with the dump. Keep backups private: they contain the saved logins.

`docker compose down -v` **deletes all volumes** (database, files, logins, traces). Use it only to start
over on purpose.

## 12. Security checklist

- [ ] `.env` exists only on the server, with `chmod 600`. It is not in git (`.gitignore` and `.dockerignore` already exclude it).
- [ ] Accounts are on (`WA_ACCOUNTS=1`, the default in `docker-compose.yml`). Only `WA_SIGNUP_DOMAINS` emails (default `t2.sa`) can have an account. The email is not verified yet, so also set a spending limit on the Groq key (console.groq.com).
- [ ] HTTPS is on (step 7): sign-in cookies are sent only over HTTPS there, and the microphone needs it.
- [ ] Only ports 22, 80 and 443 are open (`sudo ufw status`). Ports 8020, 5000, 5432 and 6379 are not.
- [ ] MLflow only through the SSH tunnel.
- [ ] Optional: limit the sites the agent may visit with `WA_ALLOWED_DOMAINS` / `WA_BLOCKED_DOMAINS`.
- [ ] Optional: SSH with keys only (`PasswordAuthentication no` in `/etc/ssh/sshd_config`).

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `set GROQ_API_KEY in .env` when starting | `.env` is missing or the key line is empty |
| Tasks stay "queued" | worker not running: `docker compose logs worker` |
| Browser crashes / "Target closed" | not enough RAM or shared memory; keep `shm_size: 1gb`, add RAM, fewer workers |
| `web_search` falls back to Wikipedia | search sites block the server IP: set `WA_BRAVE_SEARCH_KEY` |
| Login button: "No screen on this server" | expected on a server: press **Take over** and sign in in the live browser (step 8) |
| Everyone gets "Please sign in" after the update | expected: accounts are on. Create an account on the sign-in page |
| Eval scripts get 401 | accounts are on: run the eval scripts locally, or set `WA_ACCOUNTS=0` for that test server |


## Many people at the same time

Each running task has its own browser. `WA_WORKERS` says how many run at once; more tasks wait in line and the
chat shows "Waiting for a free browser (2nd in line)…". One account never runs more than `WA_PER_USER` tasks at
once, so one person cannot fill every browser.

| People at once | Setup | RAM for browsers |
|---|---|---|
| up to 4 | one server, `WA_WORKERS=4` | about 2 GB |
| about 10 | one server, `WA_WORKERS=10`, `shm_size: 4gb` | about 5 GB |
| about 20 | `WA_WORKERS=10` on two worker servers (same Redis and Postgres), or `WA_WORKERS=20` on one 16 GB server | about 10 GB |

Use Postgres + Redis + Celery (this file's setup) for many people. SQLite and `WA_INLINE=1` are for one PC or
a small test: SQLite lets only one task write at a time, so with many browsers the tasks wait for each other.
Check the load with `/api/health` (`parallel`).
