# Deploying the web agent on a server

This guide puts the whole system on one Linux server with Docker:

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
- **Logins are made on your PC and copied over** (step 8). The server cannot open a login window: the
  `/api/logins` button answers "No screen on this server".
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
openssl rand -hex 24   # run twice: one value for POSTGRES_PASSWORD, one for WA_API_KEY
nano .env
```

Set these lines in `.env` (type the keys yourself; never send them in chat, email or a commit):

```ini
GROQ_API_KEY=<your Groq key>
POSTGRES_PASSWORD=<first random value>
WA_API_KEY=<second random value>         # the dashboard asks for it once; every API call sends X-API-Key
WA_BROWSER_CHANNEL=chromium
WA_HEADLESS=1
WA_DESKTOP=0
WA_AGENT_EDGE=0
WA_INLINE=0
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
`"groq_key": "set (… chars)"` and `"api_key_required": true`. It never prints the keys themselves.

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

Open `https://agent.example.com` and enter the `WA_API_KEY` value when the dashboard asks for it.

No domain? Don't open port 8020 to the internet. Reach the dashboard through an SSH tunnel instead, as with
MLflow in step 9.

## 8. Logins (sites that need you signed in)

The agent never types passwords. You sign in yourself, on your PC, and copy the saved cookies to the server:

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
| Check before a restart | `curl -s -H "X-API-Key: $(grep ^WA_API_KEY= .env \| cut -d= -f2)" http://127.0.0.1:8020/api/tasks \| grep -o '"status":"[a-z_]*"' \| sort \| uniq -c` (none `queued`, `running`, `waiting_approval` or `waiting_user`) |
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
- [ ] `WA_API_KEY` is set, so the dashboard and API refuse calls without it.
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
| Dashboard says 401 | wrong or missing API key in the dashboard |
| `web_search` falls back to Wikipedia | search sites block the server IP: set `WA_BRAVE_SEARCH_KEY` |
| Login button: "No screen on this server" | expected: make the login on your PC (step 8) |
