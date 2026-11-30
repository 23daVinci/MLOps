# Lab 3: What's New and How to Run It

Lab 3 turns the single-container labs into a three-service ML system run by Docker Compose: a
**trainer**, a **prediction API** and a **Postgres database**. It uses the sklearn Wine dataset
(13 features, 3 classes) instead of Iris.

```
                 models volume (model_v1, model_v2, ..., latest)
  ┌──────────┐   writes  ┌──────────────┐  reads (ro)  ┌─────────────┐  INSERT   ┌──────────┐
  │ trainer  │ ────────► │   /models    │ ───────────► │  api :8000  │ ────────► │ db (pg)  │
  │ one-shot │           └──────────────┘              │  FastAPI    │           │ pgdata   │
  └──────────┘                                         └─────────────┘           └──────────┘
```

- **trainer** trains a RandomForest, saves it as a new numbered version (`model_v1`, `model_v2`, …)
  on a shared volume, updates a `latest` pointer, then exits.
- **api** (FastAPI) serves whichever version `latest` points to and logs every prediction to the
  database. A retrain is picked up without restarting or rebuilding it.
- **db** (Postgres 16) stores the prediction log on a persistent volume.

---

## 1. How Lab 3's scope differs from Lab 1 and Lab 2

Each lab asks a bigger question than the one before it.

| Lab | The question it answers | Where it stops |
|---|---|---|
| Lab 1 | Can I train a model inside a container? | The model is produced and then lost with the container. |
| Lab 2 | Can I train a model and then serve it? | The model is fixed at build time. Each request is answered and forgotten. |
| Lab 3 | Can I run the model as a service that keeps operating over time? | Retraining, versioning and record-keeping happen while it runs. |

### Lab 1: packaging a training job

Lab 1 is about **reproducibility**. A training script and its dependencies go into one image, so
anyone can run the same training with `docker run`. The scope is a single, one-off job: it trains,
prints a message and exits. The saved model stays inside the container, and nothing uses it.

### Lab 2: from a trained model to a usable one

Lab 2 adds **serving**. The trained model is handed to a second step, a Flask app with a web form,
so a person can get predictions. It introduces passing an artifact between two stages, using a
multi-stage build or a Compose volume. The scope is still a **single snapshot**:
- the model is trained once, when the stack is built or started;
- changing the model means rebuilding or restarting;
- no prediction is recorded.

### Lab 3: the model as a long-running system

Lab 3 covers what happens **after** deployment, which is what an MLOps setup has to handle:

- **The model changes over time.** Training is a job you can rerun whenever you want. Each run is
  kept as a numbered version with its metrics, in a small model registry on a Docker volume. The
  running API switches to the newest version without a restart or rebuild. In Lab 2, training and
  serving were tied together; here they are independent.
- **The system remembers.** A third service, a Postgres database, records every prediction with the
  model version that made it. The records survive the containers being removed. This is the
  starting point for monitoring and for auditing which model said what.
- **Services depend on each other's health, not just their order.** The API starts only after a
  model exists and the database is healthy. Each service reports its own health, so Docker knows
  when something is broken.
- **It is set up the way a real deployment would be.** It runs as non-root users, mounts the model
  volume read-only for the API, reads configuration from the environment, validates input, and uses
  small cached images. Labs 1 and 2 skip these.

In short: Lab 1 packages **a job**, Lab 2 deploys **a model**, and Lab 3 runs **a service** that
keeps working as the model is retrained and its use accumulates.

---

## 2. Running Lab 3

### Prerequisites

- **Docker Desktop** (Windows/macOS) or Docker Engine + Compose v2 (Linux). Check with:
  ```bash
  docker --version
  docker compose version     # must be v2 (note: "docker compose", not "docker-compose")
  ```
- Docker is **running** (Docker Desktop started).
- Port **8000** is free. If not, see Troubleshooting.
- Internet access for the first build (pulls `python:3.12-slim`, `postgres:16-alpine` and pip packages).
- About 1.5 GB free disk for the images.

Nothing else is needed: Python does not have to be installed on the host, and the dataset ships with scikit-learn.

### Step 1: Build and start

Open a terminal **inside the `Lab3` folder** (the one containing `docker-compose.yml`):

```bash
docker compose up -d --build
```

The first build takes a few minutes. When it finishes, check the services:

```bash
docker compose ps -a
```

Expected:

| Service | Status |
|---|---|
| `lab3-trainer-1` | `Exited (0)`: it trained once and stopped, as intended |
| `lab3-db-1` | `Up … (healthy)` |
| `lab3-api-1` | `Up … (healthy)`; may show `health: starting` for ~10 s |

The trainer's log should show the model version and score:

```bash
docker compose logs trainer
# trainer-1  | Trained model v1: accuracy=1.0 f1=1.0
```

### Step 2: Try the API

**Easiest:** open **http://127.0.0.1:8000/docs** in a browser. It is an interactive page where each
endpoint has a "Try it out" button.

**Or from a terminal.** Use the block for your shell.

macOS / Linux / Git Bash:
```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/model-info

curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"features":[13.2,1.78,2.14,11.2,100,2.65,2.76,0.26,1.28,4.38,1.05,3.4,1050]}'

curl "http://127.0.0.1:8000/predictions?limit=5"
```

Windows PowerShell:
```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/model-info

$body = '{"features":[13.2,1.78,2.14,11.2,100,2.65,2.76,0.26,1.28,4.38,1.05,3.4,1050]}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body $body

Invoke-RestMethod "http://127.0.0.1:8000/predictions?limit=5"
```

Expected results:

| Call | Expected response |
|---|---|
| `/health` | `{"status":"ok","model_loaded":true,"db":"ok"}` |
| `/model-info` | `version`, `params`, `accuracy`, `f1_macro`, the 13 feature names, the 3 class names |
| `/predict` | `{"predicted_class":"class_0","model_version":1}` |
| `/predictions` | The prediction you just made, with timestamp and model version |

### Step 3: Check input validation

Send only 2 features instead of 13:

```bash
curl -i -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"features":[1,2]}'
```

Expected: `HTTP/1.1 422 Unprocessable Entity`, and nothing is logged.

### Step 4: Retrain without restarting the API

```bash
docker compose run --rm trainer
# Trained model v2: accuracy=... f1=...
```

To train with different settings, set `N_ESTIMATORS` first:
- bash: `N_ESTIMATORS=50 docker compose run --rm trainer`
- PowerShell: `$env:N_ESTIMATORS=50; docker compose run --rm trainer`

Now repeat the `/predict` call from Step 2. The response shows **`"model_version": 2`**, from the
same API container, which was never restarted. `/predictions` shows rows from both versions.

### Step 5: Check persistence

```bash
docker compose down        # removes the containers, keeps the volumes
docker compose up -d
```

Wait ~10 seconds, then call `/predictions` again. The earlier predictions are still there.
(The trainer runs again on `up`, so the model version goes up by one. This is expected.)

### Step 6 (optional): Look inside

```bash
docker exec lab3-api-1 whoami                     # appuser (not root)
docker inspect --format "{{.State.Health.Status}}" lab3-api-1   # healthy
docker compose exec db psql -U mlops -d predictions -c "SELECT * FROM predictions;"
docker run --rm -v lab3_models:/m alpine ls -l /m # model registry: model_vN, metrics_vN.json, latest
docker images                                     # lab3-api and lab3-trainer images
```

### Step 7: Clean up

```bash
docker compose down -v     # stops everything and deletes the models and database volumes
```

To also remove the built images: `docker rmi lab3-api lab3-trainer`.

---

## 3. Troubleshooting

| Problem | Fix |
|---|---|
| `port is already allocated` on 8000 | Use another port: create a `.env` file containing `API_PORT=8080` (or copy `.env.example`), run `docker compose up -d` again, then use port 8080 in the URLs. |
| `curl` to `localhost` returns nothing (Windows Git Bash) | Use `127.0.0.1` instead of `localhost`. |
| `Cannot connect to the Docker daemon` | Start Docker Desktop and wait until it says it is running. |
| `docker-compose: command not found` | Use `docker compose` (with a space): Compose v2. |
| API shows `unhealthy` or keeps restarting | `docker compose logs api` and `docker compose logs db`. Usually the DB was still starting; `docker compose up -d` again. |
| Version numbers or old predictions from an earlier run appear | Volumes persist by design. Start clean with `docker compose down -v`, then `docker compose up -d --build`. |
| Was a model **v1** expected but a higher number appears? | Every `up` retrains once. After a clean `down -v`, the first `up` gives v1. |
