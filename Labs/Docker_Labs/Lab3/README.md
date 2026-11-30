# Lab 3: Train · Serve · Log — a multi-service ML stack with Docker Compose

Lab 1 trained a model inside one container. Lab 2 trained and served it (multi-stage build, Compose).
Lab 3 extends both into a small production-style system: three services, each with its own job,
talking over Compose's private network, with models versioned on a shared volume and every
prediction logged to a database.

```
                 models volume (model_v1, model_v2, ..., latest)
  ┌──────────┐   writes  ┌──────────────┐  reads (ro)  ┌─────────────┐  INSERT   ┌──────────┐
  │ trainer  │ ────────► │   /models    │ ───────────► │  api :8000  │ ────────► │ db (pg)  │
  │ one-shot │           └──────────────┘              │  FastAPI    │           │ pgdata   │
  └──────────┘                                         └─────────────┘           └──────────┘
```

| Service | Image | Job |
|---|---|---|
| `trainer` | `./trainer` | Trains a RandomForest on the sklearn **Wine** dataset, saves `model_vN.joblib` + `metrics_vN.json`, then updates the `latest` pointer. Exits. |
| `api` | `./api` | FastAPI app. Serves the version `latest` points to, logs each prediction to Postgres. |
| `db` | `postgres:16-alpine` | Stores the prediction log on a persistent volume. |

## What's new compared with Labs 1 and 2

| Concept | Where |
|---|---|
| Model "registry" on a named volume, with versions and an atomic `latest` pointer | `trainer/train.py` |
| Hot model reload: retrain and the API serves the new version with no restart or rebuild | `api/app.py` → `current_model()` |
| Third service (database) with a persistent volume | `db` in `docker-compose.yml` |
| Start-up ordering on *health*, not just start: `service_healthy`, `service_completed_successfully` | `depends_on` in compose |
| `HEALTHCHECK` in the image (and `pg_isready` for Postgres) | `api/Dockerfile`, compose |
| Non-root containers (`appuser`, uid 10001) | both Dockerfiles |
| Read-only mount for the consumer (`models:/models:ro`) | compose |
| Config via environment and `.env` with defaults (`${VAR:-default}`) | compose, `.env.example` |
| Layer caching (requirements copied before code) and `.dockerignore` | both Dockerfiles |
| Multi-stage build that ships only a virtualenv, not the build tools | `api/Dockerfile` |
| Input validation (wrong feature count → HTTP 422) | `PredictRequest` in `api/app.py` |
| Port mapping that matches what the app listens on (Lab 2's `80` vs `4000` bug) | compose `ports` |

## Run it

```bash
docker compose up -d --build     # db + trainer start; api waits for both
docker compose ps -a             # trainer: Exited (0), db/api: healthy
```

Then open http://127.0.0.1:8000/docs for the interactive Swagger UI, or use curl:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/model-info

curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"features":[13.2,1.78,2.14,11.2,100,2.65,2.76,0.26,1.28,4.38,1.05,3.4,1050]}'
# {"predicted_class":"class_0","model_version":1}

curl "http://127.0.0.1:8000/predictions?limit=5"
```

> On Windows Git Bash, use `127.0.0.1` rather than `localhost`.

## Retrain without touching the API

```bash
N_ESTIMATORS=50 docker compose run --rm trainer   # -> "Trained model v2 ..."
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"features":[...]}'
# "model_version": 2   <- same api container, new model
```

Note: every `docker compose up` also re-runs the trainer, so the version number goes up each time.

## Persistence

```bash
docker compose down              # removes containers, keeps volumes
docker compose up -d
curl http://127.0.0.1:8000/predictions   # old predictions are still there

docker compose down -v           # also deletes the models and pgdata volumes (clean slate)
```

## Inspect what Docker is doing

```bash
docker inspect --format '{{.State.Health.Status}}' lab3-api-1   # healthy
docker exec lab3-api-1 whoami                                   # appuser, not root
docker compose exec db psql -U mlops -d predictions -c "SELECT * FROM predictions;"
docker run --rm -v lab3_models:/m alpine ls -l /m               # the model registry
docker images | grep lab3                                       # image sizes
```

## Endpoints

| Method | Path | Returns |
|---|---|---|
| GET | `/health` | 200 if a model exists and the DB answers, else 503 (used by `HEALTHCHECK`) |
| GET | `/model-info` | Version, params, accuracy/F1, feature and class names |
| POST | `/predict` | `{"features": [13 floats]}` → predicted class + model version |
| GET | `/predictions?limit=N` | Latest N logged predictions |

## Files

```
Lab3/
├── docker-compose.yml
├── .env.example          # copy to .env to override defaults
├── trainer/
│   ├── Dockerfile
│   ├── .dockerignore
│   ├── requirements.txt
│   └── train.py
└── api/
    ├── Dockerfile         # multi-stage, non-root, HEALTHCHECK
    ├── .dockerignore
    ├── requirements.txt
    └── app.py
```
