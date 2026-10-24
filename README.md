# CineMatch

Personalized movie recommendation (Spark ALS) with semantic movie search, built as an
end-to-end AIOps pipeline for DA3408. Runs fully on a laptop, no cloud services.

## Setup

```bash
conda env create -f environment.yml
conda activate cinematch
pip install -e .
export SPARK_LOCAL_IP=127.0.0.1
dvc pull            # raw data from the local DVC remote
```

## Data pipeline (Phase 1)

```
data/raw  --ingest-->  data/interim  --validate-->  reports/validation  --transform-->  data/processed + data/replay
```

| Stage | Module | What it does |
|---|---|---|
| ingest | `cinematch.ingest.ingest` | Raw CSV -> Parquet with explicit schemas, logs rows/sec per table |
| validate | `cinematch.validate.validate` | Great Expectations suites + referential check; stops the pipeline on critical failures |
| transform | `cinematch.transform.transform` | Cleans titles/genres, joins TMDB metadata, splits ratings at `data.cutoff_date` into training history and weekly replay batches (UTC, Monday weeks) |

```bash
dvc repro           # run the pipeline (only changed stages re-run)
dvc dag             # show the DAG
dvc metrics show    # throughput, validation summary, split sizes
pytest              # unit tests on a small synthetic dataset
```

Outputs:

- `data/processed/movies.parquet` - catalogue with year, genres array, TMDB overview etc.
- `data/processed/train_ratings.parquet` - ratings before the cutoff
- `data/replay/week_start=YYYY-MM-DD/` - ratings after the cutoff, one folder per week
- `reports/*.json` - metrics tracked by DVC; `reports/validation/raw_validation.json` has every expectation result
- `logs/cinematch.log` - pipeline log

## Training (Phase 3)

The MLflow tracking server runs in Docker (see Phase 7): `docker compose up -d mlflow`.

```
data/processed/train_ratings.parquet --train_eval--> reports/train_eval_metrics.json --train_final--> models/als_factors.npz
```

| Stage / script | What it does |
|---|---|
| `train_eval` (DVC) | Time-based holdout: fit popularity + ALS on ratings before `train.val_start`, evaluate on `val_start..cutoff` (Precision/Recall/NDCG/hit-rate@k, RMSE, coverage, popularity bias), log to MLflow |
| `train_final` (DVC) | Refit on all pre-cutoff ratings with the chosen `als:` params, save factors + popularity table, log to MLflow (tagged with the eval run id) |
| `python -m cinematch.train.grid` | ALS rank x regParam grid on a 20% user sample, nested MLflow runs, writes `reports/grid_results.csv` |

Every MLflow run is tagged with the Git commit, a dirty-tree flag and the DVC md5 of the training data.
Top-k selection (`cinematch.train.scoring`) is plain NumPy and is reused at serving time.

## Packaging & serving (Phase 4)

```
models/als_factors.npz --export_model--> models/cinematch_pyfunc --sanity_gate--> reports/gate_report.json --register--> MLflow Model Registry
```

| Stage | What it does |
|---|---|
| `export_model` | Wraps the factors in a Spark-free MLflow pyfunc (numpy only; our code ships inside the model). Refuses to run if the factor file was trained with different `als:` params |
| `sanity_gate` | Loads the model the way serving does and runs pipeline checks: no Spark needed, k valid unique movies per user, exclusions honoured, fold-in and popularity paths work, bad input rejected, fold-in reproduces trained user vectors, p95 latency, ALS beats popularity offline. Any failure stops `dvc repro` |
| `register` | Logs + registers `cinematch-recommender`; alias `challenger` = newest gated version, `champion` = served version (first version only, afterwards via canary/promotion) |

The model answers three kinds of request: a known `user_id` (ALS vector), `ratings_json` from a new user
(fold-in: one ALS user step against fixed item factors, no retraining) and anything else (popularity).

```bash
./scripts/serve_model.sh                 # mlflow models serve models:/cinematch-recommender@champion on :5001
./scripts/query_model.sh                 # example requests incl. a rejected bad request
python -m cinematch.serve.register --promote 3   # make version 3 champion (old one -> previous_champion)
mlflow run . -e sanity_gate --env-manager local  # any stage through the MLproject
```

## Application (Phase 7)

```
Streamlit frontend :8501 --REST--> FastAPI backend :8000 --REST--> MLflow model server :5001
                                          |                              |
                                          +--REST--> MLflow tracking/registry :5000 <--+
```

| Service | Image | What it does |
|---|---|---|
| `mlflow` | `docker/mlflow` | Tracking server + model registry (`mlflow_store/` holds the DB and artifacts) |
| `model-server` | same image | `mlflow models serve models:/cinematch-recommender@champion` - numpy only, no Spark |
| `backend` | `backend/` | FastAPI: movies, profiles, ratings (SQLite), recommendations, pipeline status, `/metrics` |
| `frontend` | `frontend/` | Streamlit UI: profile, rate movies, recommendations, my ratings, pipeline console, help |

```bash
dvc repro serving_store                  # catalogue + user histories the backend loads
docker compose up -d --build             # start everything (localhost only)
docker compose ps                        # all services should become "healthy"
```

- App: http://localhost:8501 · API docs: http://localhost:8000/docs · MLflow: http://localhost:5000
- The frontend only knows `BACKEND_URL`; the backend only knows `MODEL_URL` / `MLFLOW_TRACKING_URI`.
- Every API error has the same shape: `{"error": {"code", "message", "request_id"}}`; a model outage is a 503,
  never a 500, and the rest of the app keeps working.
- Training still runs on the host (`dvc repro`) and logs to the `mlflow` container on port 5000.

## Monitoring & alerting (Phase 8a)

| Service | Port | What it does |
|---|---|---|
| `prometheus` | 9090 | Scrapes backend, Pushgateway, node-exporter; evaluates `monitoring/prometheus/alert_rules.yml` |
| `alertmanager` | 9093 | Groups alerts, notifies the backend webhook (`/alerts/webhook`) |
| `pushgateway` | 9091 | Receives metrics from the weekly replay batch job |
| `node-exporter` | - | Laptop CPU / memory / disk |
| `grafana` | 3000 | "CineMatch - service & model monitoring" dashboard (anonymous view; admin / `cinematch`) |

**Weekly replay** - plays the held-back 2019 ratings back one week at a time as live traffic:

```bash
python -m cinematch.monitoring.replay --next          # one week
python -m cinematch.monitoring.replay --weeks 6       # six weeks, 20 s apart (so Prometheus sees each)
python -m cinematch.monitoring.replay --status        # progress
```

Each week: validate the batch, measure drift vs training data (PSI of rating and genre
distributions, share of new users / movies), measure **online hit-rate@10** by asking the live
backend for each active user's top-10 and checking the movies they then rated >= 4, then push
everything to Prometheus and `monitoring_state/replay_history.jsonl` (shown in the pipeline console).

**Alerts** (11 rules, unit-tested with `promtool test rules`): BackendDown, ModelServerDown,
HighErrorRate, SlowRecommendations, ModelErrors, ReplayBatchRejected, DataDriftDetected,
OnlineHitRateLow, ReplayNotRunning, HostMemoryHigh, HostDiskAlmostFull.
Alerts labelled `action=retrain` will trigger retraining in Phase 8b.

```bash
./scripts/check_monitoring.sh    # validate Prometheus/Alertmanager configs + run alert rule tests
```

## Data sources

- MovieLens 25M - F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM TiiS 5(4).
- The Movies Dataset (Kaggle, Rounak Banik) - TMDB metadata, CC BY 4.0. Covers movies up to mid-2017.
