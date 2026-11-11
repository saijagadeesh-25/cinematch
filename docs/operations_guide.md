# CineMatch - Operations Guide

For the person who installs and runs CineMatch on the laptop. People who only use the app
need the [user manual](user_manual.md) instead.

## 1. Requirements

- Linux laptop with 14 GB RAM or more, and enough free disk for MovieLens 25M, the DVC cache
  and the MLflow store
- Docker with Docker Compose v2
- Miniconda
- Close Chrome (or other heavy programs) while **training** runs; Spark uses up to 5 GB.

## 2. First-time setup

```bash
git clone https://github.com/saijagadeesh-25/cinematch.git && cd cinematch
conda env create -f environment.yml        # env "cinematch", Python 3.11
conda activate cinematch
pip install -e .
export SPARK_LOCAL_IP=127.0.0.1
dvc pull                                    # raw data from the local DVC remote
make keys                                   # creates secrets/keyring.json
```

**Copy `secrets/keyring.json` somewhere off the laptop** (USB stick or password manager).
Without it, encrypted models and backups cannot be opened. Never commit it; it is in
`.gitignore`.

Airflow lives in its own env (`cinematch-airflow`, Airflow 3.3) so its packages never clash
with the project.

## 3. Build everything and start the services

```bash
docker compose up -d mlflow qdrant          # training logs to MLflow; indexing needs Qdrant
make repro                                  # all 17 DVC stages (first run takes a while)
make up                                     # docker compose up -d (checks the keyring first)
make status                                 # all services should be "healthy"
```

| Address | Service |
|---|---|
| http://localhost:8501 | the app |
| http://localhost:8000/docs | API documentation |
| http://localhost:5000 | MLflow (runs and model registry) |
| http://localhost:3000 | Grafana dashboard (view without login; admin / `cinematch`) |
| http://localhost:9090 | Prometheus |
| http://localhost:9093 | Alertmanager |

The blackbox exporter has no page of its own: its health probes of the frontend, MLflow and
the model server show in Grafana ("Service probes" row) and raise `ServiceUnreachable`.
| http://localhost:8080 | Airflow (when started) |

All of them listen on 127.0.0.1 only.

## 4. Start Airflow

```bash
conda activate cinematch-airflow
export AIRFLOW_HOME=~/airflow-cinematch
export AIRFLOW__CORE__DAGS_FOLDER=~/cinematch/airflow/dags
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__API__HOST=127.0.0.1 AIRFLOW__API__PORT=8080
export CINEMATCH_REPO=~/cinematch
export CINEMATCH_PYTHON=~/miniconda3/envs/cinematch/bin/python
airflow standalone
```

| DAG | What it does |
|---|---|
| `cinematch_weekly` | replay the next week -> decide -> start a retrain if needed |
| `cinematch_alert_watch` | every 5 minutes: a new `action=retrain` alert starts a retrain |
| `cinematch_retrain` | train -> gate -> register -> canary -> promote or roll back |
| `cinematch_revert_champion` | put an older model back (parameters `to_version`, `reason`) |
| `cinematch_backup` | nightly at 02:17: key check -> encrypted backup + verify -> prune |

A DAG run stays "queued" if Airflow itself is not running.

## 5. Everyday commands

| Task | Command |
|---|---|
| Replay the next week of traffic | `make replay` |
| Replay status | `python -m cinematch.monitoring.replay --status` |
| Retrain / canary state | `python -m cinematch.retrain.cycle status` |
| Would a retrain be triggered now? | `python -m cinematch.retrain.cycle decide` |
| Canary an existing model again (no training) | `make retry-canary TO=6 REASON="..."` |
| Put an older model back | `make revert-champion TO=4 REASON="..."` (default: `previous_champion`) |
| Which version is serving? | MLflow -> Models -> `cinematch-recommender`, alias `champion` |
| Refresh the data analysis (`docs/eda.md`) | `dvc repro eda` |
| Refresh the feature importance | `dvc repro explain` (needs MLflow running) |
| See the pipeline in MLflow | `mlflow run . -e <stage> --env-manager local` runs one stage through the MLproject |
| Feature store state | `make features-status` |
| Re-push one week of features | `make features-push WEEK=2019-03-18` |
| Backup / verify / list / restore | `make backup`, `make backup-verify`, `make backup-list`, `make restore` |
| Check the keyring | `make keys-check` |
| Rotate the key | `make keys-rotate`, then `docker compose up -d --force-recreate model-server` |
| Stop everything (data kept) | `make down` |

## 6. Reading a canary result

The retrain DAG and `retry-canary` print four checks. All must pass:

```
canary_traffic PASS  101 canary requests (need 100)
error_rate     PASS  canary 0.0% vs stable 0.0% (max 2.0%)
latency_p95    PASS  canary 32 ms vs stable 10 ms (max 60 ms)
hit_rate       PASS  challenger 0.159 vs champion 0.139 on 567 users ...
                     difference +0.019, 95% CI -0.004..+0.042, McNemar p=0.126 (needs CI low >= -0.020)
```

- `hit_rate` passes when the lower end of the confidence interval is -0.02 or higher: the new
  model is at most 2 points worse, with 95 % confidence. The p-value says whether the
  difference is significant; it does not decide.
- On a rollback the old champion keeps serving and nothing else changes. The history is in the
  Pipeline console and in `monitoring_state/canary_history.jsonl`.

## 7. Development

```bash
make dev-deps      # pytest, flake8, pytest-cov
make hooks         # pre-push hook: CI runs before every git push
make ci            # lint, tests + coverage, configs, DAGs, full pipeline check
```

A failing check blocks the push. `git push --no-verify` skips it, for emergencies only.


## 8. Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| Laptop freezes during training | out of memory (Spark + browser) | close Chrome; `spark.driver_memory` is 5g in params.yaml |
| DAG run stays "queued" | Airflow not running | start `airflow standalone` (section 4) |
| Red "model not reachable" in the app | model-server down or starting | `docker compose ps`; `docker compose up -d model-server` |
| Model server fails to start: keyring error | `secrets/keyring.json` missing or wrong | restore it from your safe copy; `make keys-check` |
| Search shows "unavailable" | Qdrant down or index missing | `docker compose up -d qdrant`; `dvc repro search_index` |
| Taste summary / recent activity missing | feature store unavailable or behind | `make features-status`; `make features-rebuild` |
| Canary rolled back on latency | new model slower under load | check the 4 lines (section 6); measure the model servers directly before changing any limit (see the test report, section 4.3) |
| `git push` fails with 403 | expired GitHub token | create a new token, `git credential reject` the old one, push and type the token at the prompt |
| `git push` cannot connect | no network | the commit is safe locally; push later |
| `dvc repro` reruns stages for no reason | Python cache files | `.dvcignore` must have `__pycache__/` and `*.pyc` (CI checks this) |
| Alert BackupStale | nightly backup did not run | `make backup`; check the `cinematch_backup` DAG |
