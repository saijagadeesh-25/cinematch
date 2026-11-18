# CineMatch

Personalized movie recommendation (Spark ALS) with semantic movie search, built as an
end-to-end AIOps pipeline for DA3408. Runs fully on a laptop, no cloud services.

**Documentation:** [architecture](docs/architecture.md) · [HLD](docs/hld.md) ·
[LLD](docs/lld.md) · [test plan](docs/test_plan.md) · [test cases](docs/test_cases.md) ·
[test report](docs/test_report.md) · [user manual](docs/user_manual.md) ·
[operations guide](docs/operations_guide.md) · [data and biases](docs/data.md) ·
[exploratory data analysis](docs/eda.md)

## Setup

```bash
conda env create -f environment.yml
conda activate cinematch
pip install -e .
export SPARK_LOCAL_IP=127.0.0.1
dvc pull            # raw data from the local DVC remote
make keys           # encryption keyring (Phase 9) - needed by training and the model servers
```

## Data pipeline (Phase 1)

Sources, formats and known biases: [docs/data.md](docs/data.md). The `eda` stage
(`dvc repro eda`) analyses all 25M ratings and regenerates [docs/eda.md](docs/eda.md) with its
plots: distributions, long tail, activity over time, missing values, outliers and the
training-vs-replay shift.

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
| `train_reranker` (DVC) | Hybrid re-ranker (see below): learns on the validation weeks on top of `train_eval`'s ALS, compares ALS-only vs hybrid on held-out users, switches itself on only if it wins |
| `python -m cinematch.train.grid` | ALS rank x regParam grid on a 20% user sample, nested MLflow runs, writes `reports/grid_results.csv` |

Every MLflow run is tagged with the Git commit, a dirty-tree flag and the DVC md5 of the training data.
Top-k selection (`cinematch.train.scoring`) is plain NumPy and is reused at serving time.

### Hybrid re-ranker (improvement)

ALS only sees who rated what. A second stage re-orders ALS's top 100 candidates per user
with gradient-boosted trees (scikit-learn, exported to plain numpy arrays - serving needs no
scikit-learn and never unpickles anything) using signals ALS cannot see:

| Feature | Meaning |
|---|---|
| `als_score`, `als_rank`, `als_gap` | ALS's own opinion |
| `content_sim` | cosine between the movie's description embedding (the semantic-search vectors) and the mean embedding of the movies the user rated |
| `genre_match` | share of the user's rated movies in the movie's genres |
| `movie_bayes_rating`, `movie_log_n`, `movie_log_recent`, `movie_log_rank`, `movie_liked_share` | the Phase 2 movie features (same definitions) |
| `user_log_n` | how much history the user has |

`train_reranker` learns without seeing the future: history = ratings before `train.val_start`,
ALS = `train_eval`'s model of that period (`models/eval_factors.npz.enc`), movie features
computed as of `val_start`, labels = candidates the user rated >= 4 in the validation weeks.
Users are split in two halves: the trees learn on one, and **ALS-only vs hybrid** are compared
on the other (NDCG / recall / hit-rate @10, also for users with little history). With
`reranker.enabled: auto` the re-ranker is switched on only if it beats ALS by 2% (relative);
otherwise the model ships as plain ALS. The result goes into `models/reranker.npz.enc`
(encrypted, with the serving side data of the final model's movies) and
`reports/reranker_metrics.json`; the gate check `reranker_consistent` verifies the served model
only re-orders ALS's own candidates, and the statistical canary then decides on live users.
`src/cinematch/serve/rerank.py` is the single place the features are computed - for training
and for serving.


**Feature importance** (`explain` stage, `dvc repro explain`): shuffles each of the 11 re-ranker
features on the held-out users and measures the NDCG@10 drop (permutation importance). Logged to
MLflow (run `explain`: `importance_<feature>` metrics + bar chart) and shown in the Pipeline
console. It reads the model and never changes it, so it adds no model version.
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
| `frontend` | `frontend/` | Streamlit UI: welcome + onboarding, recommendations, Discover (semantic search), rate movies, my ratings, pipeline console (tabs: pipeline / monitoring / retraining / models), help. Theme in `frontend/.streamlit/config.toml`; cards and poster fallback tiles in `frontend/ui.py` |

```bash
dvc repro serving_store                  # catalogue + user histories the backend loads
docker compose up -d --build             # start everything (localhost only)
docker compose ps                        # all services should become "healthy"
```

- App: http://localhost:8501 · API docs: http://localhost:8000/docs · MLflow: http://localhost:5000
- The frontend only knows `BACKEND_URL`; the backend only knows `MODEL_URL` / `MLFLOW_TRACKING_URI`.
- App profiles are private: create one with a name + 4-12 digit PIN (`POST /users`), sign in with
  profile number + PIN (`POST /auth/login`) and send the returned token as `Authorization: Bearer`.
  PINs are stored as salted PBKDF2-SHA256 hashes, session tokens only as SHA-256; 5 wrong PINs lock a
  profile for 5 minutes. There is no endpoint that lists profiles. The browser remembers the session
  (30-day cookie) only if "Remember me" is ticked. MovieLens users stay public demo personas.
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

**Alerts** (16 rules, unit-tested with `promtool test rules`): BackendDown, ServiceUnreachable, ModelServerDown,
HighErrorRate, SlowRecommendations, ModelErrors, SearchUnavailable, ReplayBatchRejected, DataDriftDetected,
OnlineHitRateLow, ReplayNotRunning, BackupStale, FeatureStoreUnavailable, FeaturesBehindReplay, HostMemoryHigh, HostDiskAlmostFull.
Alerts labelled `action=retrain` trigger retraining (Phase 8b). A blackbox exporter probes the
health URLs of the services without metrics of their own (frontend, MLflow, model server);
ServiceUnreachable fires when one stops answering.

```bash
./scripts/check_monitoring.sh    # validate Prometheus/Alertmanager configs + run alert rule tests
```

## Automated retraining & canary rollout (Phase 8b)

Airflow runs on the host in its own conda env (`cinematch-airflow`) and only orchestrates:
every task runs a command of this project in the `cinematch` env.

| DAG | Schedule | What it does |
|---|---|---|
| `cinematch_weekly` | on demand (`CINEMATCH_WEEKLY_SCHEDULE`, e.g. `@hourly`) | replay the next week -> decide -> trigger `cinematch_retrain` |
| `cinematch_alert_watch` | every 5 min | a *new* Alertmanager alert labelled `action=retrain` -> trigger `cinematch_retrain` |
| `cinematch_retrain` | triggered | `prepare` -> `dvc repro` -> `finish_retrain` -> `canary_start` -> `canary_traffic` -> `canary_evaluate` -> `promote` / `rollback` (+ `cleanup` teardown) |
| `cinematch_revert_champion` | manual (params: `to_version`, `reason`) | put an older version back in production (default `previous_champion`) - same zero-downtime switch as a promotion |

**When to retrain** (`retrain:` in params.yaml, `cinematch.retrain.triggers`): rating/genre PSI > 0.2,
returning users' hit-rate@10 < 0.06, champion older than 8 replayed weeks, a firing retrain alert, or
`force_retrain`. A cooldown of 4 replayed weeks and a "retrain already running" check stop loops.

**Retraining** sets `retrain.through_week` to the last replayed week; the `training_set` stage adds
those weeks to the training ratings and `dvc repro` reruns training, the sanity gate and register
(new version = alias `challenger`). Each retrain commits `params.yaml` before training and
`dvc.lock` after, so every model version is tagged with the exact commit and data hash.

**Canary** (`canary:` in params.yaml, `cinematch.retrain.canary`): `model-canary` (:5002) serves the
challenger and the backend sends it 10% of traffic. After one replayed week the DAG checks
- live (backend `/metrics`, per variant): enough canary requests, error rate, p95 latency
- paired: champion and challenger answer for the same returning users (up to 3,000) of that unseen week.
  Only users where the two disagree carry information, so the check is a **non-inferiority
  test**: the 95% bootstrap confidence interval of (challenger - champion) hit-rate@10 must have
  its lower end at -0.02 or above, i.e. we are 95% sure the challenger is at most 2 points worse.
  The exact McNemar p-value says whether a difference is significant at all. A small or noisy
  sample gives a wide interval and keeps the champion: luck alone cannot promote a model.

All pass -> **promote**: traffic moves to the canary, `champion` alias -> challenger
(old one -> `previous_champion`), model-server restarts, traffic moves back, canary removed.
Any failure -> **rollback**: canary removed, champion untouched, version tagged `canary=rolled_back`.

**Fair latency measurement.** A freshly started canary is first sent 50 realistic requests
directly (real users and histories, bypassing the backend), so one-time start-up costs are paid
before any user reaches it and never enter the latency it is judged on. The decision then needs
at least 100 canary requests (a p95 from fewer is mostly the single slowest request); the probe
budget scales with the 10% canary weight. The model-latency histogram has fine buckets between
10 and 100 ms, so the p95 the check reads is not rounded to a bucket edge.

**Model servers run numpy on one thread** (`x-numpy-one-thread` in docker-compose.yml, guarded
by the CI configs step). The hybrid v6 was rolled back twice on latency ("98 ms vs 26 ms") even
with warm-up and 100 requests. Measuring layer by layer showed why: the pip numpy in the serving
image starts an OpenBLAS thread per CPU core (20), which is pure overhead for one request of
100 candidates x 300 trees, and the champion's and canary's thread pools fought over the cores.
v6 over HTTP next to the champion: p50 94 ms with default threads, 38 ms with one thread; the
re-ranker itself costs ~8 ms. The latency limit was not changed.
`make retry-canary TO=6` (or `cycle retry-canary --to 6`) canaries an already registered
version again - same steps as the DAG - without retraining.

**Reverting the champion** (`make revert-champion [TO=3] [REASON=...]`, or the
`cinematch_revert_champion` DAG): if a promoted model turns out bad later, an older version goes
back into production with the same zero-downtime moves - the target is started on `model-canary`
first (a version that cannot load fails here, before anything users depend on is touched), all
traffic moves to it, the `champion` alias moves (old one -> `previous_champion`), `model-server`
restarts, traffic moves back and the canary is removed. Any failure restores the old champion.
It refuses while a canary or retrain is running, and refuses a version that failed its canary
unless `--force`. Every revert is recorded in the canary history (shown in the console).
The `cleanup` teardown runs even when a step crashes, so a canary is never left running.
Results: Pipeline console, MLflow run `canary-vN`, `monitoring_state/canary_history.jsonl`.

```bash
python -m cinematch.retrain.cycle status        # retrain + canary state
python -m cinematch.retrain.cycle decide        # what would the weekly DAG decide now?
```

## Semantic movie search (Phase 5)

```
data/processed/movies.parquet --embed_movies--> data/search/movie_vectors.npz --search_index--> Qdrant (alias "movies")
```

| Stage / service | What it does |
|---|---|
| `embed_movies` (DVC) | "Title (year). Genres: ... . TMDB overview" -> 384-d vector with `BAAI/bge-small-en-v1.5` (fastembed / ONNX Runtime, no PyTorch). Fails if a movie's own overview doesn't find it first for >= 70% of a sample (`self_retrieval@1`); also reports `genre_overlap@10`. Logged to MLflow with example queries |
| `search_index` (DVC) | Loads the vectors into a new collection `movies_<md5>`, verifies count + self-hits, then switches the alias `movies` atomically (blue/green); keeps the previous collection for `python -m cinematch.search.index --rollback` |
| `qdrant` (compose, :6333) | Vector database (cosine, payload indexes on genres / year); scraped by Prometheus |
| backend | `GET /movies/semantic-search?q=...&genre=&year_from=&year_to=` and `GET /movies/{id}/similar`; the image bakes in the same embedding model. Qdrant down / no index -> 503 `search_unavailable`, everything else keeps working; `cinematch_search_up` + alert SearchUnavailable |
| frontend | **Discover** page: describe a movie in your own words, filter by genre / years, "More like this" |

```bash
docker compose up -d qdrant
dvc repro search_index          # embeds (first run downloads the model) and indexes
```

## Continuous integration (Phase 6)

Local CI - nothing runs in the cloud. `make help` lists all commands; `make dev-deps` installs
pytest, flake8 and pytest-cov into the active env.

| Command | What it checks |
|---|---|
| `make lint` | flake8 over all Python code |
| `make test` | 250 tests with line coverage (minimum 85%, `reports/ci/coverage.json`): pipeline stages, retrain triggers, the canary start / promote / rollback / crash-cleanup flows against a real MLflow registry, encryption + tamper detection + backup/restore, the feature store (exact feature values, online/offline skew, weekly pushes), search, backend API incl. privacy rules, and **UI smoke tests** that render every Streamlit page signed in and out (Streamlit AppTest + a fake backend) |
| `make configs` | params.yaml / dvc.yaml, Prometheus + Alertmanager configs and alert-rule unit tests (promtool/amtool in Docker), docker-compose.yml, Grafana JSON |
| `make dags` | the Airflow DAG file imports cleanly in the `cinematch-airflow` env |
| `make pipeline-check` | **every DVC stage end to end** on a tiny synthetic dataset in a throwaway folder (MLflow -> SQLite, Qdrant in memory, test embedder), then a second `dvc repro` that must do nothing |
| `make ci` | all of the above -> `reports/ci/ci_report.json` |

`make hooks` installs a **pre-push hook**: every `git push` first runs lint, configs, DAG import
and tests (stopping at the first failure); if the pushed commits touch `dvc.yaml`, `params.yaml`,
`src/`, `scripts/ci/` or `pyproject.toml` it also runs the full pipeline check. A failing check
blocks the push (`git push --no-verify` skips it in an emergency).

Known limits: the hook is local (nothing enforces it on GitHub - that would need cloud CI such as
GitHub Actions); Docker images are not rebuilt by CI; the pipeline check uses stand-ins (test
embedder, in-memory Qdrant, SQLite MLflow) instead of the real services.

## Security: encrypted models & backups (Phase 9)

**What is protected and how**

| Asset | Protection |
|---|---|
| Trained model factors (`models/als_factors.npz.enc`, the copy inside every registered MLflow model, the DVC cache) | AES-256-GCM, written encrypted by `train_final` - there is never a plaintext copy on disk |
| Backups of MLflow (runs, registry, models), the app database, monitoring state, `params.yaml`, `dvc.lock` | AES-256-GCM in authenticated 1 MiB chunks, streamed - no plaintext archive on disk |
| User PINs (Phase 7b) | PBKDF2-SHA256 hashes, session tokens stored as SHA-256 |
| The key itself | `secrets/keyring.json`, mode 600, in `.gitignore`; Docker gets it as a compose **secret** (`/run/secrets/cinematch_keyring`) and only the two model servers receive it - it is never in an image, in git, in a backup or in a log |

GCM also authenticates: a factor file that was modified (or swapped for another file) is
refused at load time instead of serving wrong recommendations. Every encrypted file records
the id of its key, and the purpose ("model-factors" / "backup") is authenticated too, so a
backup can't be passed off as a model. Models trained after Phase 9 refuse a plaintext
factor file (no downgrade); models v1/v2 from before Phase 9 are plaintext and still load.

```bash
make keys            # once: create secrets/keyring.json  -> copy it somewhere safe (USB / password manager)
make keys-check      # loads, permissions 600, encrypt/decrypt + tamper test
make keys-rotate     # new key for new files; old keys stay so older models/backups still open
make backup          # encrypted backup -> backups/, verified, old ones pruned (keep 7)
make backup-verify   # decrypt the newest backup end to end, compare with its manifest
make restore         # newest backup -> restore/<name>/ (live data untouched)
python -m cinematch.security.backup restore latest --in-place   # replace live state
```

After `make keys-rotate`, running containers still see the old keyring file until they are
recreated (the canary is always started fresh and the champion is recreated on promote, so
the retrain flow handles this; otherwise `docker compose up -d --force-recreate model-server`).

The sanity gate has an extra check, `artifacts_encrypted`: the packaged factors must be
ciphertext and a tampered copy must be rejected. Airflow DAG `cinematch_backup` runs nightly
(keyring check -> backup + verify -> prune) and pushes
`cinematch_backup_last_success_timestamp_seconds`; alert **BackupStale** fires when no verified
backup succeeded for 36 h. Live SQLite databases are copied with SQLite's online-backup API, so
backups are consistent while the services run. An in-place restore refuses to run while MLflow
or the backend are up, decrypts everything to a staging folder first, and keeps the replaced
state as `<path>.pre-restore-<time>`.

Limits (honest): the key sits on the same laptop as the data, so encryption protects copies
(backups, a pushed DVC remote, a stolen artifact folder) rather than a fully compromised
machine; keep the keyring copy off the laptop and point `security.backup_dir` at an external
disk. Training data (MovieLens, public) is versioned by DVC and not encrypted; the Qdrant index
is rebuilt from data rather than backed up. Models v1/v2 were trained before Phase 9, so
their factors stay plaintext in the MLflow store and the DVC cache (kept for rollback and
reproducibility). Losing the keyring means encrypted models and
backups can't be opened - retrain and take a new backup.

## Feature store (Phase 2)

User and movie features are defined **once** (`cinematch.features.compute`) and served by
[Feast](https://feast.dev) 0.67, all local: Parquet files are the offline store (training),
SQLite is the online store (serving), and the registry is a file.

```
training_ratings + movies --features--> data/features/*.parquet --feature_store--> Feast online store
        weekly replay (each accepted week) --push-week--> online store          (data/feature_store/)
```

| Feature view | Entity | Features |
|---|---|---|
| `user_stats` | `userId` | ratings, mean, spread, share liked (>= 4), days active, ratings in the last 4 weeks, top 3 genres |
| `movie_stats` | `movieId` | ratings, mean, Bayesian mean (shrunk to the global mean, prior 50), share liked, ratings in the last 4 weeks, popularity rank |

Feature services: `user_profile`, `movie_card` (what the app reads) and `recommender_v1`
(both views, for a future re-ranker). Definitions: `feature_repo/definitions.py`.

- **`features` stage** computes the snapshot "as of" the end of the training data (the end of
  `retrain.through_week`, else `data.cutoff_date`) with numpy (no Spark; for 25M ratings
  about 10 s and a 1.6 GB peak); `event_timestamp` = that moment, so historical lookups are point-in-time correct.
- **`feature_store` stage** runs `feast apply`, materializes the snapshot into the online store
  and immediately runs a **skew check**: for 500 sampled users and 500 movies the online values
  must equal the offline values exactly, otherwise the stage (and the pipeline) fails. Only then
  are weeks replayed after the snapshot re-applied (about a minute in total at full size).
- **Freshness:** every accepted replay week recomputes the features as of that week and writes
  the changed users and all movies to the online store, then reads a sample back and compares
  it with what it computed, so the app sees new, verified activity without a retrain. The push is idempotent and never fails the replay; `cinematch_features_lag_weeks`
  and the **FeaturesBehindReplay** alert show when the online store falls behind.
- **Serving:** the backend reads through the Feast SDK in-process (about +90 MB, a few ms per
  lookup; a separate `feast serve` container would use ~400 MB on this laptop). Movie
  responses get `bayes_rating`, `ratings_recent` and `popularity_rank`; `GET
  /users/{id}/features` returns a profile's stats (app profiles: computed from their app
  ratings with the same definitions, via an identical copy kept in sync by a test). If Feast is
  unavailable, these fields are simply empty, `cinematch_feature_store_up` drops to 0 and
  **FeatureStoreUnavailable** fires; recommendations are unaffected.

```bash
make features                       # dvc repro feature_store (features + online store + skew check)
make features-status                # snapshot date, last weekly push, lag, last skew check
make features-push WEEK=2019-03-18  # re-push one replayed week by hand
make features-rebuild               # reload the online store after deleting data/feature_store/
```

## Data sources

- MovieLens 25M - F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM TiiS 5(4).
- The Movies Dataset (Kaggle, Rounak Banik) - TMDB metadata, CC BY 4.0. Covers movies up to mid-2017.


## Video Link

[Project Video](https://drive.google.com/drive/folders/1qEpJtRfQW4Rdr1iuxbxEcMXPV2oBUXMr?usp=sharing)

