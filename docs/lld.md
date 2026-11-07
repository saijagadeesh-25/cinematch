# CineMatch - Low-Level Design (LLD)

This document goes one level below the [HLD](hld.md): modules, data formats, interfaces,
algorithms and configuration. All tunable values live in `params.yaml`; the values quoted
here are the current ones.

## 1. Code layout

| Path | Contents |
|---|---|
| `src/cinematch/ingest` | CSV -> Parquet with explicit Spark schemas |
| `src/cinematch/validate` | Great Expectations suites (`expectations.py`) + referential check |
| `src/cinematch/transform` | cleaning, TMDB join, time split, weekly replay batches |
| `src/cinematch/retrain` | `training_set.py`, `triggers.py`, `canary.py`, `cycle.py` (all retrain/canary CLI commands) |
| `src/cinematch/train` | ALS (`als_model.py`), popularity, evaluation + metrics, grid search, `train_eval`, `train_final`, `train_reranker`, numpy top-k (`scoring.py`) |
| `src/cinematch/features` | `compute.py` (the only feature definitions), `build.py` (snapshot), `store.py` (Feast apply / push / skew check) |
| `src/cinematch/serve` | `recommender.py` (numpy serving), `rerank.py`, `pyfunc_model.py`, `packaging.py`, `export.py`, `gate.py`, `register.py` |
| `src/cinematch/serving_store` | catalogue + user histories for the backend |
| `src/cinematch/search` | embedding (`embedder.py`, `embed.py`) and Qdrant indexing (`index.py`) |
| `src/cinematch/monitoring` | `replay.py` (weekly replay job), `drift.py` (PSI) |
| `src/cinematch/security` | `crypto.py` (AES-GCM, keyring), `keys.py` (CLI), `backup.py` |
| `src/cinematch/utils` | params loading, paths, logging, MLflow setup and run tags |
| `backend/app` | FastAPI app: `main.py` (routes), `service.py`, `model_client.py`, `store.py` (SQLite), `catalog.py`, `search.py`, `features.py`, `pipeline.py`, `metrics.py`, `errors.py`, `schemas.py` |
| `frontend` | Streamlit `app.py` (pages), `ui.py` (cards), `api_client.py` |
| `feature_repo` | Feast definitions and `feature_store.yaml` |
| `airflow/dags/cinematch_dags.py` | the 5 DAGs |
| `monitoring/` | Prometheus config + 15 alert rules + rule tests, Alertmanager, Grafana dashboard |
| `scripts/ci` | `ci.py` (all CI steps), `pipeline_check.py` |
| `tests`, `backend/tests`, `frontend/tests` | 242 tests |

## 2. Pipeline stages: inputs and outputs

| Stage | Command (module) | Main inputs | Outputs | Metrics file |
|---|---|---|---|---|
| ingest | `ingest.ingest` | `data/raw/ml-25m`, `data/raw/tmdb` | `data/interim/*.parquet` | `ingest_metrics.json` |
| validate | `validate.validate` | `data/interim` | `reports/validation/raw_validation.json` | `validation_metrics.json` |
| transform | `transform.transform` | interim + validation result | `movies.parquet`, `train_ratings.parquet`, `data/replay/week_start=*/` | `transform_metrics.json` |
| training_set | `retrain.training_set` | train ratings + replay weeks up to `retrain.through_week` | `training_ratings.parquet` | `training_set_metrics.json` |
| train_eval | `train.train_eval` | training ratings, movies | `models/eval_factors.npz.enc` | `train_eval_metrics.json` |
| train_final | `train.train_final` | training ratings, eval metrics | `models/als_factors.npz.enc` | `train_final_metrics.json` |
| features | `features.build` | training ratings, movies | `data/features/*.parquet` | `features_metrics.json` |
| feature_store | `features.store apply` | features, `feature_repo` | Feast registry + online SQLite | `feature_store.json` |
| train_reranker | `train.train_reranker` | eval + final factors, features, movies | `models/reranker.npz.enc` | `reranker_metrics.json` |
| export_model | `serve.export` | final factors, re-ranker | `models/cinematch_pyfunc/` | `export_metrics.json` |
| sanity_gate | `serve.gate` | packaged model, training ratings | `reports/gate_report.json` | `gate_metrics.json` |
| register | `serve.register` | packaged model, gate report | new registry version | `register.json` |
| serving_store | `serving_store.build` | training ratings, movies | `data/serving/movies.parquet`, `user_history.npz` | `serving_store_metrics.json` |
| embed_movies | `search.embed` | movies | `data/search/movie_vectors.npz` | `embed_metrics.json` |
| search_index | `search.index` | vectors, movies | Qdrant collection `movies_<md5>` + alias `movies` | `search_index.json` |

A failing check inside validate, sanity_gate, feature_store (skew) or embed_movies
(self-retrieval) raises an error, so `dvc repro` stops and nothing after it runs.

## 3. Data formats

**Ratings** (`train_ratings.parquet`, `training_ratings.parquet`, replay weeks):
`userId int, movieId int, rating double (0.5-5.0 in steps of 0.5), timestamp long, event_ts timestamp (UTC)`.
Replay weeks are partitioned as `week_start=YYYY-MM-DD` (Monday, UTC).

**Movies** (`movies.parquet`): `movieId, title, year, genres array<string>, tmdbId, overview,
release_date, original_language, popularity, vote_average, vote_count, runtime, poster_path, has_overview`.

**Model factors** (`als_factors.npz.enc`, encrypted npz): `user_ids, user_factors (n_users x 64),
item_ids, item_factors (n_items x 64), pop_item_ids, pop_scores, pop_counts, global_mean` plus the
ALS parameters they were trained with (export refuses factors trained with other `als:` params).

**Serving store** (`user_history.npz`): CSR layout `user_ids, indptr, movie_ids, ratings`.

**App database** (`data/app/app.db`, SQLite; `/appdata/app.db` inside the backend container):

| Table | Columns |
|---|---|
| users | `user_id` (starts at 10,000,000 so it never clashes with MovieLens ids), `name`, `created_at`, `pin_hash`, `failed_logins`, `locked_until` |
| sessions | `token_hash` (SHA-256 of the token), `user_id`, `created_at`, `expires_at` |
| ratings | `user_id`, `movie_id`, `rating` (CHECK 0.5-5.0), `rated_at`; primary key (user_id, movie_id) |

**Feast** (`feature_repo/definitions.py`): entities `user` (`userId`) and `movie` (`movieId`);
feature views `user_stats`, `movie_stats`; feature services `user_profile`, `movie_card`,
`recommender_v1`. Offline = Parquet in `data/features/`, online = SQLite in `data/feature_store/`.

## 4. Model

### 4.1 ALS (training, Spark)

Implicit-feedback ALS, rank 64, regParam 0.1, 15 iterations, seed 42. A rating `r` becomes a
preference and a confidence around the centre 3.0:

```
p = 1 if r > 3.0 else 0
c = 1 + alpha * |r - 3.0|        alpha = 10
```

So a 1-star rating is a confident "no" and a 5-star rating a confident "yes". Only movies with
at least 20 training ratings are candidates (`min_item_ratings`).

### 4.2 Serving (numpy, `recommender.py`)

`recommend(user_id, ratings, k, exclude)` picks one of three strategies:

1. **fold_in** if the request carries ratings of known movies: solve one ALS user step with the
   item factors Y fixed (Spark scales the regularisation by the number of ratings n, so this does too):
   `(Y'Y + Y_u'(C_u - I)Y_u + reg*n*I) x = Y_u' C_u p_u`. `Y'Y` is precomputed once at load.
   Returns nothing if all ratings are dislikes, and then falls through.
2. **als** if the `user_id` is known: use the trained user vector.
3. **popularity** otherwise: Bayesian average `v/(v+m)*R + m/(v+m)*C` with `m = 50`.

Scores are `item_factors @ x`; already rated / excluded movies are masked; `scoring.topk_excluding_seen`
returns the top `max(k, 100)` when the re-ranker is on.

### 4.3 Hybrid re-ranker (`rerank.py`, `train_reranker.py`)

ALS proposes 100 candidates; gradient-boosted trees re-order them using 11 features:

| Feature | Definition |
|---|---|
| als_score, als_rank, als_gap | ALS score, position 0..99, score minus the top score |
| content_sim | cosine(movie description vector, mean vector of the user's rated movies) |
| genre_match | candidate genres (one-hot) dot share of the user's rated movies in each genre |
| movie_bayes_rating, movie_log_n, movie_log_recent, movie_log_rank, movie_liked_share | Phase 2 movie features (log1p / log transformed) |
| user_log_n | log1p(number of ratings of the user) |

Training (no future leakage): history = ratings before `train.val_start` (2018-07-01), ALS =
`train_eval`'s model of that period, features as of `val_start`, label = candidate rated >= 4 in
the validation weeks. 30,000 validation users are split in half: trees learn on one half
(scikit-learn `HistGradientBoostingClassifier`, 300 iterations, 31 leaves, learning rate 0.05),
and ALS-only vs hybrid are compared on the other half. With `enabled: auto` the re-ranker is
switched on only if hybrid NDCG@10 beats ALS by at least 2 % (relative).

The trees are exported to flat numpy arrays (`TreeEnsemble`: feature, threshold,
missing-goes-left, left, right, is_leaf, value, roots) and checked against scikit-learn's own
predictions. Prediction walks all trees for all rows at once, in chunks of 2,048 rows so memory
stays bounded. Everything is stored in one encrypted file (purpose `model-reranker`).

### 4.4 Packaging

`CineMatchModel(mlflow.pyfunc.PythonModel)` with artifacts `factors`, `config` and (if present)
`reranker`, and the project code shipped inside the model. Input signature:
`user_id long?, ratings_json string?, exclude_json string?, k long?`. Output columns:
`strategy, movie_ids, scores, ratings_used`.

### 4.5 Sanity gate (11 checks, `gate.py`)

| Check | Passes when |
|---|---|
| loads_without_spark | the model loads in a process where `pyspark` cannot be imported |
| artifacts_encrypted | packaged factors are ciphertext and a tampered copy is rejected |
| reranker_consistent | the re-ranker only re-orders ALS's own candidates and matches its training report |
| known_user_recs | 50 sampled users get k valid, unique, known movies |
| excludes_seen | no movie the user already rated is returned |
| fold_in_recs | ratings-only requests get personalised (`fold_in`) answers |
| popularity_fallback | an empty request gets popularity |
| rejects_bad_input | bad k, bad ratings and bad JSON raise errors |
| fold_in_matches_training | fold-in of 20 users' histories has cosine >= 0.8 with their trained vectors |
| latency | p95 of 200 requests < 200 ms |
| beats_popularity | ALS NDCG@10 > popularity NDCG@10 on returning users (from train_eval) |

## 5. Backend API

All errors have the shape `{"error": {"code", "message", "request_id"}}`.

| Method + path | Purpose | Auth |
|---|---|---|
| GET /health | status of model server, canary, MLflow, search, feature store | - |
| GET /metrics | Prometheus metrics | - |
| POST /alerts/webhook | Alertmanager notifications | - |
| GET /movies/search?q= | title search | - |
| GET /movies/semantic-search?q=&genre=&year_from=&year_to= | search by meaning | - |
| GET /movies/popular, /movies/genres, /movies/{id}, /movies/{id}/similar | catalogue | - |
| POST /users | create a profile (name + 4-12 digit PIN), returns a session | - |
| POST /auth/login, /auth/logout, GET /auth/me | sessions | token for logout / me |
| GET /users/examples | MovieLens demo personas | - |
| GET /users/{id}, /users/{id}/features | profile and its stats | own profile only for app profiles |
| GET, PUT /users/{id}/ratings; DELETE /users/{id}/ratings/{movie} | ratings | own profile only for app profiles |
| GET /users/{id}/recommendations?k= | recommendations | own profile only for app profiles |
| POST /recommendations | stateless recommendations from given ratings | - |
| GET /pipeline/stages, runs, models, monitoring, alerts, features, retraining | pipeline console data | - |

| Error code | HTTP | When |
|---|---|---|
| bad_request | 400 | invalid input |
| auth_required | 401 | no / expired token for a private profile |
| forbidden | 403 | someone else's profile |
| not_found | 404 | unknown user or movie |
| too_many_attempts | 429 | 5 wrong PINs -> locked for 5 minutes |
| model_unavailable | 503 | model server down or bad answer |
| search_unavailable | 503 | Qdrant down or no index |
| store_unavailable | 503 | app database problem |

**Security details.** PIN hashes: PBKDF2-SHA256 with a random salt. Session tokens are random,
only their SHA-256 is stored, 30-day expiry. There is no endpoint that lists profiles.

**Canary routing** (`model_client.py`): per request, with probability `CANARY_WEIGHT` (0.1) the
call goes to `CANARY_MODEL_URL`, otherwise to `MODEL_URL`. Every call is measured with the
label `variant=stable|canary`.

## 6. Monitoring

**Backend metrics** (prefix `cinematch_`): `http_requests_total`, `http_request_seconds`,
`model_request_seconds{variant}` (buckets 2 ms ... 3 s, fine between 10 and 100 ms),
`model_errors_total{variant,kind}`, `recommendations_total{strategy,variant}`,
`model_server_up{variant}`, `search_up`, `feature_store_up`, `feature_lookups_total`,
`feature_lookup_seconds`, `logins_total`, `ratings_submitted_total`, `search_queries_total`,
`alerts_received_total`, `app_users`, `catalogue_movies`.

**Replay metrics** (Pushgateway): `drift_psi{feature}`, `online_hit_rate_at_10{segment,variant}`,
`replay_validation_failed_checks{severity}`, `replay_last_success_timestamp_seconds`,
`features_lag_weeks`, `drift_share` (new users / movies), `drift_mean_rating_shift`, batch size,
duration and throughput. Backup job: `backup_last_success_timestamp_seconds`.

**PSI** over fixed bins (10 rating bins 0.5-5.0, one bin per genre), probabilities clipped at 1e-4:
`PSI = sum (a_i - e_i) * ln(a_i / e_i)`. Above 0.2 = significant drift.

**Online hit-rate@10.** For each sampled active user of the week (200 returning, 100 new): ask
the live backend for 10 movies; a hit if the user then rated one of them >= 4 that week.

**Alert rules** (`monitoring/prometheus/alert_rules.yml`):

| Alert | Condition | Severity |
|---|---|---|
| BackendDown | `up{job="backend"} == 0` for 1 m | critical |
| ModelServerDown | stable model server not up for 1 m | critical |
| HighErrorRate | share of 5xx responses too high for 2 m | critical |
| SlowRecommendations | p95 recommendation latency too high for 5 m | warning |
| ModelErrors | more than 5 model errors in 5 m | warning |
| SearchUnavailable | `search_up == 0` for 5 m | warning |
| FeatureStoreUnavailable | `feature_store_up == 0` for 10 m | warning |
| FeaturesBehindReplay | `features_lag_weeks > 0` for 10 m | warning |
| ReplayBatchRejected | a critical batch check failed | critical |
| DataDriftDetected | `drift_psi > 0.2` | warning, `action=retrain` |
| OnlineHitRateLow | warm hit-rate@10 < 0.06 | warning, `action=retrain` |
| ReplayNotRunning | no successful replay for 3 days | warning |
| BackupStale | no verified backup for 36 h | warning |
| HostMemoryHigh | memory in use > 92 % for 5 m | warning |
| HostDiskAlmostFull | root disk almost full for 10 m | warning |

Every rule has a unit test in `alert_rules_test.yml` (run with `promtool test rules`).

## 7. Retraining and canary (`cinematch.retrain`)

**State files** (`monitoring_state/`): `replay_state.json`, `replay_history.jsonl`,
`retrain_state.json` (champion's last week, running flag), `canary_state.json`,
`canary_history.jsonl` (one line per canary / revert outcome).

**`cycle` commands:** `decide`, `watch-alerts`, `prepare`, `finish-retrain`, `canary-start`,
`canary-evaluate`, `promote`, `rollback`, `cleanup`, `revert-champion`, `retry-canary`, `status`.

**Decision** (`triggers.py`): retrain if any of: rating or genre PSI > 0.2; warm hit-rate@10 < 0.06;
champion has not seen 8 replayed weeks; a firing `action=retrain` alert; `force`. Blocked if a
retrain is running or the last one was fewer than 4 replayed weeks ago (unless forced).

**Retrain DAG**: `prepare` (set `retrain.through_week`, commit `params.yaml`) -> `dvc repro` ->
`finish_retrain` (commit `dvc.lock`, `dvc push`) -> `canary_start` -> `canary_traffic` (replay the
next week) -> `canary_evaluate` -> `promote` or `rollback` -> `cleanup` (Airflow teardown, runs
even after a crash).

**canary_start**: set alias `challenger`, start `model-canary`, wait for health, send 50 warm-up
requests directly to it (they never reach the backend's metrics), then restart the backend with
`CANARY_WEIGHT=0.1`.

**canary_evaluate** - all four must pass:

| Check | Rule |
|---|---|
| canary_traffic | canary served >= 100 requests (the backend is probed with up to max(500, 3 x 100 / 0.1) extra requests if needed) |
| error_rate | canary error rate <= champion error rate + 0.02 |
| latency_p95 | canary p95 <= max(1.5 x champion p95, champion p95 + 50 ms), p95 from the histogram |
| hit_rate | paired non-inferiority, below |

**Paired hit-rate test.** Up to 3,000 returning users of the canary week; both models answer
for the same users; each user is a hit / miss for each model. Only discordant users carry
information: `b` = only the challenger hit, `c` = only the champion hit, `n` = users.
Difference `d = (b - c) / n`. A 95 % confidence interval for `d` is found by bootstrap over users
(5,000 resamples). The challenger passes if the CI's lower end >= -0.02 (it is at most 2 points
worse with 95 % confidence). An exact McNemar test (binomial on b vs c) gives the p-value that
is reported. A small sample gives a wide CI and keeps the champion.

**promote**: backend weight 1.0 to the canary -> alias `champion` = challenger (old one ->
`previous_champion`) -> restart `model-server` -> backend back to `model-server` -> remove canary.
Users are always served by a healthy container.

## 8. Security

**Keyring** `secrets/keyring.json` (mode 600, git-ignored): `{"format": 1, "current": kid,
"keys": {kid: {"key": base64, "created": ...}}}`. Rotation adds a key; old keys stay so old files open.

**Blob format** (model files): `"CMENC1" | key id (12 B) | nonce (12 B) | ciphertext + GCM tag`;
associated data = header + purpose (`model-factors`, `model-reranker`, ...).

**Stream format** (backups): `"CMSTR1" | key id | nonce prefix (7 B) | records`, each record =
final flag (1) | length (4) | ciphertext + tag of a chunk up to 1 MiB; nonce = prefix | counter (4) |
final flag (1). Reordering, dropping, truncating or appending chunks fails authentication.

**Backups** (`backup.py`): tar stream of `mlflow_store`, `data/app`, `monitoring_state`,
`params.yaml`, `dvc.lock` -> encrypted stream -> `backups/`, with a manifest listing every file,
its size, the sources and the key id.
SQLite databases are copied with SQLite's online-backup API. `verify` decrypts end to end and
compares with the manifest; `restore` decrypts to a staging folder first; `prune` keeps 7.

## 9. Configuration and environment

| Variable / file | Used by | Meaning |
|---|---|---|
| `params.yaml` | everything on the host | all pipeline, model, monitoring, retrain, canary and security settings |
| `MODEL_URL`, `CANARY_MODEL_URL`, `CANARY_WEIGHT` | backend | where the models are and the canary share |
| `MLFLOW_TRACKING_URI` | backend, model servers | MLflow server |
| `FEATURE_REPO` | backend | Feast repo path inside the container |
| `BACKEND_URL` | frontend | backend address |
| `CINEMATCH_KEYRING` | model servers, host | keyring path (`/run/secrets/cinematch_keyring` in Docker) |
| `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS` = 1 | model servers | numpy on one thread (checked by CI) |
| `CINEMATCH_REPO`, `CINEMATCH_PYTHON` | Airflow | where the project and its Python are |
