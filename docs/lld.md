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
| `src/cinematch/analysis` | `eda.py` (exploratory data analysis -> `docs/eda.md`), `explain.py` (re-ranker feature importance) |
| `src/cinematch/utils` | params loading, paths, logging, MLflow setup and run tags |
| `backend/app` | FastAPI app: `main.py` (routes), `service.py`, `model_client.py`, `store.py` (SQLite), `catalog.py`, `search.py`, `features.py`, `pipeline.py`, `metrics.py`, `errors.py`, `schemas.py` |
| `frontend` | Streamlit `app.py` (pages), `ui.py` (cards), `api_client.py` |
| `feature_repo` | Feast definitions and `feature_store.yaml` |
| `airflow/dags/cinematch_dags.py` | the 5 DAGs |
| `monitoring/` | Prometheus config + 16 alert rules + rule tests, Alertmanager, blackbox exporter config, Grafana dashboard |
| `scripts/ci` | `ci.py` (all CI steps), `pipeline_check.py` |
| `MLproject`, `conda.yaml` | one MLflow entry point per stage, in the same pinned environment |
| `tests`, `backend/tests`, `frontend/tests` | 250 tests |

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
| explain | `analysis.explain` | re-ranker, eval factors, training ratings, movies, vectors | MLflow run `explain`, `reports/feature_importance.png` | `feature_importance.json` |
| eda | `analysis.eda` | train ratings, replay weeks, movies, interim TMDB | `docs/eda.md`, `docs/images/eda/*.png` | `eda_metrics.json` |

A failing check inside validate, sanity_gate, feature_store (skew) or embed_movies
(self-retrieval) raises an error, so `dvc repro` stops and nothing after it runs. `explain` and
`eda` only read outputs: no other stage depends on them, and they never change the model.

### 2.1 Feature importance (`explain`)

Rebuilds the held-out half of validation users that `train_reranker` compared ALS and hybrid on
(same sample, same seed, same split rule), takes up to 5,000 of them, and for each of the 11
features shuffles that column across all rows and re-ranks:

```
importance(f) = NDCG@10(hybrid) - mean over 2 shuffles of NDCG@10(hybrid with f shuffled)
```

A large value means the ranking relies on the feature; about 0 means it is unused; negative
means the feature hurt on these users. Split counts (how many tree splits use each feature) are
reported too. Logged to MLflow as `importance_<feature>` metrics plus a bar chart, written to
`reports/feature_importance.json`, and drawn in the Pipeline console.

### 2.2 Exploratory data analysis (`eda`)

Reads all 25M ratings (training + replay) with compact types and reports: size and density,
the rating distribution, ratings per user and per movie (quantiles), long-tail concentration
(top-1 % / top-10 % share, Gini), ratings per year, power users (top 0.1 %), genre shares in
training vs replay, new users and movies in the replay period, missing values and duplicates.
Writes `reports/eda_metrics.json`, five plots and `docs/eda.md`.

### 2.3 Programming paradigm

Object-oriented where state lives across calls, functional where it doesn't:

| Style | Where | Why |
|---|---|---|
| Classes | `Recommender`, `Reranker`, `TreeEnsemble`, `SideData` (model in memory); `RecommenderService`, `ModelClient`, `AppStore`, `Catalog`, `FeatureClient` (backend); `Keyring`; the pyfunc `CineMatchModel` | they hold loaded models, connections and caches for the life of a process |
| Functions | every pipeline stage is `run(params) -> report` plus a `main()` CLI; metrics, PSI, feature computation and canary statistics are pure functions | easy to test with plain inputs, and the same function is called by DVC, MLproject, Airflow and the tests |
| Typed data | `dataclass`es and Pydantic models (`schemas.py`) for every object crossing a boundary | the API contract of section 5 is enforced by the types |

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

## 5. Endpoint definitions and IO specification

The backend is the only public interface (FastAPI, `http://localhost:8000`). Its live,
clickable OpenAPI spec is at `/docs`; this section is the same contract in writing. Request
and response models are in `backend/app/schemas.py`, and FastAPI checks every request against
them before any code runs.

### 5.1 Conventions

| Item | Rule |
|---|---|
| Format | JSON in and out (`Content-Type: application/json`), UTF-8 |
| Authentication | app profiles (ids from 10,000,000) need `Authorization: Bearer <token>` from sign-up or sign-in, for their own profile only. MovieLens users (ids below 10,000,000) are public demo personas |
| Request id | every response has an `X-Request-ID` header (sent by the client or generated); errors repeat it in the body |
| Errors | always `{"error": {"code": str, "message": str, "request_id": str}}` |
| Validation | wrong types or out-of-range values -> **422** `validation_error`, the message names the field |
| Rating values | 0.5, 1.0, ..., 5.0 (half stars); anything else -> 422 |

**Error codes**

| Code | HTTP | When |
|---|---|---|
| validation_error | 422 | a request field fails its schema |
| bad_request | 400 | input is valid but inconsistent (e.g. `year_from` > `year_to`) |
| auth_required | 401 | no token, expired token, or wrong profile number / PIN (same message, no hints) |
| forbidden | 403 | a valid token for another profile |
| not_found | 404 | unknown user or movie |
| too_many_attempts | 429 | 5 wrong PINs -> locked for 5 minutes |
| model_unavailable | 503 | model server down or answered badly |
| search_unavailable | 503 | Qdrant down or no index |
| store_unavailable | 503 | app database problem |
| internal_error | 500 | anything unexpected (logged with the request id) |

### 5.2 Shared response objects

**Movie**

| Field | Type | Meaning |
|---|---|---|
| movie_id | int | MovieLens id |
| title | str | without the year |
| year | int or null | release year |
| genres | list[str] | MovieLens genres |
| overview | str or null | TMDB plot summary |
| poster_url | str or null | TMDB poster image |
| n_ratings | int | ratings in the training data |
| avg_rating | float or null | mean rating |
| bayes_rating | float or null | rating pulled towards the global mean (Feast) |
| ratings_recent | int or null | ratings in the last 4 weeks (Feast) |
| popularity_rank | int or null | 1 = most rated movie (Feast) |

The three Feast fields are `null` when the feature store is unavailable; nothing else changes.

**User**: `user_id` int, `name` str, `kind` `"app"` or `"movielens"`, `n_ratings` int (ratings made
in the app), `n_history` int (ratings in the MovieLens training data), `created_at` datetime or null.

**Session**: `user` (User), `token` str, `expires_at` datetime (30 days), `pin_was_set` bool
(true when an old profile without a PIN set one at first sign-in).

### 5.3 Recommendations

**GET /users/{user_id}/recommendations**

| Input | Type | Rule |
|---|---|---|
| user_id (path) | int | existing user; app profile needs its own token |
| k (query) | int | 1-50, default 10 |

Output **200** `RecommendationResponse`:

| Field | Type | Meaning |
|---|---|---|
| user_id | int or null | the user |
| strategy | `"als"`, `"fold_in"` or `"popularity"` | how the list was made (section 4.2) |
| explanation | str | the sentence shown to the user: als "Personalised from your full rating history.", fold_in "Personalised from the N movies you rated.", popularity "Popular, highly rated movies - rate a few movies to personalise these." |
| ratings_used | int | app ratings used for fold-in |
| model_variant | `"stable"` or `"canary"` | which model server answered |
| items | list of Movie + `rank` int (1 = best) + `score` float | the recommendations, best first |

Errors: 401, 403, 404, 422, 503 `model_unavailable`.

Example (MovieLens user 42, k = 2; values shortened and illustrative):

```json
GET /users/42/recommendations?k=2
200 {"user_id": 42, "strategy": "als", "ratings_used": 0, "model_variant": "stable",
     "explanation": "Personalised from your full rating history.",
     "items": [{"rank": 1, "score": 1.8, "movie_id": 2571, "title": "Matrix, The", "year": 1999,
                "genres": ["Action", "Sci-Fi", "Thriller"], "n_ratings": 80000, "avg_rating": 4.2,
                "bayes_rating": 4.2, "ratings_recent": 200, "popularity_rank": 4,
                "overview": "...", "poster_url": "..."},
               {"rank": 2, "...": "..."}]}
```

**POST /recommendations** (stateless, no profile)

| Body field | Type | Rule |
|---|---|---|
| ratings | object movieId -> rating | optional; each rating 0.5-5.0 in half steps |
| exclude | list[int] | optional; movies never to return |
| k | int | 1-50, default 10 |

Output **200** `RecommendationResponse` (`user_id` null). Errors: 422, 503.

### 5.4 Movies and search

| Endpoint | Inputs | Output 200 | Errors |
|---|---|---|---|
| GET /movies/search | `q` str (title part, max 100, may be empty), `genre` str (max 40), `limit` 1-100 (20) | `MovieList`: `items` list[Movie], `total` int (all matches) | 422 |
| GET /movies/popular | `limit` 1-100 (20) | `MovieList` | 422 |
| GET /movies/genres | - | list[str] | - |
| GET /movies/{movie_id} | `movie_id` int | Movie | 404 |
| GET /movies/semantic-search | `q` str 2-300 (required), `genre` str, `year_from`, `year_to` 1870-2100, `limit` 1-50 (10) | `SemanticSearchResponse` | 400, 422, 503 `search_unavailable` |
| GET /movies/{movie_id}/similar | `movie_id` int, `genre` str, `limit` 1-50 (10) | `SemanticSearchResponse` (the movie itself left out) | 404, 422, 503 |

`SemanticSearchResponse`: `query` str, `items` list of Movie + `score` float (cosine similarity
-1..1, shown as "% match"), `model` str (embedding model name), `took_ms` float.

### 5.5 Profiles, sign-in and ratings

| Endpoint | Input | Output | Errors |
|---|---|---|---|
| POST /users | body `name` str 1-60 (not blank), `pin` str of 4-12 digits | **201** Session | 422 |
| POST /auth/login | body `user_id` int, `pin` str of 4-12 digits | 200 Session | 401, 422, 429 |
| POST /auth/logout | Bearer token | **204** (token deleted) | - |
| GET /auth/me | Bearer token | 200 User | 401 |
| GET /users/examples | - | list[int]: MovieLens demo user ids | - |
| GET /users/{user_id} | path id (+ token for app profiles) | User | 401, 403, 404 |
| GET /users/{user_id}/features | path id (+ token) | `UserFeatures` | 401, 403, 404 |
| GET /users/{user_id}/ratings | path id (+ token) | `RatingList`: `user_id`, `items` list of {`movie_id`, `rating`, `title`, `rated_at`} | 401, 403, 404 |
| PUT /users/{user_id}/ratings | body `movie_id` int, `rating` float (half steps 0.5-5.0) | Rating (insert or update) | 400 (movie not in the catalogue), 401, 403, 404 (unknown user), 422 |
| DELETE /users/{user_id}/ratings/{movie_id} | path ids (+ token) | **204** | 401, 403, 404 (not rated in the app) |

`UserFeatures`: `user_id`, `source` (`"feature_store"` for MovieLens users, `"computed"` from app
ratings with the same definitions, `"unavailable"`), `n_ratings`, `mean_rating`, `rating_std`,
`liked_share` (share rated 4 or more), `days_active`, `ratings_recent`, `top_genres` (up to 3).

Example sign-up:

```json
POST /users {"name": "Sai", "pin": "2468"}
201 {"user": {"user_id": 10000003, "name": "Sai", "kind": "app", "n_ratings": 0, "n_history": 0,
              "created_at": "2026-11-07T10:00:00Z"},
     "token": "Qm9...", "expires_at": "2026-12-07T10:00:00Z", "pin_was_set": false}
```

### 5.6 Operations and pipeline console

| Endpoint | Input | Output |
|---|---|---|
| GET /health | - | `status` `"ok"` or `"degraded"` (model server or app database down), `model_server` bool, `canary_model_server` bool or null (null = no canary), `mlflow` bool, `search` bool, `feature_store` bool, `catalogue_movies` int, `history_users` int |
| GET /metrics | - | Prometheus text format (section 6) |
| POST /alerts/webhook | Alertmanager payload: `status`, `receiver`, `alerts` list of {`status`, `labels`, `annotations`, `startsAt`} | 204; counted in `cinematch_alerts_received_total` |
| GET /pipeline/stages | - | `stages` list of {`stage`, `status` succeeded / failed / not_run, `last_run`, `metrics`}, `validation_tables`, `gate_checks` |
| GET /pipeline/runs | `limit` 1-100 (15) | `available` bool, `runs` (recent MLflow runs with params, metrics, tags) |
| GET /pipeline/models | - | `available`, `model_name`, `versions` (registry versions with aliases and tags) |
| GET /pipeline/monitoring | `limit` 1-500 (60) | `available`, `weeks` (one replay record per week: counts, drift PSI, hit-rate, batch checks) |
| GET /pipeline/alerts | - | `available`, `alerts` active in Alertmanager |
| GET /pipeline/features | - | `offline` (snapshot report), `apply` (skew check), `last_push`, `last_replayed_week`, `lag_weeks` int, `online_available` bool, `error` |
| GET /pipeline/retraining | `limit` 1-200 (20) | `available`, `state`, `canary` (active canary or `{"active": false}`), `decisions`, `canaries` (history) |

The pipeline endpoints never fail because a report is missing: they answer `available: false`
with an `error` text, and the console shows "not run yet".

### 5.7 Model server (internal)

Called only by the backend: `POST {MODEL_URL}/invocations` (MLflow scoring protocol).

Input (one row per request):

| Column | Type | Meaning |
|---|---|---|
| user_id | long, optional | known user -> `als` |
| ratings_json | string, optional | JSON object movieId -> rating, for fold-in |
| exclude_json | string, optional | JSON list of movieIds never to return (e.g. the user's whole history) |
| k | long, optional | number of results (default 10) |

```json
POST /invocations {"dataframe_records": [{"user_id": 42, "ratings_json": "{}",
                                          "exclude_json": "[1, 2, 3]", "k": 10}]}
200 {"predictions": [{"strategy": "als", "movie_ids": [2571, 4993, ...],
                      "scores": [1.83, 1.79, ...], "ratings_used": 0}]}
```

Bad input (k out of range, ratings that are not valid JSON, unknown strategy) -> HTTP 400 from
MLflow; the backend turns any failure into 503 `model_unavailable`. The backend also drops
movie ids it doesn't know, so a stale model can never show a broken card.

### 5.8 Security and routing details

**PINs and sessions.** PIN hashes: PBKDF2-SHA256 with a random salt. Session tokens are random,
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
The Pushgateway saves pushed metrics to a Docker volume every minute (`--persistence.file`), so a
restart or a laptop reboot does not empty the replay panels until the next replay.

**PSI** over fixed bins (10 rating bins 0.5-5.0, one bin per genre), probabilities clipped at 1e-4:
`PSI = sum (a_i - e_i) * ln(a_i / e_i)`. Above 0.2 = significant drift.

**Online hit-rate@10.** For each sampled active user of the week (200 returning, 100 new): ask
the live backend for 10 movies; a hit if the user then rated one of them >= 4 that week.

**Health probes** (blackbox exporter, Prometheus job `blackbox`): every 15 s an HTTP GET to the
frontend (`/_stcore/health`), MLflow (`/health`) and the model server (`/ping`); the result is
`probe_success{service=...}` (1 = healthy) plus the response time.

**Prometheus scrape jobs:** backend, pushgateway, qdrant, node (host), blackbox (probes),
alertmanager, prometheus itself.

**Alert rules** (`monitoring/prometheus/alert_rules.yml`):

| Alert | Condition | Severity |
|---|---|---|
| BackendDown | `up{job="backend"} == 0` for 1 m | critical |
| ServiceUnreachable | `probe_success{job="blackbox"} == 0` for 2 m (frontend, MLflow, model server) | critical |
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
| `params.yaml` | everything on the host | all pipeline, model, monitoring, retrain, canary and security settings (`explain:` and `eda:` sections for the analysis stages) |
| `MLproject` + `conda.yaml` | `mlflow run . -e <stage>` | the same pinned environment for dev and test, one entry point per stage |
| `MODEL_URL`, `CANARY_MODEL_URL`, `CANARY_WEIGHT` | backend | where the models are and the canary share |
| `MLFLOW_TRACKING_URI` | backend, model servers | MLflow server |
| `FEATURE_REPO` | backend | Feast repo path inside the container |
| `BACKEND_URL` | frontend | backend address |
| `CINEMATCH_KEYRING` | model servers, host | keyring path (`/run/secrets/cinematch_keyring` in Docker) |
| `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS` = 1 | model servers | numpy on one thread (checked by CI) |
| `CINEMATCH_REPO`, `CINEMATCH_PYTHON` | Airflow | where the project and its Python are |
