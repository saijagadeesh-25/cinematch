# CineMatch - Test Plan

## 1. Purpose

The project is graded on the pipeline, so testing aims less at "is the model good" and more at
**"does every step either do the right thing or stop loudly"**. A wrong model, bad data, a
broken service or a tampered file should be caught by a test, a gate, or a live check before a
user sees it. The numbered test cases are in [test cases](test_cases.md), and the results of running them in the
[test report](test_report.md).

## 2. Test levels

| Level | What | Tool | When it runs |
|---|---|---|---|
| L1 Unit | single functions with hand-computed answers (metrics, PSI, McNemar, fold-in maths, feature values, crypto) | pytest | `make test`, every push |
| L2 Component | one stage or service with real files and stand-ins (backend with a fake model server, Streamlit pages with a fake backend, Feast with a temp repo, a real MLflow registry in a temp folder) | pytest, FastAPI TestClient, Streamlit AppTest | `make test`, every push |
| L3 Pipeline | all 17 DVC stages end to end on a tiny synthetic dataset, then a second `dvc repro` that must do nothing | `scripts/ci/pipeline_check.py` | `make pipeline-check`, pushes that touch pipeline files |
| L4 Configuration | params/dvc.yaml, docker-compose.yml, Prometheus and Alertmanager configs, alert rule unit tests, Grafana JSON, model-server thread settings, `.dvcignore` | promtool, amtool, `docker compose config`, ci.py | `make configs`, every push |
| L5 Orchestration | the Airflow DAG file imports and defines the expected 5 DAGs | Airflow env | `make dags`, every push |
| L6 Built-in gates (run in production too) | data validation, sanity gate (11 checks), feature skew check, search self-retrieval check, canary checks | the pipeline itself | every `dvc repro` and every canary |
| L7 Operational / acceptance | full-size runs on the laptop: training, promotion, rollback, retry, encryption, backup, latency | make targets, CLI | manually, recorded in the test report |

## 3. What is tested (by area)

| Area | Key cases | File |
|---|---|---|
| Ingest | types kept (leading zeros in ids), all tables written, clear error and non-zero exit when a raw file is missing | `tests/test_ingest.py` |
| Validation | clean data passes; out-of-range rating, duplicate (user, movie), orphan movie id are critical and fail the stage | `tests/test_validate.py` |
| Transform | title / year / genre parsing, bad TMDB ids dropped, split at the cutoff, Monday weeks in UTC | `tests/test_transform.py` |
| Training | temporal split, implicit ALS ranks well, popularity Bayesian average, ALS beats popularity, deterministic sampling | `tests/test_train.py` |
| Metrics | precision, recall, hit-rate, NDCG by hand; coverage, popularity bias; top-k excludes seen | `tests/test_metrics.py` |
| Serving | ALS / fold-in / popularity paths, fold-in reproduces Spark's user vectors, exclusions, k cap, bad input, broken artifacts, gate failure blocks register | `tests/test_serve.py` |
| Re-ranker | exported trees equal scikit-learn exactly, off unless it wins, refuses other features, encrypted round trip, learns what ALS misses | `tests/test_reranker.py` |
| Feature store | features by hand, as-of excludes later ratings, Feast definitions match the code, skew check catches a wrong value, push failures keep the lag, backend copy identical | `tests/test_features.py` |
| Search | embedding deterministic and normalised, stage fails on broken embeddings, blue/green index with rollback | `tests/test_search.py` |
| Monitoring | PSI 0 for identical data and grows with shift, batch checks, replay week end to end, backend down fails the run | `tests/test_monitoring.py` |
| Retrain decision | each trigger, cooldown, age, running, force, alerts trigger once, through_week edit keeps comments | `tests/test_retrain.py` |
| Canary statistics | McNemar against hand-computed values, paired CI, non-inferiority rule, metric parsing and p95 from buckets | `tests/test_retrain.py` |
| Canary flow (real MLflow registry, Docker calls faked) | good canary promoted without downtime, bad one rolled back, crash cleaned up, failed promotion restores champion, warm-up before users, probes until enough traffic, retry-canary, revert-champion and its refusals | `tests/test_canary_flow.py` |
| Security | blob and stream round trips, every kind of tamper detected (bit flip, truncation, reordering, extension), purpose authenticated, key rotation, keyring file mode 600, backup create / verify / restore / prune, tampered backup refused, recommender refuses a plaintext downgrade | `tests/test_security.py` |
| Backend API | profiles private, PIN lockout after 5 tries, PINs and tokens never stored in clear, model down = 503 not 500, search down = 503 and the rest works, error body shape, request id, metrics | `backend/tests/test_api.py`, `test_features_api.py` |
| Frontend | every page renders signed in and signed out, token sent only when signed in, sign up / wrong PIN / expiry, rating updates "My ratings", backend down gives friendly messages | `frontend/tests/` |
| Analysis stages | EDA numbers by hand (counts, missing values, duplicates, Gini, long tail), report and plots; permutation importance finds the one feature a model uses and gives exactly 0 for unused ones | `tests/test_analysis.py` |
| CI itself | pre-push runs the pipeline check only for pipeline changes, `.dvcignore` rule, model-server thread rule | `tests/test_ci.py` |

## 4. Test data

- **Tiny raw dataset** (`tests/cm_fixtures.py`): a handful of ratings and movies in the real
  MovieLens/TMDB file formats, including the problems the real files have (a date in the TMDB id
  column, a duplicate TMDB id, an empty overview, a comma in a title, a newline in an overview),
  with 2019 rows in three different replay weeks. Unit and component tests run in seconds.
- **Synthetic pipeline dataset** (`scripts/ci/pipeline_check.py`): 14,765 ratings with real
  formats, large enough for ALS, the re-ranker and the gate to work, small enough for all 17
  stages to finish in about two minutes.
- **Hand-made cases** for exact answers (metrics, PSI, McNemar, feature values).
- **Full data** (MovieLens 25M) only for L7 runs on the laptop.
- Tests never touch the real keyring: an autouse fixture creates a throwaway keyring per session.

## 5. Entry, exit and acceptance criteria

**Entry:** code lints (flake8), the conda env has the dev dependencies (`make dev-deps`).

**Exit (a push is allowed only if):**
- all tests pass,
- line coverage >= 85 % (the run fails below this),
- configs and alert-rule tests pass, DAGs import,
- for pipeline changes: all 17 stages run on the synthetic data and a second `dvc repro` is a no-op.

**Acceptance criteria.** The software is accepted when every criterion below is met. Each is
checked by the test or measurement named, and the result is recorded in the
[test report](test_report.md), section 6.

| ID | Criterion | Checked by |
|---|---|---|
| AC1 | All automated tests pass, 0 failures, line coverage >= 85 % | CI step "test" |
| AC2 | The whole pipeline runs end to end and is reproducible (second `dvc repro` does nothing) | CI step "pipeline" |
| AC3 | Bad data is stopped: a critical validation failure stops the pipeline | TC-D04 to TC-D06 |
| AC4 | A model is registered only if all 11 sanity-gate checks pass | TC-S07, TC-S08, TC-OP01 |
| AC5 | The model beats the popularity baseline on held-out users (NDCG@10) | gate `beats_popularity`, TC-OP01 |
| AC6 | Online and offline features agree (0 mismatches in the skew check) | TC-F05, TC-OP02 |
| AC7 | A new model replaces the old one only after passing the canary, without downtime; a failing one is rolled back | TC-R10 to TC-R13, TC-OP04 to TC-OP07 |
| AC8 | Recommendation p95 latency under 200 ms in the model, and within the canary limit in production | gate `latency`, TC-OP07 |
| AC9 | A dependency outage gives a clear error for that feature only; the rest of the app works | TC-A10, TC-A11, TC-U09 |
| AC10 | Profiles are private; PINs and tokens are never stored in clear; 5 wrong PINs lock a profile | TC-A04 to TC-A06 |
| AC11 | Models and backups are encrypted, and any tampering is detected | TC-X01 to TC-X07 |
| AC12 | A non-technical user can create a profile, rate, get recommendations and search, following the user manual | TC-U02 to TC-U07 |
| AC13 | Every service is monitored and an outage raises an alert | TC-R17, TC-R18 |

**Release of a model (production exit criteria):** validation passes, the 11 gate checks pass,
the skew check finds 0 mismatches, and the canary passes all 4 checks.

## 6. Environment

| Item | Value |
|---|---|
| Machine | ASUS VivoBook laptop, 20 logical CPUs, 14 GB RAM, Linux |
| Python | 3.11 (conda env `cinematch`); Airflow in its own env |
| Services in tests | MLflow on SQLite in a temp folder, Qdrant in memory, a test embedder, fake model server / backend |
| Docker | used by the configs step (promtool, amtool, compose) and for L7 |

## 7. Risks and what covers them

| Risk | Covered by |
|---|---|
| Corrupt or unexpected raw data | validation suites (critical checks stop the pipeline), replay batch validation |
| Training / serving maths differ | `fold_in_reproduces_spark_user_vectors`, gate `fold_in_matches_training`, trees equal scikit-learn |
| Training / serving features differ | single definition + Feast skew check + backend-copy test |
| Model worse than the current one | canary non-inferiority test on the same users |
| Model slower | gate latency check + canary latency check |
| Tampered or swapped model file | AES-GCM authentication, gate `artifacts_encrypted` |
| A canary left running after a crash | Airflow teardown `cleanup`, `test_cleanup_rolls_back_a_canary_left_by_a_crash` |
| A dependency outage breaks the app | 503 per feature, tests for model / search / feature store / backend down |
| Silent pipeline changes | second `dvc repro` must be a no-op, `.dvcignore` rule |

## 8. Known gaps

- Docker images are not rebuilt by CI, and the pipeline check uses stand-ins instead of the
  real MLflow server, Qdrant and embedding model.
- No load test beyond the latency probes; one user at a time is the realistic load here.
- The hook is local; nothing on GitHub enforces it.
