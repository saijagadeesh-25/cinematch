# CineMatch - High-Level Design (HLD)

Author: Mandi Sai Jagadeesh (DA24B013) · Course: DA3408 AIOps · Repo: `saijagadeesh-25/cinematch`

## 1. Problem and goal

CineMatch recommends movies to a user and lets them search for movies by describing them in
their own words. The recommender itself is not the point of the course. The point is the
**operations around it**: the model has to be built, checked, deployed, watched and replaced
by a repeatable pipeline that catches its own mistakes. So the main goal was:

> An end-to-end AIOps pipeline where data, features, training, serving, monitoring,
> retraining and rollout are automated, versioned and tested, and where a bad model or bad
> data is stopped before users see it.

Everything runs locally on a 14 GB laptop. No cloud services are used.

## 2. Scope

**In scope**
- Data pipeline with validation and versioning (MovieLens 25M + TMDB metadata).
- Feature store shared by training and serving.
- Collaborative-filtering model (implicit ALS on Spark) plus a hybrid re-ranker.
- Packaging, a sanity gate, and a model registry with aliases.
- Web app (Streamlit + FastAPI) with private profiles, ratings and semantic search.
- Monitoring, alerting, drift detection and an online quality metric.
- Automated retraining with a statistical canary rollout, rollback and manual revert.
- Encryption of model artifacts and backups.
- Local CI with a pre-push hook.

**Out of scope**
- Real production traffic. Live traffic is simulated by replaying the 2019 part of MovieLens
  one week at a time (section 4).
- Cloud deployment, multi-machine scaling, high availability.
- Ratings made in the app do not flow back into training (only MovieLens replay data does).

## 3. Requirements

### Functional

| ID | Requirement | Where it is met |
|---|---|---|
| F1 | Personal top-k recommendations for a known user | model-server (ALS + re-ranker) via backend |
| F2 | Recommendations for a new user from a few ratings, without retraining | fold-in in the served model |
| F3 | Something sensible for a user with no ratings | popularity fallback (Bayesian average) |
| F4 | Search movies by meaning, and "more like this" | Qdrant + embedding model |
| F5 | Private profiles: create, sign in with PIN, rate, see own ratings | backend + SQLite |
| F6 | Pipeline console showing stages, runs, models, monitoring, alerts, retraining | backend `/pipeline/*` + frontend |
| F7 | Retrain automatically when data drifts, quality drops or the model gets old | Airflow + `cinematch.retrain` |
| F8 | Replace a model only if it is not worse on live users | canary with non-inferiority test |
| F9 | Undo a promotion | `revert-champion` |

### Non-functional

| ID | Requirement | Target / how it is checked |
|---|---|---|
| N1 | Reproducibility | every stage in DVC; MLflow runs tagged with git commit + data hash; second `dvc repro` must be a no-op (CI) |
| N2 | Latency | sanity gate: p95 < 200 ms in-process; canary: p95 <= max(1.5 x champion, champion + 50 ms). Measured champion p95 about 10 ms, hybrid about 32 ms |
| N3 | Availability of the app | model outage -> HTTP 503 for recommendations only; search / features fail on their own |
| N4 | Zero-downtime model switch | traffic moved to the canary before the champion container restarts |
| N5 | Security | model files and backups AES-256-GCM; PINs PBKDF2-SHA256; all ports on 127.0.0.1 |
| N6 | Fits the laptop | Spark driver 5 GB, feature build 1.6 GB peak, re-ranker training about 2.3 GB |
| N7 | Quality of the code | 242 tests, 90 % line coverage (minimum 85 %), flake8 clean |

## 4. Data

| Source | Use |
|---|---|
| MovieLens 25M (ratings 1995-2019, 62,423 movies, 162,541 users) | ratings for training and replay |
| The Movies Dataset (Kaggle, TMDB metadata) | overviews for search and the re-ranker |

The ratings are split at **2019-01-01**. Ratings before it are the training history. Ratings
after it are cut into 47 weekly batches ("replay weeks"). The replay job plays one week at a
time as if it were new live traffic: it validates the batch, measures drift, asks the live
backend for each active user's top 10 and checks which movies they then rated 4 or more.
This gives a real online quality signal without real users, and it is what retraining reacts to.

## 5. Architecture summary

Diagrams are in [architecture.md](architecture.md). The system has five parts:

1. **Offline pipeline (DVC, host).** 15 stages from raw CSV to a registered model, the
   feature store, the serving data and the search index. Only changed stages rerun.
2. **Serving (Docker Compose).** Frontend -> backend -> model server. The backend is the only
   service that talks to everything else.
3. **Model management (MLflow).** Every run is tracked. The registry holds all versions;
   aliases decide which one serves (`champion`) and which one is being tested (`challenger`).
4. **Operations loop (Prometheus, Alertmanager, Airflow).** Metrics -> alerts -> decision ->
   retrain -> gate -> canary -> promote or roll back.
5. **Security and recovery.** Keyring, encrypted artifacts, encrypted backups, restore.

## 6. Key design decisions

| Decision | Why | Trade-off |
|---|---|---|
| Implicit ALS (Spark) as the base model | Scales to 25M ratings on a laptop, gives user and item vectors that allow fold-in for new users | Only sees who rated what; fixed by the re-ranker |
| Serve without Spark (numpy pyfunc) | Spark in a serving container would need Java and gigabytes of RAM | Top-k and fold-in had to be written in numpy and are tested against Spark's vectors (gate check `fold_in_matches_training`) |
| Hybrid re-ranker over ALS's top 100 | Adds what ALS cannot see: description similarity, genre match, movie popularity and quality | About 8 ms extra per request; it switches itself on only if it beats ALS by 2 % NDCG on held-out users |
| Trees exported to plain numpy arrays | No scikit-learn and no pickle in serving; nothing executable is loaded from a file | Small custom predictor, tested against scikit-learn's own predictions |
| Time-based split + weekly replay | A random split leaks the future; replay gives drift and an online metric | Replay is still simulated traffic |
| DVC for pipeline and data | Every output is reproducible and cached; `dvc.lock` pins the exact data | Large data stays local (local DVC remote) |
| MLflow registry with aliases | Switching the served model is just moving an alias | Model server restarts to pick up the new alias |
| Canary with a paired statistical test | Same users scored by both models, so the comparison is fair; a noisy result keeps the old model | Needs one replayed week per decision |
| Feast with local stores | One definition of every feature for training and serving; skew check proves they agree | In-process SQLite read adds about 90 MB to the backend |
| Airflow only orchestrates | Every step is a normal CLI command, testable without Airflow | Two conda envs to manage |
| Local CI + pre-push hook | Nothing in the cloud by design | Not enforced on GitHub itself |
| AES-256-GCM for artifacts | Confidentiality and tamper detection in one step | Key lives on the same laptop (see limitations) |
| Model servers on one numpy thread | One request is small; OpenBLAS's 20 threads per server made champion and canary fight for the CPU | None for this workload; measured p50 94 ms -> 38 ms |

## 7. How the main flows work

**Training and release.** `dvc repro` builds the training set, trains and evaluates ALS,
trains the re-ranker, packages the model, runs 11 sanity-gate checks and registers the model
as `challenger`. A failing gate check stops the pipeline, so a broken model is never registered.

**Serving.** The backend decides what to send: a known user's id, a profile's ratings
(fold-in), or nothing (popularity). It adds online features to the answer and records
metrics per variant (stable / canary).

**Monitoring.** The backend exposes request, error, latency, model-call and feature metrics.
The replay job pushes drift, hit-rate and batch-validation metrics. 15 alert rules cover
service health, data, model quality, features, backups and the host.

**Retraining.** Triggers: rating or genre PSI above 0.2, returning users' hit-rate@10 below
0.06, champion older than 8 replayed weeks, or a firing alert labelled `action=retrain`. A
cooldown of 4 weeks and a "retrain already running" check prevent loops. The new training set
is the old history plus the replayed weeks.

**Canary.** The challenger runs next to the champion and gets 10 % of traffic for one
replayed week, after a 50-request warm-up. It is promoted only if: it served at least 100
requests, its error rate is at most 2 points above the champion's, its p95 latency is within
the limit, and the 95 % bootstrap confidence interval of (challenger - champion) hit-rate@10 on
the same users has its lower end at -0.02 or above. Anything else rolls it back.

**Recovery.** `revert-champion` puts an older version back with the same zero-downtime
switch. Nightly encrypted backups of MLflow, the app database and the monitoring state can be
verified and restored.

## 8. Results so far (real data, on the laptop)

| Item | Result |
|---|---|
| Offline (v3) | ALS NDCG@10 0.098 vs popularity 0.036 on returning users |
| Re-ranker (v6 training) | NDCG@10 0.101 -> 0.129 (+28 %) on 2,301 held-out users |
| Semantic search | self-retrieval@1 96.2 %, genre overlap@10 81.5 % |
| Feature store skew check | 500 users + 500 movies, 0 mismatches |
| Models v1-v6 | v2, v3, v4 promoted by canary; v5 rolled back on purpose (rollback demo); v6 (hybrid) rolled back twice on latency, then promoted after the threading fix |
| v6 canary hit-rate vs v4 | +0.048 (p = 0.0002), +0.029 (p = 0.027), +0.019 (p = 0.13) on three different weeks |
| Tests | 242 passed, 90 % coverage, full pipeline check 15 stages |

The v6 story is the best example of the pipeline doing its job: the canary refused a model
that was more accurate because it was slower, measuring layer by layer found the real cause
(numpy's thread pool, not the model), and the fix was made without loosening the limit.

## 9. Limitations and future work

- **Simulated traffic.** Replay is not real user behaviour; recommendations do not change what
  replayed users rate. A real deployment would need logging of impressions and clicks.
- **App ratings do not reach training.** Adding them to `training_set` is a small next step.
- **One machine.** No high availability; if the laptop or Docker stops, everything stops.
  Containers only have Docker's restart policies.
- **Key on the same laptop.** Encryption protects copies (backups, the DVC remote, a stolen
  artifact folder), not a fully compromised machine. A hardware key or a secrets manager
  would fix this.
- **CI is local.** The pre-push hook can be skipped; GitHub Actions would enforce it.
- **Model quality.** ALS + trees is a solid baseline; sequence models or recency weighting could
  do better, and the canary would decide.
- **Cold start for new movies.** A movie with fewer than 20 training ratings is never
  recommended by ALS; content-only candidates from the embeddings would cover it.
