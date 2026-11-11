# CineMatch - Architecture

This page has the diagrams. The reasoning behind them is in the [HLD](hld.md), and the
module-level detail is in the [LLD](lld.md). GitHub draws the diagrams from the Mermaid
code below, so they always match this file.

## 1. System overview

Everything runs on one laptop. Training and orchestration run on the host (two conda
environments); the services run in Docker Compose and are bound to `127.0.0.1` only.

```mermaid
flowchart LR
    user([User - browser])

    subgraph compose["Docker Compose (localhost only)"]
        fe["frontend<br/>Streamlit :8501"]
        be["backend<br/>FastAPI :8000"]
        ms["model-server<br/>MLflow serve :5001<br/>alias champion"]
        mc["model-canary<br/>MLflow serve :5002<br/>alias challenger<br/>(only during a canary)"]
        mlf["mlflow<br/>tracking + registry :5000"]
        qd["qdrant<br/>vector DB :6333"]
        subgraph mon["Monitoring"]
            prom["prometheus :9090"]
            am["alertmanager :9093"]
            pg["pushgateway :9091"]
            ne["node-exporter"]
            bb["blackbox-exporter"]
            gf["grafana :3000"]
        end
    end

    subgraph host["Host (conda envs)"]
        dvc["DVC pipeline<br/>17 stages, Spark ALS"]
        af["Airflow 3<br/>5 DAGs"]
        rp["weekly replay job"]
        feast[("Feast<br/>offline Parquet +<br/>online SQLite")]
        keys[("secrets/keyring.json")]
    end

    user --> fe
    fe -- REST --> be
    be -- "REST 90%" --> ms
    be -. "REST 10%" .-> mc
    be --> qd
    be --> feast
    be --> mlf
    ms --> mlf
    mc --> mlf
    prom --> be
    prom --> pg
    prom --> ne
    prom --> bb
    bb -. "health probes" .-> fe
    bb -.-> mlf
    bb -.-> ms
    prom --> qd
    prom --> am
    am -- webhook --> be
    gf --> prom
    dvc -- "runs, models" --> mlf
    dvc --> feast
    dvc --> qd
    rp -- "replayed users" --> be
    rp -- metrics --> pg
    rp --> feast
    af -- "runs commands" --> dvc
    af --> rp
    af -- "alerts?" --> am
    keys -. "compose secret" .-> ms
    keys -. "compose secret" .-> mc
    keys -.-> dvc
```

| Box | Role |
|---|---|
| frontend | The only thing a user sees. Knows just `BACKEND_URL`. |
| backend | All business logic: catalogue, profiles and PINs, ratings (SQLite), calls to the model, search, features, pipeline status, Prometheus metrics, alert webhook. Splits traffic between champion and canary. |
| model-server / model-canary | `mlflow models serve` of a registered pyfunc model. numpy only, no Spark. Decrypts the model with the keyring secret. |
| mlflow | Experiment tracking for every training run and the Model Registry (aliases `champion`, `challenger`, `previous_champion`). |
| qdrant | Movie description vectors for semantic search. |
| prometheus | Scrapes metrics every 15 s from the backend, Pushgateway, node-exporter, Qdrant and the blackbox exporter, and evaluates the 16 alert rules. |
| alertmanager | Groups firing alerts and sends them to the backend's webhook (shown in the console). Alerts labelled `action=retrain` are picked up by Airflow. |
| pushgateway | Holds metrics from short jobs that can't be scraped: the weekly replay (drift, hit-rate) and the backup job. Saved to a volume, so they survive restarts. |
| node-exporter | Host CPU, memory and disk, for the HostMemoryHigh / HostDiskAlmostFull alerts. |
| blackbox-exporter | Calls the health URLs of the frontend, MLflow and the model server (which have no metrics of their own) and reports `probe_success`; ServiceUnreachable fires if one stops answering. |
| grafana | The dashboard over Prometheus (traffic, latency per model variant, drift, hit-rate, host). |
| DVC pipeline | The 17 stages that turn raw data into a registered model, features, serving data and the search index, plus EDA and feature importance (section 2). |
| weekly replay job | Plays one held-back week of 2019 ratings as live traffic and measures drift and hit-rate (section 4). |
| Feast | User and movie features. Offline store = Parquet (training), online store = SQLite (serving). |
| keyring | `secrets/keyring.json`: the AES keys. Only the model servers (as a Docker secret) and host jobs can read it. |
| Airflow | Only orchestrates. Every task runs a command of this project in the `cinematch` env. |

## 2. Data and model pipeline (DVC)

`dvc repro` runs only the stages whose inputs changed. Arrows are file dependencies.

```mermaid
flowchart TD
    raw[("data/raw<br/>MovieLens 25M + TMDB")] --> ingest
    ingest --> validate
    validate --> transform
    transform --> training_set
    replay[("data/replay<br/>weekly batches")] --> training_set
    transform -.-> replay
    training_set --> train_eval
    train_eval --> train_final
    training_set --> features
    features --> feature_store
    train_eval -- "eval factors" --> train_reranker
    train_final -- "final factors" --> train_reranker
    features --> train_reranker
    train_final --> export_model
    train_reranker --> export_model
    export_model --> sanity_gate
    sanity_gate --> register
    register --> registry[("MLflow Registry<br/>alias challenger")]
    feature_store --> online[("Feast online store")]
    training_set --> serving_store
    serving_store --> sdata[("data/serving<br/>catalogue + histories")]
    transform --> embed_movies
    embed_movies --> search_index
    search_index --> qdrant[("Qdrant alias movies")]
    transform --> eda
    eda --> edadoc[("docs/eda.md + plots")]
    train_reranker --> explain
    explain --> fi[("feature importance<br/>MLflow + console")]
```

| Block | Input -> output | What it does |
|---|---|---|
| raw data | - | MovieLens 25M CSVs + TMDB metadata, versioned with DVC |
| ingest | CSV -> Parquet | Reads with explicit Spark schemas so types never drift |
| validate | Parquet -> report | Great Expectations checks (ranges, duplicates, missing movies). Critical failure = pipeline stops |
| transform | -> movies, training ratings, replay weeks | Cleans titles and genres, joins TMDB plots, splits at 2019-01-01; ratings after it become 47 weekly replay batches |
| replay weeks | - | The "future" traffic; the weekly job plays them one by one |
| training_set | ratings (+ replay weeks) -> training ratings | On a retrain, adds the replay weeks up to `retrain.through_week` |
| train_eval | -> eval factors, metrics | Trains ALS and the popularity baseline on older data and scores them on the newest weeks (NDCG, hit-rate, ...) |
| train_final | -> final factors | Retrains ALS on all training ratings; factors saved encrypted |
| features | -> offline features | User and movie features as of the end of the training data |
| feature_store | -> Feast online store | Registers features, loads the online store, skew check (online must equal offline) |
| train_reranker | factors + features -> re-ranker | Learns the hybrid re-ranker on held-out weeks; switches it on only if it beats ALS by 2 % |
| export_model | factors + re-ranker -> MLflow model | Packages everything as a numpy-only pyfunc model |
| sanity_gate | model -> gate report | 11 checks; one failure stops the pipeline |
| register | model -> registry | New version with alias `challenger` |
| serving_store | -> catalogue + histories | Files the backend loads: movie details and each user's history |
| embed_movies | movies -> vectors | 384-d description vectors (bge-small); quality check on self-retrieval |
| search_index | vectors -> Qdrant | New collection, then the alias `movies` is switched (blue/green, can roll back) |
| eda | ratings + movies -> report | Exploratory analysis: distributions, long tail, activity over time, missing values, outliers, training-vs-replay shift; writes `docs/eda.md` with plots |
| explain | re-ranker -> importance | Shuffles each re-ranker feature on held-out users and measures the NDCG drop; logged to MLflow and shown in the console. Reads the model, never changes it |

## 3. Serving a recommendation

```mermaid
sequenceDiagram
    autonumber
    participant U as Browser
    participant F as frontend
    participant B as backend
    participant M as model-server (or canary)
    participant S as Feast online store
    U->>F: open Recommendations
    F->>B: GET /users/{id}/recommendations?k=10 (Bearer token for app profiles)
    B->>B: check token, load history + app ratings
    B->>B: pick variant (canary with probability 0.10 during a canary)
    B->>M: POST /invocations {user_id | ratings_json, exclude_json, k}
    M->>M: ALS top 100 candidates (or fold-in / popularity)
    M->>M: re-ranker orders candidates, keep top 10
    M-->>B: movie_ids, scores, strategy
    B->>S: movie features for the 10 movies (one batched lookup)
    B-->>F: movies + explanation + model_variant
    F-->>U: movie cards
    Note over B,M: model down or bad answer -> HTTP 503, the rest of the app keeps working
```

| Step | Explanation |
|---|---|
| 1-2 | The frontend only knows the backend's URL. A signed-in app profile sends its session token. |
| 3 | The backend checks the token belongs to this profile, then loads the user's MovieLens history (to exclude seen movies) and their app ratings. |
| 4 | During a canary, 10 % of requests go to the challenger's server; otherwise everything goes to the champion's. |
| 5 | One row: `user_id` for a known user, `ratings_json` for fold-in, `exclude_json`, `k`. |
| 6 | The model picks ALS, fold-in or popularity, takes the top 100 candidates. |
| 7 | The re-ranker re-orders the 100 candidates; the top k are returned. |
| 8 | Movie ids, scores and the strategy used. |
| 9 | Live movie features (recent activity, Bayesian rating, popularity rank) from Feast, in one batched read. |
| 10-11 | The answer says which strategy and which model variant answered; the frontend draws the cards. |

## 4. Monitoring, retraining and canary loop

```mermaid
flowchart TD
    week["Weekly replay<br/>(next held-back week of 2019)"] --> checks["validate batch<br/>drift PSI<br/>online hit-rate@10"]
    checks --> pg["Pushgateway -> Prometheus"]
    checks --> fs["push week to Feast online store"]
    pg --> rules{"alert rules"}
    rules -- "action=retrain" --> am["Alertmanager"]
    am --> watch["DAG cinematch_alert_watch"]
    checks --> decide{"decide<br/>PSI > 0.2?<br/>hit-rate < 0.06?<br/>age >= 8 weeks?<br/>cooldown ok?"}
    watch --> retrain
    decide -- yes --> retrain["DAG cinematch_retrain<br/>prepare -> dvc repro -> register"]
    decide -- no --> stop([keep champion])
    retrain --> canary["canary_start<br/>challenger on :5002, warm-up,<br/>10% of traffic"]
    canary --> traffic["one replayed week<br/>of live traffic"]
    traffic --> eval{"canary_evaluate<br/>traffic, errors, p95 latency,<br/>paired hit-rate CI"}
    eval -- all pass --> promote["promote<br/>champion = challenger"]
    eval -- any fail --> rollback["rollback<br/>champion unchanged"]
    promote --> cleanup["cleanup (always runs)"]
    rollback --> cleanup
```

| Block | Explanation |
|---|---|
| Weekly replay | Takes the next held-back week, validates it, measures drift (PSI of rating and genre distributions vs training) and the online hit-rate@10 of returning and new users. |
| Pushgateway -> Prometheus | Replay metrics are pushed, then scraped, so alerts and Grafana see them. |
| push week to Feast | Updates the online features with that week, then reads a sample back to verify. |
| alert rules / Alertmanager | DataDriftDetected and OnlineHitRateLow carry `action=retrain`. |
| cinematch_alert_watch | Every 5 minutes; starts a retrain once per new `action=retrain` alert. |
| decide | Retrain if drift, low hit-rate or a model older than 8 replayed weeks, unless one is running or the last was under 4 weeks ago. |
| cinematch_retrain | Sets the training week, runs `dvc repro` (train, re-ranker, gate, register), commits `params.yaml` and `dvc.lock`. |
| canary_start | Starts the challenger on its own container, warms it up with 50 requests, gives it 10 % of traffic. |
| one replayed week of traffic | Real requests reach both models. |
| canary_evaluate | 4 checks: enough canary requests, error rate, p95 latency, and the paired hit-rate confidence interval on the same users. |
| promote / rollback | Move the `champion` alias (zero downtime), or remove the canary and keep the champion. |
| cleanup | Airflow teardown: runs even after a crash, so a canary is never left half-done. |

## 5. Model version lifecycle

```mermaid
stateDiagram-v2
    [*] --> Registered: register (gate passed)
    Registered --> Challenger: alias challenger
    Challenger --> Canary: canary-start
    Canary --> Champion: all checks pass (promote)
    Canary --> RolledBack: a check fails (rollback)
    RolledBack --> Canary: retry-canary (no retraining)
    Champion --> PreviousChampion: a newer model is promoted
    PreviousChampion --> Champion: revert-champion
```

| State | Meaning |
|---|---|
| Registered | Passed the sanity gate and stored in the MLflow registry. A model that fails the gate never gets here. |
| Challenger | Alias `challenger`: the version waiting for (or in) a canary. |
| Canary | Serving 10 % of traffic next to the champion. |
| Champion | Alias `champion`: what `model-server` serves to users. Exactly one version at a time. |
| RolledBack | Failed a canary check; stays in the registry and can be retried with `retry-canary`. |
| PreviousChampion | Alias `previous_champion`: the version that was replaced, kept ready for `revert-champion`. |

## 6. Deployment view

| Where | What | Notes |
|---|---|---|
| conda env `cinematch` (Python 3.11) | DVC stages, Spark 4.2 (local mode, 5 GB driver), Feast, replay job, CLI tools | training needs Chrome closed on the 14 GB laptop |
| conda env `cinematch-airflow` | Airflow 3.3 standalone on :8080 | separate env so Airflow's dependencies never clash with the project |
| Docker image `cinematch-mlflow:3.17.2` | mlflow, model-server, model-canary | `python:3.11-slim` + mlflow, numpy, pandas, cryptography. numpy on one thread |
| Docker image `cinematch-backend` | FastAPI backend | bakes in the embedding model (`BAAI/bge-small-en-v1.5`) |
| Docker image `cinematch-frontend` | Streamlit UI | |
| Official images | qdrant, prometheus, alertmanager, pushgateway, node-exporter, grafana | pinned versions |
| Disk | `data/`, `models/`, `mlflow_store/`, `data/app/`, `monitoring_state/`, `backups/` | data versioned by DVC; backups encrypted |
