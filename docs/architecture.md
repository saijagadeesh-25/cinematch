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
            gf["grafana :3000"]
        end
    end

    subgraph host["Host (conda envs)"]
        dvc["DVC pipeline<br/>15 stages, Spark ALS"]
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
| Feast | User and movie features. Offline store = Parquet (training), online store = SQLite (serving). |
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
```

| Group | Stages |
|---|---|
| Data | ingest, validate, transform, training_set |
| Features | features, feature_store |
| Model | train_eval, train_final, train_reranker, export_model, sanity_gate, register |
| Serving data | serving_store, embed_movies, search_index |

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
