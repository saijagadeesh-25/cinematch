# CineMatch - Test Report

Runs of the [test plan](test_plan.md). Automated results are from the CI run before pushing
commit `eced95c` (7 November 2026) on the laptop. Operational results are from full-size runs
on MovieLens 25M on the same laptop.

## 1. Summary

| Item | Result |
|---|---|
| Automated tests | **242 passed, 0 failed** |
| Line coverage | **90 %** (minimum 85 %) |
| Lint | flake8: no findings |
| Configs | dvc.yaml (15 stages), model servers on 1 numpy thread, Grafana JSON, Prometheus + Alertmanager configs, 15 alert rules with unit tests, docker-compose.yml: all OK |
| DAGs | 5 DAGs import cleanly |
| Pipeline check | 15 stages on 14,765 synthetic ratings in 154 s; second `dvc repro` did nothing |
| Production gates | data validation, 11 gate checks, skew check (0 mismatches), search self-retrieval: all pass on real data |
| Canary decisions on real data | 6 decisions, each one matched what the checks showed (table in section 4) |

## 2. CI run

```
── lint …      ✔ lint      passed      0.7s  no flake8 findings
── configs …   ✔ configs   passed      9.5s  dvc.yaml ok (15 stages); model servers on 1 numpy thread;
                                             dashboard JSON ok; prometheus/alertmanager configs + ...
── dags …      ✔ dags      passed      2.5s  DAGs import cleanly: ['cinematch_alert_watch',
                                             'cinematch_backup', 'cinematch_retrain', 'cinematch_revert_champion', ...]
── test …      ✔ test      passed    349.7s  242 passed in 339.60s (0:05:39); coverage 90%
── pipeline …  ✔ pipeline  passed    158.3s  15 stages in 154.4s, re-run was a no-op, dataset 14765 ratings
CI PASSED - report: reports/ci/ci_report.json
```

## 3. Tests per area

| File | Tests | Area |
|---|---|---|
| tests/test_ingest.py | 4 | ingest |
| tests/test_validate.py | 5 | data validation |
| tests/test_transform.py | 4 | transform and split |
| tests/test_serving_store.py | 5 | serving store, training set |
| tests/test_train.py | 9 | training |
| tests/test_metrics.py | 7 | ranking metrics, top-k |
| tests/test_serve.py | 16 | serving model, export, gate, register |
| tests/test_reranker.py | 7 | hybrid re-ranker |
| tests/test_features.py | 13 | feature store |
| tests/test_search.py | 7 | semantic search |
| tests/test_monitoring.py | 7 | replay, drift |
| tests/test_retrain.py | 24 | triggers, canary statistics |
| tests/test_canary_flow.py | 24 | canary, promote, rollback, retry, revert |
| tests/test_security.py | 23 | encryption, keys, backups |
| tests/test_ci.py | 5 | CI rules |
| backend/tests/test_api.py | 39 | REST API, privacy, failures |
| backend/tests/test_features_api.py | 9 | features in the API |
| frontend/tests/test_api_client.py | 8 | frontend HTTP client |
| frontend/tests/test_app_ui.py | 26 | every Streamlit page |
| **Total** | **242** | |

## 4. Operational tests on real data

### 4.1 Pipeline gates

| Check | Result |
|---|---|
| Offline evaluation (v3) | ALS NDCG@10 0.098 vs popularity 0.036 on returning users -> gate `beats_popularity` passed |
| Re-ranker evaluation (v6) | 2,301 held-out users: NDCG@10 0.101 (ALS) -> 0.129 (hybrid), +28.2 %; users with little history 0.170 -> 0.176; switched on |
| Sanity gate (v6) | 11 / 11 checks passed, including `reranker_consistent` and `artifacts_encrypted` |
| Feature store skew check | 500 users + 500 movies online vs offline: 0 mismatches (158,477 users, 53,780 movies as of 2019-03-18) |
| Semantic search | 62,423 movies indexed; self-retrieval@1 96.2 % (minimum 70 %), genre overlap@10 81.5 % |

### 4.2 Canary decisions

| Model | Trained through | Result | Reason |
|---|---|---|---|
| v2 | 2019-02-04 | promoted | hit-rate 0.143 vs 0.120 for v1 |
| v3 | 2019-02-25 | promoted | all checks passed |
| v4 | 2019-03-04 | promoted | all checks passed |
| v5 | 2019-03-11 | rolled back | forced failure (`--force-rollback`) to test the rollback path; v4 kept serving |
| v6 run 1 | 2019-03-18 | rolled back | `latency_p95` 98 ms vs limit 73 ms from only 28 canary requests; hit-rate +0.048 (95 % CI +0.022..+0.071, p = 0.0002, 671 users) |
| v6 run 2 | (retry, warm-up + 100 requests) | rolled back | `latency_p95` 98 ms vs limit 76 ms; hit-rate +0.029 (CI +0.005..+0.054, p = 0.027, 616 users) |
| v6 run 3 | (retry, numpy on 1 thread) | **promoted** | 101 requests, errors 0 %, `latency_p95` 32 ms vs limit 60 ms, hit-rate 0.159 vs 0.139 (+0.019, CI -0.004..+0.042, p = 0.13, 567 users) |

### 4.3 Latency investigation (v6)

The canary kept reporting exactly 98 ms. That number turned out to be an artefact of the
histogram buckets (50 and 100 ms), so the real latency was measured directly with three probe
scripts, 200-300 users each, champion and canary called alternately:

| Measurement | v4 | v6 (default threads) | v6 (1 thread) |
|---|---|---|---|
| HTTP from the host, p50 / p95 | 33 / 55 ms | 94 / 114 ms | **38 / 43 ms** |
| HTTP inside the container, p50 | 13 ms | 37 ms | 16 ms |
| `predict()` in the container, re-ranker on, p50 | - | 25.9 ms | 10.2 ms |
| `predict()` in the container, re-ranker off, p50 | 3.4 ms | 3.4 ms | 1.9 ms |

Conclusion: the model was fine. numpy's OpenBLAS started 20 threads per server, and the
champion and canary servers competed for the cores. With one thread per server the hybrid is
fast enough and the limit did not need changing. The fix (compose setting + CI guard + finer
histogram buckets) is commit `eced95c`.

### 4.4 Security and recovery

| Test | Result |
|---|---|
| `make keys-check` | keyring loads, mode 600, encrypt / decrypt and tamper test OK |
| Encrypted models | v3-v6 factors are ciphertext in the registry and the DVC cache; a modified copy is refused (gate `artifacts_encrypted`) |
| `make backup` + `make backup-verify` | encrypted backup created and decrypted end to end against its manifest |
| Restore | covered by `test_backup_create_verify_restore` and `test_in_place_restore_keeps_previous_state`; not yet done on the real backups |

### 4.5 Failure handling seen in practice

| Situation | What happened |
|---|---|
| Laptop froze during training (out of memory, twice) | the DAG run stopped and the champion kept serving; Spark driver memory lowered from 6 GB to 5 GB and Chrome closed during training |
| Airflow not running while a retrain was triggered | run stayed queued, nothing half-done; started Airflow and re-ran |
| Network down during `git push` | commit kept locally, pushed later; the pre-push hook re-ran CI first |

## 5. Defects found by testing and fixed

| Defect | Found by | Fix |
|---|---|---|
| Python cache files made DVC think code changed | CI pipeline check (re-run was not a no-op) | `.dvcignore` + CI rule |
| Skew check compared 0 movies after the weekly catch-up push | reading the real run output | skew check moved before the catch-up; every push verified by read-back |
| Feast CLI not found when DVC ran with another Python | pipeline run | stage calls Feast through the current interpreter |
| prometheus-client version clash with Feast | install | pinned 0.24.1 |
| Feature build used 4 GB | memory measurement | dense lookups and Arrow casts: 1.6 GB |
| Re-ranker training killed (out of memory) on 1.5M rows | full-size run | chunked tree prediction (2,048 rows) |
| Embedding stage out of memory | full-size run | batch size 256 -> 32 |
| Console said "in sync" when the feature store was behind | UI test | backend computes `lag_weeks` |
| Canary judged latency from 28 cold requests | real canary | warm-up + 100-request minimum |
| Hybrid 3x slower in the server than in-process | latency probes | numpy on one thread in the model servers |
| p95 always "98 ms" | latency probes | finer histogram buckets between 10 and 100 ms |

## 6. Open items

- Revert-champion has been tested automatically (`test_revert_champion_goes_back_without_downtime`)
  but not yet run on the laptop's real registry.
- No GitHub-side CI; the pre-push hook is the only gate.
