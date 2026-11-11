# CineMatch - Test Report

Runs of the [test plan](test_plan.md) and its [test cases](test_cases.md). Automated results
are from the CI run of the commit that added the EDA and feature-importance stages
(11 November 2026) on the laptop. Operational results are from full-size runs on MovieLens 25M
on the same laptop.

## 1. Summary

| Item | Result |
|---|---|
| Automated tests | **250 passed, 0 failed** |
| Line coverage | **89 %** (minimum 85 %) |
| Lint | flake8: no findings |
| Configs | dvc.yaml (17 stages), model servers on 1 numpy thread, Grafana JSON, Prometheus + Alertmanager configs, 16 alert rules with unit tests, docker-compose.yml: all OK |
| DAGs | 5 DAGs import cleanly |
| Pipeline check | 17 stages on 14,765 synthetic ratings in 160 s; second `dvc repro` did nothing |
| Production gates | data validation, 11 gate checks, skew check (0 mismatches), search self-retrieval: all pass on real data |
| Canary decisions on real data | 6 decisions, each one matched what the checks showed, plus 2 operator reverts (section 4.2) |
| Acceptance criteria | **13 of 13 met** (section 6) |

## 2. CI run

```
── lint …      ✔ lint      passed      0.8s  no flake8 findings
── test …      ✔ test      passed    348.0s  250 passed in 337.54s (0:05:37); coverage 89%
── configs …   ✔ configs   passed      9.8s  dvc.yaml ok (17 stages); model servers on 1 numpy thread;
                                             dashboard JSON ok; prometheus/alertmanager configs + ...
── dags …      ✔ dags      passed      2.2s  DAGs import cleanly: ['cinematch_alert_watch',
                                             'cinematch_backup', 'cinematch_retrain', 'cinematch_revert_champion', ...]
── pipeline …  ✔ pipeline  passed    163.8s  17 stages in 160.2s, re-run was a no-op, dataset 14765 ratings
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
| tests/test_analysis.py | 7 | EDA, feature importance |
| tests/test_ci.py | 5 | CI rules |
| backend/tests/test_api.py | 39 | REST API, privacy, failures |
| backend/tests/test_features_api.py | 9 | features in the API |
| frontend/tests/test_api_client.py | 8 | frontend HTTP client |
| frontend/tests/test_app_ui.py | 27 | every Streamlit page, console charts |
| **Total** | **250** | |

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
| revert v6 -> v4 | (operator) | **reverted** | `make revert-champion TO=4`: v4 started on the canary container, traffic moved, alias and model server switched, canary removed - 1 min 24 s, no downtime |
| revert v4 -> v6 | (operator) | **reverted** | `make revert-champion TO=6`: the same switch back to the hybrid - 1 min 18 s; v6 is the champion |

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
| `make backup` + `make backup-verify` | encrypted backup created and decrypted end to end against its manifest (11 Nov: 490 files, 653 MB -> 647 MB encrypted in 26.5 s, verified; prune kept the newest 7) |
| `make restore` | the newest real backup (490 files) decrypted and restored into `restore/cinematch-20261111T173611Z/` without touching live data; also covered by `test_backup_create_verify_restore` and `test_in_place_restore_keeps_previous_state` |

### 4.5 Pipeline speed and throughput (real data)

| Stage | Data | Time | Throughput |
|---|---|---|---|
| ingest (Spark) | 25,170,407 rows, 4 tables | 13.1 s | 1.92 M rows/s (ratings alone: 25,000,095 rows in 9.9 s, 2.54 M rows/s) |
| transform (Spark) | 25,000,095 ratings + catalogue | 12.9 s | 1.94 M rows/s |
| features | 24,152,692 ratings -> 158,619 users, 53,877 movies | 5.7 s | 4.2 M ratings/s |
| eda | 25,000,095 ratings | 38.3 s | 0.65 M ratings/s |
| train_reranker | 30,000 users x 100 candidates | 47 s | peak 2.3 GB RAM |
| explain | 2,301 held-out users x 100 candidates, 11 features x 2 shuffles | see `seconds` in `reports/feature_importance.json` | reads the model, no new version |
| Serving | one recommendation, hybrid model | p50 38 ms / p95 43 ms over HTTP | champion alone p95 10 ms |

The Pipeline console shows the same numbers live ("Ingestion throughput" and "Pipeline speed"
charts), read from each stage's report.

### 4.6 Data analysis and feature importance

**EDA** (`eda` stage, full report in [eda.md](eda.md)):

| Finding | Value | Design consequence |
|---|---|---|
| Density | 0.26 % of user-movie pairs rated | matrix factorisation (ALS) instead of per-user models |
| Ratings 4 or more | 49.8 % (mean 3.53) | "liked" = 4+, the label everywhere |
| Long tail | top 1 % of movies get 47.6 % of ratings, top 10 % get 94.0 %, Gini 0.94 | popularity baseline to beat; coverage and popularity-bias metrics; plot similarity in the re-ranker |
| Movies below 20 ratings | 40,617 (68.8 %) | not ALS candidates (`min_item_ratings`); limitation in the HLD |
| User activity | min 20, median 71, p99 1,228, max 32,202 | 163 power users (top 0.1 %) made only 2.6 % of ratings; metrics are per user |
| Replay vs training | mean rating 3.53 -> 3.58; Comedy -2.2 pts, Romance -1.9 pts, Sci-Fi +1.6 pts; 53.8 % of replay users are new | drift monitoring, fold-in for new users, retraining |
| Missing data | 0 missing rating fields, 0 duplicates; 20,431 movies without an overview, 5,062 without genres, 412 without a year, 107 without a TMDB match, 3 malformed TMDB ids | handled in validate / transform / embedding (eda.md section 7) |

**Feature importance** (`explain` stage on the v6 re-ranker, 2,301 held-out users, 230,100
candidate rows; hybrid NDCG@10 0.129 vs ALS 0.101):

| Rank | Feature | NDCG@10 drop when shuffled |
|---|---|---|
| 1 | movie_log_recent (ratings in the last 4 weeks) | 0.056 |
| 2 | als_score | 0.038 |
| 3 | user_log_n (how much history the user has) | 0.030 |
| 4 | movie_log_n (total ratings of the movie) | 0.023 |
| 5 | als_rank | 0.008 |
| 6-11 | als_gap, movie_bayes_rating, genre_match, movie_liked_share, content_sim, movie_log_rank | 0.003-0.006 each |

Every feature has a positive importance (none hurts). The re-ranker's gain comes mainly from
**what is popular right now** combined with ALS's own score and how much the user has rated:
it learns to push currently-trending candidates up, which ALS (trained on the whole history)
cannot see. Plot similarity helps but only a little on these users.

### 4.7 Failure handling seen in practice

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

## 6. Acceptance criteria

| ID | Criterion (test plan, section 5) | Result | Evidence |
|---|---|---|---|
| AC1 | All tests pass, coverage >= 85 % | Met | 250 passed, 0 failed, 89 % |
| AC2 | Pipeline runs end to end and is reproducible | Met | 17 stages, second `dvc repro` a no-op |
| AC3 | Bad data stops the pipeline | Met | TC-D04 to TC-D06 |
| AC4 | Only models passing all 11 gate checks are registered | Met | TC-S07, TC-S08; v6 11/11 |
| AC5 | Model beats the popularity baseline | Met | NDCG@10 0.098 vs 0.036 (v3); hybrid 0.129 vs ALS 0.101 |
| AC6 | Online and offline features agree | Met | 0 mismatches (500 + 500) |
| AC7 | Canary-gated, zero-downtime model switch; failing models rolled back | Met | TC-R10 to TC-R13; v2-v6 decisions (section 4.2) |
| AC8 | p95 under 200 ms in the model and within the canary limit | Met | gate latency check; v6 canary p95 32 ms vs limit 60 ms |
| AC9 | An outage affects only its own feature | Met | TC-A10, TC-A11, TC-U09 |
| AC10 | Private profiles, no secrets in clear, PIN lockout | Met | TC-A04 to TC-A06 |
| AC11 | Encryption and tamper detection | Met | TC-X01 to TC-X07, gate `artifacts_encrypted` |
| AC12 | A non-technical user can complete the main tasks | Met | TC-U02 to TC-U07; user manual screenshots taken by driving the real app |
| AC13 | Every service monitored, outages alerted | Met | TC-R17, TC-R18; blackbox probes for frontend, MLflow, model server |

## 7. Open items

- No GitHub-side CI; the pre-push hook is the only gate.
