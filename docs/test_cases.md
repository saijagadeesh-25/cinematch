# CineMatch - Test Cases

The numbered test cases behind the [test plan](test_plan.md). Requirement ids (F1-F9, N1-N7)
are from the [HLD](hld.md), section 3.

- **Automated** cases name the pytest function that runs them (`file::test`). They run on every
  push; all of them passed in the CI run of 11 November 2026 (250 passed, 0 failed).
- **Operational** cases (TC-OP) are run by hand on the real data on the laptop; their results
  are in the [test report](test_report.md), section 4.

Result: **PASS** = passed in the latest run.

## 1. Data pipeline

| ID | Req | Scenario / input | Expected result | Test | Result |
|---|---|---|---|---|---|
| TC-D01 | N1 | Raw CSVs in the real formats (IMDb ids with leading zeros, quotes in titles, newlines in overviews) | Parquet with the declared types; "0114709" stays a string, text kept exactly | `tests/test_ingest.py::test_ingest_keeps_types_and_leading_zeros` | PASS |
| TC-D02 | N1 | A raw file is missing | Clear error naming the file, non-zero exit, pipeline stops | `tests/test_ingest.py::test_ingest_fails_clearly_when_raw_file_missing` | PASS |
| TC-D03 | - | Clean data | Validation passes; known harmless issues reported as warnings | `tests/test_validate.py::test_clean_data_passes_but_flags_known_issues` | PASS |
| TC-D04 | - | A rating of 6.0 | Critical failure, stage exits 1, nothing after it runs | `tests/test_validate.py::test_out_of_range_rating_is_critical` | PASS |
| TC-D05 | - | The same (user, movie) pair twice | Critical failure | `tests/test_validate.py::test_duplicate_user_movie_pair_is_critical` | PASS |
| TC-D06 | - | A rating for a movie not in movies.csv | Critical failure (referential check) | `tests/test_validate.py::test_orphan_movie_id_is_critical` | PASS |
| TC-D07 | - | Titles like "Matrix, The (1999)" and genre strings | Title, year and genre list parsed | `tests/test_transform.py::test_clean_movies_parses_year_title_and_genres` | PASS |
| TC-D08 | - | Ratings before and after 2019-01-01 | Split at the cutoff; replay batches start on Mondays (UTC) | `tests/test_transform.py::test_split_by_cutoff_and_monday_weeks` | PASS |
| TC-D09 | F7 | `through_week` set to a replay week | Training set = history + replay weeks up to that week, no later | `tests/test_retrain.py::test_training_set_adds_replay_weeks_up_to_through_week` | PASS |
| TC-D10 | N1 | All 17 stages, then `dvc repro` again | Second run does nothing | `scripts/ci/pipeline_check.py` (CI step "pipeline") | PASS |
| TC-D11 | N1 | Python cache files appear in `src/` | DVC ignores them (`.dvcignore`); CI fails if the rule is missing | `tests/test_ci.py::test_dvcignore_must_exclude_python_caches` | PASS |
| TC-D12 | - | EDA on 9 hand-made ratings (two periods, one movie without year, genres, TMDB match or overview, one malformed TMDB id) | Every count by hand: sizes, density, rating distribution, quantiles, movies below the minimum, ratings per year, new users and movies, all missing-value counts | `tests/test_analysis.py::test_analyse_counts_everything_by_hand` | PASS |
| TC-D13 | - | Concentration measures on known inputs | Gini 0 for equal counts, 0.75 for one movie of four; top-25 % share 0.9; one duplicate pair found | `tests/test_analysis.py::test_gini_and_top_share_by_hand` | PASS |
| TC-D14 | - | EDA report and plots | The 5 plots are written; the report shows the numbers and links the plots | `tests/test_analysis.py::test_report_shows_the_numbers_and_plots` | PASS |

## 2. Features

| ID | Req | Scenario / input | Expected result | Test | Result |
|---|---|---|---|---|---|
| TC-F01 | - | A small hand-made rating set | Every user feature equals the value worked out by hand | `tests/test_features.py::test_user_features_by_hand` | PASS |
| TC-F02 | - | Same, for movies | Every movie feature equals the hand value | `tests/test_features.py::test_movie_features_by_hand` | PASS |
| TC-F03 | - | Snapshot "as of" a date with later ratings present | Later ratings are not used (no leakage) | `tests/test_features.py::test_as_of_excludes_later_ratings_and_unknown_genres` | PASS |
| TC-F04 | - | Feast definitions vs the computed columns | Same names and types | `tests/test_features.py::test_feast_definitions_match_compute` | PASS |
| TC-F05 | - | One online value changed by hand | Skew check fails the stage | `tests/test_features.py::test_skew_check_catches_a_wrong_online_value` | PASS |
| TC-F06 | - | A weekly push that does not land | Error raised, lag stays > 0 | `tests/test_features.py::test_a_push_that_does_not_land_is_an_error_and_keeps_the_lag` | PASS |
| TC-F07 | - | Backend copy of the feature code | Byte-identical to the pipeline's | `tests/test_features.py::test_backend_copy_is_identical` | PASS |
| TC-F08 | N3 | Feature store unavailable | App works, movies just lack the Feast fields | `backend/tests/test_features_api.py::test_without_a_feature_store_everything_still_works` | PASS |

## 3. Model and training

| ID | Req | Scenario / input | Expected result | Test | Result |
|---|---|---|---|---|---|
| TC-M01 | - | Ratings with timestamps | Temporal split: evaluation weeks after training weeks | `tests/test_train.py::test_temporal_split` | PASS |
| TC-M02 | F1 | Implicit ALS on a small set with clear tastes | Liked movies ranked high | `tests/test_train.py::test_implicit_als_ranks_well_and_skips_rmse` | PASS |
| TC-M03 | F3 | Movies with few vs many ratings | Bayesian average pulls small counts to the mean | `tests/test_train.py::test_popularity_bayesian_average` | PASS |
| TC-M04 | - | train_eval with MLflow | Run logged with tags; ALS beats popularity | `tests/test_train.py::test_train_eval_logs_run_and_beats_popularity` | PASS |
| TC-M05 | - | NDCG, precision, recall, hit-rate on a tiny list | Equal to the hand-computed values | `tests/test_metrics.py::test_ndcg_by_hand`, `test_precision_recall_hit_rate_by_hand` | PASS |
| TC-M06 | - | Re-ranker trees exported to numpy | Predictions identical to scikit-learn | `tests/test_reranker.py::test_exported_trees_equal_scikit_learn` | PASS |
| TC-M07 | - | Data where ALS misses a content signal | Re-ranker learns it and beats ALS | `tests/test_reranker.py::test_train_reranker_learns_what_als_misses` | PASS |
| TC-M08 | - | Re-ranker gain below 2 % | Re-ranker stays off (`enabled: auto`) | `tests/test_reranker.py::test_reranker_is_off_unless_it_wins` | PASS |
| TC-M09 | - | Re-ranker trained on other features or stale eval factors | Refused at load / training | `tests/test_reranker.py::test_reranker_refuses_other_features`, `test_stale_eval_factors_and_mismatched_reranker_are_refused` | PASS |
| TC-M10 | F10 | A model that scores by feature 0 only; shuffle each feature | Feature 0's NDCG drop > 0.3; every unused feature exactly 0 | `tests/test_analysis.py::test_permutation_importance_finds_the_feature_the_model_uses` | PASS |
| TC-M11 | F10 | Subsample 2 of 3 users | Whole users kept (all their rows); no-op when there are fewer users | `tests/test_analysis.py::test_subsample_keeps_whole_users` | PASS |

## 4. Serving and gate

| ID | Req | Scenario / input | Expected result | Test | Result |
|---|---|---|---|---|---|
| TC-S01 | F1 | Known user | k unique known movies, sorted by score, none already rated | `tests/test_serve.py::test_known_user_gets_als_recs_sorted_and_unique` | PASS |
| TC-S02 | F2 | Only ratings, no user id | `fold_in` answer; rated movies excluded | `tests/test_serve.py::test_fold_in_for_ratings_and_rated_movies_excluded` | PASS |
| TC-S03 | F2 | Fold-in of a trained user's history | Same vector as Spark trained | `tests/test_serve.py::test_fold_in_reproduces_spark_user_vectors` | PASS |
| TC-S04 | F3 | Empty request, unknown user | `popularity` answer | `tests/test_serve.py::test_popularity_fallbacks` | PASS |
| TC-S05 | - | k = 0, k = -3, rating 7.0, movie id "abc" | Rejected with a bad-request error | `tests/test_serve.py::test_bad_requests_raise` | PASS |
| TC-S06 | - | Broken or missing factor file | Model refuses to load with a clear message | `tests/test_serve.py::test_broken_artifacts_are_rejected`, `test_missing_factor_file` | PASS |
| TC-S07 | - | Export -> gate -> register on test data | Registered as `challenger` | `tests/test_serve.py::test_export_gate_register_end_to_end` | PASS |
| TC-S08 | - | One gate check fails | Register is not run | `tests/test_serve.py::test_gate_failure_blocks_register` | PASS |
| TC-S09 | - | Factors trained with other ALS params | Export refuses | `tests/test_serve.py::test_export_refuses_mismatched_params` | PASS |
| TC-S10 | N5 | Model files on disk | Ciphertext; plaintext copy refused (no downgrade) | `tests/test_security.py::test_recommender_reads_encrypted_factors_and_refuses_downgrade` | PASS |

## 5. Backend API

| ID | Req | Scenario / input | Expected result | Test | Result |
|---|---|---|---|---|---|
| TC-A01 | F1 | GET /users/{MovieLens id}/recommendations | 200, strategy `als`, no history movies | `backend/tests/test_api.py::test_movielens_user_uses_als_and_excludes_history` | PASS |
| TC-A02 | F2, F5 | New profile: recommendations, rate, recommendations | `popularity` first, then `fold_in` | `backend/tests/test_api.py::test_new_profile_flow_popularity_then_fold_in` | PASS |
| TC-A03 | F2 | POST /recommendations with ratings | 200 with personalised items | `backend/tests/test_api.py::test_stateless_recommendations` | PASS |
| TC-A04 | F5 | Profile A reads profile B's ratings / recommendations | 401 without token, 403 with A's token | `backend/tests/test_api.py::test_profiles_are_private` | PASS |
| TC-A05 | F5 | 5 wrong PINs, then the right PIN | 401, 401, 401, 401, 429; the right PIN also gets 429 while locked | `backend/tests/test_api.py::test_five_wrong_pins_lock_the_profile` | PASS |
| TC-A06 | N5 | Database contents after sign-up and sign-in | No PIN or token stored in clear | `backend/tests/test_api.py::test_pins_and_tokens_are_never_stored_in_clear` | PASS |
| TC-A07 | F5 | Login, /auth/me, logout, /auth/me | 200, 200, 204, 401 | `backend/tests/test_api.py::test_login_me_logout` | PASS |
| TC-A08 | - | Bad k, bad rating, unknown field values | 422 with the field named, standard error body | `backend/tests/test_api.py::test_bad_requests_get_clear_errors` | PASS |
| TC-A09 | - | Unknown movie id | 404 with error body and request id | `backend/tests/test_api.py::test_unknown_movie_is_404_with_error_body` | PASS |
| TC-A10 | N3 | Model server down | 503 `model_unavailable` (not 500); health `degraded` | `backend/tests/test_api.py::test_model_down_gives_503_not_500` | PASS |
| TC-A11 | N3 | Qdrant down | Search 503; recommendations and ratings still work | `backend/tests/test_api.py::test_search_down_gives_503_and_rest_keeps_working` | PASS |
| TC-A12 | F4 | Semantic search "star wars farm boy"; "prison" with genre Drama; "space" from 1970 to 1980 | Star Wars first; only the drama; only the 1970s films | `backend/tests/test_api.py::test_semantic_search_finds_by_description` | PASS |
| TC-A13 | F4 | "More like this" for a movie | The movie itself is not in the list | `backend/tests/test_api.py::test_similar_movies_excludes_itself` | PASS |
| TC-A14 | - | Model returns an unknown movie id | It is skipped, the rest is shown | `backend/tests/test_api.py::test_unknown_movies_from_model_are_skipped` | PASS |
| TC-A15 | F6 | Pipeline endpoints with missing reports / MLflow down | 200 with `available: false`, no crash | `backend/tests/test_api.py::test_pipeline_console_survives_missing_reports_and_mlflow` | PASS |
| TC-A16 | - | Any request | `X-Request-ID` header; metrics counted | `backend/tests/test_api.py::test_request_id_is_returned_and_metrics_exposed` | PASS |
| TC-A17 | - | Alertmanager webhook POST | 204, counted in metrics | `backend/tests/test_api.py::test_alertmanager_webhook_is_counted` | PASS |
| TC-A18 | F6, F10 | `explain` report present, `eda` report missing | Stage list shows explain succeeded and eda not run | `backend/tests/test_api.py::test_pipeline_console_survives_missing_reports_and_mlflow` | PASS |

## 6. User interface (each case is also a user acceptance step)

| ID | Req | Steps | Expected result | Test | Result |
|---|---|---|---|---|---|
| TC-U01 | - | Open every page signed out | Every page renders; no profile is listed | `frontend/tests/test_app_ui.py::test_every_page_renders_signed_out`, `test_welcome_page_never_lists_other_profiles` | PASS |
| TC-U02 | F5 | New tab: name, PIN, repeat PIN, Create profile | Signed in; profile number shown | `frontend/tests/test_app_ui.py::test_sign_up_creates_profile_and_shows_profile_number` | PASS |
| TC-U03 | F5 | PIN "12", or two different PINs | Warning, no profile created | `frontend/tests/test_app_ui.py::test_sign_up_validates_pin` | PASS |
| TC-U04 | F5 | Sign in with wrong PIN, then right PIN | Refused, then signed in | `frontend/tests/test_app_ui.py::test_wrong_pin_is_refused_right_pin_signs_in` | PASS |
| TC-U05 | F5 | Rate a movie | Appears in My ratings; taste line in the sidebar | `frontend/tests/test_app_ui.py::test_rating_a_movie_updates_my_ratings`, `test_taste_line_from_the_feature_store_after_rating` | PASS |
| TC-U06 | F4 | Discover query, then More like this | Results shown, then similar movies | `frontend/tests/test_app_ui.py::test_discover_search_and_more_like_this` | PASS |
| TC-U07 | - | Every page signed in | Renders; token sent with every call | `frontend/tests/test_app_ui.py::test_every_page_renders_signed_in_and_sends_the_token` | PASS |
| TC-U08 | - | Session expires | Signed out with a message | `frontend/tests/test_app_ui.py::test_expired_session_signs_out_with_a_message` | PASS |
| TC-U09 | N3 | Backend down | Friendly messages, no crash | `frontend/tests/test_app_ui.py::test_backend_down_gives_friendly_messages_not_crashes` | PASS |
| TC-U10 | F6 | Pipeline console with EDA and explain reports | Stage summaries for both; "Pipeline speed" and "feature importance" charts shown | `frontend/tests/test_app_ui.py::test_console_shows_pipeline_speed_and_feature_importance` | PASS |

## 7. Monitoring, retraining and canary

| ID | Req | Scenario / input | Expected result | Test | Result |
|---|---|---|---|---|---|
| TC-R01 | - | Two identical distributions, then shifted ones | PSI 0, then growing | `tests/test_monitoring.py::test_psi_zero_for_identical_and_grows_with_shift` | PASS |
| TC-R02 | - | A replay batch with each kind of problem | Each problem flagged | `tests/test_monitoring.py::test_validate_batch_flags_each_problem` | PASS |
| TC-R03 | - | Replay of one week end to end | Metrics pushed, hit-rate measured, state updated | `tests/test_monitoring.py::test_replay_week_end_to_end` | PASS |
| TC-R04 | F7 | Each trigger alone (PSI, hit-rate, age, alert) | Retrain decided, with the reason | `tests/test_retrain.py::test_each_trigger` | PASS |
| TC-R05 | F7 | All metrics within limits | No retrain | `tests/test_retrain.py::test_no_retrain_when_all_within_limits` | PASS |
| TC-R06 | F7 | Retrain running / in cooldown / forced | Blocked / blocked / allowed | `tests/test_retrain.py::test_age_cooldown_running_and_force` | PASS |
| TC-R07 | F7 | The same alert seen twice | One retrain only | `tests/test_retrain.py::test_alerts_trigger_once`, `tests/test_canary_flow.py::test_watch_alerts_triggers_once_per_alert` | PASS |
| TC-R08 | F8 | McNemar on known counts | Equal to hand-computed p-values | `tests/test_retrain.py::test_mcnemar_exact_matches_hand_computed_values` | PASS |
| TC-R09 | F8 | Paired hits (both, champion only, challenger only, neither): (180, 20, 40, 1260); (200, 30, 30, 1240); (180, 60, 20, 1240); (10, 2, 2, 86) | promote (better); promote (equal, narrow CI); rollback (worse); rollback (equal but 100 users: CI too wide) | `tests/test_retrain.py::test_hit_rate_check_is_a_non_inferiority_test` | PASS |
| TC-R10 | F8 | Good canary | Promoted; users never hit a stopped container | `tests/test_canary_flow.py::test_good_canary_is_promoted_without_downtime` | PASS |
| TC-R11 | F8 | Canary fails a check | Rolled back; champion unchanged | `tests/test_canary_flow.py::test_bad_canary_is_rolled_back_and_champion_kept` | PASS |
| TC-R12 | N4 | Promotion fails half way | Old champion restored | `tests/test_canary_flow.py::test_failed_promotion_restores_the_old_champion` | PASS |
| TC-R13 | - | Crash with a canary running | Cleanup rolls it back | `tests/test_canary_flow.py::test_cleanup_rolls_back_a_canary_left_by_a_crash` | PASS |
| TC-R14 | N2 | Canary start | 50 warm-up requests sent directly before users | `tests/test_canary_flow.py::test_canary_is_warmed_up_before_users_reach_it` | PASS |
| TC-R15 | F9 | revert-champion to an older version | Switched without downtime; unsafe requests refused | `tests/test_canary_flow.py::test_revert_champion_goes_back_without_downtime`, `test_revert_champion_refuses_unsafe_requests` | PASS |
| TC-R16 | F8 | retry-canary on a registered version | Promoted or rolled back without retraining | `tests/test_canary_flow.py::test_retry_canary_promotes_an_existing_version_without_retraining`, `test_retry_canary_rolls_back_on_failed_checks_and_errors` | PASS |
| TC-R17 | - | All 16 alert rules | Fire / stay silent on prepared series | `monitoring/prometheus/alert_rules_test.yml` (promtool, CI step "configs") | PASS |
| TC-R18 | AC13 | The frontend's health probe fails for 2 minutes; MLflow's keeps passing | `ServiceUnreachable` fires for the frontend only | `monitoring/prometheus/alert_rules_test.yml` (promtool) | PASS |

## 8. Security and backups

| ID | Req | Scenario / input | Expected result | Test | Result |
|---|---|---|---|---|---|
| TC-X01 | N5 | Encrypt, then flip one bit / cut / change the header | Every change detected on decrypt | `tests/test_security.py::test_blob_roundtrip_and_every_tamper_is_detected` | PASS |
| TC-X02 | N5 | Backup stream truncated, reordered or extended | Detected | `tests/test_security.py::test_stream_detects_truncation_reordering_and_extension` | PASS |
| TC-X03 | N5 | A file encrypted for "backup" opened as "model" | Refused (purpose is authenticated) | `tests/test_security.py::test_purpose_is_authenticated` | PASS |
| TC-X04 | N5 | Rotate the key | New files use the new key; old files still open | `tests/test_security.py::test_rotation_keeps_old_files_readable` | PASS |
| TC-X05 | N5 | Keyring file | Mode 600 | `tests/test_security.py::test_keyring_file_is_private_and_reloads` | PASS |
| TC-X06 | - | Backup, verify, restore | Restored files equal the originals | `tests/test_security.py::test_backup_create_verify_restore` | PASS |
| TC-X07 | - | Tampered backup | Verify and restore refuse it | `tests/test_security.py::test_tampered_or_truncated_backup_is_refused` | PASS |

## 9. Configuration and CI

| ID | Req | Scenario / input | Expected result | Test | Result |
|---|---|---|---|---|---|
| TC-C01 | N2 | Model servers in docker-compose.yml | numpy on one thread; CI fails otherwise | `tests/test_ci.py::test_model_servers_run_numpy_on_one_thread` | PASS |
| TC-C02 | N7 | Push touching pipeline files / only docs | Pipeline check runs / is skipped | `tests/test_ci.py::test_pre_push_runs_pipeline_check_only_for_pipeline_changes` | PASS |
| TC-C03 | - | Airflow DAG file | Imports, 5 DAGs | CI step "dags" | PASS |
| TC-C04 | N7 | Test coverage | >= 85 % (90 %) | CI step "test" | PASS |

## 10. Operational cases on real data

| ID | Req | Scenario | Expected result | Result |
|---|---|---|---|---|
| TC-OP01 | - | `dvc repro` on MovieLens 25M | All stages succeed, gate 11/11 | PASS (v6) |
| TC-OP02 | - | Feature store skew check, 500 users + 500 movies | 0 mismatches | PASS |
| TC-OP03 | F4 | Search quality on the real index | Self-retrieval >= 70 % | PASS (96.2 %) |
| TC-OP04 | F8 | Canary of a better model (v2, v3, v4) | Promoted | PASS |
| TC-OP05 | F8 | Forced failing canary (v5) | Rolled back, v4 keeps serving | PASS |
| TC-OP06 | N2 | Canary of a slower model (v6, before the fix) | Rolled back on latency even though hit-rate was better | PASS |
| TC-OP07 | F8 | retry-canary v6 after the threading fix | Promoted, p95 32 ms vs limit 60 ms | PASS |
| TC-OP08 | N5 | `make keys-check`, `make backup`, `make backup-verify` | Key OK; backup verified end to end | PASS |
| TC-OP09 | F9 | `make revert-champion` on the real registry, v6 -> v4 -> v6 | Older version serves, no downtime | PASS (1 min 24 s and 1 min 18 s; v6 champion again) |
| TC-OP10 | - | `dvc repro eda` on MovieLens 25M | `docs/eda.md` and 5 plots regenerated from all 25M ratings | PASS (25,000,095 ratings in 38 s) |
| TC-OP11 | F10 | `dvc repro explain` on the v6 re-ranker | Importance for all 11 features, logged to MLflow, shown in the console; no new model version | PASS (2,301 users; top: movie_log_recent) |
| TC-OP12 | - | `make backup` then `make restore` on the real data | Backup verified; restored into a separate folder, live data untouched | PASS (490 files, 653 MB) |
