# CineMatch - one-word commands. Run `make` or `make help` to list them.
# Uses the active Python (conda activate cinematch first); override with `make PY=...`.

PY ?= python
CI := $(PY) scripts/ci/ci.py
export SPARK_LOCAL_IP ?= 127.0.0.1
export DVC_PAGER ?= cat

.DEFAULT_GOAL := help
.PHONY: help dev-deps hooks unhooks lint test configs dags pipeline-check ci ci-fast \
        up down status repro replay keys keys-rotate keys-check need-keys \
        backup backup-verify backup-list restore features features-rebuild features-status \
        features-push revert-champion retry-canary

help:  ## list the commands
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS = ":.*?## "}; {printf "  make %-15s %s\n", $$1, $$2}'

# ------------------------------------------------------------------ CI
dev-deps:  ## install the test / lint tools into the active env
	$(PY) -m pip install -q pytest flake8 "pytest-cov==7.1.0"

hooks:  ## install the git pre-push hook (CI runs before every push)
	git config core.hooksPath scripts/git-hooks
	@echo "pre-push hook installed: every 'git push' now runs lint + tests + config checks"

unhooks:  ## remove the git hook again
	git config --unset core.hooksPath || true

lint:  ## flake8 over all Python code
	$(CI) lint

test:  ## all unit + integration + UI tests, with coverage (reports/ci/coverage.json)
	$(CI) test

configs:  ## Prometheus/Alertmanager configs, alert rule tests, compose, dvc.yaml
	$(CI) configs

dags:  ## Airflow DAGs import cleanly (uses the cinematch-airflow env)
	$(CI) dags

pipeline-check:  ## run ALL DVC stages on a tiny synthetic dataset (~3-5 min)
	$(PY) scripts/ci/pipeline_check.py

ci-fast:  ## lint + test + configs + dags (the hook adds pipeline-check when needed)
	$(CI) lint test configs dags

ci:  ## everything, including the full pipeline check -> reports/ci/ci_report.json
	$(CI) all

# ------------------------------------------------------------------ daily use
up: need-keys  ## start all services (docker compose)
	docker compose up -d

down:  ## stop all services (data is kept)
	docker compose stop

status:  ## service health + pipeline status
	docker compose ps --format "table {{.Service}}\t{{.Status}}"
	$(PY) -m dvc status

repro:  ## run the DVC pipeline (only changed stages)
	$(PY) -m dvc repro

replay:  ## replay the next week of traffic (monitoring)
	$(PY) -m cinematch.monitoring.replay --next

# ------------------------------------------------------------------ security (Phase 9)
KEYRING ?= $(or $(CINEMATCH_KEYRING),secrets/keyring.json)

keys:  ## create the encryption keyring secrets/keyring.json (once; no-op if it exists)
	$(PY) -m cinematch.security.keys init

keys-rotate:  ## new key for new files (old keys stay, so old models/backups still open)
	$(PY) -m cinematch.security.keys rotate

keys-check:  ## keyring loads, is private (600) and encrypts/decrypts correctly
	$(PY) -m cinematch.security.keys check

need-keys:
	@test -f "$(KEYRING)" || { echo "no keyring at $(KEYRING) - run 'make keys' first" \
	  "(or restore your saved copy of keyring.json there)"; exit 1; }

backup:  ## encrypted backup of MLflow, app DB, monitoring state (+ verify, + prune)
	$(PY) -m cinematch.security.backup create
	$(PY) -m cinematch.security.backup prune

backup-verify:  ## decrypt the newest backup end to end and check it against its manifest
	$(PY) -m cinematch.security.backup verify latest

backup-list:  ## list the backups
	$(PY) -m cinematch.security.backup list

restore:  ## restore the newest backup into restore/<name>/ (live data is not touched)
	$(PY) -m cinematch.security.backup restore latest

# ------------------------------------------------------------------ feature store (Phase 2)
features:  ## build the offline features and load the Feast online store (if out of date)
	$(PY) -m dvc repro feature_store

features-rebuild:  ## reload the online store even if DVC says up to date (e.g. after deleting it)
	$(PY) -m dvc repro --force --single-item feature_store

features-status:  ## snapshot date, last weekly push, lag behind the replay, last skew check
	$(PY) -m cinematch.features.store status

features-push:  ## push one replayed week to the online store: make features-push WEEK=2019-03-18
	@test -n "$(WEEK)" || { echo "usage: make features-push WEEK=YYYY-MM-DD"; exit 1; }
	$(PY) -m cinematch.features.store push-week $(WEEK)

# ------------------------------------------------------------------ operations
revert-champion:  ## put an older model back in production: make revert-champion [TO=3] [REASON=...]
	$(PY) -m cinematch.retrain.cycle revert-champion $(if $(TO),--to $(TO)) \
	  --reason "$(or $(REASON),manual revert)"

retry-canary:  ## canary a registered version again without retraining: make retry-canary TO=6
	@test -n "$(TO)" || { echo "usage: make retry-canary TO=VERSION"; exit 1; }
	$(PY) -m cinematch.retrain.cycle retry-canary --to $(TO) --reason "$(or $(REASON),canary retry)"
