# CineMatch - one-word commands. Run `make` or `make help` to list them.
# Uses the active Python (conda activate cinematch first); override with `make PY=...`.

PY ?= python
CI := $(PY) scripts/ci/ci.py
export SPARK_LOCAL_IP ?= 127.0.0.1
export DVC_PAGER ?= cat

.DEFAULT_GOAL := help
.PHONY: help dev-deps hooks unhooks lint test configs dags pipeline-check ci ci-fast \
        up down status repro replay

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
up:  ## start all services (docker compose)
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
