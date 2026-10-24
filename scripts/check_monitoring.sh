#!/usr/bin/env bash
# Validate the monitoring configs and unit-test the alert rules, using the same image
# versions as docker-compose.yml (no local Prometheus install needed).
set -euo pipefail
cd "$(dirname "$0")/.."
PROM=prom/prometheus:v3.7.3
AM=prom/alertmanager:v0.29.0
run_promtool() { docker run --rm --entrypoint promtool -v "$PWD/monitoring/prometheus:/p:ro" -w /p "$PROM" "$@"; }

echo "== prometheus config";  docker run --rm --entrypoint promtool \
  -v "$PWD/monitoring/prometheus/prometheus.yml:/etc/prometheus/prometheus.yml:ro" \
  -v "$PWD/monitoring/prometheus/alert_rules.yml:/etc/prometheus/alert_rules.yml:ro" \
  "$PROM" check config /etc/prometheus/prometheus.yml
echo "== alert rules";        run_promtool check rules alert_rules.yml
echo "== alert rule tests";   run_promtool test rules alert_rules_test.yml
echo "== alertmanager config"; docker run --rm --entrypoint amtool \
  -v "$PWD/monitoring/alertmanager:/a:ro" "$AM" check-config /a/alertmanager.yml
echo "== grafana dashboard JSON"; python -c "import json; json.load(open('monitoring/grafana/dashboards/cinematch.json')); print('valid JSON')"
echo "all monitoring checks passed"
