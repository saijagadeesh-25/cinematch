#!/usr/bin/env bash
# Serve the registered model over REST with MLflow (no Spark needed).
#   ./scripts/serve_model.sh            -> champion on port 5001
#   ./scripts/serve_model.sh challenger 5002
set -euo pipefail
ALIAS="${1:-champion}"
PORT="${2:-5001}"
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://127.0.0.1:5000}"
echo "serving models:/cinematch-recommender@${ALIAS} on http://127.0.0.1:${PORT}"
exec mlflow models serve -m "models:/cinematch-recommender@${ALIAS}" \
  --host 127.0.0.1 --port "${PORT}" --env-manager local
