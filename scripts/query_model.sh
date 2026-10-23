#!/usr/bin/env bash
# Example requests against `mlflow models serve` (see scripts/serve_model.sh).
set -euo pipefail
URL="http://127.0.0.1:${1:-5001}"

echo "--- health";            curl -s "$URL/ping"; echo
echo "--- known user (ALS)"
curl -s -X POST "$URL/invocations" -H 'Content-Type: application/json' \
  -d '{"dataframe_records": [{"user_id": 1, "k": 5}]}'; echo
echo "--- new user who rated a few movies (fold-in)"
curl -s -X POST "$URL/invocations" -H 'Content-Type: application/json' \
  -d '{"dataframe_records": [{"user_id": -1, "ratings_json": "{\"260\": 5, \"1196\": 5, \"2571\": 4.5}", "k": 5}]}'; echo
echo "--- unknown user, no ratings (popularity)"
curl -s -X POST "$URL/invocations" -H 'Content-Type: application/json' \
  -d '{"dataframe_records": [{"user_id": -1, "k": 5}]}'; echo
echo "--- bad request (rating out of range) -> error"
curl -s -X POST "$URL/invocations" -H 'Content-Type: application/json' \
  -d '{"dataframe_records": [{"ratings_json": "{\"1\": 9}"}]}'; echo
