"""MLflow pyfunc wrapper around the Spark-free Recommender.

Input: one row per request, all columns optional
  user_id       long    known MovieLens userId
  ratings_json  string  JSON object {"movieId": rating, ...} (e.g. from the web app)
  exclude_json  string  JSON list of movieIds never to recommend (already watched)
  k             long    how many movies to return (default 10, capped at max_k)

Output: one row per request with strategy, movie_ids, scores, ratings_used.

Example request to `mlflow models serve`:
  curl -X POST localhost:5001/invocations -H 'Content-Type: application/json' \
       -d '{"dataframe_records": [{"user_id": 1, "k": 5}]}'
"""

from __future__ import annotations

import json
import math
from typing import Any

import mlflow.pyfunc
import pandas as pd
from mlflow.models import ModelSignature
from mlflow.types.schema import ColSpec, Schema

from cinematch.serve.recommender import (
    BadRequestError,
    Recommender,
    RecommenderConfig,
)

INPUT_SCHEMA = Schema(
    [
        ColSpec("long", "user_id", required=False),
        ColSpec("string", "ratings_json", required=False),
        ColSpec("string", "exclude_json", required=False),
        ColSpec("long", "k", required=False),
    ]
)
SIGNATURE = ModelSignature(inputs=INPUT_SCHEMA)


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _opt_int(value: Any, name: str) -> int | None:
    if _missing(value):
        return None
    try:
        as_float = float(value)
    except (TypeError, ValueError) as exc:
        raise BadRequestError(f"{name} must be an integer, got {value!r}") from exc
    if not as_float.is_integer():
        raise BadRequestError(f"{name} must be an integer, got {value!r}")
    return int(as_float)


def _json(value: Any, name: str, expected: type):
    if _missing(value) or value == "":
        return expected()
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError) as exc:
        raise BadRequestError(f"{name} is not valid JSON: {exc}") from exc
    if not isinstance(parsed, expected):
        raise BadRequestError(f"{name} must be a JSON {expected.__name__}")
    return parsed


class CineMatchModel(mlflow.pyfunc.PythonModel):
    """The MLflow pyfunc wrapper that `mlflow models serve` runs."""

    def load_context(self, context) -> None:
        """Load the factors, config and re-ranker from the model's artifacts (decrypting them)."""
        config = RecommenderConfig.from_json(context.artifacts["config"])
        self.recommender = Recommender(context.artifacts["factors"], config,
                                       context.artifacts.get("reranker"))  # fmt: skip

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        """One recommendation per input row (user_id, ratings_json, exclude_json, k)."""
        if not isinstance(model_input, pd.DataFrame):
            model_input = pd.DataFrame(model_input)
        rows = []
        for record in model_input.to_dict("records"):
            rec = self.recommender.recommend(
                user_id=_opt_int(record.get("user_id"), "user_id"),
                ratings=_json(record.get("ratings_json"), "ratings_json", dict),
                exclude=_json(record.get("exclude_json"), "exclude_json", list),
                k=_opt_int(record.get("k"), "k"),
            )
            rows.append(
                {
                    "strategy": rec.strategy,
                    "movie_ids": rec.movie_ids,
                    "scores": [round(s, 6) for s in rec.scores],
                    "ratings_used": rec.ratings_used,
                }
            )
        return pd.DataFrame(rows, columns=["strategy", "movie_ids", "scores", "ratings_used"])
