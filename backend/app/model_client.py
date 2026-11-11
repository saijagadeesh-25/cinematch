"""REST client for the MLflow model server(s).

The backend never imports the model: it only sends JSON to `mlflow models serve`
(POST /invocations), so model and API are independent services. With a canary
configured, CANARY_WEIGHT of the traffic goes to the canary server instead.
"""

from __future__ import annotations

import json
import logging
import random
import time
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import Settings
from app.errors import BadRequestError, ModelUnavailableError
from app.metrics import MODEL_ERRORS, MODEL_LATENCY

log = logging.getLogger("cinematch.backend.model")


@dataclass
class ModelAnswer:
    """What the model server answered for one request, and which variant answered."""
    strategy: str
    movie_ids: list[int]
    scores: list[float]
    ratings_used: int
    variant: str


class ModelClient:
    """Calls the MLflow model server(s) over REST and splits traffic between champion and canary."""

    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None):
        self.settings = settings
        self._http = httpx.Client(timeout=settings.model_timeout_s, transport=transport)
        self._rng = random.Random()

    def close(self) -> None:
        """Close the HTTP connection pool."""
        self._http.close()

    def _pick(self) -> tuple[str, str]:
        s = self.settings
        if s.canary_model_url and s.canary_weight > 0 and self._rng.random() < s.canary_weight:
            return "canary", s.canary_model_url
        return "stable", s.model_url

    def ping(self, variant: str = "stable") -> bool:
        """True when the given model server (stable or canary) answers /ping."""
        url = self.settings.canary_model_url if variant == "canary" else self.settings.model_url
        if not url:
            return False
        try:
            return self._http.get(f"{url}/ping", timeout=2).status_code == 200
        except httpx.HTTPError:
            return False

    def recommend(
        self,
        user_id: int | None,
        ratings: dict[int, float] | None,
        exclude: list[int],
        k: int,
    ) -> ModelAnswer:
        """Ask a model server for k movies.

        Sends one row (user_id, ratings_json, exclude_json, k) to /invocations. Any failure (down,
        timeout, bad answer) raises ModelUnavailableError, which the API returns as 503.
        """
        variant, url = self._pick()
        record = {
            "user_id": int(user_id) if user_id is not None else -1,
            "ratings_json": json.dumps({str(m): float(r) for m, r in (ratings or {}).items()}),
            "exclude_json": json.dumps([int(m) for m in exclude]),
            "k": int(k),
        }
        start = time.perf_counter()
        try:
            resp = self._post(url, {"dataframe_records": [record]})
        finally:
            MODEL_LATENCY.labels(variant).observe(time.perf_counter() - start)

        if resp.status_code == 400:
            MODEL_ERRORS.labels(variant, "bad_request").inc()
            raise BadRequestError(_model_error_message(resp))
        if resp.status_code != 200:
            MODEL_ERRORS.labels(variant, f"http_{resp.status_code}").inc()
            raise ModelUnavailableError(f"model server answered HTTP {resp.status_code}")
        try:
            pred = resp.json()["predictions"][0]
            return ModelAnswer(
                strategy=str(pred["strategy"]),
                movie_ids=[int(m) for m in pred["movie_ids"]],
                scores=[float(s) for s in pred["scores"]],
                ratings_used=int(pred.get("ratings_used", 0)),
                variant=variant,
            )
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            MODEL_ERRORS.labels(variant, "bad_response").inc()
            raise ModelUnavailableError(f"unexpected model server response: {exc}") from exc

    def _post(self, url: str, payload: dict[str, Any]) -> httpx.Response:
        """One retry on connection problems (e.g. model server just restarted)."""
        last: Exception | None = None
        for attempt in range(2):
            try:
                return self._http.post(f"{url}/invocations", json=payload)
            except (httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError) as exc:
                last = exc
                log.warning("model server %s unreachable (attempt %d): %s", url, attempt + 1, exc)
                time.sleep(0.2)
        MODEL_ERRORS.labels("stable" if url == self.settings.model_url else "canary",
                            "unreachable").inc()  # fmt: skip
        raise ModelUnavailableError(f"model server not reachable at {url}: {last}")


def _model_error_message(resp: httpx.Response) -> str:
    """MLflow puts our BadRequestError text on the last line of its stack trace."""
    try:
        body = resp.json()
        trace = body.get("stack_trace") or ""
        for line in reversed(trace.strip().splitlines()):
            if "Error:" in line:
                return line.split("Error:", 1)[1].strip()
        return body.get("message", "invalid request")
    except ValueError:
        return "invalid request"
