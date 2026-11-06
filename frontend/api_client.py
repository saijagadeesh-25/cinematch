"""Thin REST client for the CineMatch backend. The frontend's only link to the system."""

from __future__ import annotations

import os
from typing import Any

import requests

BACKEND_URL = os.environ.get("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT_S = float(os.environ.get("BACKEND_TIMEOUT_S", "10"))


class ApiError(Exception):
    """Something the user should see as a friendly message."""

    def __init__(self, message: str, status: int | None = None, code: str | None = None):
        super().__init__(message)
        self.message, self.status, self.code = message, status, code


class Api:
    def __init__(self, base_url: str = BACKEND_URL, session: requests.Session | None = None,
                 token: str | None = None):  # fmt: skip
        self.base = base_url.rstrip("/")
        self.http = session or requests.Session()
        self.token = token  # session token of the signed-in profile (sent on every call)

    def _call(self, method: str, path: str, **kwargs) -> Any:
        if self.token:
            kwargs.setdefault("headers", {})["Authorization"] = f"Bearer {self.token}"
        try:
            resp = self.http.request(method, f"{self.base}{path}", timeout=TIMEOUT_S, **kwargs)
        except requests.ConnectionError as exc:
            raise ApiError(
                "The CineMatch service is not reachable. Is the backend running?"
            ) from exc
        except requests.Timeout as exc:
            raise ApiError(
                "The CineMatch service took too long to answer. Please try again."
            ) from exc
        if resp.status_code == 204:
            return None
        if resp.status_code >= 400:
            try:
                err = resp.json()["error"]
                message, code = err["message"], err["code"]
            except (ValueError, KeyError, TypeError):
                message, code = resp.text[:200] or f"HTTP {resp.status_code}", None
            if resp.status_code == 503:
                message = (
                    "Recommendations are temporarily unavailable (model service down). " + message
                )
            raise ApiError(message, resp.status_code, code)
        return resp.json()

    # health / catalogue
    def health(self):
        return self._call("GET", "/health")

    def search(self, q: str = "", genre: str | None = None, limit: int = 20):
        params = {"q": q, "limit": limit}
        if genre:
            params["genre"] = genre
        return self._call("GET", "/movies/search", params=params)

    def semantic_search(self, q: str, genre: str | None = None, year_from: int | None = None,
                        year_to: int | None = None, limit: int = 10):  # fmt: skip
        params = {"q": q, "limit": limit, "genre": genre, "year_from": year_from,
                  "year_to": year_to}  # fmt: skip
        return self._call("GET", "/movies/semantic-search",
                          params={k: v for k, v in params.items() if v is not None})  # fmt: skip

    def similar(self, movie_id: int, limit: int = 10):
        return self._call("GET", f"/movies/{int(movie_id)}/similar", params={"limit": limit})

    def popular(self, limit: int = 20):
        return self._call("GET", "/movies/popular", params={"limit": limit})

    def genres(self):
        return self._call("GET", "/movies/genres")

    # users / ratings
    def create_user(self, name: str, pin: str):
        return self._call("POST", "/users", json={"name": name, "pin": pin})

    def login(self, user_id: int, pin: str):
        return self._call("POST", "/auth/login", json={"user_id": int(user_id), "pin": pin})

    def logout(self):
        return self._call("POST", "/auth/logout")

    def me(self):
        return self._call("GET", "/auth/me")

    def user(self, user_id: int):
        return self._call("GET", f"/users/{int(user_id)}")

    def user_features(self, user_id: int):
        return self._call("GET", f"/users/{int(user_id)}/features")

    def example_users(self):
        return self._call("GET", "/users/examples")

    def ratings(self, user_id: int):
        return self._call("GET", f"/users/{int(user_id)}/ratings")

    def rate(self, user_id: int, movie_id: int, rating: float):
        return self._call("PUT", f"/users/{int(user_id)}/ratings",
                          json={"movie_id": int(movie_id), "rating": float(rating)})  # fmt: skip

    def unrate(self, user_id: int, movie_id: int):
        return self._call("DELETE", f"/users/{int(user_id)}/ratings/{int(movie_id)}")

    def recommendations(self, user_id: int, k: int = 10):
        return self._call("GET", f"/users/{int(user_id)}/recommendations", params={"k": k})

    # pipeline console
    def pipeline_stages(self):
        return self._call("GET", "/pipeline/stages")

    def pipeline_runs(self, limit: int = 15):
        return self._call("GET", "/pipeline/runs", params={"limit": limit})

    def pipeline_monitoring(self, limit: int = 60):
        return self._call("GET", "/pipeline/monitoring", params={"limit": limit})

    def pipeline_alerts(self):
        return self._call("GET", "/pipeline/alerts")

    def pipeline_retraining(self, limit: int = 20):
        return self._call("GET", "/pipeline/retraining", params={"limit": limit})

    def pipeline_features(self):
        return self._call("GET", "/pipeline/features")

    def pipeline_models(self):
        return self._call("GET", "/pipeline/models")
