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
    """Client for the backend REST API - the only way the frontend talks to the rest of the system.

    Each method is one endpoint (see the LLD, section 5). Errors come back as ApiError with the
    backend's error code and message; the session token is sent when signed in.
    """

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
        """GET /health - state of the backend and its dependencies."""
        return self._call("GET", "/health")

    def search(self, q: str = "", genre: str | None = None, limit: int = 20):
        """GET /movies/search - movies by title, optionally in one genre."""
        params = {"q": q, "limit": limit}
        if genre:
            params["genre"] = genre
        return self._call("GET", "/movies/search", params=params)

    def semantic_search(self, q: str, genre: str | None = None, year_from: int | None = None,
                        year_to: int | None = None, limit: int = 10):  # fmt: skip
        """GET /movies/semantic-search - movies by description, with optional genre and year
        filters.
        """
        params = {"q": q, "limit": limit, "genre": genre, "year_from": year_from,
                  "year_to": year_to}  # fmt: skip
        return self._call("GET", "/movies/semantic-search",
                          params={k: v for k, v in params.items() if v is not None})  # fmt: skip

    def similar(self, movie_id: int, limit: int = 10):
        """GET /movies/{id}/similar - movies with a similar plot."""
        return self._call("GET", f"/movies/{int(movie_id)}/similar", params={"limit": limit})

    def popular(self, limit: int = 20):
        """GET /movies/popular - the most-rated movies."""
        return self._call("GET", "/movies/popular", params={"limit": limit})

    def genres(self):
        """GET /movies/genres - all genre names."""
        return self._call("GET", "/movies/genres")

    # users / ratings
    def create_user(self, name: str, pin: str):
        """POST /users - create a profile; returns a signed-in session."""
        return self._call("POST", "/users", json={"name": name, "pin": pin})

    def login(self, user_id: int, pin: str):
        """POST /auth/login - sign in with profile number and PIN."""
        return self._call("POST", "/auth/login", json={"user_id": int(user_id), "pin": pin})

    def logout(self):
        """POST /auth/logout - end the current session."""
        return self._call("POST", "/auth/logout")

    def me(self):
        """GET /auth/me - the profile of the current session."""
        return self._call("GET", "/auth/me")

    def user(self, user_id: int):
        """GET /users/{id} - one profile."""
        return self._call("GET", f"/users/{int(user_id)}")

    def user_features(self, user_id: int):
        """GET /users/{id}/features - taste summary of a profile."""
        return self._call("GET", f"/users/{int(user_id)}/features")

    def example_users(self):
        """GET /users/examples - MovieLens demo user ids."""
        return self._call("GET", "/users/examples")

    def ratings(self, user_id: int):
        """GET /users/{id}/ratings - the profile's ratings."""
        return self._call("GET", f"/users/{int(user_id)}/ratings")

    def rate(self, user_id: int, movie_id: int, rating: float):
        """PUT /users/{id}/ratings - save or change a rating."""
        return self._call("PUT", f"/users/{int(user_id)}/ratings",
                          json={"movie_id": int(movie_id), "rating": float(rating)})  # fmt: skip

    def unrate(self, user_id: int, movie_id: int):
        """DELETE /users/{id}/ratings/{movie} - remove a rating."""
        return self._call("DELETE", f"/users/{int(user_id)}/ratings/{int(movie_id)}")

    def recommendations(self, user_id: int, k: int = 10):
        """GET /users/{id}/recommendations - top-k movies for the user."""
        return self._call("GET", f"/users/{int(user_id)}/recommendations", params={"k": k})

    # pipeline console
    def pipeline_stages(self):
        """GET /pipeline/stages - DVC stage status, metrics and checks."""
        return self._call("GET", "/pipeline/stages")

    def pipeline_runs(self, limit: int = 15):
        """GET /pipeline/runs - recent MLflow runs."""
        return self._call("GET", "/pipeline/runs", params={"limit": limit})

    def pipeline_monitoring(self, limit: int = 60):
        """GET /pipeline/monitoring - weekly replay history (drift, hit-rate)."""
        return self._call("GET", "/pipeline/monitoring", params={"limit": limit})

    def pipeline_alerts(self):
        """GET /pipeline/alerts - alerts firing in Alertmanager."""
        return self._call("GET", "/pipeline/alerts")

    def pipeline_retraining(self, limit: int = 20):
        """GET /pipeline/retraining - retrain decisions and canary history."""
        return self._call("GET", "/pipeline/retraining", params={"limit": limit})

    def pipeline_features(self):
        """GET /pipeline/features - feature store state and lag."""
        return self._call("GET", "/pipeline/features")

    def pipeline_models(self):
        """GET /pipeline/models - registered model versions and aliases."""
        return self._call("GET", "/pipeline/models")
