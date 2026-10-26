"""The frontend's REST client turns every failure into a friendly ApiError."""

import sys
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api_client import Api, ApiError  # noqa: E402


class FakeResponse:
    def __init__(self, status, payload=None, text=""):
        self.status_code, self._payload, self.text = status, payload, text

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class FakeSession:
    def __init__(self, response=None, exc=None):
        self.response, self.exc, self.calls = response, exc, []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        if self.exc:
            raise self.exc
        return self.response


def test_success_returns_json_and_builds_url():
    session = FakeSession(FakeResponse(200, {"items": [], "total": 0}))
    assert Api("http://backend:8000/", session).search("toy", "Comedy", 5)["total"] == 0
    method, url, kwargs = session.calls[0]
    assert (method, url) == ("GET", "http://backend:8000/movies/search")
    assert kwargs["params"] == {"q": "toy", "limit": 5, "genre": "Comedy"}


def test_backend_error_message_is_passed_through():
    body = {"error": {"code": "not_found", "message": "user 5 not found", "request_id": "x"}}
    with pytest.raises(ApiError) as err:
        Api("http://b", FakeSession(FakeResponse(404, body))).user(5)
    assert err.value.status == 404 and err.value.message == "user 5 not found"


def test_model_down_gets_a_plain_language_prefix():
    body = {"error": {"code": "model_unavailable", "message": "not reachable"}}
    with pytest.raises(ApiError, match="temporarily unavailable"):
        Api("http://b", FakeSession(FakeResponse(503, body))).recommendations(1)


@pytest.mark.parametrize(
    "exc, text",
    [(requests.ConnectionError(), "not reachable"), (requests.Timeout(), "too long")],
)
def test_network_problems_become_friendly_errors(exc, text):
    with pytest.raises(ApiError, match=text):
        Api("http://b", FakeSession(exc=exc)).health()


def test_non_json_error_body():
    with pytest.raises(ApiError, match="Bad Gateway"):
        Api("http://b", FakeSession(FakeResponse(502, None, "Bad Gateway"))).health()


def test_delete_204_returns_none():
    assert Api("http://b", FakeSession(FakeResponse(204))).unrate(1, 2) is None


def test_session_token_is_sent_only_when_signed_in():
    session = FakeSession(FakeResponse(200, {"user_id": 10000001}))
    Api("http://b", session).me()
    assert "headers" not in session.calls[-1][2]
    Api("http://b", session, token="tok123").me()
    assert session.calls[-1][2]["headers"] == {"Authorization": "Bearer tok123"}
