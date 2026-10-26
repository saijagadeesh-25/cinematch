"""Pytest fixtures for the pipeline tests. Test data lives in cm_fixtures.py."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from cinematch.security.crypto import Keyring
from cinematch.utils.config import get_spark
from cm_fixtures import make_params, make_raw

# stages the tests start as `python -m cinematch...` must import this checkout's code
# (pyproject's pytest `pythonpath` only covers the test process itself)
_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in os.environ.get("PYTHONPATH", "").split(os.pathsep):
    os.environ["PYTHONPATH"] = os.pathsep.join(
        p for p in (_SRC, os.environ.get("PYTHONPATH")) if p)  # fmt: skip


@pytest.fixture(scope="session", autouse=True)
def test_keyring(tmp_path_factory):
    """A throwaway keyring for the whole run - tests never touch secrets/keyring.json.
    Set in os.environ, so stages started as subprocesses use it too."""
    path = tmp_path_factory.mktemp("secrets") / "keyring.json"
    ring = Keyring.create(path)
    old = os.environ.get("CINEMATCH_KEYRING")
    os.environ["CINEMATCH_KEYRING"] = str(path)
    yield ring
    if old is None:
        os.environ.pop("CINEMATCH_KEYRING", None)
    else:
        os.environ["CINEMATCH_KEYRING"] = old


@pytest.fixture(scope="session")
def spark():
    session = get_spark(
        "cinematch-tests",
        {"master": "local[2]", "driver_memory": "1g", "shuffle_partitions": 4, "timezone": "UTC"},
    )
    yield session
    session.stop()


@pytest.fixture()
def workdir(tmp_path):
    make_raw(tmp_path)
    return tmp_path


@pytest.fixture()
def params(workdir):
    return make_params(workdir)
