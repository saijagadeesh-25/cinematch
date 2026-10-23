"""Pytest fixtures for the pipeline tests. Test data lives in cm_fixtures.py."""

from __future__ import annotations

import pytest

from cinematch.utils.config import get_spark
from cm_fixtures import make_params, make_raw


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
