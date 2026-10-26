"""Backend test fixtures: a tiny serving store and a fake model server (httpx MockTransport)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.embedding import HashEmbedder  # noqa: E402
from app.model_client import ModelClient  # noqa: E402
from app.search import SemanticSearch  # noqa: E402

MOVIES = [
    (1, "Toy Story", 1995, ["Adventure", "Animation"], "Toys come alive.", "/toy.jpg", 500, 3.9),
    (2, "Jumanji", 1995, ["Adventure", "Fantasy"], None, None, 300, 3.2),
    (260, "Star Wars: Episode IV - A New Hope", 1977, ["Action", "Sci-Fi"], "A farm boy...",
     None, 900, 4.1),
    (1196, "Star Wars: Episode V - The Empire Strikes Back", 1980, ["Action", "Sci-Fi"], None,
     None, 850, 4.2),
    (318, "Shawshank Redemption, The", 1994, ["Crime", "Drama"], "Two imprisoned men...", None,
     1000, 4.4),
]  # fmt: skip
HISTORY = {7: {1: 4.0, 2: 3.5}, 42: {318: 5.0}}


def write_store(serving: Path) -> None:
    serving.mkdir(parents=True, exist_ok=True)
    cols = ["movieId", "title", "year", "genres", "overview", "poster_path", "n_ratings",
            "avg_rating"]  # fmt: skip
    pd.DataFrame(MOVIES, columns=cols).to_parquet(serving / "movies.parquet", index=False)
    users = sorted(HISTORY)
    indptr, movies, stars = [0], [], []
    for u in users:
        for m, r in HISTORY[u].items():
            movies.append(m)
            stars.append(int(r * 2))
        indptr.append(len(movies))
    np.savez(serving / "user_history.npz", user_ids=np.array(users), indptr=np.array(indptr),
             movie_ids=np.array(movies, dtype=np.int32),
             ratings_x2=np.array(stars, np.uint8))  # fmt: skip


class FakeModelServer:
    """Behaves like `mlflow models serve` for our pyfunc; records what it was sent."""

    def __init__(self):
        self.requests: list[dict] = []
        self.down = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("connection refused", request=request)
        if request.url.path == "/ping":
            return httpx.Response(200, text="\n")
        record = json.loads(request.content)["dataframe_records"][0]
        self.requests.append(record)
        ratings = json.loads(record["ratings_json"] or "{}")
        if any(float(r) > 5 for r in ratings.values()):
            trace = "Traceback...\ncinematch.serve.recommender.BadRequestError: rating too high"
            return httpx.Response(400, json={"error_code": "BAD_REQUEST", "stack_trace": trace})
        exclude = set(json.loads(record["exclude_json"]))
        exclude |= {int(m) for m in ratings}
        if ratings:
            strategy = "fold_in"
        elif record["user_id"] in HISTORY:
            strategy = "als"
        else:
            strategy = "popularity"
        ids = [m for m in (318, 260, 1196, 1, 2, 99999) if m not in exclude][: record["k"]]
        pred = {"strategy": strategy, "movie_ids": ids, "scores": [1.0 / (i + 1) for i in
                range(len(ids))], "ratings_used": len(ratings)}  # fmt: skip
        return httpx.Response(200, json={"predictions": [pred]})


@pytest.fixture()
def fake_model():
    return FakeModelServer()


@pytest.fixture()
def settings(tmp_path):
    repo = tmp_path / "repo"
    write_store(repo / "data" / "serving")
    (repo / "reports").mkdir(parents=True)
    return Settings(
        model_url="http://model:5001",
        mlflow_url="http://127.0.0.1:9",  # nothing listens here -> "unavailable"
        alertmanager_url="http://127.0.0.1:9",  # never hit a real Alertmanager from tests
        qdrant_url=":memory:",
        search_model="hash:64",
        repo_dir=repo,
        serving_dir=repo / "data" / "serving",
        app_db=tmp_path / "app.db",
    )


def index_movies(embedder, alias: str = "movies"):
    """In-memory Qdrant holding the test catalogue, like the search_index stage builds it."""
    from qdrant_client import QdrantClient, models

    qc = QdrantClient(":memory:")
    qc.create_collection("movies_test", vectors_config=models.VectorParams(
        size=embedder.dim, distance=models.Distance.COSINE))  # fmt: skip
    texts = [f"{t} ({y}). Genres: {', '.join(g)}. {o or ''}" for _, t, y, g, o, *_ in MOVIES]
    qc.upsert("movies_test", points=models.Batch(
        ids=[m[0] for m in MOVIES], vectors=embedder.passages(texts).tolist(),
        payloads=[{"movie_id": m[0], "year": m[2], "genres": m[3]} for m in MOVIES]))  # fmt: skip
    create = models.CreateAlias(collection_name="movies_test", alias_name=alias)
    qc.update_collection_aliases(
        change_aliases_operations=[models.CreateAliasOperation(create_alias=create)])
    return qc


@pytest.fixture()
def search_engine(settings):
    embedder = HashEmbedder(64)
    return SemanticSearch(settings, client=index_movies(embedder), embedder=embedder)


@pytest.fixture()
def client(settings, fake_model, search_engine):
    model = ModelClient(settings, transport=httpx.MockTransport(fake_model))
    with TestClient(create_app(settings, model_client=model, search=search_engine)) as c:
        yield c
