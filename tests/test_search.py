"""Phase 5: movie documents, embedder, embed_movies and search_index stages (in-memory Qdrant)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cinematch.search import embed, embedder, index

ROOT = Path(__file__).resolve().parents[1]

MOVIES = pd.DataFrame(
    {
        "movieId": [1, 2, 3, 4, 5, 6],
        "title": ["Toy Story", "Alien", "Heat", "Amelie", "Lassie", "Untitled"],
        "year": [1995, 1979, 1995, 2001, None, 2010],
        "genres": [["Animation", "Children"], ["Horror", "Sci-Fi"], ["Crime", "Thriller"],
                   ["Comedy", "Romance"], ["Children"], ["(no genres listed)"]],
        "overview": ["toys come alive when their owner leaves the room and go on an adventure",
                     "the crew of a space ship meets a deadly alien creature on a distant moon",
                     "a professional thief plans one last bank heist while a detective hunts him",
                     "a shy waitress in paris secretly changes the lives of people around her",
                     "a loyal collie travels hundreds of miles to find her way back home",
                     None],
    }
)  # fmt: skip


@pytest.fixture()
def params(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:9")  # never the real server
    processed = tmp_path / "processed"
    processed.mkdir()
    MOVIES.to_parquet(processed / "movies.parquet", index=False)
    return {
        "paths": {"processed_dir": str(processed), "reports_dir": str(tmp_path / "reports")},
        "search": {"model": "hash:128", "batch_size": 4, "eval_sample": 10,
                   "min_self_retrieval": 0.8, "seed": 1, "alias": "movies",
                   "keep_collections": 2, "vectors": str(tmp_path / "vectors.npz"),
                   "qdrant_url": ":memory:"},
    }  # fmt: skip


def test_document_text():
    text = embed.document("Heat", 1995, ["Crime"], " A heist. ")
    assert text == "Heat (1995). Genres: Crime. A heist."
    assert embed.document("Lassie", None, [], None) == "Lassie"
    assert embed.document("X", 2010.0, ["(no genres listed)"], "") == "X (2010)"


def test_hash_embedder_is_deterministic_and_normalised():
    e = embedder.get_embedder("hash:32")
    a, b = e.passages(["space ship alien", "space ship alien"]), e.query("space ship alien")
    assert a.shape == (2, 32) and np.allclose(a[0], a[1]) and np.allclose(a[0], b)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0)


def test_backend_embedding_module_is_the_same_code():
    """The backend image can't import the cinematch package, so it carries a copy."""
    src = (ROOT / "src/cinematch/search/embedder.py").read_text().splitlines()[1:]
    copy = (ROOT / "backend/app/embedding.py").read_text().splitlines()[1:]
    assert src == copy, "backend/app/embedding.py drifted from src/cinematch/search/embedder.py"


def test_embed_stage_writes_vectors_and_checks_quality(params):
    m = embed.run(params)
    data = np.load(params["search"]["vectors"])
    assert data["vectors"].shape == (6, 128) and str(data["model"]) == "hash:128"
    assert data["movie_ids"].tolist() == [1, 2, 3, 4, 5, 6]
    assert m["self_retrieval_at_1"] == 1.0 and m["passed"] and m["movies_with_overview"] == 5
    saved = json.loads((Path(params["paths"]["reports_dir"]) / "embed_metrics.json").read_text())
    assert saved["movies"] == 6 and 0 <= saved["genre_overlap_at_10"] <= 1


def test_embed_stage_fails_on_broken_embeddings(params, monkeypatch):
    class Constant(embedder.HashEmbedder):  # every text gets the same vector
        def _one(self, text):
            return np.ones(self.dim, dtype=np.float32)

    monkeypatch.setattr(embed, "get_embedder", lambda name: Constant(16))
    with pytest.raises(RuntimeError, match="self-retrieval"):
        embed.run(params)


def test_index_blue_green_idempotent_and_rollback(params):
    embed.run(params)
    client = index.connect(":memory:")
    first = index.run(params, client)
    assert first["points"] == 6 and first["self_hits"] == "6/6"
    assert index.alias_target(client, "movies") == first["collection"]

    hits = client.query_points("movies", query=embedder.HashEmbedder(128).query("alien space ship"),
                               limit=1, with_payload=True).points  # fmt: skip
    assert hits[0].id == 2 and hits[0].payload["genres"] == ["Horror", "Sci-Fi"]
    assert client.retrieve("movies", [6], with_payload=True)[0].payload["genres"] == []

    again = index.run(params, client)  # same vectors -> nothing to do
    assert again["collection"] == first["collection"] and again["self_hits"] == "skipped"

    params["search"]["model"] = "hash:64"  # new embeddings -> new collection, alias switches
    embed.run(params)
    second = index.run(params, client)
    assert second["collection"] != first["collection"]
    assert second["previous_collection"] == first["collection"]
    assert index.alias_target(client, "movies") == second["collection"]
    assert index.rollback(params, client) == first["collection"]
    assert index.alias_target(client, "movies") == first["collection"]


def test_cleanup_keeps_live_and_previous(params):
    from qdrant_client import models

    client = index.connect(":memory:")
    for name in ("movies_a", "movies_b", "movies_c", "other"):
        client.create_collection(name, vectors_config=models.VectorParams(
            size=2, distance=models.Distance.COSINE))  # fmt: skip
    dropped = index.cleanup(client, "movies", "movies_c", "movies_b", keep=2)
    left = {c.name for c in client.get_collections().collections}
    assert dropped == ["movies_a"] and left == {"movies_b", "movies_c", "other"}
