"""DVC stage search_index - load the movie vectors into Qdrant, blue/green style.

    1. create collection  movies_<first 8 chars of the vectors' md5>   (new "green" copy)
    2. upsert all points  id = movieId, payload = title, year, genres, has_overview
    3. verify             point count + every point finds itself as its own top hit (sample)
    4. switch alias       movies -> new collection   (one atomic Qdrant operation)
    5. clean up           keep the previous collection for rollback, drop older ones

The backend only ever queries the alias, so re-indexing never shows users a half-filled
collection; rolling back is pointing the alias back (python -m cinematch.search.index
--rollback). The same collection name for the same vectors makes the stage idempotent.

Run:  python -m cinematch.search.index --params params.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

from cinematch.search.embed import vectors_path
from cinematch.utils.config import load_params, resolve_path, write_json
from cinematch.utils.logging_utils import get_logger

log = get_logger("cinematch.search_index")
PREFIX = "movies_"


def connect(url: str):
    """A Qdrant client for a URL (":memory:" gives an in-process instance for tests)."""
    from qdrant_client import QdrantClient

    if url == ":memory:":
        return QdrantClient(":memory:")
    return QdrantClient(url=url, timeout=60)


def file_md5(path) -> str:
    """MD5 of a file, used to name the collection after the vectors it holds."""
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def alias_target(client, alias: str) -> str | None:
    """Collection the alias points to, or None."""
    for a in client.get_aliases().aliases:
        if a.alias_name == alias:
            return a.collection_name
    return None


def payloads(movies: pd.DataFrame) -> list[dict[str, Any]]:
    """Per-movie payloads stored next to the vectors (title, year, genres) for filtering."""
    out = []
    for r in movies.itertuples(index=False):
        genres = [str(g) for g in (r.genres if r.genres is not None else [])
                  if g != "(no genres listed)"]  # fmt: skip
        out.append({
            "movie_id": int(r.movieId),
            "title": str(r.title),
            "year": int(r.year) if pd.notna(r.year) else None,
            "genres": genres,
            "has_overview": isinstance(r.overview, str) and bool(r.overview.strip()),
        })  # fmt: skip
    return out


def build(client, ids: np.ndarray, vectors: np.ndarray, movies: pd.DataFrame, name: str,
          batch: int = 1000) -> None:  # fmt: skip
    """Create a collection and upload all vectors and payloads in batches."""
    from qdrant_client import models

    if client.collection_exists(name):
        client.delete_collection(name)  # a half-built leftover from a crashed run
    client.create_collection(
        name,
        vectors_config=models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE),
    )
    client.create_payload_index(name, "genres", models.PayloadSchemaType.KEYWORD)
    client.create_payload_index(name, "year", models.PayloadSchemaType.INTEGER)
    meta = payloads(movies.set_index("movieId").loc[ids].reset_index())
    for start in range(0, len(ids), batch):
        sl = slice(start, start + batch)
        points = models.Batch(ids=[int(i) for i in ids[sl]], vectors=vectors[sl].tolist(),
                              payloads=meta[sl])  # fmt: skip
        client.upsert(name, wait=True, points=points)


def verify(client, name: str, ids: np.ndarray, vectors: np.ndarray, n: int = 50) -> dict:
    """Check the new collection: right number of points, and sampled movies find themselves."""
    count = client.count(name, exact=True).count
    if count != len(ids):
        raise RuntimeError(f"{name} holds {count} points, expected {len(ids)}")
    sample = np.random.default_rng(0).permutation(len(ids))[:n]
    found = 0
    for i in sample:
        hits = client.query_points(name, query=vectors[i].tolist(), limit=1).points
        # an identical vector (MovieLens has a few duplicate movies) also counts
        found += bool(hits) and (hits[0].id == int(ids[i]) or hits[0].score > 0.9999)
    if found < len(sample):
        raise RuntimeError(f"only {found}/{len(sample)} sampled vectors find themselves")
    return {"points": count, "self_hits": f"{found}/{len(sample)}"}


def switch_alias(client, alias: str, new: str) -> str | None:
    """Point the alias at the new collection in one step (blue/green); returns the old one."""
    from qdrant_client import models

    old = alias_target(client, alias)
    ops = []
    if old is not None:
        ops.append(models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias)))
    ops.append(models.CreateAliasOperation(
        create_alias=models.CreateAlias(collection_name=new, alias_name=alias)))  # fmt: skip
    client.update_collection_aliases(change_aliases_operations=ops)  # atomic
    return old


def cleanup(client, alias: str, current: str, previous: str | None, keep: int) -> list[str]:
    """Drop old movies_* collections, keeping the live one and `keep - 1` previous."""
    names = [c.name for c in client.get_collections().collections if c.name.startswith(PREFIX)]
    keepers = {current} | ({previous} if previous and keep > 1 else set())
    dropped = [n for n in names if n not in keepers]
    for n in dropped:
        client.delete_collection(n)
    return dropped


def run(params: dict[str, Any], client=None) -> dict[str, Any]:
    """The search_index stage: build a new collection, verify it, switch the alias, drop old
    collections.
    """
    scfg = params["search"]
    alias = scfg.get("alias", "movies")
    path = vectors_path(params)
    data = np.load(path)
    ids, vectors = data["movie_ids"], data["vectors"].astype(np.float32)
    model = str(data["model"])
    movies = pd.read_parquet(
        resolve_path(params["paths"]["processed_dir"]) / "movies.parquet",
        columns=["movieId", "title", "year", "genres", "overview"],
    )
    client = client or connect(scfg.get("qdrant_url", "http://127.0.0.1:6333"))
    name = PREFIX + file_md5(path)[:8]

    start = time.perf_counter()
    if alias_target(client, alias) == name and client.count(name).count == len(ids):
        log.info("alias %s already points at %s with all %d points - nothing to do",
                 alias, name, len(ids))  # fmt: skip
        previous, checks, dropped = None, {"points": len(ids), "self_hits": "skipped"}, []
    else:
        build(client, ids, vectors, movies, name)
        checks = verify(client, name, ids, vectors)
        previous = switch_alias(client, alias, name)
        dropped = cleanup(client, alias, name, previous, int(scfg.get("keep_collections", 2)))
        log.info("alias %s: %s -> %s (%d points, self hits %s); dropped %s", alias, previous,
                 name, checks["points"], checks["self_hits"], dropped or "none")  # fmt: skip
    seconds = time.perf_counter() - start
    out = {"alias": alias, "collection": name, "previous_collection": previous,
           "model": model, "dim": int(vectors.shape[1]), **checks,
           "dropped": dropped, "seconds": round(seconds, 1),
           "points_per_second": round(len(ids) / seconds, 1) if seconds else 0.0}  # fmt: skip
    write_json(resolve_path(params["paths"]["reports_dir"]) / "search_index.json", out)
    return out


def rollback(params: dict[str, Any], client=None) -> str:
    """Point the alias back at the previous collection recorded in search_index.json."""
    import json

    report = json.loads((resolve_path(params["paths"]["reports_dir"])
                         / "search_index.json").read_text())  # fmt: skip
    previous = report.get("previous_collection")
    client = client or connect(params["search"].get("qdrant_url", "http://127.0.0.1:6333"))
    if not previous or not client.collection_exists(previous):
        raise RuntimeError("no previous collection to roll back to")
    switch_alias(client, report["alias"], previous)
    log.info("alias %s rolled back to %s", report["alias"], previous)
    return previous


def main(argv: list[str] | None = None) -> int:
    """CLI: build the index, or --rollback to the previous collection; returns the exit code."""
    parser = argparse.ArgumentParser(description="Load movie vectors into Qdrant")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--rollback", action="store_true", help="alias -> previous collection")
    args = parser.parse_args(argv)
    try:
        params = load_params(args.params)
        rollback(params) if args.rollback else run(params)
    except Exception:  # noqa: BLE001
        log.exception("search_index stage failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
