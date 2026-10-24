"""Semantic movie search: embed the query, ask Qdrant for the nearest movie vectors.

The backend only reads the alias (default "movies"), which the DVC stage search_index
points at a fully built collection - so a re-index is invisible to users. Everything
here degrades gracefully: if Qdrant is down, the alias is missing, or the index was
built with a different embedding model than the one in this image, search answers 503
(search_unavailable) and the rest of the API keeps working.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from app.config import Settings
from app.errors import NotFoundError, SearchUnavailableError
from app.metrics import SEARCH_QUERIES

log = logging.getLogger("cinematch.backend.search")


class SemanticSearch:
    def __init__(self, settings: Settings, client: Any = None, embedder: Any = None):
        self.settings = settings
        self._client = client
        self._embedder = embedder
        self.problem: str | None = None
        if self._embedder is None:
            try:
                from app.embedding import get_embedder

                self._embedder = get_embedder(settings.search_model)
            except Exception as exc:  # noqa: BLE001 - search is optional
                self.problem = f"embedding model {settings.search_model} not available: {exc}"
                log.warning(self.problem)
        index = self._index_report()
        if self._embedder and index.get("model") and index["model"] != self._embedder.model_name:
            self.problem = (f"index built with {index['model']} but the backend embeds "
                            f"queries with {self._embedder.model_name} - rebuild the image "
                            "or the index")  # fmt: skip
            log.warning(self.problem)

    @property
    def model_name(self) -> str:
        return self._embedder.model_name if self._embedder else self.settings.search_model

    def _index_report(self) -> dict[str, Any]:
        try:
            return json.loads((self.settings.reports_dir / "search_index.json").read_text())
        except (OSError, ValueError):
            return {}

    @property
    def client(self):
        if self._client is None:
            from qdrant_client import QdrantClient

            url = self.settings.qdrant_url
            self._client = (QdrantClient(":memory:") if url == ":memory:"
                            else QdrantClient(url=url, timeout=3))  # fmt: skip
        return self._client

    def ping(self) -> bool:
        if self.problem:
            return False
        try:
            aliases = self.client.get_aliases().aliases
        except Exception:  # noqa: BLE001
            return False
        return any(a.alias_name == self.settings.search_alias for a in aliases)

    def _filter(self, genre: str | None, year_from: int | None, year_to: int | None):
        from qdrant_client import models

        must = []
        if genre:
            must.append(models.FieldCondition(key="genres", match=models.MatchValue(value=genre)))
        if year_from is not None or year_to is not None:
            years = models.Range(gte=year_from, lte=year_to)
            must.append(models.FieldCondition(key="year", range=years))
        return models.Filter(must=must) if must else None

    def _query(self, kind: str, query, limit: int, flt) -> list[tuple[int, float]]:
        if self.problem:
            SEARCH_QUERIES.labels(kind, "unavailable").inc()
            raise SearchUnavailableError(self.problem)
        try:
            points = self.client.query_points(
                self.settings.search_alias, query=query, limit=limit, query_filter=flt,
                with_payload=False,
            ).points  # fmt: skip
        except Exception as exc:  # noqa: BLE001 - any client/transport error
            SEARCH_QUERIES.labels(kind, "unavailable").inc()
            if "not found" in str(exc).lower() and kind == "similar":
                raise NotFoundError("this movie is not in the search index") from exc
            log.warning("qdrant query failed: %s", exc)
            raise SearchUnavailableError(
                f"search index not reachable at {self.settings.qdrant_url} "
                f"(alias '{self.settings.search_alias}') - is Qdrant running and indexed?"
            ) from exc
        SEARCH_QUERIES.labels(kind, "ok").inc()
        return [(int(p.id), float(p.score)) for p in points]

    def search(self, text: str, limit: int, genre=None, year_from=None, year_to=None):
        start = time.perf_counter()
        vector = self._embedder.query(text).tolist() if self._embedder else None
        hits = self._query("text", vector, limit, self._filter(genre, year_from, year_to))
        return hits, (time.perf_counter() - start) * 1000

    def similar(self, movie_id: int, limit: int, genre=None):
        start = time.perf_counter()
        hits = self._query("similar", int(movie_id), limit, self._filter(genre, None, None))
        return [h for h in hits if h[0] != movie_id], (time.perf_counter() - start) * 1000
