"""Recommendation logic: decide what to send to the model and enrich its answer.

MovieLens user, no new ratings   -> user_id (ALS vector), exclude their history
MovieLens user who rated in app  -> history + new ratings via fold-in
app profile with ratings         -> fold-in on their ratings
app profile with no ratings      -> popularity
"""

from __future__ import annotations

from typing import TypeVar

from app.catalog import Catalog, UserHistory
from app.errors import NotFoundError
from app.features import FeatureClient, live_user_features
from app.metrics import RECOMMENDATIONS
from app.model_client import ModelClient
from app.schemas import Movie, RecommendationResponse, RecommendedMovie, UserFeatures
from app.store import AppStore

M = TypeVar("M", bound=Movie)

EXPLANATIONS = {
    "als": "Personalised from your full rating history.",
    "fold_in": "Personalised from the {n} you rated.",
    "popularity": "Popular, highly rated movies - rate a few movies to personalise these.",
}


class RecommenderService:
    """The backend's business logic: users, recommendations and features, over the stores and the
    model.
    """

    def __init__(self, catalog: Catalog, history: UserHistory, store: AppStore, model: ModelClient,
                 features: FeatureClient | None = None):  # fmt: skip
        self.catalog = catalog
        self.history = history
        self.store = store
        self.model = model
        self.features = features

    def user_exists(self, user_id: int) -> bool:
        """True for an existing app profile or a MovieLens user with history."""
        if AppStore.is_app_user(user_id):
            return self.store.get_user(user_id) is not None
        return user_id in self.history

    def require_user(self, user_id: int) -> None:
        """Raise NotFoundError unless the user exists."""
        if not self.user_exists(user_id):
            raise NotFoundError(f"user {user_id} not found")

    def for_user(self, user_id: int, k: int) -> RecommendationResponse:
        """Top-k recommendations for a profile or a MovieLens user.

        App profiles send their app ratings (fold-in); MovieLens users send their id; both exclude
        everything already rated. Movie features from Feast are added to the answer.
        """
        self.require_user(user_id)
        new = {r["movie_id"]: r["rating"] for r in self.store.ratings(user_id)}
        if AppStore.is_app_user(user_id):
            answer = self.model.recommend(None, new, list(new), k)
        else:
            history = self.history.get(user_id)
            if new:
                merged = {**history, **new}
                answer = self.model.recommend(None, merged, list(merged), k)
            else:
                answer = self.model.recommend(user_id, None, list(history), k)
        return self._enrich(user_id, answer)

    def stateless(self, ratings: dict[int, float], exclude: list[int], k: int):
        """Recommendations from ratings given in the request, without a profile."""
        answer = self.model.recommend(None, ratings, list(set(exclude) | set(ratings)), k)
        return self._enrich(None, answer)

    def _enrich(self, user_id: int | None, answer) -> RecommendationResponse:
        movies = self.catalog.many(answer.movie_ids)
        items = []
        for rank, (movie_id, score) in enumerate(zip(answer.movie_ids, answer.scores), start=1):
            movie = movies.get(movie_id)
            if movie is None:  # model knows a movie the catalogue doesn't - skip, don't crash
                continue
            items.append(RecommendedMovie(**movie.model_dump(), rank=rank, score=round(score, 4)))
        items = self.with_features(items)
        RECOMMENDATIONS.labels(answer.strategy, answer.variant).inc()
        return RecommendationResponse(
            user_id=user_id,
            strategy=answer.strategy,
            explanation=_explain(answer.strategy, answer.ratings_used),
            ratings_used=answer.ratings_used,
            model_variant=answer.variant,
            items=items,
        )

    # ------------------------------------------------------------ features (Phase 2)

    def with_features(self, movies: list[M]) -> list[M]:
        """Movies with their online features filled in (one batched lookup)."""
        if not self.features or not movies:
            return movies
        found = self.features.movies([m.movie_id for m in movies])
        return [m.model_copy(update={
            "bayes_rating": f["movie_bayes_rating"],
            "ratings_recent": f["movie_ratings_recent"],
            "popularity_rank": f["movie_popularity_rank"],
        }) if (f := found.get(m.movie_id)) else m for m in movies]  # fmt: skip

    def user_features(self, user_id: int) -> UserFeatures:
        """Profile statistics: from Feast for MovieLens users, computed with the same definitions
        for app profiles.
        """
        self.require_user(user_id)
        if AppStore.is_app_user(user_id):
            ratings = self.store.ratings(user_id)
            movies = self.catalog.many([r["movie_id"] for r in ratings])
            values = live_user_features(ratings, {m: mv.genres for m, mv in movies.items()})
            source = "computed"
        else:
            values = self.features.user(user_id) if self.features else None
            source = "feature_store"
        if values is None:
            return UserFeatures(user_id=user_id, source="unavailable")
        return UserFeatures(user_id=user_id, source=source,
                            **{k.removeprefix("user_"): v for k, v in values.items()})


def _explain(strategy: str, n: int) -> str:
    movies = "movie" if n == 1 else f"{n} movies"
    return EXPLANATIONS[strategy].format(n=movies)
