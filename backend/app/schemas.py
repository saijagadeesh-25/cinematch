"""Request/response models - the API contract documented in the LLD.

FastAPI turns these into the OpenAPI spec at /docs, and validates every request
against them (wrong types or out-of-range values -> HTTP 422 with a clear message).
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Strategy = Literal["als", "fold_in", "popularity"]


class ErrorBody(BaseModel):
    """Details of an error: a stable code, a readable message and the request id."""
    code: str
    message: str
    request_id: str | None = None


class ErrorResponse(BaseModel):
    """Body of every error response."""
    error: ErrorBody


class Movie(BaseModel):
    """A movie as returned by the API (catalogue data plus live Feast features)."""
    movie_id: int
    title: str
    year: int | None = None
    genres: list[str] = []
    overview: str | None = None
    poster_url: str | None = None
    n_ratings: int = 0
    avg_rating: float | None = None
    # from the Feast online store (Phase 2) - refreshed every replayed week; None if absent
    bayes_rating: float | None = Field(None, description="rating shrunk towards the average")
    ratings_recent: int | None = Field(None, description="ratings in the last 4 weeks")
    popularity_rank: int | None = Field(None, description="1 = most rated movie")


class MovieList(BaseModel):
    """A page of movies and the total number of matches."""
    items: list[Movie]
    total: int


class RecommendedMovie(Movie):
    """A recommended movie with its rank (1 = best) and model score."""
    rank: int
    score: float


class RecommendationResponse(BaseModel):
    """Recommendations plus how they were made (strategy, explanation, model variant)."""
    user_id: int | None
    strategy: Strategy
    explanation: str
    ratings_used: int
    model_variant: Literal["stable", "canary"]
    items: list[RecommendedMovie]


class StatelessRecommendationRequest(BaseModel):
    """Recommendations for someone we don't store: just send ratings."""

    ratings: dict[int, float] = Field(default_factory=dict, description="movieId -> rating")
    exclude: list[int] = Field(default_factory=list, description="movieIds never to return")
    k: int = Field(10, ge=1, le=50)

    @field_validator("ratings")
    @classmethod
    def check_ratings(cls, value: dict[int, float]) -> dict[int, float]:
        """Every rating must be 0.5-5.0 in half stars."""
        for movie_id, rating in value.items():
            _check_rating(rating, movie_id)
        return value


PIN_PATTERN = r"^[0-9]{4,12}$"


class UserCreate(BaseModel):
    """Sign-up request: a name and a 4-12 digit PIN."""
    name: str = Field(..., min_length=1, max_length=60)
    pin: str = Field(..., pattern=PIN_PATTERN, description="4-12 digits, needed to sign in")

    @field_validator("name")
    @classmethod
    def strip(cls, value: str) -> str:
        """Trim the name and reject a blank one."""
        value = value.strip()
        if not value:
            raise ValueError("name must not be blank")
        return value


class User(BaseModel):
    """A profile: an app profile (private) or a MovieLens demo user."""
    user_id: int
    name: str
    kind: Literal["app", "movielens"]
    n_ratings: int
    n_history: int = Field(0, description="ratings from the MovieLens training history")
    created_at: datetime | None = None


class LoginRequest(BaseModel):
    """Sign-in request: profile number and PIN."""
    user_id: int = Field(..., description="profile number shown when the profile was created")
    pin: str = Field(..., pattern=PIN_PATTERN)


class Session(BaseModel):
    """Returned by sign-up and sign-in. Send the token as `Authorization: Bearer <token>`."""

    user: User
    token: str
    expires_at: datetime
    pin_was_set: bool = False


class RatingIn(BaseModel):
    """A rating to save: movie id and 0.5-5.0 stars."""
    movie_id: int
    rating: float

    @field_validator("rating")
    @classmethod
    def check(cls, value: float) -> float:
        """The rating must be 0.5-5.0 in half stars."""
        return _check_rating(value)


class Rating(BaseModel):
    """A saved rating with the movie title and when it was made."""
    movie_id: int
    rating: float
    title: str | None = None
    rated_at: datetime | None = None


class RatingList(BaseModel):
    """All app ratings of one profile."""
    user_id: int
    items: list[Rating]


class SearchHit(Movie):
    """A semantic-search result: a movie and its similarity to the query."""
    score: float = Field(description="cosine similarity to the query, -1..1")


class SemanticSearchResponse(BaseModel):
    """Results of a semantic search or a "more like this" query, with the model used and the time
    taken.
    """
    query: str
    items: list[SearchHit]
    model: str
    took_ms: float


class UserFeatures(BaseModel):
    """A profile's taste and activity, from the feature store (Phase 2)."""

    user_id: int
    source: Literal["feature_store", "computed", "unavailable"] = Field(
        description="feature_store: Feast online store (MovieLens users); computed: from the "
        "profile's app ratings with the same definitions; unavailable: no data")
    n_ratings: int | None = None
    mean_rating: float | None = None
    rating_std: float | None = None
    liked_share: float | None = None
    days_active: int | None = None
    ratings_recent: int | None = None
    top_genres: list[str] = []


class HealthResponse(BaseModel):
    """State of the backend and every service it depends on."""
    status: Literal["ok", "degraded"]
    model_server: bool
    canary_model_server: bool | None = None
    mlflow: bool
    search: bool = False
    feature_store: bool = False
    catalogue_movies: int
    history_users: int


def _check_rating(value: float, movie_id: int | None = None) -> float:
    where = f" for movie {movie_id}" if movie_id is not None else ""
    if not 0.5 <= value <= 5.0 or (value * 2) % 1 != 0:
        raise ValueError(f"rating{where} must be 0.5, 1.0, ..., 5.0 (got {value})")
    return value


class AlertmanagerAlert(BaseModel):
    """One alert in an Alertmanager webhook notification."""
    status: str
    labels: dict[str, str] = {}
    annotations: dict[str, str] = {}
    startsAt: str | None = None


class AlertmanagerWebhook(BaseModel):
    """Payload Alertmanager POSTs to webhook receivers (only the fields we use)."""

    status: str
    receiver: str | None = None
    alerts: list[AlertmanagerAlert] = []
