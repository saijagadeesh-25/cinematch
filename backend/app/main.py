"""CineMatch backend - FastAPI.

The UI talks only to this API; this API talks to the model server and MLflow only
over REST. Interactive docs: http://localhost:8000/docs

Run locally:  uvicorn app.main:app --port 8000      (from the backend/ folder)
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app import pipeline
from app.catalog import Catalog, UserHistory
from app.config import Settings, get_settings
from app.errors import (
    AppError,
    AuthRequiredError,
    BadRequestError,
    ForbiddenError,
    NotFoundError,
    TooManyAttemptsError,
)
from app.features import FeatureClient
from app.metrics import (
    ALERTS_RECEIVED,
    APP_USERS,
    BUILD,
    CATALOGUE_SIZE,
    FEATURE_STORE_UP,
    HTTP_LATENCY,
    HTTP_REQUESTS,
    LOGINS,
    MODEL_SERVER_UP,
    RATINGS_SUBMITTED,
    REGISTRY,
    SEARCH_UP,
)
from app.model_client import ModelClient
from app.schemas import (
    AlertmanagerWebhook,
    ErrorResponse,
    HealthResponse,
    LoginRequest,
    Movie,
    MovieList,
    Rating,
    RatingIn,
    RatingList,
    RecommendationResponse,
    SearchHit,
    SemanticSearchResponse,
    Session,
    StatelessRecommendationRequest,
    User,
    UserCreate,
    UserFeatures,
)
from app.search import SemanticSearch
from app.service import RecommenderService
from app.store import AppStore

API_VERSION = "1.0.0"
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
)
log = logging.getLogger("cinematch.backend")
ERRORS = {code: {"model": ErrorResponse} for code in (400, 401, 403, 404, 422, 429, 503)}


def create_app(
    settings: Settings | None = None,
    model_client: ModelClient | None = None,
    search: SemanticSearch | None = None,
    features: FeatureClient | None = None,
) -> FastAPI:
    """Build the FastAPI app with all routes, error handlers and metrics.

    Every dependency can be passed in (tests use fakes); by default they are created from the
    settings when the app starts.
    """
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        catalog = Catalog(settings.serving_dir)
        history = UserHistory(settings.serving_dir)
        store = AppStore(settings.app_db)
        model = model_client or ModelClient(settings)
        feature_client = features or FeatureClient(settings.feature_repo_dir)
        app.state.service = RecommenderService(catalog, history, store, model, feature_client)
        app.state.mlflow = pipeline.MlflowInfo(settings)
        app.state.search = search or SemanticSearch(settings)
        CATALOGUE_SIZE.set(len(catalog))
        APP_USERS.set(store.count_users())
        BUILD.info({"version": API_VERSION, "model_url": settings.model_url})
        log.info("backend ready: model at %s, canary weight %.2f", settings.model_url,
                 settings.canary_weight)  # fmt: skip
        yield
        model.close()

    app = FastAPI(
        title="CineMatch API",
        version=API_VERSION,
        description="Movie recommendations, ratings and pipeline status for the CineMatch UI.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------ middleware / errors
    @app.middleware("http")
    async def observe(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = request_id
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
        finally:
            route = request.scope.get("route")
            path = getattr(route, "path", "unmatched")
            elapsed = time.perf_counter() - start
            if path != "/metrics":
                HTTP_REQUESTS.labels(request.method, path, str(status)).inc()
                HTTP_LATENCY.labels(path).observe(elapsed)
                log.info("%s %s -> %s in %.1f ms [%s]", request.method, request.url.path,
                         status, elapsed * 1000, request_id)  # fmt: skip
        response.headers["X-Request-ID"] = request_id
        return response

    def error(request: Request, status: int, code: str, message: str) -> JSONResponse:
        rid = getattr(request.state, "request_id", None)
        body = {"error": {"code": code, "message": message, "request_id": rid}}
        return JSONResponse(status_code=status, content=body)

    @app.exception_handler(AppError)
    async def app_error(request: Request, exc: AppError):
        if exc.status_code >= 500:
            log.error("%s: %s", exc.code, exc.message)
        return error(request, exc.status_code, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        parts = []
        for e in exc.errors():
            where = ".".join(str(p) for p in e.get("loc", []) if p != "body")
            parts.append(f"{where}: {e.get('msg')}" if where else str(e.get("msg")))
        return error(request, 422, "validation_error", "; ".join(parts))

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        log.exception("unhandled error [%s]", getattr(request.state, "request_id", "-"))
        return error(request, 500, "internal_error", "something went wrong - check the backend log")

    def svc(request: Request) -> RecommenderService:
        return request.app.state.service

    # ------------------------------------------------------------ health / metrics
    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    def health(request: Request):
        s = svc(request)
        model_ok = s.model.ping("stable")
        canary = s.model.ping("canary") if settings.canary_model_url else None
        return HealthResponse(
            status="ok" if model_ok and s.store.ping() else "degraded",
            model_server=model_ok,
            canary_model_server=canary,
            mlflow=request.app.state.mlflow.ping(),
            search=request.app.state.search.ping(),
            feature_store=s.features.ping() if s.features else False,
            catalogue_movies=len(s.catalog),
            history_users=len(s.history),
        )

    @app.get("/metrics", include_in_schema=False)
    def metrics(request: Request):
        # liveness of the model server(s), refreshed on every Prometheus scrape
        model = svc(request).model
        MODEL_SERVER_UP.labels("stable").set(1 if model.ping("stable") else 0)
        if settings.canary_model_url:
            MODEL_SERVER_UP.labels("canary").set(1 if model.ping("canary") else 0)
        SEARCH_UP.set(1 if request.app.state.search.ping() else 0)
        features = svc(request).features
        FEATURE_STORE_UP.set(1 if features and features.ping() else 0)
        return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)

    @app.post("/alerts/webhook", status_code=204, tags=["ops"])
    def alert_webhook(body: AlertmanagerWebhook):
        """Alertmanager notifications land here: logged + counted (see Grafana)."""
        for alert in body.alerts:
            name = alert.labels.get("alertname", "unknown")
            ALERTS_RECEIVED.labels(name, alert.status).inc()
            level = logging.WARNING if alert.status == "firing" else logging.INFO
            log.log(level, "ALERT %s %s: %s", alert.status.upper(), name,
                    alert.annotations.get("summary", ""))  # fmt: skip
        return Response(status_code=204)

    # ------------------------------------------------------------ movies
    @app.get("/movies/search", response_model=MovieList, tags=["movies"], responses=ERRORS)
    def search_movies(
        request: Request,
        q: str = Query("", max_length=100, description="part of the title"),
        genre: str | None = Query(None, max_length=40),
        limit: int = Query(20, ge=1, le=100),
    ):
        items, total = svc(request).catalog.search(q, limit, genre)
        return MovieList(items=svc(request).with_features(items), total=total)

    def _hits(request: Request, hits: list[tuple[int, float]]) -> list[SearchHit]:
        movies = svc(request).catalog.many([m for m, _ in hits])
        return svc(request).with_features(
            [SearchHit(**movies[m].model_dump(), score=round(s, 4)) for m, s in hits
             if m in movies])  # fmt: skip

    @app.get("/movies/semantic-search", response_model=SemanticSearchResponse, tags=["movies"],
             responses=ERRORS)  # fmt: skip
    def semantic_search(
        request: Request,
        q: str = Query(..., min_length=2, max_length=300,
                       description="describe the movie, e.g. 'a heist that goes wrong'"),
        genre: str | None = Query(None, max_length=40),
        year_from: int | None = Query(None, ge=1870, le=2100),
        year_to: int | None = Query(None, ge=1870, le=2100),
        limit: int = Query(10, ge=1, le=50),
    ):
        """Movies whose plot/genre/title best match a free-text description."""
        if year_from and year_to and year_from > year_to:
            raise BadRequestError("year_from must not be after year_to")
        engine = request.app.state.search
        hits, took = engine.search(q.strip(), limit, genre, year_from, year_to)
        return SemanticSearchResponse(query=q.strip(), items=_hits(request, hits),
                                      model=engine.model_name, took_ms=round(took, 1))  # fmt: skip

    @app.get("/movies/popular", response_model=MovieList, tags=["movies"])
    def popular_movies(request: Request, limit: int = Query(20, ge=1, le=100)):
        items = svc(request).with_features(svc(request).catalog.popular(limit))
        return MovieList(items=items, total=len(items))

    @app.get("/movies/genres", response_model=list[str], tags=["movies"])
    def genres(request: Request):
        return svc(request).catalog.genres()

    @app.get("/movies/{movie_id}", response_model=Movie, tags=["movies"], responses=ERRORS)
    def get_movie(request: Request, movie_id: int):
        movie = svc(request).catalog.get(movie_id)
        if movie is None:
            raise NotFoundError(f"movie {movie_id} not found")
        return svc(request).with_features([movie])[0]

    @app.get("/movies/{movie_id}/similar", response_model=SemanticSearchResponse,
             tags=["movies"], responses=ERRORS)  # fmt: skip
    def similar_movies(
        request: Request,
        movie_id: int,
        genre: str | None = Query(None, max_length=40),
        limit: int = Query(10, ge=1, le=50),
    ):
        """Movies with the most similar description (nearest neighbours in Qdrant)."""
        movie = svc(request).catalog.get(movie_id)
        if movie is None:
            raise NotFoundError(f"movie {movie_id} not found")
        engine = request.app.state.search
        hits, took = engine.similar(movie_id, limit + 1, genre)
        return SemanticSearchResponse(query=movie.title, items=_hits(request, hits[:limit]),
                                      model=engine.model_name, took_ms=round(took, 1))  # fmt: skip

    # ------------------------------------------------------------ profiles and sign-in
    def bearer(request: Request) -> str | None:
        header = request.headers.get("Authorization", "")
        return header[7:].strip() or None if header.lower().startswith("bearer ") else None

    def authorize(request: Request, user_id: int) -> None:
        """App profiles are private: only a session of that profile may read or change it.
        MovieLens users are public demo personas from the dataset."""
        if not AppStore.is_app_user(user_id):
            return
        token = bearer(request)
        owner = svc(request).store.session_user(token) if token else None
        if owner is None:
            raise AuthRequiredError("please sign in with your profile number and PIN")
        if owner != user_id:
            raise ForbiddenError("this profile belongs to someone else")

    def user_record(request: Request, user_id: int) -> User:
        s = svc(request)
        s.require_user(user_id)
        n_new = len(s.store.ratings(user_id))
        if AppStore.is_app_user(user_id):
            row = s.store.get_user(user_id)
            return User(user_id=user_id, name=row["name"], kind="app", n_ratings=n_new,
                        created_at=row["created_at"])  # fmt: skip
        n_hist = len(s.history.get(user_id))
        return User(user_id=user_id, name=f"MovieLens user {user_id}", kind="movielens",
                    n_ratings=n_new, n_history=n_hist)  # fmt: skip

    def new_session(request: Request, user_id: int, pin_was_set: bool = False) -> Session:
        token, expires = svc(request).store.create_session(user_id)
        return Session(user=user_record(request, user_id), token=token, expires_at=expires,
                       pin_was_set=pin_was_set)  # fmt: skip

    @app.post("/users", response_model=Session, status_code=201, tags=["users"],
              responses=ERRORS)  # fmt: skip
    def create_user(request: Request, body: UserCreate):
        """Create a profile protected by a PIN; returns a signed-in session."""
        row = svc(request).store.create_user(body.name, body.pin)
        APP_USERS.inc()
        LOGINS.labels("signup").inc()
        return new_session(request, row["user_id"])

    @app.post("/auth/login", response_model=Session, tags=["users"], responses=ERRORS)
    def login(request: Request, body: LoginRequest):
        """Sign in with profile number + PIN. 5 wrong PINs lock the profile for 5 minutes."""
        if not AppStore.is_app_user(body.user_id):
            raise AuthRequiredError("wrong profile number or PIN")
        outcome = svc(request).store.check_pin(body.user_id, body.pin)
        LOGINS.labels(outcome).inc()
        if outcome == "locked":
            raise TooManyAttemptsError("too many wrong PINs - try again in 5 minutes")
        if outcome in ("unknown", "wrong"):
            raise AuthRequiredError("wrong profile number or PIN")  # same message: no hints
        return new_session(request, body.user_id, pin_was_set=outcome == "pin_set")

    @app.post("/auth/logout", status_code=204, tags=["users"])
    def logout(request: Request):
        token = bearer(request)
        if token:
            svc(request).store.delete_session(token)
        return Response(status_code=204)

    @app.get("/auth/me", response_model=User, tags=["users"], responses=ERRORS)
    def me(request: Request):
        """The profile behind the session token (used to restore a remembered sign-in)."""
        token = bearer(request)
        owner = svc(request).store.session_user(token) if token else None
        if owner is None:
            raise AuthRequiredError("session expired - please sign in again")
        return user_record(request, owner)

    @app.get("/users/examples", response_model=list[int], tags=["users"])
    def example_users(request: Request):
        """A few real MovieLens user ids to try in the UI."""
        return svc(request).history.sample_users(5)

    @app.get("/users/{user_id}", response_model=User, tags=["users"], responses=ERRORS)
    def get_user(request: Request, user_id: int):
        authorize(request, user_id)
        return user_record(request, user_id)

    @app.get("/users/{user_id}/features", response_model=UserFeatures, tags=["users"],
             responses=ERRORS)  # fmt: skip
    def user_features(request: Request, user_id: int):
        """Taste and activity stats: Feast online store for MovieLens users, computed from
        the app ratings (same definitions) for app profiles."""
        authorize(request, user_id)
        return svc(request).user_features(user_id)

    @app.get("/users/{user_id}/ratings", response_model=RatingList, tags=["users"],
             responses=ERRORS)  # fmt: skip
    def list_ratings(request: Request, user_id: int):
        authorize(request, user_id)
        s = svc(request)
        s.require_user(user_id)
        rows = s.store.ratings(user_id)
        titles = s.catalog.many([r["movie_id"] for r in rows])
        items = [
            Rating(movie_id=r["movie_id"], rating=r["rating"], rated_at=r["rated_at"],
                   title=titles[r["movie_id"]].title if r["movie_id"] in titles else None)
            for r in rows
        ]  # fmt: skip
        return RatingList(user_id=user_id, items=items)

    @app.put("/users/{user_id}/ratings", response_model=Rating, tags=["users"], responses=ERRORS)
    def rate(request: Request, user_id: int, body: RatingIn):
        authorize(request, user_id)
        s = svc(request)
        s.require_user(user_id)
        movie = s.catalog.get(body.movie_id)
        if movie is None:
            raise BadRequestError(f"movie {body.movie_id} is not in the catalogue")
        s.store.upsert_rating(user_id, body.movie_id, body.rating)
        RATINGS_SUBMITTED.inc()
        return Rating(movie_id=body.movie_id, rating=body.rating, title=movie.title)

    @app.delete("/users/{user_id}/ratings/{movie_id}", status_code=204, tags=["users"],
                responses=ERRORS)  # fmt: skip
    def unrate(request: Request, user_id: int, movie_id: int):
        authorize(request, user_id)
        s = svc(request)
        s.require_user(user_id)
        if not s.store.delete_rating(user_id, movie_id):
            raise NotFoundError(f"user {user_id} has not rated movie {movie_id} in the app")
        return Response(status_code=204)

    # ------------------------------------------------------------ recommendations
    @app.get("/users/{user_id}/recommendations", response_model=RecommendationResponse,
             tags=["recommendations"], responses=ERRORS)  # fmt: skip
    def recommend_for_user(request: Request, user_id: int, k: int = Query(10, ge=1, le=50)):
        authorize(request, user_id)
        return svc(request).for_user(user_id, min(k, settings.max_k))

    @app.post("/recommendations", response_model=RecommendationResponse,
              tags=["recommendations"], responses=ERRORS)  # fmt: skip
    def recommend_stateless(request: Request, body: StatelessRecommendationRequest):
        unknown = [m for m in body.ratings if m not in svc(request).catalog]
        if unknown:
            raise BadRequestError(f"unknown movie ids: {unknown[:10]}")
        return svc(request).stateless(body.ratings, body.exclude, body.k)

    # ------------------------------------------------------------ pipeline console
    @app.get("/pipeline/stages", tags=["pipeline"])
    def pipeline_stages():
        return {"stages": pipeline.stages(settings), **pipeline.quality_reports(settings)}

    @app.get("/pipeline/runs", tags=["pipeline"])
    def pipeline_runs(request: Request, limit: int = Query(15, ge=1, le=100)):
        return request.app.state.mlflow.recent_runs(limit)

    @app.get("/pipeline/models", tags=["pipeline"])
    def pipeline_models(request: Request):
        return request.app.state.mlflow.model_versions()

    @app.get("/pipeline/monitoring", tags=["pipeline"])
    def pipeline_monitoring(limit: int = Query(60, ge=1, le=500)):
        """Weekly replay results: drift, online hit-rate, batch validation."""
        return pipeline.replay_history(settings, limit)

    @app.get("/pipeline/alerts", tags=["pipeline"])
    def pipeline_alerts():
        """Alerts currently active in Alertmanager."""
        return pipeline.active_alerts(settings)

    @app.get("/pipeline/features", tags=["pipeline"])
    def pipeline_features(request: Request):
        """Feature store: offline snapshot, last weekly push, skew check, lag."""
        features = svc(request).features
        return {**pipeline.feature_store(settings),
                "online_available": bool(features and features.ping()),
                "error": features.error if features else None}  # fmt: skip

    @app.get("/pipeline/retraining", tags=["pipeline"])
    def pipeline_retraining(limit: int = Query(20, ge=1, le=200)):
        """Retrain decisions and canary rollouts from the Airflow DAGs."""
        return pipeline.retraining(settings, limit)

    return app


app = create_app()
