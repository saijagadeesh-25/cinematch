"""Prometheus metrics exposed at GET /metrics (scraped by Prometheus in Phase 8)."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, Info

REGISTRY = CollectorRegistry(auto_describe=True)

HTTP_REQUESTS = Counter(
    "cinematch_http_requests_total",
    "HTTP requests handled by the backend",
    ["method", "route", "status"],
    registry=REGISTRY,
)
HTTP_LATENCY = Histogram(
    "cinematch_http_request_seconds",
    "Backend request latency",
    ["route"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
    registry=REGISTRY,
)
RECOMMENDATIONS = Counter(
    "cinematch_recommendations_total",
    "Recommendation lists served",
    ["strategy", "variant"],
    registry=REGISTRY,
)
MODEL_LATENCY = Histogram(
    "cinematch_model_request_seconds",
    "Latency of calls to the model server",
    ["variant"],
    # fine around 10-100 ms: the canary's latency check reads its p95 from these buckets
    buckets=(0.002, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.075, 0.1,
             0.15, 0.25, 0.5, 1, 3),
    registry=REGISTRY,
)
MODEL_ERRORS = Counter(
    "cinematch_model_errors_total",
    "Failed calls to the model server",
    ["variant", "kind"],
    registry=REGISTRY,
)
RATINGS_SUBMITTED = Counter(
    "cinematch_ratings_submitted_total", "Ratings saved through the API", registry=REGISTRY
)
APP_USERS = Gauge("cinematch_app_users", "Profiles created in the app", registry=REGISTRY)
CATALOGUE_SIZE = Gauge("cinematch_catalogue_movies", "Movies in the catalogue", registry=REGISTRY)
BUILD = Info("cinematch_backend", "Backend build information", registry=REGISTRY)
MODEL_SERVER_UP = Gauge(
    "cinematch_model_server_up",
    "1 if the model server answered /ping at the last scrape",
    ["variant"],
    registry=REGISTRY,
)
SEARCH_UP = Gauge(
    "cinematch_search_up",
    "1 if semantic search (Qdrant + index + embedding model) was usable at the last scrape",
    registry=REGISTRY,
)
SEARCH_QUERIES = Counter(
    "cinematch_search_queries_total",
    "Semantic search requests",
    ["kind", "outcome"],
    registry=REGISTRY,
)
LOGINS = Counter(
    "cinematch_logins_total",
    "Sign-ups and sign-in attempts by outcome (ok, wrong, locked, unknown, pin_set, signup)",
    ["outcome"],
    registry=REGISTRY,
)
ALERTS_RECEIVED = Counter(
    "cinematch_alerts_received_total",
    "Alert notifications received from Alertmanager",
    ["alertname", "status"],
    registry=REGISTRY,
)
FEATURE_LOOKUPS = Counter(
    "cinematch_feature_lookups_total",
    "Online feature lookups by entity view and outcome (hit, miss, error, unavailable)",
    ["view", "outcome"],
    registry=REGISTRY,
)
FEATURE_LATENCY = Histogram(
    "cinematch_feature_lookup_seconds",
    "Latency of Feast online-store lookups",
    ["view"],
    buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25),
    registry=REGISTRY,
)
FEATURE_STORE_UP = Gauge(
    "cinematch_feature_store_up",
    "1 if the Feast online store was usable at the last scrape",
    registry=REGISTRY,
)
