"""Feast objects for CineMatch: what the features are, where they come from, who uses them.

The values are computed by cinematch.features.compute (one definition for training and
serving); this file only tells Feast their names and types. A test checks that the
names here and in compute.py stay the same.
"""

from datetime import timedelta

from feast import Entity, FeatureService, FeatureView, Field, FileSource, ValueType
from feast.types import Array, Float64, Int64, String

user = Entity(name="user", join_keys=["userId"], value_type=ValueType.INT64,
              description="A MovieLens user")
movie = Entity(name="movie", join_keys=["movieId"], value_type=ValueType.INT64,
               description="A movie in the catalogue")

user_source = FileSource(name="user_features_source",
                         path="../data/features/user_features.parquet",
                         timestamp_field="event_timestamp")
movie_source = FileSource(name="movie_features_source",
                          path="../data/features/movie_features.parquet",
                          timestamp_field="event_timestamp")

user_stats = FeatureView(
    name="user_stats",
    entities=[user],
    ttl=timedelta(0),  # no expiry: a user's stats stay valid until they rate again
    schema=[
        Field(name="userId", dtype=Int64),
        Field(name="user_n_ratings", dtype=Int64),
        Field(name="user_mean_rating", dtype=Float64),
        Field(name="user_rating_std", dtype=Float64),
        Field(name="user_liked_share", dtype=Float64),
        Field(name="user_days_active", dtype=Int64),
        Field(name="user_ratings_recent", dtype=Int64),
        Field(name="user_top_genres", dtype=Array(String)),
    ],
    source=user_source,
    online=True,
    tags={"owner": "cinematch", "computed_by": "cinematch.features.compute"},
)

movie_stats = FeatureView(
    name="movie_stats",
    entities=[movie],
    ttl=timedelta(0),
    schema=[
        Field(name="movieId", dtype=Int64),
        Field(name="movie_n_ratings", dtype=Int64),
        Field(name="movie_mean_rating", dtype=Float64),
        Field(name="movie_bayes_rating", dtype=Float64),
        Field(name="movie_liked_share", dtype=Float64),
        Field(name="movie_ratings_recent", dtype=Int64),
        Field(name="movie_popularity_rank", dtype=Int64),
    ],
    source=movie_source,
    online=True,
    tags={"owner": "cinematch", "computed_by": "cinematch.features.compute"},
)

# what the app reads (profile panel, movie cards) and what a future re-ranker trains on
user_profile = FeatureService(name="user_profile", features=[user_stats])
movie_card = FeatureService(name="movie_card", features=[movie_stats])
recommender_v1 = FeatureService(name="recommender_v1", features=[user_stats, movie_stats])
