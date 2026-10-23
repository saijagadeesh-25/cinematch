import datetime as dt
import json
from pathlib import Path

from pyspark.sql import functions as F

from cinematch.ingest import ingest
from cinematch.transform import transform


def test_clean_movies_parses_year_title_and_genres(spark):
    df = spark.createDataFrame(
        [
            (1, "Toy Story (1995)", "Adventure|Animation"),
            (2, "American President, The (1995) ", "Comedy|Drama"),
            (3, "Some Untitled Thing", "(no genres listed)"),
        ],
        "movieId int, title string, genres string",
    )
    rows = {r.movieId: r for r in transform.clean_movies(df).collect()}

    assert rows[1].title == "Toy Story" and rows[1].year == 1995
    assert rows[1].genres == ["Adventure", "Animation"]
    assert rows[2].title == "American President, The" and rows[2].year == 1995
    assert rows[3].year is None and rows[3].genres == []


def test_clean_tmdb_drops_bad_ids_dedupes_and_casts(spark):
    df = spark.createDataFrame(
        [
            ("862", "Toys come alive.", "1995-10-30", "21.9", "5415"),
            ("1997-08-20", "shifted row", "abc", "abc", "x"),
            ("862", "duplicate", "1995-10-30", "21.9", "5415"),
            ("949", "   ", "not-a-date", "abc", "12.0"),
        ],
        "id string, overview string, release_date string, popularity string, vote_count string",
    )
    for col in ("original_language", "vote_average", "runtime", "poster_path"):
        df = df.withColumn(col, F.lit(""))  # empty strings, like the real file
    rows = {r.tmdbId: r for r in transform.clean_tmdb(df).collect()}

    assert set(rows) == {862, 949}  # bad id gone, duplicate collapsed
    assert rows[862].release_date == dt.date(1995, 10, 30)
    assert rows[862].popularity == 21.9 and rows[862].vote_count == 5415
    assert rows[949].overview is None  # blank overview becomes NULL
    assert rows[949].release_date is None and rows[949].popularity is None  # no crash in ANSI mode
    assert rows[949].vote_count == 12


def test_split_by_cutoff_and_monday_weeks(spark):
    df = spark.createDataFrame(
        [(1, 1, 4.0, 1546300799), (1, 2, 4.0, 1546300800), (1, 3, 4.0, 1546905600)],
        "userId int, movieId int, rating double, timestamp long",
    )  # 2018-12-31 23:59:59, 2019-01-01 00:00:00, 2019-01-08 00:00:00 (UTC)
    train, replay = transform.split_by_cutoff(df, "2019-01-01")

    assert [r.movieId for r in train.collect()] == [1]
    weeks = {r.movieId: r.week_start for r in replay.collect()}
    assert weeks == {2: dt.date(2018, 12, 31), 3: dt.date(2019, 1, 7)}
    assert all(w.weekday() == 0 for w in weeks.values())  # Mondays


def test_full_stage_outputs_and_metrics(spark, params):
    ingest.run(params)
    metrics = transform.run(params)

    assert metrics["train_ratings"] == 6
    assert metrics["replay_ratings"] == 4
    assert metrics["replay_weeks"] == 3
    assert metrics["replay_new_users"] == 1  # user 4
    assert metrics["replay_new_movies"] == 1  # movie 5
    assert metrics["movies"] == 5
    assert metrics["movies_with_tmdb"] == 4  # movie 4 has no tmdbId
    assert metrics["movies_with_overview"] == 3  # 9087 has a blank overview

    processed = Path(params["paths"]["processed_dir"])
    movies = spark.read.parquet(str(processed / "movies.parquet"))
    toy = movies.filter("movieId = 1").first()
    assert toy.tmdbId == 862 and toy.has_overview and toy.title == "Toy Story"

    replay_dirs = sorted(p.name for p in Path(params["paths"]["replay_dir"]).glob("week_start=*"))
    assert replay_dirs == [
        "week_start=2018-12-31",
        "week_start=2019-01-07",
        "week_start=2019-01-14",
    ]
    saved = json.loads(
        (Path(params["paths"]["reports_dir"]) / "transform_metrics.json").read_text()
    )
    assert saved["replay_weeks"] == 3
