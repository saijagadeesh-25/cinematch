import json
from pathlib import Path

import pytest

from cinematch.ingest import ingest


def test_ingest_writes_all_tables(spark, params):
    metrics = ingest.run(params)

    interim = Path(params["paths"]["interim_dir"])
    for name in ("ratings", "movies", "links", "tmdb"):
        assert (interim / name).is_dir(), f"{name} parquet missing"

    assert metrics["tables"]["ratings"]["rows"] == 10
    assert metrics["tables"]["movies"]["rows"] == 5
    assert metrics["tables"]["links"]["rows"] == 5
    assert metrics["tables"]["tmdb"]["rows"] == 6  # multi-line overview must not split a row
    assert metrics["total_rows"] == 26

    saved = json.loads((Path(params["paths"]["reports_dir"]) / "ingest_metrics.json").read_text())
    assert saved["total_rows"] == 26
    assert saved["tables"]["ratings"]["rows_per_sec"] > 0


def test_ingest_keeps_types_and_leading_zeros(spark, params):
    ingest.run(params)
    interim = Path(params["paths"]["interim_dir"])

    ratings = spark.read.parquet(str(interim / "ratings"))
    assert dict(ratings.dtypes) == {
        "userId": "int",
        "movieId": "int",
        "rating": "double",
        "timestamp": "bigint",
    }
    movies = spark.read.parquet(str(interim / "movies"))
    assert movies.filter("movieId = 4").first().title == '"Great Performances" Cats (1998)'

    links = spark.read.parquet(str(interim / "links"))
    assert links.filter("movieId = 1").first().imdbId == "0114709"

    tmdb = spark.read.parquet(str(interim / "tmdb"))
    toy = tmdb.filter("id = '862'").first()
    assert "\n" in toy.overview and '"Buzz"' in toy.overview


def test_ingest_fails_clearly_when_raw_file_missing(spark, params):
    params["paths"]["raw_tmdb"] = "/nonexistent/movies_metadata.csv"
    with pytest.raises(FileNotFoundError, match="tmdb"):
        ingest.run(params)


def test_main_returns_nonzero_on_error(tmp_path):
    assert ingest.main(["--params", str(tmp_path / "missing.yaml")]) == 1
