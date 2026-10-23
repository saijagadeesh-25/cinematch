import json
from pathlib import Path

import pytest
import yaml

from cm_fixtures import RATINGS, make_params, make_raw
from cinematch.ingest import ingest
from cinematch.validate import validate
from cinematch.validate.expectations import ratings_suite


def _check(report, table, expectation, column=None):
    for c in report["tables"][table]["checks"]:
        if c["expectation"] == expectation and (column is None or c["column"] == column):
            return c
    raise AssertionError(f"{expectation} not found for {table}")


def test_clean_data_passes_but_flags_known_issues(spark, params):
    ingest.run(params)
    report = validate.run(params)

    assert report["success"] is True
    bad_ids = _check(report, "tmdb", "expect_column_values_to_match_regex", "id")
    assert bad_ids["success"] is True  # within "mostly", so only a warning
    assert bad_ids["unexpected_count"] == 1
    assert bad_ids["sample_unexpected"] == ["1997-08-20"]

    metrics = json.loads(
        (Path(params["paths"]["reports_dir"]) / "validation_metrics.json").read_text()
    )
    assert metrics["success"] is True
    assert metrics["critical_failed"] == 0
    assert metrics["tmdb_bad_ids"] == 1


def test_out_of_range_rating_is_critical(spark, tmp_path):
    make_raw(tmp_path, ratings=RATINGS + [(9, 1, 6.0, "2018-05-05")])
    params = make_params(tmp_path)
    ingest.run(params)

    with pytest.raises(validate.ValidationFailedError):
        validate.run(params)

    report = json.loads(
        (Path(params["paths"]["reports_dir"]) / "validation/raw_validation.json").read_text()
    )
    rating_check = _check(report, "ratings", "expect_column_values_to_be_in_set", "rating")
    assert rating_check["success"] is False
    assert rating_check["sample_unexpected"] == ["6.0"]


def test_orphan_movie_id_is_critical(spark, tmp_path):
    make_raw(tmp_path, ratings=RATINGS + [(1, 999, 3.0, "2018-05-05")])
    params = make_params(tmp_path)
    ingest.run(params)

    with pytest.raises(validate.ValidationFailedError):
        validate.run(params)
    report = json.loads(
        (Path(params["paths"]["reports_dir"]) / "validation/raw_validation.json").read_text()
    )
    ref = report["cross_table_checks"][0]
    assert ref["success"] is False and ref["sample_unexpected"] == ["999"]


def test_duplicate_user_movie_pair_is_critical(spark):
    df = spark.createDataFrame(
        [(1, 1, 4.0, 900_000_000), (1, 1, 3.0, 900_000_100)],
        "userId int, movieId int, rating double, timestamp long",
    )
    summary = validate.validate_dataframe(df, "dup_ratings", ratings_suite({}))
    assert summary["success"] is False
    assert summary["critical_failed"] == 1


def test_main_returns_1_when_validation_fails(spark, tmp_path):
    make_raw(tmp_path, ratings=RATINGS + [(9, 1, 7.5, "2018-05-05")])
    params = make_params(tmp_path)
    ingest.run(params)
    params_file = tmp_path / "params.yaml"
    params_file.write_text(yaml.safe_dump(params))
    assert validate.main(["--params", str(params_file)]) == 1
