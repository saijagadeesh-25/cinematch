"""Stage 2 - validate.

Runs the Great Expectations suites (see expectations.py) on the interim Parquet
tables, plus one cross-table check GE can't express nicely: every rated movieId
must exist in movies.csv.

Outputs
  reports/validation/raw_validation.json  - full per-expectation results
  reports/validation_metrics.json         - small summary that DVC tracks as metrics

If any *critical* expectation fails the stage exits with code 1, so `dvc repro`
stops before bad data reaches the transform/training stages.

Run:  python -m cinematch.validate.validate --params params.yaml
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

from cinematch.utils.config import get_spark, load_params, resolve_path, write_json
from cinematch.utils.logging_utils import get_logger
from cinematch.validate.expectations import SUITES

os.environ.setdefault("GX_ANALYTICS_ENABLED", "False")  # no usage stats sent anywhere

import great_expectations as gx  # noqa: E402  (must come after the env var)
from great_expectations.data_context.types.base import ProgressBarsConfig  # noqa: E402

log = get_logger("cinematch.validate")


class ValidationFailedError(RuntimeError):
    """Raised when at least one critical expectation fails."""


def _new_context():
    ctx = gx.get_context(mode="ephemeral")
    ctx.variables.progress_bars = ProgressBarsConfig(globally=False)
    return ctx


def validate_dataframe(df, table: str, expectations: list, context=None) -> dict[str, Any]:
    """Validate one Spark DataFrame against a list of expectations.

    Returns a plain dict summary (JSON friendly). Reused for weekly replay batches.
    """
    ctx = context or _new_context()
    source_name = f"spark_{table}"
    try:
        datasource = ctx.data_sources.get(source_name)
    except KeyError:
        datasource = ctx.data_sources.add_spark(name=source_name)
    asset = datasource.add_dataframe_asset(name=table)
    batch_def = asset.add_batch_definition_whole_dataframe(f"{table}_all")
    suite = ctx.suites.add(gx.ExpectationSuite(name=f"{table}_suite"))
    for exp in expectations:
        suite.add_expectation(exp)

    start = time.perf_counter()
    result = batch_def.get_batch(batch_parameters={"dataframe": df}).validate(suite)
    seconds = time.perf_counter() - start

    checks = []
    for r in result.results:
        cfg = r.expectation_config
        res = r.result or {}
        checks.append(
            {
                "expectation": cfg.type,
                "column": cfg.kwargs.get("column") or cfg.kwargs.get("column_list"),
                "severity": (cfg.meta or {}).get("severity", "critical"),
                "success": bool(r.success),
                "element_count": res.get("element_count"),
                "unexpected_count": res.get("unexpected_count"),
                "unexpected_percent": res.get("unexpected_percent"),
                "observed_value": res.get("observed_value"),
                "sample_unexpected": [str(v) for v in (res.get("partial_unexpected_list") or [])][
                    :5
                ],
            }
        )

    critical_failed = [c for c in checks if c["severity"] == "critical" and not c["success"]]
    warning_failed = [c for c in checks if c["severity"] == "warning" and not c["success"]]
    flagged = [c for c in checks if c["success"] and (c["unexpected_count"] or 0) > 0]
    summary = {
        "table": table,
        "success": not critical_failed,
        "n_checks": len(checks),
        "critical_failed": len(critical_failed),
        "warning_failed": len(warning_failed),
        "seconds": round(seconds, 2),
        "checks": checks,
    }

    status = "PASS" if summary["success"] else "FAIL"
    log.info(
        "%-8s %s  (%d checks, %d critical failed, %d warnings failed, %.1fs)",
        table,
        status,
        len(checks),
        len(critical_failed),
        len(warning_failed),
        seconds,
    )
    for c in critical_failed + warning_failed + flagged:
        log.warning(
            "  %s [%s] %s on %s: %s unexpected, e.g. %s",
            table,
            c["severity"],
            c["expectation"],
            c["column"],
            c["unexpected_count"],
            c["sample_unexpected"],
        )
    return summary


def check_referential_integrity(ratings, movies) -> dict[str, Any]:
    """Every movieId in ratings must exist in movies (left anti join)."""
    orphans = (
        ratings.select("movieId").distinct().join(movies.select("movieId"), "movieId", "left_anti")
    )
    n_orphans = orphans.count()
    sample = [r.movieId for r in orphans.limit(5).collect()]
    ok = n_orphans == 0
    log.info("ratings.movieId subset of movies.movieId: %s (%d orphan ids)", ok, n_orphans)
    return {
        "expectation": "ratings_movieId_in_movies",
        "column": "movieId",
        "severity": "critical",
        "success": ok,
        "unexpected_count": n_orphans,
        "sample_unexpected": [str(s) for s in sample],
    }


def run(params: dict[str, Any]) -> dict[str, Any]:
    """The validate stage: run the suites and the referential check; critical failures stop the
    pipeline.
    """
    paths = params["paths"]
    vcfg = params.get("validation", {})
    spark = get_spark("cinematch-validate", params.get("spark"))
    interim = resolve_path(paths["interim_dir"])

    tables = {name: spark.read.parquet(str(interim / name)).cache() for name in SUITES}
    ctx = _new_context()

    start = time.perf_counter()
    results = {
        name: validate_dataframe(df, name, SUITES[name](vcfg), ctx) for name, df in tables.items()
    }
    ref_check = check_referential_integrity(tables["ratings"], tables["movies"])
    seconds = time.perf_counter() - start

    for df in tables.values():
        df.unpersist()

    success = all(r["success"] for r in results.values()) and ref_check["success"]
    report = {
        "success": success,
        "seconds": round(seconds, 2),
        "tables": results,
        "cross_table_checks": [ref_check],
    }
    reports = resolve_path(paths["reports_dir"])
    write_json(reports / "validation" / "raw_validation.json", report)

    metrics = {
        "success": success,
        "critical_failed": sum(r["critical_failed"] for r in results.values())
        + (0 if ref_check["success"] else 1),
        "warning_failed": sum(r["warning_failed"] for r in results.values()),
        "tmdb_bad_ids": next(
            (
                c["unexpected_count"]
                for c in results["tmdb"]["checks"]
                if c["expectation"] == "expect_column_values_to_match_regex"
            ),
            None,
        ),
        "seconds": round(seconds, 2),
    }
    write_json(reports / "validation_metrics.json", metrics)

    if not success:
        raise ValidationFailedError(
            "critical data-quality checks failed - see reports/validation/raw_validation.json"
        )
    log.info("validation passed in %.1fs", seconds)
    return report


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point (used by DVC and the MLproject); returns the exit code."""
    parser = argparse.ArgumentParser(description="Validate interim tables with Great Expectations")
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args(argv)
    try:
        run(load_params(args.params))
    except ValidationFailedError as exc:
        log.error(str(exc))
        return 1
    except Exception:  # noqa: BLE001
        log.exception("validate stage crashed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
