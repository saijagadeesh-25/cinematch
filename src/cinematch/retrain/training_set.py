"""DVC stage training_set - the ratings every model stage trains on.

    training_ratings = train_ratings (before data.cutoff_date)
                     + replayed weeks up to retrain.through_week

retrain.through_week is "" for the original model (history only). The retrain DAG sets
it to the last replayed week, so a retrained model also learns from the "live" weeks it
has already seen - exactly what a production system does with new feedback.

Streams with pyarrow (no Spark, low memory). The output is a parquet directory that
Spark, pyarrow and pandas can all read.

Run:  python -m cinematch.retrain.training_set --params params.yaml
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.dataset as ds

from cinematch.utils.config import load_params, resolve_path, training_data_path, write_json
from cinematch.utils.logging_utils import get_logger

log = get_logger("cinematch.training_set")

COLUMNS = ["userId", "movieId", "rating", "timestamp"]


def replay_weeks(replay_dir: Path) -> list[str]:
    """Replay weeks found in `replay_dir`, oldest first."""
    return sorted(
        p.name.split("=", 1)[1] for p in replay_dir.glob("week_start=*") if p.is_dir()
    )


def build(
    history_path: Path, replay_dir: Path, through_week: str, out_path: Path
) -> dict[str, Any]:
    """Write history + replay weeks <= through_week to out_path. Returns counts."""
    history = ds.dataset(str(history_path), format="parquet")
    schema = pa.schema([history.schema.field(c) for c in COLUMNS])
    sources = [history.scanner(columns=COLUMNS)]

    weeks: list[str] = []
    if through_week:
        available = replay_weeks(replay_dir)
        if through_week not in available:
            raise ValueError(f"retrain.through_week={through_week!r} is not a replay week "
                             f"(have {available[0]} .. {available[-1]})" if available
                             else f"no replay weeks in {replay_dir}")  # fmt: skip
        weeks = [w for w in available if w <= through_week]
        files = [str(f) for w in weeks
                 for f in sorted((replay_dir / f"week_start={w}").glob("*.parquet"))]  # fmt: skip
        replay = ds.dataset(files, format="parquet")
        sources.append(replay.scanner(columns=COLUMNS))

    def batches():
        for scanner in sources:
            for batch in scanner.to_batches():
                yield pa.RecordBatch.from_arrays(
                    [batch.column(c).cast(schema.field(c).type) for c in COLUMNS], schema=schema
                )

    if out_path.exists():
        shutil.rmtree(out_path) if out_path.is_dir() else out_path.unlink()
    ds.write_dataset(
        batches(), str(out_path), schema=schema, format="parquet",
        basename_template="part-{i}.parquet", max_rows_per_file=5_000_000,
        max_rows_per_group=1_000_000,
    )  # fmt: skip
    n_history = history.count_rows()
    n_total = ds.dataset(str(out_path), format="parquet").count_rows()
    return {
        "through_week": through_week or None,
        "replay_weeks_added": len(weeks),
        "history_ratings": n_history,
        "replay_ratings_added": n_total - n_history,
        "training_ratings": n_total,
    }


def run(params: dict[str, Any]) -> dict[str, Any]:
    """Build the training ratings: history plus replay weeks up to retrain.through_week."""
    paths = params["paths"]
    through_week = str((params.get("retrain") or {}).get("through_week") or "")
    start = time.perf_counter()
    metrics = build(
        resolve_path(paths["processed_dir"]) / "train_ratings.parquet",
        resolve_path(paths["replay_dir"]),
        through_week,
        training_data_path(params),
    )
    metrics["seconds"] = round(time.perf_counter() - start, 1)
    write_json(resolve_path(paths["reports_dir"]) / "training_set_metrics.json", metrics)
    log.info(
        "training set: %d history + %d replayed ratings (%d weeks, through %s) = %d",
        metrics["history_ratings"], metrics["replay_ratings_added"],
        metrics["replay_weeks_added"], through_week or "cutoff", metrics["training_ratings"],
    )  # fmt: skip
    return metrics


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point (used by DVC and the MLproject); returns the exit code."""
    parser = argparse.ArgumentParser(description="Assemble the training ratings")
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args(argv)
    try:
        run(load_params(args.params))
    except Exception:  # noqa: BLE001
        log.exception("training_set stage failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
