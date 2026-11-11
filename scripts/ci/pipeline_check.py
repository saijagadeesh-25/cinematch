"""End-to-end check of the whole DVC pipeline on a tiny synthetic dataset.

In a throwaway folder: generate raw data -> copy dvc.yaml + params.yaml (with small
settings) -> `dvc repro` every stage -> check the outputs -> `dvc repro` again, which must
do nothing (the pipeline is reproducible/idempotent). Needs no Docker, no internet and
no running services: MLflow logs to a local SQLite file, Qdrant runs in memory and the
search stage uses the test embedder.

    python scripts/ci/pipeline_check.py            # ~3-5 minutes
    python scripts/ci/pipeline_check.py --keep     # keep the folder for inspection
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))  # this checkout's code (the keyring helper)
from tiny_dataset import make  # noqa: E402

# small, fast settings; everything else comes from the real params.yaml
OVERRIDES = {
    "spark": {"driver_memory": "1g", "shuffle_partitions": 4},
    "als": {"rank": 8, "max_iter": 5, "min_item_ratings": 5},
    "eval": {"max_eval_users": 200, "batch_size": 128},
    "gate": {"sample_users": 20, "fold_in_users": 10, "latency_requests": 50,
             "min_fold_in_cosine": 0.5, "require_beats_popularity": False},
    "retrain": {"through_week": ""},
    "search": {"model": "hash:64", "min_self_retrieval": 0.3, "eval_sample": 100,
               "qdrant_url": ":memory:"},
    "features": {"skew_sample": 100},
    # forced on: CI checks that a hybrid model packages, passes the gate and serves -
    # whether it *helps* is decided on real data (enabled: auto in params.yaml)
    "reranker": {"enabled": "on", "users": 300, "candidates": 30, "min_positives": 10,
                 "max_iter": 30, "min_samples_leaf": 10},
    "explain": {"users": 100, "repeats": 1},
}  # fmt: skip


def merge(base: dict, extra: dict) -> dict:
    """Deep-merge `extra` into `base` (used for the small CI settings)."""
    for key, value in extra.items():
        if isinstance(value, dict):
            base[key] = merge(dict(base.get(key) or {}), value)
        else:
            base[key] = value
    return base


def dvc(workdir: Path, *args: str) -> subprocess.CompletedProcess:
    """Run a DVC command in the throwaway folder with a test keyring and a local MLflow."""
    env = {**os.environ, "SPARK_LOCAL_IP": "127.0.0.1", "DVC_PAGER": "cat",
           # a throwaway keyring: the check never touches the real secrets/keyring.json
           "CINEMATCH_KEYRING": str(workdir / "secrets" / "keyring.json"),
           "DVC_NO_ANALYTICS": "1", "MLFLOW_TRACKING_URI": f"sqlite:///{workdir}/mlflow.db",
           "CINEMATCH_ROOT": str(workdir), "CINEMATCH_LOG_DIR": str(workdir / "logs"),
           # the stages must run this checkout's code, not another installed copy
           "PYTHONPATH": os.pathsep.join(
               p for p in (str(ROOT / "src"), os.environ.get("PYTHONPATH")) if p)}  # fmt: skip
    return subprocess.run([sys.executable, "-m", "dvc", *args], cwd=workdir, env=env,
                          capture_output=True, text=True)  # fmt: skip


def check(workdir: Path) -> list[str]:
    """Problems found in the outputs (empty = all good)."""
    rep = workdir / "reports"
    load = lambda name: json.loads((rep / name).read_text())  # noqa: E731
    problems = []
    expect = {
        "validation_metrics.json": lambda m: m.get("success") is True,
        "training_set_metrics.json": lambda m: m["training_ratings"] > 0,
        "train_eval_metrics.json": lambda m: m.get("als_warm_ndcg_at_10", 0) > 0,
        "gate_metrics.json": lambda m: m.get("passed") is True,
        "register.json": lambda m: str(m.get("version")) == "1",
        "serving_store_metrics.json": lambda m: m["users"] > 0,
        "embed_metrics.json": lambda m: m.get("passed") is True,
        "search_index.json": lambda m: m["points"] > 0 and m["self_hits"].startswith("50/50"),
        "features_metrics.json": lambda m: m["users"] > 0 and m["movies"] > 0,
        "reranker_metrics.json": lambda m: m["enabled"] is True and m["trees"] > 0,
        "gate_report.json": lambda m: m["checks"]["reranker_consistent"]["passed"] is True
        and "trees" in m["checks"]["reranker_consistent"]["detail"]
        and m["checks"]["artifacts_encrypted"]["detail"].startswith("2 model file"),
        "feature_store.json": lambda m: m["passed"] is True and m["skew"]["mismatches"] == 0
        and m["skew"]["user_stats"]["checked"] > 0,
        "feature_importance.json": lambda m: m["available"] is True
        and set(m["importance"]) == set(m["split_counts"]) and len(m["ranking"]) == 11,
        "eda_metrics.json": lambda m: m["ratings"] > 0 and len(m["plots"]) == 5
        and m["missing"]["duplicate_user_movie_pairs"] == 0,
    }
    for name, ok in expect.items():
        try:
            if not ok(load(name)):
                problems.append(f"{name}: unexpected values {load(name)}")
        except (OSError, ValueError, KeyError) as exc:
            problems.append(f"{name}: {exc}")
    for out in ("data/processed/training_ratings.parquet", "models/cinematch_pyfunc",
                "models/als_factors.npz.enc", "models/eval_factors.npz.enc",
                "models/reranker.npz.enc",
                "data/serving/user_history.npz", "data/search/movie_vectors.npz",
                "data/features/user_features.parquet", "data/feature_store/online.db",
                "docs/eda.md", "docs/images/eda/genre_shift.png",
                "reports/feature_importance.png"):  # fmt: skip
        if not (workdir / out).exists():
            problems.append(f"missing output {out}")
    return problems


def run(keep: bool = False, workdir: Path | None = None) -> dict:
    """Build the synthetic data, run `dvc repro` twice and check every output."""
    workdir = workdir or Path(tempfile.mkdtemp(prefix="cinematch-ci-"))
    started = time.perf_counter()
    result = {"workdir": str(workdir), "passed": False, "problems": []}
    try:
        result["dataset"] = make(workdir)
        shutil.copy(ROOT / "dvc.yaml", workdir / "dvc.yaml")
        (workdir / "src").symlink_to(ROOT / "src", target_is_directory=True)
        # a copy, not a symlink: Feast resolves its ../data paths from this folder
        shutil.copytree(ROOT / "feature_repo", workdir / "feature_repo",
                        ignore=shutil.ignore_patterns("__pycache__"))  # fmt: skip
        params = merge(yaml.safe_load((ROOT / "params.yaml").read_text()), OVERRIDES)
        (workdir / "params.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
        subprocess.run(["git", "init", "-q"], cwd=workdir, check=True)  # dvc wants a scm
        from cinematch.security.crypto import Keyring

        Keyring.create(workdir / "secrets" / "keyring.json")
        init = dvc(workdir, "init", "-q")
        if init.returncode:
            raise RuntimeError(f"dvc init failed: {init.stderr}")
        with open(workdir / ".dvcignore", "a") as fh:  # same rules as the repo (ci.py)
            fh.write("\n__pycache__/\n*.pyc\n")

        t0 = time.perf_counter()
        first = dvc(workdir, "repro")
        result["repro_seconds"] = round(time.perf_counter() - t0, 1)
        result["stages_run"] = first.stdout.count("Running stage")
        if first.returncode:
            tail = "\n".join((first.stdout + first.stderr).splitlines()[-40:])
            raise RuntimeError(f"dvc repro failed:\n{tail}")

        result["problems"] = check(workdir)
        second = dvc(workdir, "repro")  # nothing changed -> nothing may run
        if "Running stage" in second.stdout:
            result["problems"].append("second `dvc repro` re-ran stages (not reproducible)")
        status = dvc(workdir, "status")
        if "up to date" not in status.stdout:
            result["problems"].append(f"dvc status not clean: {status.stdout.strip()[:300]}")
        result["passed"] = not result["problems"]
    except Exception as exc:  # noqa: BLE001
        result["problems"].append(str(exc))
    finally:
        result["seconds"] = round(time.perf_counter() - started, 1)
        if not keep and result["passed"]:
            shutil.rmtree(workdir, ignore_errors=True)
    return result


def main(argv: list[str] | None = None) -> int:
    """CLI: run the pipeline check and print the result."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--keep", action="store_true", help="keep the temporary folder")
    args = parser.parse_args(argv)
    result = run(keep=args.keep)
    for p in result["problems"]:
        print(f"  PROBLEM: {p}")
    print(f"pipeline check {'PASSED' if result['passed'] else 'FAILED'}: "
          f"{result.get('stages_run', 0)} stages in {result.get('repro_seconds', '?')}s, "
          f"dataset {result.get('dataset')}"
          + ("" if result["passed"] else f" (folder kept: {result['workdir']})"))  # fmt: skip
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
