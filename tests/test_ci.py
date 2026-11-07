"""Phase 6: the CI helpers - tiny dataset generator and the param overrides."""

import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ci"))
import ci  # noqa: E402
import pipeline_check  # noqa: E402
import tiny_dataset  # noqa: E402


def test_tiny_dataset_has_real_formats_and_replay_weeks(tmp_path):
    stats = tiny_dataset.make(tmp_path, n_users=50, n_movies=30)
    raw = tmp_path / "data" / "raw"
    ratings = pd.read_csv(raw / "ml-25m" / "ratings.csv")
    movies = pd.read_csv(raw / "ml-25m" / "movies.csv")
    tmdb = pd.read_csv(raw / "tmdb" / "movies_metadata.csv")
    assert list(ratings.columns) == ["userId", "movieId", "rating", "timestamp"]
    assert len(ratings) == stats["ratings"] and not ratings.duplicated(["userId", "movieId"]).any()
    assert ratings["rating"].isin([x / 2 for x in range(1, 11)]).all()
    assert movies["title"].str.contains(r"\(\d{4}\)$").all()
    assert tmdb["overview"].str.len().min() > 20 and len(tmdb) == 30
    after_cutoff = pd.to_datetime(ratings["timestamp"], unit="s") >= "2019-01-01"
    assert 0 < after_cutoff.mean() < 0.2  # some weeks to replay, most data for training
    # deterministic: same seed -> same file
    again = tmp_path / "again"
    tiny_dataset.make(again, n_users=50, n_movies=30)
    assert (raw / "ml-25m" / "ratings.csv").read_bytes() == \
        (again / "data/raw/ml-25m/ratings.csv").read_bytes()


def test_overrides_merge_into_real_params():
    base = {"als": {"rank": 64, "alpha": 10.0}, "search": {"model": "BAAI/x", "alias": "movies"}}
    merged = pipeline_check.merge(base, {"als": {"rank": 8}, "search": {"model": "hash:64"}})
    assert merged["als"] == {"rank": 8, "alpha": 10.0}
    assert merged["search"] == {"model": "hash:64", "alias": "movies"}


def _commit(repo: Path, path: str) -> str:
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(path)
    git = ["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", path], check=True)
    return subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()  # fmt: skip


def test_pre_push_runs_pipeline_check_only_for_pipeline_changes(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    base = _commit(tmp_path, "README.md")
    docs = _commit(tmp_path, "docs/notes.md")
    stage = _commit(tmp_path, "src/cinematch/train/x.py")
    line = "refs/heads/main {new} refs/heads/main {old}".format

    only_docs = ci.pushed_files([line(new=docs, old=base)], tmp_path)
    assert only_docs == {"docs/notes.md"} and not ci.needs_pipeline(only_docs)
    with_src = ci.pushed_files([line(new=stage, old=base)], tmp_path)
    assert with_src == {"docs/notes.md", "src/cinematch/train/x.py"}
    assert ci.needs_pipeline(with_src)
    for f in ("dvc.yaml", "params.yaml", "scripts/ci/ci.py"):
        assert ci.needs_pipeline({f})
    assert not ci.needs_pipeline({"backend/app/main.py", "frontend/app.py", "README.md"})
    # a new branch or an unknown remote commit -> can't tell -> run everything
    assert ci.pushed_files([line(new=stage, old=ci.ZERO)], tmp_path) is None
    assert ci.pushed_files([line(new=stage, old="f" * 40)], tmp_path) is None
    assert ci.needs_pipeline(None)
    # deleting a remote branch pushes nothing
    assert ci.pushed_files([line(new=ci.ZERO, old=base)], tmp_path) == set()


def test_dvcignore_must_exclude_python_caches(tmp_path):
    assert ci.dvcignore_missing(tmp_path) == ["__pycache__/", "*.pyc"]
    (tmp_path / ".dvcignore").write_text("# dvc\n__pycache__/\n")
    assert ci.dvcignore_missing(tmp_path) == ["*.pyc"]
    (tmp_path / ".dvcignore").write_text("__pycache__/\n*.pyc\n")
    assert ci.dvcignore_missing(tmp_path) == []


def test_model_servers_run_numpy_on_one_thread(tmp_path):
    assert ci.model_server_threads_missing() == []  # the real docker-compose.yml
    (tmp_path / "docker-compose.yml").write_text(
        "x-t: &t\n  OPENBLAS_NUM_THREADS: '1'\n  OMP_NUM_THREADS: '1'\n  MKL_NUM_THREADS: '1'\n"
        "services:\n"
        "  model-server:\n    environment:\n      <<: *t\n      A: b\n"
        "  model-canary:\n    environment:\n      - OPENBLAS_NUM_THREADS=1\n"
        "      - OMP_NUM_THREADS=4\n"
    )
    assert ci.model_server_threads_missing(tmp_path) == [
        "model-canary: OMP_NUM_THREADS", "model-canary: MKL_NUM_THREADS"]
