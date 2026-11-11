"""CineMatch local CI: run checks, print a summary, write reports/ci/ci_report.json.

    python scripts/ci/ci.py lint test configs dags     # what the pre-push hook runs
    python scripts/ci/ci.py all                        # + full DVC pipeline check
    --fail-fast                                        # stop at the first failing step
    python scripts/ci/ci.py --pre-push                 # used by the git hook: reads the
                                                       # pushed refs on stdin and adds the
                                                       # pipeline check if pipeline files changed

Steps
  lint      flake8 over all Python code
  test      pytest: unit + integration + UI smoke tests, with line coverage
            (reports/ci/coverage.json; fails below [tool.coverage.report] fail_under)
  configs   Prometheus config + alert rules + rule unit tests, Alertmanager config,
            docker-compose.yml, dvc.yaml / params.yaml
  dags      the Airflow DAG file imports cleanly in the Airflow env (5 DAGs, no errors)
  pipeline  `dvc repro` of all stages on a tiny synthetic dataset (scripts/ci/pipeline_check.py)
A step whose tool is missing (no Docker, no Airflow env) is reported as "skipped".
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
AIRFLOW_PY = os.environ.get(
    "CINEMATCH_AIRFLOW_PYTHON",
    str(Path.home() / "miniconda3" / "envs" / "cinematch-airflow" / "bin" / "python"),
)


EXPECTED_DAGS = 5  # weekly, alert_watch, retrain, revert_champion, backup


class Skip(Exception):
    """A CI step that cannot run here (e.g. no Docker) - reported as skipped, not failed."""
    pass


def this_checkout_env() -> dict[str, str]:
    """Subprocesses (`python -m cinematch...`) must run this checkout's src/, not whatever
    copy of the package happens to be installed in the environment."""
    old = os.environ.get("PYTHONPATH")
    return {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep + old if old else ''}"}


# DVC hashes every file in a directory dependency, so Python's bytecode caches would make
# stages look changed whenever Python happens to write a .pyc - .dvcignore must exclude them
DVCIGNORE_REQUIRED = ("__pycache__/", "*.pyc")


def dvcignore_missing(root: Path = ROOT) -> list[str]:
    """Lines .dvcignore must have but doesn't (Python caches would make DVC see code changes)."""
    path = root / ".dvcignore"
    lines = {ln.strip() for ln in path.read_text().splitlines()} if path.exists() else set()
    return [p for p in DVCIGNORE_REQUIRED if p not in lines]


MODEL_SERVERS = ("model-server", "model-canary")
ONE_THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def model_server_threads_missing(root: Path = ROOT) -> list[str]:
    """'service: VAR' for every model server not running numpy on one thread (compose)."""
    import yaml

    services = yaml.safe_load((root / "docker-compose.yml").read_text()).get("services", {})
    out = []
    for name in MODEL_SERVERS:
        env = (services.get(name) or {}).get("environment") or {}
        if isinstance(env, list):  # "KEY=value" form
            env = dict(item.split("=", 1) for item in env if "=" in item)
        out += [f"{name}: {v}" for v in ONE_THREAD_VARS if str(env.get(v)) != "1"]
    return out


def docker_ok() -> bool:
    """docker CLI present *and* the daemon answering."""
    if not shutil.which("docker"):
        return False
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def sh(cmd: list[str], timeout: int = 1800, cwd: Path = ROOT, **kw) -> str:
    """Run a command and return its output; raise with the output if it fails."""
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, **kw)
    out = (res.stdout + res.stderr).strip()
    if res.returncode:
        raise RuntimeError(f"`{' '.join(cmd)}` failed:\n" + "\n".join(out.splitlines()[-30:]))
    return out


def step_lint() -> str:
    """CI step lint: flake8 over all Python code."""
    try:
        import flake8  # noqa: F401
    except ImportError:
        raise RuntimeError("flake8 is not installed: pip install flake8") from None
    sh([PY, "-m", "flake8", "src", "airflow", "backend/app", "backend/tests", "frontend",
        "tests", "scripts", "feature_repo"])  # fmt: skip
    return "no flake8 findings"


def step_test() -> str:
    """CI step test: pytest with line coverage, failing below the minimum."""
    try:
        import pytest_cov  # noqa: F401
    except ImportError:
        raise RuntimeError("pytest-cov is not installed: run `make dev-deps`") from None
    cov_json = ROOT / "reports" / "ci" / "coverage.json"
    cov_json.parent.mkdir(parents=True, exist_ok=True)
    out = sh([PY, "-m", "pytest", "-p", "no:warnings", "-o", "addopts=", "-q", "--cov",
              "--cov-report=term", f"--cov-report=json:{cov_json}"], timeout=3600,
             env=this_checkout_env())  # fmt: skip
    summary = [line for line in out.splitlines() if re.search(r"\d+ passed", line)]
    pct = json.loads(cov_json.read_text())["totals"]["percent_covered"]
    return f"{summary[-1].strip('= ') if summary else 'tests passed'}; coverage {pct:.0f}%"


def step_configs() -> str:
    """CI step configs: dvc.yaml, compose, Prometheus/Alertmanager configs and alert-rule tests,
    Grafana JSON, project rules.
    """
    import yaml

    done = []
    yaml.safe_load((ROOT / "params.yaml").read_text())
    stages = yaml.safe_load((ROOT / "dvc.yaml").read_text())["stages"]
    if (ROOT / ".dvc").is_dir():  # `dvc dag` validates the stage graph (no cycles, deps ok)
        sh([PY, "-m", "dvc", "dag"], env={**os.environ, "DVC_PAGER": "cat"})
        missing = dvcignore_missing()
        if missing:
            raise RuntimeError(f".dvcignore lacks {missing} - Python caches would make DVC "
                               "stages look changed; add those lines")  # fmt: skip
    done.append(f"dvc.yaml ok ({len(stages)} stages)")
    threads = model_server_threads_missing()
    if threads:
        raise RuntimeError(f"model servers must run numpy on one thread, missing: {threads} "
                           "(see x-numpy-one-thread in docker-compose.yml)")  # fmt: skip
    done.append("model servers on 1 numpy thread")
    json.loads((ROOT / "monitoring/grafana/dashboards/cinematch.json").read_text())
    done.append("dashboard JSON ok")
    if docker_ok():
        # same image versions as docker-compose.yml: prometheus config, rules, rule tests,
        # alertmanager config
        sh(["bash", "scripts/check_monitoring.sh"], timeout=600)
        sh(["docker", "compose", "config", "--quiet"])
        done.append("prometheus/alertmanager configs + alert rule tests ok; compose ok")
    elif shutil.which("promtool"):
        prom = ROOT / "monitoring" / "prometheus"
        sh(["promtool", "check", "rules", "alert_rules.yml"], cwd=prom)
        sh(["promtool", "test", "rules", "alert_rules_test.yml"], cwd=prom)
        done.append("alert rules + rule tests ok (no docker: compose not checked)")
    else:
        done.append("monitoring configs skipped (no docker or promtool)")
    return "; ".join(done)


def step_dags() -> str:
    """CI step dags: the Airflow DAG file imports without errors and defines the expected DAGs."""
    if not Path(AIRFLOW_PY).exists():
        raise Skip(f"Airflow env not found ({AIRFLOW_PY}); set CINEMATCH_AIRFLOW_PYTHON")
    code = ("from airflow.dag_processing.dagbag import DagBag; "
            "b = DagBag('airflow/dags'); "
            "assert not b.import_errors, b.import_errors; print(sorted(b.dag_ids))")  # fmt: skip
    out = sh([AIRFLOW_PY, "-c", code], env={**os.environ, "AIRFLOW__CORE__LOAD_EXAMPLES": "False"})
    dags = out.splitlines()[-1]
    if dags.count("cinematch_") != EXPECTED_DAGS:
        raise RuntimeError(f"expected {EXPECTED_DAGS} cinematch DAGs, got {dags}")
    return f"DAGs import cleanly: {dags}"


def step_pipeline() -> str:
    """CI step pipeline: all DVC stages on synthetic data, then a no-op second run."""
    sys.path.insert(0, str(ROOT / "scripts" / "ci"))
    import pipeline_check

    result = pipeline_check.run()
    if not result["passed"]:
        raise RuntimeError("; ".join(result["problems"])[-3000:] +
                           f"\n(folder kept: {result['workdir']})")  # fmt: skip
    return (f"{result['stages_run']} stages in {result['repro_seconds']}s, re-run was a no-op, "
            f"dataset {result['dataset']['ratings']} ratings")


STEPS = {"lint": step_lint, "test": step_test, "configs": step_configs, "dags": step_dags,
         "pipeline": step_pipeline}  # fmt: skip


# a push touching any of these runs the full DVC pipeline check as well
PIPELINE_PATHS = ("dvc.yaml", "params.yaml", "src/", "scripts/ci/", "pyproject.toml",
                  "feature_repo/")
ZERO = "0" * 40


def pushed_files(lines: list[str], repo: Path = ROOT) -> set[str] | None:
    """Files changed by a push (git pre-push stdin: <local ref> <sha> <remote ref> <sha>).
    None = can't tell (e.g. a brand-new branch) -> callers should assume everything."""
    files: set[str] = set()
    for line in lines:
        parts = line.split()
        if len(parts) != 4 or parts[1] == ZERO:  # malformed, or deleting a branch
            continue
        local, remote = parts[1], parts[3]
        if remote == ZERO:
            return None
        try:
            files |= set(sh(["git", "diff", "--name-only", remote, local], cwd=repo).split())
        except RuntimeError:  # remote commit unknown locally
            return None
    return files


def needs_pipeline(files: set[str] | None) -> bool:
    """True when the push touches files that can change the pipeline (or the file list is
    unknown).
    """
    return files is None or any(f == p or f.startswith(p) for f in files for p in PIPELINE_PATHS)


def git_commit() -> str:
    """Short hash of HEAD, for the CI report."""
    try:
        return sh(["git", "rev-parse", "--short", "HEAD"])
    except Exception:  # noqa: BLE001
        return "unknown"


def main(argv: list[str]) -> int:
    """Run the CI steps (all, or the ones named) and write reports/ci/ci_report.json."""
    fail_fast = "--fail-fast" in argv
    if "--pre-push" in argv:
        files = pushed_files(sys.stdin.read().splitlines())
        argv = ["lint", "configs", "dags", "test"]
        if needs_pipeline(files):
            argv.append("pipeline")
            print("pipeline files changed -> the full DVC pipeline check runs too", flush=True)
        fail_fast = True
    argv = [a for a in argv if a not in ("--fail-fast", "--pre-push")]
    names = list(STEPS) if argv in ([], ["all"]) else argv
    unknown = [n for n in names if n not in STEPS]
    if unknown:
        print(f"unknown steps {unknown}; choose from {list(STEPS)} or 'all'")
        return 2
    results = []
    for name in names:
        print(f"── {name} …", flush=True)
        t0 = time.perf_counter()
        try:
            detail, status = STEPS[name](), "passed"
        except Skip as exc:
            detail, status = str(exc), "skipped"
        except Exception as exc:  # noqa: BLE001
            detail, status = str(exc), "failed"
        secs = round(time.perf_counter() - t0, 1)
        results.append({"step": name, "status": status, "seconds": secs, "detail": detail})
        mark = {"passed": "✔", "skipped": "–", "failed": "✘"}[status]
        print(f"   {mark} {name:<9} {status:<8} {secs:>6.1f}s  {detail.splitlines()[0][:110]}")
        if status == "failed":
            print("\n".join("     " + line for line in detail.splitlines()[1:]))
            if fail_fast:
                break
    ok = all(r["status"] != "failed" for r in results)
    report = {"passed": ok, "commit": git_commit(), "steps": results,
              "finished_at": datetime.now(timezone.utc).isoformat()}  # fmt: skip
    out = ROOT / "reports" / "ci" / "ci_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nCI {'PASSED' if ok else 'FAILED'} - report: {out.relative_to(ROOT)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
