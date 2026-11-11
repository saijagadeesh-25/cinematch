"""Retrain / canary steps, one command per Airflow task.

Every command prints one JSON line on stdout as its last line (Airflow keeps it as the
task's XCom); logs go to stderr and logs/cinematch.log. State lives in monitoring_state/.

  python -m cinematch.retrain.cycle decide [--force] [--alerts]   should we retrain?
  python -m cinematch.retrain.cycle watch-alerts                 any fresh action=retrain alert?
  python -m cinematch.retrain.cycle prepare --reason "..."       set retrain.through_week, commit
  (dvc repro)                                                    training_set .. register
  python -m cinematch.retrain.cycle finish-retrain               dvc push, commit dvc.lock
  python -m cinematch.retrain.cycle canary-start                 challenger next to champion
  (python -m cinematch.monitoring.replay --next)                 one week of mixed traffic
  python -m cinematch.retrain.cycle canary-evaluate              live + paired checks
  python -m cinematch.retrain.cycle promote | rollback
  python -m cinematch.retrain.cycle cleanup                      teardown: never leave a canary
  python -m cinematch.retrain.cycle status
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from cinematch.retrain import canary, triggers
from cinematch.retrain.triggers import append_jsonl, load_json, save_json
from cinematch.utils.config import PROJECT_ROOT, load_params, resolve_path
from cinematch.utils.logging_utils import get_logger

log = get_logger("cinematch.cycle")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Ctx:
    """Params plus the state files every command reads."""

    def __init__(self, params_path: str):
        self.params_path = resolve_path(params_path)
        self.params = load_params(params_path)
        mon = self.params["monitoring"]
        self.state_dir = resolve_path(mon.get("state_dir", "monitoring_state"))
        self.retrain_file = self.state_dir / "retrain_state.json"
        self.canary_file = self.state_dir / "canary_state.json"

    @property
    def rcfg(self) -> dict[str, Any]:
        """The retrain: section of params.yaml."""
        return self.params.get("retrain", {})

    @property
    def ccfg(self) -> dict[str, Any]:
        """The canary: section of params.yaml."""
        return self.params["canary"]

    def retrain_state(self) -> dict[str, Any]:
        """Retrain state: the champion's last training week and whether a retrain is running."""
        return load_json(self.retrain_file, {"champion_through_week": "", "running": False})

    def canary_state(self) -> dict[str, Any]:
        """State of the current canary (active, versions, start time)."""
        return load_json(self.canary_file, {"active": False})

    def replayed(self) -> list[str]:
        """Replay weeks played so far, oldest first."""
        return sorted(load_json(self.state_dir / "replay_state.json", {"replayed": []})["replayed"])

    def replay_records(self) -> list[dict[str, Any]]:
        """One record per replayed week from replay_history.jsonl."""
        path = self.state_dir / "replay_history.jsonl"
        if not path.exists():
            return []
        out = []
        for line in path.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out


# ------------------------------------------------------------------ helpers
def run_cmd(cmd: list[str], timeout: int = 3600) -> subprocess.CompletedProcess:
    """Run a command in the repo, logging it; returns the finished process."""
    log.info("$ %s", " ".join(cmd))
    return subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=timeout)


def git_commit(paths: list[str], message: str) -> str | None:
    """Commit only `paths` (other staged work is left alone). Returns the commit hash."""
    run_cmd(["git", "add", "--", *paths])
    if run_cmd(["git", "diff", "--cached", "--quiet", "--", *paths]).returncode == 0:
        log.info("git: nothing to commit for %s", paths)
        return None
    result = run_cmd(["git", "commit", "-q", "-m", message, "--", *paths])
    if result.returncode != 0:
        log.warning("git commit failed (continuing): %s", result.stderr.strip()[-500:])
        return None
    return run_cmd(["git", "rev-parse", "--short", "HEAD"]).stdout.strip()


def set_through_week(params_path: Path, week: str) -> None:
    """Edit retrain.through_week in place (keeps the comments in params.yaml)."""
    text = params_path.read_text()
    new, n = re.subn(r'^(\s+through_week:\s*)"[^"\n]*"', rf'\g<1>"{week}"', text, flags=re.M)
    if n != 1:
        raise ValueError(f"expected exactly one 'through_week: \"...\"' line in {params_path}")
    params_path.write_text(new)


def fetch_retrain_alerts(url: str) -> list[dict[str, Any]]:
    """Firing, unsilenced alerts labelled action=retrain."""
    try:
        resp = requests.get(
            f"{url.rstrip('/')}/api/v2/alerts",
            params={"active": "true", "silenced": "false", "inhibited": "false",
                    "filter": 'action="retrain"'},
            timeout=5,
        )  # fmt: skip
        resp.raise_for_status()
    except requests.RequestException as exc:
        log.warning("Alertmanager not reachable at %s (%s) - ignoring alerts", url, exc)
        return []
    return [
        {"alertname": a["labels"].get("alertname"), "startsAt": a.get("startsAt"),
         "labels": a["labels"], "summary": a.get("annotations", {}).get("summary")}
        for a in resp.json()
    ]  # fmt: skip


def registry(ctx: Ctx):
    """MLflow client and the registered model name."""
    from mlflow import MlflowClient

    from cinematch.utils.tracking import setup_mlflow

    setup_mlflow(ctx.params)
    return MlflowClient(), ctx.params["serve"]["model_name"]


def alias_version(client, name: str, alias: str) -> str | None:
    """Version behind a registry alias, or None when the alias is not set."""
    from mlflow.exceptions import MlflowException

    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except MlflowException:
        return None


def drop_alias(client, name: str, alias: str) -> None:
    """Remove a registry alias if it exists."""
    from mlflow.exceptions import MlflowException

    try:
        client.delete_registered_model_alias(name, alias)
    except MlflowException:
        pass


# ------------------------------------------------------------------ commands
def cmd_decide(ctx: Ctx, args) -> dict[str, Any]:
    """Decide whether to retrain now (drift, hit-rate, model age, alerts, cooldown) and log the
    decision.
    """
    records = ctx.replay_records()
    alerts = (fetch_retrain_alerts(ctx.rcfg.get("alertmanager_url", "http://127.0.0.1:9093"))
              if args.alerts else [])  # fmt: skip
    result = triggers.decide(
        records[-1] if records else None, ctx.replayed(), ctx.retrain_state(), ctx.rcfg,
        alerts=triggers.new_alerts(alerts, ctx.retrain_state()), force=args.force,
    )  # fmt: skip
    result["source"] = "weekly"
    append_jsonl(ctx.state_dir / "retrain_decisions.jsonl", result)
    verdict = "RETRAIN" if result["retrain"] else "no retrain"
    log.info("week %s: %s - %s", result["week"], verdict,
             "; ".join(result["reasons"]) or "all within limits")  # fmt: skip
    if result["suppressed_by"]:
        log.info("suppressed: %s", result["suppressed_by"])
    return result


def cmd_watch_alerts(ctx: Ctx, args) -> dict[str, Any]:
    """Start one retrain per new firing alert labelled action=retrain."""
    state = ctx.retrain_state()
    alerts = fetch_retrain_alerts(ctx.rcfg.get("alertmanager_url", "http://127.0.0.1:9093"))
    fresh = triggers.new_alerts(alerts, state)
    if not fresh:
        return {"retrain": False, "reasons": [], "firing": len(alerts), "fresh": 0}
    result = triggers.decide(None, ctx.replayed(), state, ctx.rcfg, alerts=fresh)
    result["reasons"] = [r for r in result["reasons"] if r.startswith("alert:")]
    result.update(source="alertmanager", firing=len(alerts), fresh=len(fresh))
    append_jsonl(ctx.state_dir / "retrain_decisions.jsonl", result)
    verdict = "RETRAIN" if result["retrain"] else f"suppressed ({result['suppressed_by']})"
    log.info("retrain alerts: %s -> %s", result["reasons"], verdict)
    return result


def cmd_prepare(ctx: Ctx, args) -> dict[str, Any]:
    """Start a retrain: mark it running and set retrain.through_week to the last replayed week."""
    state = ctx.retrain_state()
    if triggers.is_running(state) and not args.force:
        raise RuntimeError(f"another retrain started at {state['started_at']} is still running")
    replayed = ctx.replayed()
    week = args.through_week if args.through_week not in (None, "", "latest") else (
        replayed[-1] if replayed else "")
    if not week:
        raise RuntimeError("no replayed weeks yet - run the weekly replay first")
    set_through_week(ctx.params_path, week)
    commit = None
    if ctx.rcfg.get("git_commit", True):
        commit = git_commit(["params.yaml"], f"retrain: training data through {week}\n\n"
                                             f"Reason: {args.reason or 'manual'}")  # fmt: skip
    state.update(running=True, started_at=_now(), last_retrain_week=week, through_week=week,
                 reason=args.reason or "manual", params_commit=commit,
                 challenger_version=None)  # fmt: skip
    save_json(ctx.retrain_file, state)
    log.info("retrain prepared: data through %s (commit %s)", week, commit)
    return {"through_week": week, "commit": commit, "reason": state["reason"]}


def cmd_finish_retrain(ctx: Ctx, args) -> dict[str, Any]:
    """After `dvc repro`: commit params.yaml and dvc.lock, push the data, record the new version."""
    reg = load_json(resolve_path(ctx.params["paths"]["reports_dir"]) / "register.json")
    if not reg.get("version"):
        raise RuntimeError("reports/register.json has no version - did dvc repro finish?")
    pushed = None
    if ctx.rcfg.get("dvc_push", True):
        result = run_cmd([sys.executable, "-m", "dvc", "push", "-q"], timeout=1800)
        pushed = result.returncode == 0
        if not pushed:
            log.warning("dvc push failed (continuing): %s", result.stderr.strip()[-500:])
    commit = None
    state = ctx.retrain_state()
    if ctx.rcfg.get("git_commit", True):
        commit = git_commit(["params.yaml", "dvc.lock", "reports"],
                            f"retrain: register {reg['model_name']} v{reg['version']} "
                            f"(data through {state.get('through_week')})")  # fmt: skip
    state.update(challenger_version=reg["version"], trained_at=_now(), lock_commit=commit)
    save_json(ctx.retrain_file, state)
    log.info("challenger v%s registered (champion v%s), commit %s, dvc push %s",
             reg["version"], reg.get("champion_version"), commit, pushed)  # fmt: skip
    return {"challenger_version": reg["version"], "champion_version": reg.get("champion_version"),
            "commit": commit, "dvc_push": pushed}  # fmt: skip


def cmd_canary_start(ctx: Ctx, args) -> dict[str, Any]:
    """Serve the challenger next to the champion, warm it up, then give it a share of traffic."""
    client, name = registry(ctx)
    champion = alias_version(client, name, "champion")
    challenger = alias_version(client, name, "challenger")
    if not challenger or challenger == champion:
        raise RuntimeError(f"nothing to roll out: challenger={challenger}, champion={champion}")
    weight = float(ctx.ccfg.get("weight", 0.1))
    state = {"active": True, "phase": "starting", "champion_version": champion,
             "challenger_version": challenger, "weight": weight, "started_at": _now(),
             "through_week": ctx.retrain_state().get("through_week", "")}  # fmt: skip
    save_json(ctx.canary_file, state)  # saved first, so cleanup knows to undo a half start
    canary.start_canary_server()
    canary.wait_for(ctx.ccfg["challenger_url"])
    # warm the new model up before any user is routed to it (and before latency is measured)
    history = canary.load_history(ctx.params["serving_store"]["dir"])
    state["warm_up_requests"] = canary.warm_up(ctx.ccfg["challenger_url"], history,
                                               int(ctx.ccfg.get("warm_up_requests", 50)))
    canary.set_backend_canary(ctx.ccfg["backend_url"], weight)
    canary.wait_for(ctx.params["monitoring"]["backend_url"], "/health")
    state["phase"] = "serving"
    save_json(ctx.canary_file, state)
    log.info("canary live: v%s gets %.0f%% of traffic, champion v%s the rest",
             challenger, 100 * weight, champion)  # fmt: skip
    return state


def cmd_canary_evaluate(ctx: Ctx, args) -> dict[str, Any]:
    """Check the canary (traffic, errors, latency, paired hit-rate) and record the decision."""
    state = ctx.canary_state()
    if not state.get("active"):
        raise RuntimeError("no active canary")
    backend = ctx.params["monitoring"]["backend_url"]
    after = [r for r in ctx.replay_records() if r.get("finished_at", "") > state["started_at"]]
    week = after[-1]["week"] if after else None

    history = canary.load_history(ctx.params["serving_store"]["dir"])
    probe_users = sorted(history)[:: max(len(history) // 300, 1)][:300]
    min_requests = int(ctx.ccfg.get("min_requests", 100))
    probes = canary.ensure_canary_traffic(
        backend, probe_users, min_requests,
        canary.probe_budget(min_requests, float(ctx.ccfg.get("weight", 0.1))))
    live = canary.live_metrics(backend)
    paired = canary.paired_hit_rate(ctx.params, week) if week else None
    result = canary.decide(live, paired, ctx.ccfg, force_rollback=args.force_rollback)
    paired_summary = {k: v for k, v in (paired or {}).items() if k != "sample_users"}
    result.update(traffic_week=week, probe_requests=probes, live=live, paired=paired_summary)
    result["mlflow_run_id"] = _log_canary_run(ctx, state, result)
    state.update(phase="evaluated", evaluation=result)
    save_json(ctx.canary_file, state)
    for c in result["checks"]:
        mark = {True: "PASS", False: "FAIL", None: "skip"}[c["passed"]]
        log.info("  %-14s %s  %s", c["check"], mark, c["detail"])
    log.info("canary v%s -> %s", state["challenger_version"], result["decision"].upper())
    return {"decision": result["decision"], "failed": result["failed"],
            "challenger_version": state["challenger_version"]}  # fmt: skip


def _log_canary_run(ctx: Ctx, state: dict[str, Any], result: dict[str, Any]) -> str | None:
    import mlflow

    from cinematch.utils.tracking import setup_mlflow, standard_tags
    from cinematch.utils.config import TRAINING_DATA

    setup_mlflow(ctx.params)
    with mlflow.start_run(run_name=f"canary-v{state['challenger_version']}") as run:
        mlflow.set_tags({**standard_tags(ctx.params, TRAINING_DATA), "run_kind": "canary",
                         "champion_version": state["champion_version"],
                         "challenger_version": state["challenger_version"],
                         "decision": result["decision"],
                         "failed_checks": ",".join(result["failed"]) or "none"})  # fmt: skip
        mlflow.log_params({"canary_weight": state["weight"], "traffic_week": result["traffic_week"],
                           "through_week": state.get("through_week") or "cutoff"})  # fmt: skip
        metrics = {}
        for variant, m in result["live"].items():
            metrics[f"{variant}_requests"] = m["requests"]
            metrics[f"{variant}_error_rate"] = m["error_rate"]
            if m["p95_s"] is not None:
                metrics[f"{variant}_p95_ms"] = 1000 * m["p95_s"]
        for key in ("champion_hit_rate", "challenger_hit_rate", "users", "difference",
                    "ci_low", "ci_high", "mcnemar_p"):
            if result["paired"].get(key) is not None:
                metrics[f"paired_{key}"] = result["paired"][key]
        mlflow.log_metrics(metrics)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "canary_report.json"
            path.write_text(json.dumps(result, indent=2))
            mlflow.log_artifact(str(path))
        return run.info.run_id


def _finish(ctx: Ctx, state: dict[str, Any], outcome: str, reason: str) -> dict[str, Any]:
    client, name = registry(ctx)
    version = state["challenger_version"]
    client.set_model_version_tag(name, version, "canary", outcome)
    drop_alias(client, name, "challenger")
    record = {
        "outcome": outcome, "reason": reason, "finished_at": _now(),
        "challenger_version": version, "champion_version_before": state["champion_version"],
        "champion_version_after": version if outcome == "promoted" else state["champion_version"],
        "through_week": state.get("through_week"), "started_at": state.get("started_at"),
        "evaluation": state.get("evaluation"),
    }  # fmt: skip
    append_jsonl(ctx.state_dir / "canary_history.jsonl", record)
    save_json(ctx.canary_file, {"active": False, "last_outcome": outcome, "finished_at": _now(),
                                "challenger_version": version})  # fmt: skip
    rstate = ctx.retrain_state()
    rstate["running"] = False
    if outcome == "promoted":
        rstate["champion_through_week"] = state.get("through_week", "")
    save_json(ctx.retrain_file, rstate)
    return {k: v for k, v in record.items() if k != "evaluation"}


def cmd_promote(ctx: Ctx, args) -> dict[str, Any]:
    """Make the challenger the champion without downtime and remove the canary."""
    from cinematch.serve.register import promote

    state = ctx.canary_state()
    if not state.get("active"):
        raise RuntimeError("no active canary to promote")
    version, old = state["challenger_version"], state["champion_version"]
    # 1. all traffic to the challenger, so restarting model-server affects nobody
    canary.set_backend_canary(ctx.ccfg["backend_url"], 1.0)
    # 2. registry: champion -> challenger (old champion becomes previous_champion)
    promote(ctx.params, version)
    try:
        # 3. model-server reloads models:/...@champion = the new version
        canary.restart_champion_server()
        canary.wait_for(ctx.ccfg["champion_url"])
    except Exception:
        log.error("model-server did not come back with v%s - restoring champion v%s",
                  version, old)  # fmt: skip
        promote(ctx.params, old)
        canary.restart_champion_server()
        raise  # the teardown (cleanup) then rolls the canary back
    # 4. traffic back to model-server, canary gone
    canary.set_backend_canary("", 0.0)
    canary.wait_for(ctx.params["monitoring"]["backend_url"], "/health")
    canary.stop_canary_server()
    log.info("promoted v%s to champion (was v%s)", version, state["champion_version"])
    return _finish(ctx, state, "promoted", "all canary checks passed")


def cmd_rollback(ctx: Ctx, args) -> dict[str, Any]:
    """Stop the canary and keep the champion; record why."""
    state = ctx.canary_state()
    if not state.get("active"):
        raise RuntimeError("no active canary to roll back")
    canary.set_backend_canary("", 0.0)
    canary.wait_for(ctx.params["monitoring"]["backend_url"], "/health")
    canary.stop_canary_server()
    failed = (state.get("evaluation") or {}).get("failed") or []
    reason = args.reason or (f"failed checks: {', '.join(failed)}" if failed else "rolled back")
    log.info("rolled back canary v%s (%s); champion stays v%s",
             state["challenger_version"], reason, state["champion_version"])  # fmt: skip
    return _finish(ctx, state, "rolled_back", reason)


def _through_week_of(ctx: Ctx, client, name: str, version: str) -> str:
    """Training data of an older version: from its canary record or registry tag."""
    history = ctx.state_dir / "canary_history.jsonl"
    if history.exists():
        for line in reversed(history.read_text().splitlines()):
            rec = json.loads(line)
            if rec.get("outcome") == "promoted" and str(rec.get("challenger_version")) == version:
                return rec.get("through_week") or ""
    tag = (client.get_model_version(name, version).tags or {}).get("through_week", "")
    return "" if tag == "cutoff" else tag  # "" = trained on the history before the cutoff


def cmd_revert_champion(ctx: Ctx, args) -> dict[str, Any]:
    """Put an older version back in production (default: previous_champion), without
    downtime - the same moves as a canary promotion:
      1. challenger alias -> target, start it on model-canary (a broken version fails here,
         before anything that serves users is touched)
      2. all traffic to the canary   3. champion alias -> target (old -> previous_champion)
      4. restart model-server        5. traffic back, canary stopped
    Any failure restores the old champion and leaves champion-only serving."""
    from cinematch.serve.register import promote

    if ctx.canary_state().get("active"):
        raise RuntimeError("a canary is running - finish or roll it back first")
    if triggers.is_running(ctx.retrain_state()):
        raise RuntimeError("a retrain is running - wait for it to finish")
    client, name = registry(ctx)
    current = alias_version(client, name, "champion")
    target = str(args.to) if args.to else alias_version(client, name, "previous_champion")
    if not target:
        raise RuntimeError("no previous_champion to go back to - pass --to VERSION")
    if target == current:
        raise RuntimeError(f"v{target} is already the champion")
    tags = client.get_model_version(name, target).tags or {}  # raises if it doesn't exist
    if tags.get("canary") == "rolled_back" and not args.force:
        raise RuntimeError(f"v{target} failed its canary - pass --force to use it anyway")
    reason = args.reason or "manual revert"
    log.info("reverting champion v%s -> v%s (%s)", current, target, reason)

    client.set_registered_model_alias(name, "challenger", target)
    switched = False
    try:
        canary.start_canary_server()
        canary.wait_for(ctx.ccfg["challenger_url"])
        canary.warm_up(ctx.ccfg["challenger_url"],
                       canary.load_history(ctx.params["serving_store"]["dir"]),
                       int(ctx.ccfg.get("warm_up_requests", 50)))  # fmt: skip
        canary.set_backend_canary(ctx.ccfg["backend_url"], 1.0)
        canary.wait_for(ctx.params["monitoring"]["backend_url"], "/health")
        promote(ctx.params, target)
        switched = True
        canary.restart_champion_server()
        canary.wait_for(ctx.ccfg["champion_url"])
    except Exception:
        log.error("revert to v%s failed - keeping v%s", target, current)
        if switched:
            promote(ctx.params, current)
            canary.restart_champion_server()
        raise
    finally:  # whatever happened: traffic back on model-server, canary gone
        canary.set_backend_canary("", 0.0)
        canary.wait_for(ctx.params["monitoring"]["backend_url"], "/health")
        canary.stop_canary_server()
        drop_alias(client, name, "challenger")

    record = {"outcome": "reverted", "reason": reason, "finished_at": _now(),
              "challenger_version": target, "champion_version_before": current,
              "champion_version_after": target,
              "through_week": _through_week_of(ctx, client, name, target)}  # fmt: skip
    append_jsonl(ctx.state_dir / "canary_history.jsonl", record)
    save_json(ctx.canary_file, {"active": False, "last_outcome": "reverted",
                                "finished_at": record["finished_at"],
                                "challenger_version": target})  # fmt: skip
    rstate = ctx.retrain_state()
    rstate["champion_through_week"] = record["through_week"]
    save_json(ctx.retrain_file, rstate)
    log.info("champion is v%s again (was v%s)", target, current)
    return record


def cmd_retry_canary(ctx: Ctx, args) -> dict[str, Any]:
    """Canary an already-registered version again, without retraining - e.g. after the
    canary procedure itself was fixed. Same steps as the retrain DAG: challenger alias ->
    canary-start (with warm-up) -> one replayed week of live traffic -> canary-evaluate ->
    promote or rollback. Anything failing on the way rolls the canary back."""
    import argparse

    if ctx.canary_state().get("active"):
        raise RuntimeError("a canary is already running")
    if triggers.is_running(ctx.retrain_state()):
        raise RuntimeError("a retrain is running - its own canary follows")
    if not args.to:
        raise RuntimeError("pass --to VERSION (the registered version to canary)")
    client, name = registry(ctx)
    version = str(args.to)
    if version == alias_version(client, name, "champion"):
        raise RuntimeError(f"v{version} is already the champion")
    client.get_model_version(name, version)  # raises if it does not exist
    client.set_registered_model_alias(name, "challenger", version)
    try:
        state = cmd_canary_start(ctx, args)
        state["through_week"] = _through_week_of(ctx, client, name, version)
        state["retry"] = True
        save_json(ctx.canary_file, state)
        from cinematch.monitoring import replay

        if replay.main(["--next", "--pause", "0", "--params", str(ctx.params_path)]):
            raise RuntimeError("canary traffic (replay --next) failed")
        result = cmd_canary_evaluate(ctx, args)
    except Exception:
        if ctx.canary_state().get("active"):
            cmd_rollback(ctx, argparse.Namespace(reason="canary retry failed"))
        else:
            drop_alias(client, name, "challenger")
        raise
    if result.get("decision") == "promote":
        return cmd_promote(ctx, args)
    return cmd_rollback(ctx, argparse.Namespace(reason=""))  # reason = the failed checks


def cmd_cleanup(ctx: Ctx, args) -> dict[str, Any]:
    """Airflow teardown: whatever happened, leave champion-only serving behind."""
    out: dict[str, Any] = {"rolled_back": False}
    if ctx.canary_state().get("active"):
        log.warning("canary still active after the run - rolling back")
        args.reason = "pipeline failed before a decision"
        out = cmd_rollback(ctx, args)
        out["rolled_back"] = True
    state = ctx.retrain_state()
    if state.get("running"):
        state["running"] = False
        save_json(ctx.retrain_file, state)
    return out


def cmd_status(ctx: Ctx, args) -> dict[str, Any]:
    """Retrain and canary state plus the last decision, as JSON."""
    decisions = ctx.state_dir / "retrain_decisions.jsonl"
    last = decisions.read_text().splitlines()[-1] if decisions.exists() else None
    return {"retrain": ctx.retrain_state(), "canary": ctx.canary_state(),
            "replayed_weeks": len(ctx.replayed()),
            "last_decision": json.loads(last) if last else None}  # fmt: skip


COMMANDS = {
    "decide": cmd_decide,
    "watch-alerts": cmd_watch_alerts,
    "prepare": cmd_prepare,
    "finish-retrain": cmd_finish_retrain,
    "canary-start": cmd_canary_start,
    "canary-evaluate": cmd_canary_evaluate,
    "promote": cmd_promote,
    "rollback": cmd_rollback,
    "revert-champion": cmd_revert_champion,
    "retry-canary": cmd_retry_canary,
    "cleanup": cmd_cleanup,
    "status": cmd_status,
}


def main(argv: list[str] | None = None) -> int:
    """CLI for all retrain / canary steps (see COMMANDS); returns the exit code."""
    parser = argparse.ArgumentParser(description="CineMatch retrain / canary steps")
    parser.add_argument("command", choices=sorted(COMMANDS))
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--force", action="store_true",
                        help="decide/prepare: ignore limits; revert-champion: allow a version "
                             "that failed its canary")  # fmt: skip
    parser.add_argument("--to", metavar="VERSION",
                        help="revert-champion: version to restore (default previous_champion); "
                             "retry-canary: version to canary")  # fmt: skip
    parser.add_argument("--alerts", action="store_true", help="decide: also ask Alertmanager")
    parser.add_argument("--reason", default="", help="prepare/rollback/revert-champion: why")
    parser.add_argument("--through-week", default="latest", help="prepare: last replay week")
    parser.add_argument("--force-rollback", action="store_true",
                        help="canary-evaluate: fail the canary on purpose (demo)")  # fmt: skip
    args = parser.parse_args(argv)
    try:
        result = COMMANDS[args.command](Ctx(args.params), args)
    except Exception as exc:  # noqa: BLE001
        log.exception("%s failed", args.command)
        print(json.dumps({"error": str(exc)}))
        return 1
    print(json.dumps(result, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
