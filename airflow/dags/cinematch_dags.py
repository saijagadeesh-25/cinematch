"""CineMatch Airflow DAGs (Phase 8b) - the automated AIOps loop.

    cinematch_weekly       replay the next week -> decide (drift / quality / age / alerts)
                           -> trigger cinematch_retrain if needed
    cinematch_alert_watch  every 5 min: a fresh Alertmanager alert with action=retrain
                           -> trigger cinematch_retrain
    cinematch_retrain      add replayed weeks to the training data -> dvc repro (train,
                           sanity gate, register challenger) -> canary at 10 % -> one week
                           of mixed traffic -> evaluate -> promote or roll back
    cinematch_revert_champion  manual: put an older model version back in production
                           (default previous_champion), same zero-downtime switch as a promotion
    cinematch_backup       nightly: keyring check -> encrypted backup (verified) -> prune
                           old backups (Phase 9)

Airflow only orchestrates. Every task runs a command of the project in the `cinematch`
conda env (CINEMATCH_PYTHON), inside the repo (CINEMATCH_REPO); the logic lives in
src/cinematch/retrain/ and is unit-tested there. Each command prints a JSON line that
Airflow keeps as the task's XCom.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.providers.standard.operators.empty import EmptyOperator
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import DAG, Param, task

REPO = os.environ.get("CINEMATCH_REPO", str(Path.home() / "cinematch"))
PY = os.environ.get(
    "CINEMATCH_PYTHON", str(Path.home() / "miniconda3" / "envs" / "cinematch" / "bin" / "python")
)
BIN = str(Path(PY).parent)
# None = run on demand ("Trigger" button). E.g. "@hourly" simulates one week per hour.
WEEKLY_SCHEDULE = os.environ.get("CINEMATCH_WEEKLY_SCHEDULE") or None

ENV = {
    "PATH": f"{BIN}:{os.environ.get('PATH', '/usr/local/bin:/usr/bin:/bin')}",
    "SPARK_LOCAL_IP": "127.0.0.1",
    "DVC_PAGER": "cat",
    "PYTHONUNBUFFERED": "1",
}
CYCLE = f"{PY} -m cinematch.retrain.cycle"
REPLAY = f"{PY} -m cinematch.monitoring.replay"
DEFAULTS = {"owner": "cinematch", "retries": 0}
START = datetime(2026, 1, 1)


def _json_last_line(output: str):
    """XCom = the JSON object our commands print last (plain text otherwise)."""
    try:
        return json.loads(output)
    except (TypeError, ValueError):
        return output


def cm(task_id: str, command: str, env: dict | None = None, **kwargs) -> BashOperator:
    """A BashOperator that runs one project command in the cinematch env, from the repo folder."""
    return BashOperator(
        task_id=task_id,
        bash_command=command,
        cwd=REPO,
        env={**ENV, **(env or {})},
        append_env=True,
        output_processor=_json_last_line,
        **kwargs,
    )


def _wants_retrain(decision) -> bool:
    return isinstance(decision, dict) and bool(decision.get("retrain"))


REASONS = "{{ ti.xcom_pull(task_ids='%s')['reasons'] | join('; ') }}"

# ---------------------------------------------------------------- weekly cycle
with DAG(
    dag_id="cinematch_weekly",
    description="Replay one week of traffic, check drift/quality, trigger retraining",
    schedule=WEEKLY_SCHEDULE,
    start_date=START,
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULTS,
    params={
        "force_retrain": Param(False, type="boolean",
                               description="Retrain even if every check is within limits"),
    },  # fmt: skip
    tags=["cinematch", "monitoring"],
    doc_md=__doc__,
):
    replay_week = cm("replay_week", f"{REPLAY} --next", execution_timeout=timedelta(minutes=30))
    decide = cm(
        "decide",
        CYCLE + " decide --alerts{% if params.force_retrain %} --force{% endif %}",
    )

    @task.branch(task_id="retrain_needed")
    def retrain_needed(**context):
        decision = context["ti"].xcom_pull(task_ids="decide")
        return "trigger_retrain" if _wants_retrain(decision) else "no_retrain"

    trigger = TriggerDagRunOperator(
        task_id="trigger_retrain",
        trigger_dag_id="cinematch_retrain",
        conf={"reason": REASONS % "decide"},
    )
    no_retrain = EmptyOperator(task_id="no_retrain")
    replay_week >> decide >> retrain_needed() >> [trigger, no_retrain]

# ---------------------------------------------------------------- alert-driven retraining
with DAG(
    dag_id="cinematch_alert_watch",
    description="Start a retrain when Alertmanager fires an alert labelled action=retrain",
    schedule="*/5 * * * *",
    start_date=START,
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULTS,
    tags=["cinematch", "monitoring"],
    doc_md=__doc__,
):
    watch = cm("watch_alerts", f"{CYCLE} watch-alerts", execution_timeout=timedelta(minutes=2))

    @task.branch(task_id="alert_needs_retrain")
    def alert_needs_retrain(**context):
        decision = context["ti"].xcom_pull(task_ids="watch_alerts")
        return "trigger_retrain" if _wants_retrain(decision) else "nothing_to_do"

    trigger = TriggerDagRunOperator(
        task_id="trigger_retrain",
        trigger_dag_id="cinematch_retrain",
        conf={"reason": REASONS % "watch_alerts"},
    )
    nothing = EmptyOperator(task_id="nothing_to_do")
    watch >> alert_needs_retrain() >> [trigger, nothing]

# ---------------------------------------------------------------- retrain + canary
with DAG(
    dag_id="cinematch_retrain",
    description="Retrain on new data, canary the challenger, promote or roll back",
    schedule=None,
    start_date=START,
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULTS,
    params={
        "reason": Param("manual", type="string", description="Why this retrain runs"),
        "through_week": Param("latest", type="string",
                              description="Last replay week to train on (latest = last replayed)"),
        "force_rollback": Param(False, type="boolean",
                                description="Demo: fail the canary on purpose -> rollback"),
    },  # fmt: skip
    tags=["cinematch", "training"],
    doc_md=__doc__,
):
    prepare = cm(
        "prepare",
        f'{CYCLE} prepare --reason "$CM_REASON" --through-week "$CM_WEEK"',
        env={"CM_REASON": "{{ params.reason }}", "CM_WEEK": "{{ params.through_week }}"},
    )
    dvc_repro = cm("dvc_repro", f"{BIN}/dvc repro", execution_timeout=timedelta(hours=4))
    finish = cm("finish_retrain", f"{CYCLE} finish-retrain", execution_timeout=timedelta(hours=1))
    canary_start = cm("canary_start", f"{CYCLE} canary-start",
                      execution_timeout=timedelta(minutes=15))  # fmt: skip
    canary_traffic = cm("canary_traffic", f"{REPLAY} --next",
                        execution_timeout=timedelta(minutes=30))  # fmt: skip
    evaluate = cm(
        "canary_evaluate",
        CYCLE + " canary-evaluate{% if params.force_rollback %} --force-rollback{% endif %}",
        execution_timeout=timedelta(minutes=30),
    )

    @task.branch(task_id="promote_or_rollback")
    def promote_or_rollback(**context):
        result = context["ti"].xcom_pull(task_ids="canary_evaluate")
        ok = isinstance(result, dict) and result.get("decision") == "promote"
        return "promote" if ok else "rollback"

    promote = cm("promote", f"{CYCLE} promote", execution_timeout=timedelta(minutes=20))
    rollback = cm("rollback", f"{CYCLE} rollback", execution_timeout=timedelta(minutes=20))
    # teardown: runs even if a step above failed, so a canary is never left behind
    cleanup = cm("cleanup", f"{CYCLE} cleanup", execution_timeout=timedelta(minutes=20))

    (
        prepare
        >> dvc_repro
        >> finish
        >> canary_start
        >> canary_traffic
        >> evaluate
        >> promote_or_rollback()
        >> [promote, rollback]
        >> cleanup.as_teardown(setups=prepare)
    )

# ---------------------------------------------------------------- manual champion revert
with DAG(
    dag_id="cinematch_revert_champion",
    description="Put an older model version back in production, without downtime",
    schedule=None,
    start_date=START,
    catchup=False,
    max_active_runs=1,
    default_args={**DEFAULTS, "retries": 0},  # a half-done switch is undone, never retried
    params={
        "to_version": Param("", type="string",
                            description="Version to restore (empty = previous_champion)"),
        "reason": Param("manual revert", type="string", description="Why (kept in history)"),
    },  # fmt: skip
    tags=["cinematch", "operations"],
    doc_md=__doc__,
):
    cm(
        "revert_champion",
        CYCLE + ' revert-champion --reason "$CM_REASON"'
        '{% if params.to_version %} --to "$CM_TO"{% endif %}',
        env={"CM_REASON": "{{ params.reason }}", "CM_TO": "{{ params.to_version }}"},
        execution_timeout=timedelta(minutes=20),
    )

# ---------------------------------------------------------------- encrypted backup
BACKUP = f"{PY} -m cinematch.security.backup"
with DAG(
    dag_id="cinematch_backup",
    description="Daily encrypted backup of MLflow, the app database and monitoring state",
    schedule="17 2 * * *",  # every night at 02:17 (off the hour on purpose)
    start_date=START,
    catchup=False,
    max_active_runs=1,
    default_args={**DEFAULTS, "retries": 1, "retry_delay": timedelta(minutes=10)},
    tags=["cinematch", "security"],
    doc_md=__doc__,
):
    keys_ok = cm("keys_check", f"{PY} -m cinematch.security.keys check")
    create = cm("backup_create", f"{BACKUP} create",  # verifies the new archive too
                execution_timeout=timedelta(hours=1))  # fmt: skip
    prune = cm("backup_prune", f"{BACKUP} prune")
    keys_ok >> create >> prune
