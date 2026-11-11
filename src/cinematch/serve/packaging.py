"""Everything needed to build the MLflow pyfunc model, shared by export and register.

Both stages call model_kwargs(), so the locally saved model (DVC output) and the
registered model (MLflow Model Registry) are built from exactly the same inputs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cryptography
import mlflow
import numpy as np
import pandas as pd

from cinematch.security.crypto import load_npz
from cinematch.serve.pyfunc_model import SIGNATURE, CineMatchModel
from cinematch.serve.recommender import RecommenderConfig
from cinematch.utils.config import FACTORS_FILE, PROJECT_ROOT, RERANKER_FILE, resolve_path


def factors_path(params: dict[str, Any]) -> Path:
    """Path of the encrypted final ALS factors."""
    return resolve_path(params["paths"].get("model_dir", "models")) / FACTORS_FILE


def pyfunc_dir(params: dict[str, Any]) -> Path:
    """Folder of the packaged MLflow model."""
    return resolve_path(params["paths"].get("model_dir", "models")) / "cinematch_pyfunc"


def reranker_path(params: dict[str, Any]) -> Path:
    """Path of the encrypted re-ranker."""
    return resolve_path(params["paths"].get("model_dir", "models")) / RERANKER_FILE


def build_config(params: dict[str, Any]) -> RecommenderConfig:
    """Serving settings (ALS parameters, k limits, candidate count) from params.yaml."""
    als, serve = params["als"], params.get("serve", {})
    return RecommenderConfig(
        implicit_prefs=bool(als.get("implicit_prefs", False)),
        alpha=float(als.get("alpha", 1.0)),
        implicit_center=float(als.get("implicit_center", 3.0)),
        reg_param=float(als["reg_param"]),
        min_item_ratings=int(als.get("min_item_ratings", 0)),
        min_fold_in_ratings=int(serve.get("min_fold_in_ratings", 1)),
        default_k=int(serve.get("default_k", 10)),
        max_k=int(serve.get("max_k", 100)),
        require_encrypted=True,  # a plaintext factor file swapped in is refused
    )


def check_factors_match_params(npz_path: Path, config: RecommenderConfig) -> None:
    """The factor file records the settings it was trained with; they must match params.yaml.

    Catches e.g. a stale factor file paired with edited params - the fold-in
    maths would silently use the wrong alpha/regularisation otherwise.
    """
    data = load_npz(npz_path, allow_plaintext=False)
    missing = {"implicit_prefs", "reg_param", "min_item_ratings"} - set(data.files)
    if missing:
        raise ValueError(f"factor file has no record of {sorted(missing)} - rerun train_final")
    checks = {
        "implicit_prefs": (bool(data["implicit_prefs"]), config.implicit_prefs),
        "reg_param": (float(data["reg_param"]), config.reg_param),
        "min_item_ratings": (int(data["min_item_ratings"]), config.min_item_ratings),
    }
    # alpha / implicit_center are recorded by newer train_final runs only
    if "alpha" in data.files:
        checks["alpha"] = (float(data["alpha"]), config.alpha)
    if "implicit_center" in data.files:
        checks["implicit_center"] = (float(data["implicit_center"]), config.implicit_center)
    bad = {k: v for k, v in checks.items() if v[0] != v[1]}
    if bad:
        detail = ", ".join(f"{k}: trained={a} params={b}" for k, (a, b) in bad.items())
        raise ValueError(f"factor file does not match params.yaml ({detail}) - rerun train_final")


def input_example(npz_path: Path) -> pd.DataFrame:
    """Three requests covering the three strategies (known user, fold-in, popularity)."""
    data = load_npz(npz_path, allow_plaintext=False)
    known_user = int(data["user_ids"][0])
    some_movies = [int(m) for m in data["pop_item_ids"][:3]]
    ratings = {str(m): r for m, r in zip(some_movies, (5.0, 4.5, 2.0))}
    return pd.DataFrame(
        [
            {"user_id": known_user, "ratings_json": "", "exclude_json": "[]", "k": 5},
            {"user_id": -1, "ratings_json": json.dumps(ratings), "exclude_json": "[]", "k": 5},
            {"user_id": -1, "ratings_json": "", "exclude_json": "[]", "k": 5},
        ]
    )


def pip_requirements() -> list[str]:
    """Exact package versions the served model needs (no Spark)."""
    return [
        f"mlflow=={mlflow.__version__}",
        f"numpy=={np.__version__}",
        f"pandas=={pd.__version__}",
        f"cryptography=={cryptography.__version__}",  # decrypts the factors
    ]


def model_kwargs(params: dict[str, Any], config_path: Path) -> dict[str, Any]:
    """Arguments for mlflow.pyfunc.save/log_model: the model class, artifacts, code and
    requirements.
    """
    npz = factors_path(params)
    artifacts = {"factors": str(npz), "config": str(config_path)}
    reranker = reranker_path(params)
    if reranker.exists():  # hybrid re-ranker (train_reranker stage), encrypted
        artifacts["reranker"] = str(reranker)
    return {
        "python_model": CineMatchModel(),
        "artifacts": artifacts,
        # ship our own package with the model, so serving needs no install (and no Spark)
        "code_paths": [str(PROJECT_ROOT / "src" / "cinematch")],
        "pip_requirements": pip_requirements(),
        "signature": SIGNATURE,
        "input_example": input_example(npz),
        "metadata": {"cutoff_date": str(params["data"]["cutoff_date"])},
    }
