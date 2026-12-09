"""Reproducible run metadata for Iris model training."""
from __future__ import annotations

import hashlib
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn


def sha256_file(path: str | Path) -> str:
    """Hash the exact bytes of a file in bounded memory."""
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_dataframe_bytes(frame: pd.DataFrame) -> bytes:
    """Serialize a dataframe deterministically for a reproducible fingerprint."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if frame.empty:
        raise ValueError("Cannot fingerprint an empty dataframe")
    if not frame.columns.is_unique:
        raise ValueError("Cannot fingerprint a dataframe with duplicate columns")
    return frame.to_csv(
        index=False,
        lineterminator="\n",
        float_format="%.17g",
    ).encode("utf-8")


def canonical_dataframe_sha256(frame: pd.DataFrame) -> str:
    """Fingerprint the canonical CSV serialization used for the training run."""
    return hashlib.sha256(canonical_dataframe_bytes(frame)).hexdigest()


def build_run_metadata(
    *,
    dataset: pd.DataFrame,
    model_path: str | Path,
    selected_model: str,
    selected_parameters: dict,
    cv_accuracy: float,
    cv_accuracy_std: float,
    test_metrics: dict[str, float],
    roc_auc_ovr: float | None,
    random_state: int,
    test_fraction: float,
    cv_folds: int,
    training_rows: int,
    testing_rows: int,
    features: list[str],
    classes: list[str],
) -> dict:
    """Build run metadata with CV selection and held-out test kept separate."""
    if not isinstance(selected_model, str) or not selected_model.strip():
        raise ValueError("selected_model must be a non-empty string")
    if not isinstance(selected_parameters, dict):
        raise TypeError("selected_parameters must be a dictionary")
    for value, name in (
        (cv_accuracy, "cv_accuracy"),
        (cv_accuracy_std, "cv_accuracy_std"),
        (test_fraction, "test_fraction"),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
            raise ValueError(f"{name} must be numeric")
        if not np.isfinite(float(value)):
            raise ValueError(f"{name} must be finite")
    if not 0.0 <= float(cv_accuracy) <= 1.0:
        raise ValueError("cv_accuracy must be between 0 and 1")
    if float(cv_accuracy_std) < 0.0:
        raise ValueError("cv_accuracy_std cannot be negative")
    if not 0.0 < float(test_fraction) < 1.0:
        raise ValueError("test_fraction must be between 0 and 1")
    if training_rows + testing_rows != len(dataset):
        raise ValueError("training_rows + testing_rows must equal dataset rows")

    model_file = Path(model_path)
    if not model_file.is_file():
        raise FileNotFoundError(f"Model artifact not found: {model_file}")

    required_test_metrics = {
        "accuracy", "macro_precision", "macro_recall", "macro_f1"
    }
    missing = required_test_metrics.difference(test_metrics)
    if missing:
        raise ValueError(f"Missing held-out test metrics: {sorted(missing)}")
    clean_test_metrics = {}
    for key in sorted(required_test_metrics):
        value = float(test_metrics[key])
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"test metric {key} must be finite and between 0 and 1")
        clean_test_metrics[key] = value

    if roc_auc_ovr is not None:
        roc_auc_ovr = float(roc_auc_ovr)
        if not np.isfinite(roc_auc_ovr) or not 0.0 <= roc_auc_ovr <= 1.0:
            raise ValueError("roc_auc_ovr must be None or between 0 and 1")

    serialized_dataset = canonical_dataframe_bytes(dataset)
    now = datetime.now(timezone.utc).isoformat()
    return {
        "project": "Iris Intelligence Pro",
        "recorded_at_utc": now,
        "selected_model": selected_model,
        "selection_metric": "stratified_cross_validation_accuracy",
        "selected_parameters": selected_parameters,
        "cross_validation": {
            "metric": "accuracy",
            "mean": float(cv_accuracy),
            "standard_deviation": float(cv_accuracy_std),
            "folds": int(cv_folds),
            "evaluation_scope": "training_partition_only",
            "used_for_model_selection": True,
        },
        "held_out_test": {
            **clean_test_metrics,
            "macro_roc_auc_ovr": roc_auc_ovr,
            "samples": int(testing_rows),
            "evaluation_scope": "untouched_stratified_holdout",
            "used_for_model_selection": False,
        },
        "split": {
            "method": "stratified_train_test_split",
            "random_state": int(random_state),
            "test_fraction": float(test_fraction),
            "training_rows": int(training_rows),
            "testing_rows": int(testing_rows),
        },
        "dataset": {
            "source": "sklearn.datasets.load_iris",
            "rows": int(len(dataset)),
            "columns": [str(column) for column in dataset.columns],
            "canonical_csv_sha256": hashlib.sha256(serialized_dataset).hexdigest(),
            "canonical_serialization": "UTF-8 CSV, index=false, LF line endings, float_format=%.17g",
            "scikit_learn_version": sklearn.__version__,
        },
        "model_artifact": {
            "file_name": model_file.name,
            "file_size_bytes": model_file.stat().st_size,
            "sha256": sha256_file(model_file),
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "code_revision": os.getenv("GITHUB_SHA"),
        "features": list(features),
        "classes": list(classes),
        "limitations": (
            "This run uses the classic 150-row Iris benchmark and a 30-row "
            "random stratified holdout. It is not independent-market or "
            "real-world validation. The canonical data hash identifies the "
            "serialized dataframe used by this run."
        ),
    }


def write_run_metadata(output_path: str | Path, **kwargs) -> dict:
    """Write run metadata as strict JSON."""
    metadata = build_run_metadata(**kwargs)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(metadata, indent=4, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return metadata
