"""MLflow tracking helpers for the Zepto Titanic analytics notebook.

This module logs already-fitted notebook estimators. It does not retrain models
or alter the notebook's train/test split, preprocessing, or evaluation method.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

ANALYTICS_DIR = Path(__file__).resolve().parent
DEFAULT_EXPERIMENT_NAME = "Zepto - Titanic ML Experiments"


def _json_value(value: Any) -> str:
    """Convert estimator parameters into MLflow-safe string values."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return str(value)
    try:
        return json.dumps(value, sort_keys=True, default=str)
    except TypeError:
        return str(value)


def _estimator_for_params(model: Any) -> Any:
    """Return the final estimator from a sklearn Pipeline where possible."""
    named_steps = getattr(model, "named_steps", None)
    if named_steps:
        for step_name in ("classifier", "regressor", "model"):
            if step_name in named_steps:
                return named_steps[step_name]
        return list(named_steps.values())[-1]
    return model


def _as_model_input(value: Any) -> Any:
    """Convert sparse examples to dense arrays for portable model signatures."""
    if hasattr(value, "toarray"):
        return value.toarray()
    return value


def _log_model_artifact(
    mlflow_sklearn: Any,
    mlflow_models: Any,
    model: Any,
    input_example: Any,
    artifact_name: str = "model",
) -> None:
    """Log a fitted estimator with an input example and inferred signature."""
    example = _as_model_input(input_example)
    predictions = model.predict(example)
    signature = mlflow_models.infer_signature(example, predictions)

    mlflow_sklearn.log_model(
        sk_model=model,
        name=artifact_name,
        signature=signature,
        input_example=example,
        # The fitted sklearn pipelines contain NumPy dtype metadata. Explicitly
        # trust this required NumPy type when MLflow validates skops artifacts.
        skops_trusted_types=["numpy.dtype"],
    )


def _log_estimator_params(mlflow: Any, model: Any, prefix: str = "model") -> None:
    estimator = _estimator_for_params(model)
    params = estimator.get_params(deep=False) if hasattr(estimator, "get_params") else {}
    mlflow.log_params({
        f"{prefix}.{key}": _json_value(value)
        for key, value in params.items()
    })


def _classification_metrics(y_true: Any, y_pred: Any, y_score: Any) -> dict[str, float]:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_score is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
    return metrics


def _log_classification_run(
    mlflow: Any,
    mlflow_sklearn: Any,
    mlflow_models: Any,
    *,
    run_name: str,
    model: Any,
    X_test: Any,
    y_test: Any,
    predictions: Any | None = None,
    input_example: Any | None = None,
    extra_params: Mapping[str, Any] | None = None,
    model_input_note: str | None = None,
    log_model: bool = True,
    common_params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if predictions is None:
        predictions = model.predict(X_test)

    y_score = None
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_score = model.decision_function(X_test)

    metrics = _classification_metrics(y_test, predictions, y_score)
    estimator = _estimator_for_params(model)

    with mlflow.start_run(run_name=run_name) as active_run:
        mlflow.set_tags({
            "project": "Zepto Data & AI Platform",
            "module": "Analytics & Machine Learning",
            "task": "classification",
            "dataset": "Titanic (Seaborn dataset used by analytics/02_modeling.ipynb)",
            "source_notebook": "analytics/02_modeling.ipynb",
            "model_class": estimator.__class__.__name__,
            "tracking_scope": "notebook-fitted model; no retraining in tracking helper",
        })
        if model_input_note:
            mlflow.set_tag("model_input_note", model_input_note)

        mlflow.log_params({
            str(key): _json_value(value)
            for key, value in (common_params or {}).items()
        })
        _log_estimator_params(mlflow, model)
        if extra_params:
            mlflow.log_params({
                str(key): _json_value(value)
                for key, value in extra_params.items()
                if key != "cv_results"
            })
            if extra_params.get("cv_results") is not None:
                mlflow.log_text(
                    pd.DataFrame(extra_params["cv_results"]).to_csv(index=False),
                    "evaluation/grid_search_cv_results.csv",
                )

        mlflow.log_metrics(metrics)
        mlflow.log_metric("test_rows", float(len(y_test)))
        mlflow.log_dict(
            classification_report(
                y_test,
                predictions,
                output_dict=True,
                zero_division=0,
            ),
            "evaluation/classification_report.json",
        )
        mlflow.log_dict(
            {
                "labels": [0, 1],
                "matrix": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
            },
            "evaluation/confusion_matrix.json",
        )

        if log_model:
            example = input_example if input_example is not None else X_test.head(5)
            _log_model_artifact(
                mlflow_sklearn,
                mlflow_models,
                model,
                example,
            )

        return {
            "run_id": active_run.info.run_id,
            "run_name": run_name,
            "task": "classification",
            "metrics": metrics,
            "model_logged": bool(log_model),
        }


def _log_regression_run(
    mlflow: Any,
    mlflow_sklearn: Any,
    mlflow_models: Any,
    *,
    model: Any,
    X_test: Any,
    y_test: Any,
    predictions: Any,
    adjusted_r2: float | None,
    common_params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
    }
    if adjusted_r2 is not None:
        metrics["adjusted_r2"] = float(adjusted_r2)

    estimator = _estimator_for_params(model)

    with mlflow.start_run(run_name="Fare Regression - Linear Regression") as active_run:
        mlflow.set_tags({
            "project": "Zepto Data & AI Platform",
            "module": "Analytics & Machine Learning",
            "task": "regression",
            "dataset": "Titanic (Seaborn dataset used by analytics/02_modeling.ipynb)",
            "source_notebook": "analytics/02_modeling.ipynb",
            "model_class": estimator.__class__.__name__,
        })
        mlflow.log_params({
            str(key): _json_value(value)
            for key, value in (common_params or {}).items()
        })
        _log_estimator_params(mlflow, model)
        mlflow.log_metrics(metrics)
        mlflow.log_metric("test_rows", float(len(y_test)))
        mlflow.log_dict(
            {
                "target": "fare",
                "metrics": metrics,
                "note": "Fare prediction is a separate regression task from survival classification.",
            },
            "evaluation/regression_metrics.json",
        )
        _log_model_artifact(
            mlflow_sklearn,
            mlflow_models,
            model,
            X_test.head(5),
        )

        return {
            "run_id": active_run.info.run_id,
            "run_name": "Fare Regression - Linear Regression",
            "task": "regression",
            "metrics": metrics,
            "model_logged": True,
        }


def log_zepto_notebook_experiments(
    *,
    classification_models: Mapping[str, Mapping[str, Any]],
    X_test: Any,
    y_test: Any,
    regression_model: Any,
    X_reg_test: Any,
    y_reg_test: Any,
    fare_predictions: Any,
    adjusted_r2: float | None,
    common_classification_params: Mapping[str, Any] | None = None,
    common_regression_params: Mapping[str, Any] | None = None,
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    artifact_location: str | None = None,
    summary_path: str | Path | None = None,
) -> dict[str, Any]:
    """Log fitted notebook models, parameters, metrics and artifacts.

    classification_models maps a run name to a dictionary with:
      - model: fitted sklearn estimator or Pipeline (required)
      - predictions: notebook test predictions (optional; calculated if absent)
      - input_data: data accepted by model.predict (optional; defaults to X_test)
      - input_example: small example accepted by the model (optional)
      - extra_params: additional experiment parameters (optional)
      - model_input_note: note for models that accept transformed features
      - log_model: whether to log the model artifact (default True)

    The helper deliberately logs already-fitted estimators; it does not retrain.
    """
    import mlflow
    import mlflow.models
    import mlflow.sklearn

    analytics_dir = ANALYTICS_DIR
    database_path = analytics_dir / "mlflow.db"
    artifacts_dir = analytics_dir / "mlartifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    resolved_tracking_uri = (
        tracking_uri
        or os.getenv("MLFLOW_TRACKING_URI")
        or f"sqlite:///{database_path.resolve().as_posix()}"
    )
    mlflow.set_tracking_uri(resolved_tracking_uri)

    existing_experiment = mlflow.get_experiment_by_name(experiment_name)
    if existing_experiment is None:
        location = artifact_location or artifacts_dir.resolve().as_uri()
        mlflow.create_experiment(
            name=experiment_name,
            artifact_location=location,
            tags={
                "project": "Zepto Data & AI Platform",
                "module": "Analytics & Machine Learning",
            },
        )
    mlflow.set_experiment(experiment_name)

    classification_common = dict(common_classification_params or {})
    classification_common.setdefault("test_rows", len(y_test))
    classification_common.setdefault("split_strategy", "stratified train_test_split")
    classification_common.setdefault("test_size", 0.2)
    classification_common.setdefault("random_state", 42)

    run_summaries = []
    for run_name, run_config in classification_models.items():
        model = run_config["model"]
        x_for_model = run_config.get("input_data", X_test)
        example = run_config.get("input_example")
        if example is None:
            example = x_for_model.head(5) if hasattr(x_for_model, "head") else x_for_model[:5]

        run_summaries.append(
            _log_classification_run(
                mlflow,
                mlflow.sklearn,
                mlflow.models,
                run_name=run_name,
                model=model,
                X_test=x_for_model,
                y_test=y_test,
                predictions=run_config.get("predictions"),
                input_example=example,
                extra_params=run_config.get("extra_params"),
                model_input_note=run_config.get("model_input_note"),
                log_model=run_config.get("log_model", True),
                common_params=classification_common,
            )
        )

    regression_common = dict(common_regression_params or {})
    regression_common.setdefault("test_rows", len(y_reg_test))
    regression_common.setdefault("split_strategy", "train_test_split")
    regression_common.setdefault("test_size", 0.2)
    regression_common.setdefault("random_state", 42)

    run_summaries.append(
        _log_regression_run(
            mlflow,
            mlflow.sklearn,
            mlflow.models,
            model=regression_model,
            X_test=X_reg_test,
            y_test=y_reg_test,
            predictions=fare_predictions,
            adjusted_r2=adjusted_r2,
            common_params=regression_common,
        )
    )

    summary = {
        "experiment_name": experiment_name,
        "tracking_uri": resolved_tracking_uri,
        "run_count": len(run_summaries),
        "runs": run_summaries,
    }

    output_path = Path(summary_path) if summary_path else analytics_dir / "mlflow_run_summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
