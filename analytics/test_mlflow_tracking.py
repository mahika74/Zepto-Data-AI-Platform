from __future__ import annotations

import json

import mlflow
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from analytics.mlflow_tracking import log_zepto_notebook_experiments


def test_logs_classification_and_regression_runs(tmp_path):
    x_class, y_class = make_classification(
        n_samples=100,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        random_state=42,
    )
    x_class = pd.DataFrame(
        x_class,
        columns=[f"feature_{index}" for index in range(x_class.shape[1])],
    )
    x_train, x_test, y_train, y_test = train_test_split(
        x_class,
        y_class,
        test_size=0.2,
        random_state=42,
        stratify=y_class,
    )

    classifier = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=500, random_state=42)),
    ])
    classifier.fit(x_train, y_train)
    class_predictions = classifier.predict(x_test)

    x_reg, y_reg = make_regression(
        n_samples=80,
        n_features=4,
        noise=8.0,
        random_state=42,
    )
    x_reg = pd.DataFrame(
        x_reg,
        columns=[f"reg_feature_{index}" for index in range(x_reg.shape[1])],
    )
    x_reg_train, x_reg_test, y_reg_train, y_reg_test = train_test_split(
        x_reg,
        y_reg,
        test_size=0.2,
        random_state=42,
    )
    regressor = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression()),
    ])
    regressor.fit(x_reg_train, y_reg_train)
    fare_predictions = regressor.predict(x_reg_test)

    tracking_db = tmp_path / "mlflow.db"
    artifact_dir = tmp_path / "artifacts"
    summary_path = tmp_path / "mlflow_run_summary.json"

    result = log_zepto_notebook_experiments(
        classification_models={
            "Test Logistic Regression": {
                "model": classifier,
                "predictions": class_predictions,
                "extra_params": {
                    "grid_search.best_cv_f1": 0.75,
                    "cv_results": pd.DataFrame([
                        {"params": "{'max_depth': 5}", "mean_test_score": 0.75},
                        {"params": "{'max_depth': 10}", "mean_test_score": 0.72},
                    ]),
                },
            }
        },
        X_test=x_test,
        y_test=y_test,
        regression_model=regressor,
        X_reg_test=x_reg_test,
        y_reg_test=y_reg_test,
        fare_predictions=fare_predictions,
        adjusted_r2=None,
        tracking_uri=f"sqlite:///{tracking_db.as_posix()}",
        experiment_name="MLflow Integration Unit Test",
        artifact_location=artifact_dir.as_uri(),
        summary_path=summary_path,
    )

    assert result["run_count"] == 2
    assert summary_path.exists()

    saved = json.loads(summary_path.read_text(encoding="utf-8"))
    assert len(saved["runs"]) == 2
    assert saved["runs"][0]["metrics"]["f1"] >= 0.0
    assert saved["runs"][1]["metrics"]["mae"] >= 0.0

    experiment = mlflow.get_experiment_by_name("MLflow Integration Unit Test")
    assert experiment is not None
    runs = mlflow.search_runs([experiment.experiment_id])
    assert len(runs) == 2
    assert "metrics.f1" in runs.columns
    assert "metrics.mae" in runs.columns

    classification_run_id = saved["runs"][0]["run_id"]
    client = mlflow.tracking.MlflowClient()
    artifact_paths = {
        item.path for item in client.list_artifacts(classification_run_id, "evaluation")
    }
    assert "evaluation/grid_search_cv_results.csv" in {
        item.path for item in client.list_artifacts(classification_run_id)
    } or "grid_search_cv_results.csv" in artifact_paths
