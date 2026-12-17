"""Train, compare, and register churn classifiers with MLflow."""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from churn_service.data import load_dataset, split_features_target
from churn_service.features import build_model_candidates, build_pipeline

MODEL_NAME = "customer-churn-classifier"


def train(
    dataset_path: str | None = None,
    artifact_dir: str | Path = "artifacts",
) -> dict[str, dict[str, float | str]]:
    frame = load_dataset(dataset_path)
    features, target = split_features_target(frame)
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("customer-churn")
    results: dict[str, dict[str, float | str]] = {}
    best: tuple[float, str, object] | None = None

    for name, classifier in build_model_candidates().items():
        pipeline = build_pipeline(classifier)
        with mlflow.start_run(run_name=name) as run:
            pipeline.fit(x_train, y_train)
            probabilities = pipeline.predict_proba(x_test)[:, 1]
            predictions = (probabilities >= 0.5).astype(int)
            metrics = {
                "roc_auc": float(roc_auc_score(y_test, probabilities)),
                "accuracy": float(accuracy_score(y_test, predictions)),
                "f1": float(f1_score(y_test, predictions, zero_division=0)),
            }
            mlflow.log_params({"model": name, "test_size": 0.2, "random_state": 42})
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(pipeline, artifact_path="model")
            mlflow.set_tag("selection_metric", "roc_auc")
            results[name] = {**metrics, "run_id": run.info.run_id}
            if best is None or metrics["roc_auc"] > best[0]:
                best = (metrics["roc_auc"], name, pipeline)

    if best is None:
        raise RuntimeError("No candidate model was trained.")

    output = Path(artifact_dir)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(best[2], output / "churn_model.joblib")
    summary = {
        "selected_model": best[1],
        "selection_metric": "roc_auc",
        "models": results,
    }
    (output / "training_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    selected_run_id = str(results[best[1]]["run_id"])
    mlflow.register_model(f"runs:/{selected_run_id}/model", MODEL_NAME)
    print(json.dumps(summary, indent=2))
    return results


if __name__ == "__main__":
    train(
        dataset_path=os.getenv("DATASET_PATH"),
        artifact_dir=os.getenv("ARTIFACT_DIR", "artifacts"),
    )
