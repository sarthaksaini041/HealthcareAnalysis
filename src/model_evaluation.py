import json

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from utils import ensure_parent_dir, load_params, setup_logger

logger = setup_logger("model_evaluation")


def main() -> None:
    params = load_params()

    model_path = "models/model.pkl"
    test_path = params["data"]["test_path"]
    target_col = params["data"]["target_col"]
    metrics_path = "reports/metrics.json"
    cm_path = "reports/confusion_matrix.png"

    test_df = pd.read_csv(test_path)
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col].astype(int)

    model = joblib.load(model_path)
    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    else:
        y_score = y_pred

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_score)),
    }

    ensure_parent_dir(metrics_path)
    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="Blues")
    plt.tight_layout()
    ensure_parent_dir(cm_path)
    plt.savefig(cm_path, dpi=150)
    plt.close()

    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment_name"])

    with mlflow.start_run(run_name="random_forest_evaluation"):
        mlflow.log_param("algorithm", params["model"]["algorithm"])
        for name, value in params["model"]["random_forest"].items():
            mlflow.log_param(f"rf_{name}", value)
        mlflow.log_param("test_size", params["data"]["test_size"])
        mlflow.log_param("random_state", params["data"]["random_state"])

        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)

        mlflow.log_artifact(metrics_path)
        mlflow.log_artifact(cm_path)
        mlflow.sklearn.log_model(model, name="model")

    logger.info("Saved metrics to %s", metrics_path)
    logger.info("Saved confusion matrix to %s", cm_path)


if __name__ == "__main__":
    main()
