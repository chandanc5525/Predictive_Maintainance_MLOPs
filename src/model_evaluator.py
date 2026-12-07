"""
Module: model_evaluator.py

Purpose:
Evaluate the performance of the trained classification model.

Responsibilities:
- Generate test predictions.
- Calculate classification metrics.
- Generate confusion matrix.
- Generate classification report.
- Save evaluation metrics.
"""

import logging
import json

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

logger = logging.getLogger(__name__)


def model_evaluator(model, X_test, y_test):
    """
    Evaluate the trained classification model.

    Args:
        model: Trained classification model.
        X_test: Transformed testing features.
        y_test: Original testing target.

    Returns:
        dict: Model evaluation metrics.

    Raises:
        Exception: If model evaluation fails.
    """

    try:
        logger.info("Starting model evaluation.")

        # Step 1: Generate Predictions
        y_pred = model.predict(X_test)

        # Step 2: Calculate Classification Metrics
        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test,
            y_pred,
            average="binary",
            pos_label=1,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            y_pred,
            average="binary",
            pos_label=1,
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            y_pred,
            average="binary",
            pos_label=1,
            zero_division=0
        )

        # Step 3: Confusion Matrix
        cm = confusion_matrix(
            y_test,
            y_pred,
            labels=[0, 1]
        )

        # Step 4: Classification Report
        report = classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["No Failure", "Failure"],
            output_dict=True,
            zero_division=0
        )

        # Step 5: ROC-AUC
        roc_auc = None

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(X_test)

            classes = list(model.classes_)

            if 1 in classes and len(set(y_test)) == 2:
                positive_index = classes.index(1)

                roc_auc = roc_auc_score(
                    y_test,
                    probabilities[:, positive_index]
                )

        # Step 6: Prepare Evaluation Results
        metrics = {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "roc_auc": (
                float(roc_auc)
                if roc_auc is not None
                else None
            ),
            "confusion_matrix": cm.tolist(),
            "classification_report": report
        }

        # Step 7: Save Evaluation Metrics
        metrics_path = Path("models/evaluation_metrics.json")

        metrics_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(metrics_path, "w") as file:
            json.dump(metrics, file, indent=4)

        # Step 8: Log Results
        logger.info("Model Evaluation Results:")
        logger.info("Accuracy: %.4f", accuracy)
        logger.info("Precision: %.4f", precision)
        logger.info("Recall: %.4f", recall)
        logger.info("F1 Score: %.4f", f1)

        if roc_auc is not None:
            logger.info("ROC-AUC: %.4f", roc_auc)

        logger.info("Confusion Matrix:\n%s", cm)

        logger.info(
            "Evaluation metrics saved at %s",
            metrics_path
        )

        return metrics

    except Exception:
        logger.exception("Model evaluation failed.")
        raise
