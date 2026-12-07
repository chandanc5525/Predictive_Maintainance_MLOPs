"""
Module: model_predictor.py

Purpose:
Generate predictions using the saved ML model.

Responsibilities:
- Load saved transformer.
- Load best trained model.
- Prepare incoming raw data.
- Apply the fitted transformer.
- Generate predictions and probabilities.
"""

import logging
import pickle

import pandas as pd

from config import MODEL_PATH, TRANSFORMER_PATH

logger = logging.getLogger(__name__)


def model_predictor(data):
    """
    Generate predictions for new raw input records.

    Args:
        data (pd.DataFrame): Raw input dataset.

    Returns:
        pd.DataFrame: Predictions and failure probabilities.

    Raises:
        ValueError: If required features are missing.
        Exception: If prediction fails.
    """

    try:
        logger.info("Starting model prediction.")

        # Step 1: Validate Input
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame.")

        if data.empty:
            raise ValueError("Prediction input is empty.")

        # Step 2: Load Transformer
        with open(TRANSFORMER_PATH, "rb") as file:
            transformer_bundle = pickle.load(file)

        preprocessor = transformer_bundle["preprocessor"]
        feature_columns = transformer_bundle["feature_columns"]

        # Step 3: Load Best Model
        with open(MODEL_PATH, "rb") as file:
            model = pickle.load(file)

        # Step 4: Remove Target and Unwanted Columns
        X = data.drop(
            columns=[
                transformer_bundle["target_column"],
                *transformer_bundle["drop_columns"]
            ],
            errors="ignore"
        )

        # Step 5: Validate Required Features
        missing_features = [
            col for col in feature_columns
            if col not in X.columns
        ]

        if missing_features:
            raise ValueError(
                f"Missing required features: {missing_features}"
            )

        # Step 6: Maintain Training Feature Order
        X = X[feature_columns]

        # Step 7: Apply Fitted Transformer
        X_processed = preprocessor.transform(X)

        # Step 8: Generate Predictions
        predictions = model.predict(X_processed)

        results = pd.DataFrame(
            {
                "predicted_failure": predictions
            },
            index=data.index
        )

        # Step 9: Generate Failure Probabilities
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(X_processed)

            classes = list(model.classes_)

            if 1 in classes:
                failure_index = classes.index(1)

                results["failure_probability"] = (
                    probabilities[:, failure_index]
                )

        logger.info("Prediction completed successfully.")

        return results

    except Exception:
        logger.exception("Model prediction failed.")
        raise
