"""
Module: model_builder.py

Purpose:
Train machine learning models using FLAML AutoML.

Responsibilities:
- Configure AutoML.
- Train classification models.
- Select the best estimator.
- Save the best model as a pickle file.
"""

import logging
import pickle

from flaml import AutoML

from config import (
    TIME_BUDGET,
    METRIC,
    TASK,
    ESTIMATOR_LIST,
    VERBOSE,
    RANDOM_STATE,
    MODEL_DIR,
    MODEL_PATH
)

logger = logging.getLogger(__name__)


def model_builder(X_train, y_train):
    """
    Train and save the best FLAML classification model.

    Args:
        X_train: Preprocessed training features.
        y_train: Training target.

    Returns:
        object: Best trained classification model.

    Raises:
        Exception: If model training fails.
    """

    try:
        logger.info("Starting FLAML AutoML training.")

        # Step 1: Initialize AutoML
        automl = AutoML()

        # Step 2: Train Models
        automl.fit(
            X_train=X_train,
            y_train=y_train,
            task=TASK,
            metric=METRIC,
            time_budget=TIME_BUDGET,
            estimator_list=ESTIMATOR_LIST,
            eval_method="auto",
            seed=RANDOM_STATE,
            verbose=VERBOSE
        )

        # Step 3: Retrieve Best Model
        best_model = automl.model

        logger.info(
            "Best Estimator Selected: %s",
            automl.best_estimator
        )

        logger.info(
            "Best Validation Score: %s",
            automl.best_loss
        )

        # Step 4: Save Best Model
        MODEL_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(MODEL_PATH, "wb") as file:
            pickle.dump(best_model, file)

        logger.info(
            "Best model saved successfully: %s",
            MODEL_PATH
        )

        return best_model

    except Exception:
        logger.exception("FLAML model training failed.")
        raise
