"""
Module: main.py

Purpose:
Main entry point for the Preventive Maintenance
Prediction System.

Responsibilities:
- Initialize project directories.
- Configure logging.
- Execute data ingestion.
- Execute data preprocessing.
- Train FLAML AutoML model.
- Evaluate trained model.
"""

import logging

from config import (
    RAW_DIR,
    INGESTED_DIR,
    MODEL_DIR,
    LOG_DIR
)

from src.utils import (
    setup_logging,
    create_directories
)

from src.data_ingestion import data_ingestion
from src.data_preprocesing import data_preprocessing
from src.model_builder import model_builder
from src.model_evaluator import model_evaluator


logger = logging.getLogger(__name__)


def main():
    """
    Execute the complete preventive maintenance ML pipeline.

    Returns:
        dict: Model evaluation results.
    """

    try:

        # Step 1: Initialize Project Directories
        create_directories([
            RAW_DIR,
            INGESTED_DIR,
            MODEL_DIR,
            LOG_DIR
        ])

        # Step 2: Configure Logging
        setup_logging(LOG_DIR)

        logger.info("=" * 60)
        logger.info("PREVENTIVE MAINTENANCE PIPELINE STARTED")
        logger.info("=" * 60)

        # Step 3: Data Ingestion
        logger.info("STEP 1: DATA INGESTION")

        df = data_ingestion()

        logger.info(
            "Data ingestion completed. Dataset shape: %s",
            df.shape
        )

        # Step 4: Data Preprocessing
        logger.info("STEP 2: DATA PREPROCESSING")

        (
            X_train,
            X_test,
            y_train,
            y_test
        ) = data_preprocessing(df)

        logger.info("Data preprocessing completed.")

        # Step 5: Model Building
        logger.info("STEP 3: MODEL BUILDING")

        best_model = model_builder(
            X_train,
            y_train
        )

        logger.info("Model training completed.")

        # Step 6: Model Evaluation
        logger.info("STEP 4: MODEL EVALUATION")

        evaluation_results = model_evaluator(
            best_model,
            X_test,
            y_test
        )

        logger.info("Model evaluation completed.")

        # Step 7: Pipeline Completion
        logger.info("=" * 60)
        logger.info("PREVENTIVE MAINTENANCE PIPELINE COMPLETED")
        logger.info(
            "Final F1 Score: %.4f",
            evaluation_results["f1_score"]
        )
        logger.info("=" * 60)

        return evaluation_results

    except Exception:
        logger.exception(
            "PREVENTIVE MAINTENANCE PIPELINE FAILED."
        )
        raise


if __name__ == "__main__":
    main()