"""
Module: main.py

Purpose:
Main entry point for the Preventive Maintenance
Prediction System.

Responsibilities:
- Initialize project directories.
- Configure application logging.
- Execute the ML pipeline.
- Handle pipeline-level exceptions.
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


# Initialize Logger
logger = logging.getLogger(__name__)


def main():
    """
    Execute the complete machine learning pipeline.

    Pipeline Steps:
        1. Initialize project directories.
        2. Configure logging.
        3. Load and validate raw dataset.
        4. Execute subsequent ML pipeline stages.
    """

    try:
        # Step 1: Create Project Directories
        create_directories([
            RAW_DIR,
            INGESTED_DIR,
            MODEL_DIR,
            LOG_DIR
        ])

        # Step 2: Configure Logging
        setup_logging(LOG_DIR)

        logger.info("Preventive Maintenance Pipeline Started.")

        # Step 3: Data Loading
        logger.info("Starting Data Loading.")

        df = data_ingestion()

        logger.info(
            "Data Loading Completed Successfully. Dataset Shape: %s",
            df.shape
        )

        # Step 4: Data Preprocessing
        # TODO: Implement data preprocessing

        # Step 5: Model Training
        # TODO: Implement AutoML model training

        # Step 6: Model Evaluation
        # TODO: Implement model evaluation

        # Step 7: Model Saving
        # TODO: Save the best performing model

        logger.info("Preventive Maintenance Pipeline Completed Successfully.")

    except Exception:
        logger.exception("Preventive Maintenance Pipeline Failed.")
        raise


# Application Entry Point
main()