"""
Module: data_ingestion.py

Purpose:
Handles data ingestion for the Preventive Maintenance
Prediction System.

Responsibilities:
- Load raw CSV dataset.
- Validate dataset structure.
- Check missing target column.
- Detect empty datasets and duplicate columns.
- Save ingested dataset into processed directory.
"""

import logging
import pandas as pd

from config import (
    RAW_DATA_PATH,
    INGESTED_DATA_PATH,
    TARGET_COL
)

logger = logging.getLogger(__name__)


def data_ingestion():
    """
    Load, validate, and save the raw dataset.

    Returns:
        pd.DataFrame: Validated ingested dataset.

    Raises:
        FileNotFoundError: If raw dataset is unavailable.
        ValueError: If dataset validation fails.
        Exception: If an unexpected ingestion error occurs.
    """

    try:
        logger.info("Starting data ingestion.")

        # Step 1: Load Raw Dataset
        df = pd.read_csv(RAW_DATA_PATH)

        logger.info("Raw dataset loaded successfully.")

        # Step 2: Validate Empty Dataset
        if df.empty:
            raise ValueError("Dataset is empty.")

        # Step 3: Validate Duplicate Columns
        if df.columns.duplicated().any():
            raise ValueError("Duplicate columns detected.")

        # Step 4: Validate Target Column
        if TARGET_COL not in df.columns:
            raise ValueError(
                f"Target column '{TARGET_COL}' not found."
            )

        # Step 5: Create Processed Directory
        INGESTED_DATA_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # Step 6: Save Ingested Dataset
        df.to_csv(INGESTED_DATA_PATH, index=False)

        logger.info(
            "Ingested dataset saved successfully at %s",
            INGESTED_DATA_PATH
        )

        logger.info(
            "Dataset ingestion completed. Shape: %s",
            df.shape
        )

        return df

    except FileNotFoundError:
        logger.exception("Raw dataset file not found.")
        raise

    except ValueError:
        logger.exception("Dataset validation failed.")
        raise

    except Exception:
        logger.exception("Unexpected error during data ingestion.")
        raise
