"""
Module: data_preprocessing.py

Purpose:
Preprocess the ingested preventive maintenance dataset.

Responsibilities:
- Separate features and target.
- Remove unwanted columns.
- Split training and testing datasets.
- Handle missing values.
- Encode categorical features.
- Scale numerical features.
- Apply SMOTE to training data.
- Save the fitted preprocessing transformer.
"""

import logging
import pickle

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from imblearn.over_sampling import SMOTE

from config import (
    DROP_COL,
    TARGET_COL,
    RANDOM_STATE,
    TEST_SIZE,
    MODEL_DIR,
    TRANSFORMER_PATH
)

logger = logging.getLogger(__name__)


def data_preprocessing(df):
    """
    Preprocess the ingested dataset.

    Args:
        df (pd.DataFrame): Ingested dataset.

    Returns:
        tuple: Processed training features, testing features,
               training target and testing target.

    Raises:
        ValueError: If dataset validation fails.
        Exception: If preprocessing fails.
    """

    try:
        logger.info("Starting data preprocessing.")

        # Step 1: Validate Target
        if TARGET_COL not in df.columns:
            raise ValueError(
                f"Target column {TARGET_COL} not found."
            )

        # Step 2: Remove Rows with Missing Target
        df = df.dropna(subset=[TARGET_COL]).copy()

        # Step 3: Separate Features and Target
        y = df[TARGET_COL]

        X = df.drop(
            columns=[TARGET_COL],
            errors="ignore"
        )

        # Step 4: Remove Unwanted Columns
        X = X.drop(
            columns=DROP_COL,
            errors="ignore"
        )

        if X.empty or X.shape[1] == 0:
            raise ValueError("No feature columns available.")

        feature_columns = X.columns.tolist()

        logger.info("Feature and target separation completed.")

        # Step 5: Identify Numerical and Categorical Features
        numerical_features = X.select_dtypes(
            include=["number"]
        ).columns.tolist()

        categorical_features = X.select_dtypes(
            exclude=["number"]
        ).columns.tolist()

        # Step 6: Numerical Preprocessing
        numerical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="median")
                ),
                (
                    "scaler",
                    StandardScaler()
                )
            ]
        )

        # Step 7: Categorical Preprocessing
        try:
            encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True
            )
        except TypeError:
            # Compatibility with older scikit-learn versions
            encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse=True
            )

        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),
                (
                    "encoder",
                    encoder
                )
            ]
        )

        # Step 8: Column Transformer
        transformers = []

        if numerical_features:
            transformers.append(
                (
                    "numerical",
                    numerical_pipeline,
                    numerical_features
                )
            )

        if categorical_features:
            transformers.append(
                (
                    "categorical",
                    categorical_pipeline,
                    categorical_features
                )
            )

        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop"
        )

        # Step 9: Train-Test Split
        class_counts = y.value_counts()

        if len(class_counts) < 2 or class_counts.min() < 2:
            raise ValueError(
                "Each target class must contain at least "
                "two records for stratified splitting."
            )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y
        )

        logger.info("Train-test split completed.")

        # Step 10: Fit Transformer on Training Data Only
        X_train_processed = preprocessor.fit_transform(X_train)

        # Transform Testing Data Without Refitting
        X_test_processed = preprocessor.transform(X_test)

        logger.info("Feature transformation completed.")

        # Step 11: Apply SMOTE Only on Training Data
        train_class_counts = y_train.value_counts()

        if train_class_counts.min() >= 2:
            k_neighbors = min(
                5,
                int(train_class_counts.min()) - 1
            )

            smote = SMOTE(
                random_state=RANDOM_STATE,
                k_neighbors=k_neighbors
            )

            X_train_processed, y_train = smote.fit_resample(
                X_train_processed,
                y_train
            )

            logger.info("SMOTE applied successfully.")

        else:
            logger.warning(
                "SMOTE skipped because a training class "
                "contains fewer than two samples."
            )

        # Step 12: Save Transformer
        MODEL_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        transformer_bundle = {
            "preprocessor": preprocessor,
            "feature_columns": feature_columns,
            "target_column": TARGET_COL,
            "drop_columns": DROP_COL
        }

        with open(TRANSFORMER_PATH, "wb") as file:
            pickle.dump(transformer_bundle, file)

        logger.info(
            "Transformer saved successfully: %s",
            TRANSFORMER_PATH
        )

        logger.info(
            "Preprocessing completed. Train: %s, Test: %s",
            X_train_processed.shape,
            X_test_processed.shape
        )

        return (
            X_train_processed,
            X_test_processed,
            y_train,
            y_test
        )

    except Exception:
        logger.exception("Data preprocessing failed.")
        raise
