import logging
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from config import TARGET_COLUMN


def separate_features_target(df):

    """Separate independent features (X) and target (y)."""

    try:

        logging.info("Separating features and target.")

        if TARGET_COLUMN not in df.columns:
            raise ValueError(f"Target column {TARGET_COLUMN} not found.")

        if df[TARGET_COLUMN].isnull().any():
            raise ValueError("Target column contains missing values.")

        X = df.drop(columns=[TARGET_COLUMN])
        y = df[TARGET_COLUMN]

        if y.nunique() != 2:
            raise ValueError("Target must contain exactly two classes.")

        logging.info(f"Features Shape: {X.shape}")
        logging.info(f"Target Shape: {y.shape}")

        return X, y

    except Exception:

        logging.exception("Feature and target separation failed.")
        raise


def identify_feature_types(X):

    """Identify numerical and categorical features."""

    try:

        numerical_features = X.select_dtypes(
            include=["number"]
        ).columns.tolist()

        categorical_features = X.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        logging.info(f"Numerical Features: {numerical_features}")
        logging.info(f"Categorical Features: {categorical_features}")

        return numerical_features, categorical_features

    except Exception:

        logging.exception("Feature identification failed.")
        raise


def build_preprocessor(numerical_features, categorical_features):

    """Build numerical and categorical preprocessing pipelines."""

    try:

        numerical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]
        )

        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]
        )

        transformers = []

        if numerical_features:
            transformers.append(
                ("numerical", numerical_pipeline, numerical_features)
            )

        if categorical_features:
            transformers.append(
                ("categorical", categorical_pipeline, categorical_features)
            )

        if not transformers:
            raise ValueError("No usable features found.")

        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop"
        )

        logging.info("Preprocessing pipeline created successfully.")

        return preprocessor

    except Exception:

        logging.exception("Preprocessor creation failed.")
        raise


def split_data(X, y, test_size=0.2, random_state=42):

    """Split dataset into training and testing datasets."""

    try:

        logging.info("Splitting dataset.")

        if y.value_counts().min() < 2:
            raise ValueError("Each class requires at least two records.")

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )

        logging.info(f"Training Shape: {X_train.shape}")
        logging.info(f"Testing Shape: {X_test.shape}")

        return X_train, X_test, y_train, y_test

    except Exception:

        logging.exception("Dataset splitting failed.")
        raise


def data_preprocessing(df):

    """Execute preprocessing and SMOTE resampling."""

    try:

        logging.info("Starting data preprocessing.")

        # Step 1: Separate Features and Target
        X, y = separate_features_target(df)

        # Step 2: Identify Feature Types
        numerical_features, categorical_features = (
            identify_feature_types(X)
        )

        # Step 3: Split Dataset
        X_train, X_test, y_train, y_test = split_data(X, y)

        # Step 4: Build Preprocessor
        preprocessor = build_preprocessor(
            numerical_features,
            categorical_features
        )

        # Step 5: Apply Preprocessing
        X_train_processed = preprocessor.fit_transform(X_train)

        X_test_processed = preprocessor.transform(X_test)

        # Step 6: Apply SMOTE to Training Data Only
        min_class_count = y_train.value_counts().min()

        if min_class_count < 2:
            raise ValueError("Insufficient minority samples for SMOTE.")

        k_neighbors = min(5, min_class_count - 1)

        smote = SMOTE(
            random_state=42,
            k_neighbors=k_neighbors
        )

        X_train_resampled, y_train_resampled = (
            smote.fit_resample(X_train_processed, y_train)
        )

        # Step 7: Log Class Distribution
        logging.info(
            f"Original Training Distribution: "
            f"{y_train.value_counts().to_dict()}"
        )

        logging.info(
            f"Resampled Training Distribution: "
            f"{y_train_resampled.value_counts().to_dict()}"
        )

        logging.info(
            f"Training Shape After SMOTE: {X_train_resampled.shape}"
        )

        logging.info(
            f"Testing Shape: {X_test_processed.shape}"
        )

        logging.info("Data preprocessing completed successfully.")

        return {
            "X_train": X_train_resampled,
            "X_test": X_test_processed,
            "y_train": y_train_resampled,
            "y_test": y_test,
            "preprocessor": preprocessor,
            "smote": smote
        }

    except Exception:

        logging.exception("Data preprocessing failed.")
        raise
