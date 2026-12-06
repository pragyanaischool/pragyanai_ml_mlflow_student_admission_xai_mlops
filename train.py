
"""
Student Admission Prediction - Model Training Pipeline
======================================================

Features:
1. Load admission dataset from CSV or generate synthetic demo data.
2. Validate input columns and target.
3. Preprocess numerical features.
4. Train Logistic Regression classifier.
5. Evaluate model performance.
6. Track parameters, metrics and model in MLflow.
7. Register model in MLflow Model Registry.
8. Save model.joblib, background.csv and metadata.json.
9. Upload artifacts to MinIO.
10. Expose train_model() for Streamlit integration.

Expected CSV columns:
academic_score
entrance_score
attendance
projects_completed
interview_score
admitted

Target:
0 = Not admitted
1 = Admitted
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import FEATURES, TARGET
from storage import upload_file


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

RANDOM_STATE = 42
TEST_SIZE = 0.20

EXPERIMENT_NAME = "student-admission-classification"
REGISTERED_MODEL_NAME = "StudentAdmissionModel"

MODEL_VERSION = os.getenv("MODEL_VERSION", "1")

ARTIFACT_DIR = Path("artifacts")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILENAME = "model.joblib"
BACKGROUND_FILENAME = "background.csv"
METADATA_FILENAME = "metadata.json"

MODEL_OBJECT_KEY = "models/model.joblib"
BACKGROUND_OBJECT_KEY = "models/background.csv"
METADATA_OBJECT_KEY = "models/metadata.json"

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# SYNTHETIC DATA GENERATION
# DEMO ONLY - NOT FOR REAL ADMISSION DECISIONS
# ---------------------------------------------------------

def generate_demo_data(
    n_samples: int = 1000,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Generate synthetic student admission data.

    Replace with approved historical admission data
    before production use.
    """

    rng = np.random.default_rng(random_state)

    academic_score = rng.uniform(40, 100, n_samples)
    entrance_score = rng.uniform(30, 100, n_samples)
    attendance = rng.uniform(50, 100, n_samples)
    projects_completed = rng.integers(0, 11, n_samples)
    interview_score = rng.uniform(30, 100, n_samples)

    admission_score = (
        0.25 * academic_score
        + 0.30 * entrance_score
        + 0.15 * attendance
        + 1.5 * projects_completed
        + 0.30 * interview_score
        + rng.normal(0, 8, n_samples)
    )

    threshold = np.median(admission_score)

    admitted = (admission_score >= threshold).astype(int)

    return pd.DataFrame({
        "academic_score": academic_score,
        "entrance_score": entrance_score,
        "attendance": attendance,
        "projects_completed": projects_completed,
        "interview_score": interview_score,
        "admitted": admitted,
    })


# ---------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------

def load_training_data(
    data_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load training CSV or generate synthetic demo data.
    """

    if data_path:
        path = Path(data_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Training dataset not found: {path}"
            )

        logger.info("Loading dataset: %s", path)

        df = pd.read_csv(path)

    else:
        logger.warning(
            "No CSV supplied. Generating synthetic demo data. "
            "Do not use this dataset for production admission decisions."
        )

        df = generate_demo_data()

    required_columns = FEATURES + [TARGET]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = df[required_columns].copy()

    # Convert columns to numeric
    for col in required_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove rows where target is missing
    df = df.dropna(subset=[TARGET])

    # Validate target
    valid_targets = {0, 1}

    actual_targets = set(df[TARGET].unique())

    if not actual_targets.issubset(valid_targets):
        raise ValueError(
            f"Target column '{TARGET}' must contain only 0 and 1. "
            f"Found: {actual_targets}"
        )

    df[TARGET] = df[TARGET].astype(int)

    if df.empty:
        raise ValueError("Training dataset is empty.")

    if df[TARGET].nunique() != 2:
        raise ValueError(
            "Training requires both target classes: 0 and 1."
        )

    if len(df) < 20:
        raise ValueError(
            "At least 20 valid rows are required for this training setup."
        )

    # Remove completely empty features
    empty_features = [
        col for col in FEATURES
        if df[col].notna().sum() == 0
    ]

    if empty_features:
        raise ValueError(
            f"These features contain no valid numeric values: {empty_features}"
        )

    logger.info("Dataset shape: %s", df.shape)
    logger.info("Target distribution:\n%s", df[TARGET].value_counts())

    return df


# ---------------------------------------------------------
# MODEL PIPELINE
# ---------------------------------------------------------

def build_model_pipeline() -> Pipeline:
    """
    Build preprocessing + Logistic Regression pipeline.
    """

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                FEATURES,
            )
        ],
        remainder="drop",
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    return model


# ---------------------------------------------------------
# MODEL EVALUATION
# ---------------------------------------------------------

def evaluate_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    """
    Calculate classification metrics.
    """

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "precision": float(
            precision_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),
        "f1_score": float(
            f1_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        ),
        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1],
        ).tolist(),
    }

    logger.info(
        "Classification report:\n%s",
        classification_report(
            y_test,
            predictions,
            zero_division=0,
        ),
    )

    logger.info("Evaluation metrics: %s", metrics)

    return metrics


# ---------------------------------------------------------
# SAVE MODEL ARTIFACTS
# ---------------------------------------------------------

def save_model_artifacts(
    model: Pipeline,
    X_train: pd.DataFrame,
    metrics: dict,
    dataset_size: int,
) -> dict:
    """
    Save model, background dataset and metadata.
    """

    model_path = ARTIFACT_DIR / MODEL_FILENAME

    background_path = ARTIFACT_DIR / BACKGROUND_FILENAME

    metadata_path = ARTIFACT_DIR / METADATA_FILENAME

    joblib.dump(model, model_path)

    # Small reference dataset for SHAP explainability.
    background = X_train.sample(
        n=min(100, len(X_train)),
        random_state=RANDOM_STATE,
    )

    background.to_csv(
        background_path,
        index=False,
    )

    metadata = {
        "model_name": REGISTERED_MODEL_NAME,
        "model_version": MODEL_VERSION,
        "algorithm": "LogisticRegression",
        "features": FEATURES,
        "target": TARGET,
        "dataset_size": int(dataset_size),
        "metrics": metrics,
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "synthetic_demo_data": False,
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    logger.info("Model saved: %s", model_path)
    logger.info("Background data saved: %s", background_path)
    logger.info("Metadata saved: %s", metadata_path)

    return {
        "model_path": str(model_path),
        "background_path": str(background_path),
        "metadata_path": str(metadata_path),
    }


# ---------------------------------------------------------
# MINIO UPLOAD
# ---------------------------------------------------------

def upload_model_artifacts(
    artifact_paths: dict,
) -> dict:
    """
    Upload model artifacts to MinIO.

    Assumes storage.upload_file(local_path, object_key)
    is the signature in your storage.py.
    """

    uploads = {
        artifact_paths["model_path"]: MODEL_OBJECT_KEY,
        artifact_paths["background_path"]: BACKGROUND_OBJECT_KEY,
        artifact_paths["metadata_path"]: METADATA_OBJECT_KEY,
    }

    uploaded = {}

    for local_path, object_key in uploads.items():

        logger.info(
            "Uploading %s to MinIO as %s",
            local_path,
            object_key,
        )

        result = upload_file(
            local_path,
            object_key,
        )

        uploaded[object_key] = result

    return uploaded


# ---------------------------------------------------------
# MLFLOW TRACKING
# ---------------------------------------------------------

def configure_mlflow() -> None:
    """
    Configure MLflow tracking.
    """

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")

    if not tracking_uri:
        raise EnvironmentError(
            "MLFLOW_TRACKING_URI is not configured."
        )

    mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment(EXPERIMENT_NAME)


def log_to_mlflow(
    model: Pipeline,
    X_train: pd.DataFrame,
    metrics: dict,
    artifact_paths: dict,
) -> Optional[str]:
    """
    Log parameters, metrics, artifacts and model to MLflow.

    Model registry requires a tracking server that supports
    model registration and a configured backend store.
    """

    configure_mlflow()

    with mlflow.start_run(
        run_name="student-admission-training"
    ) as run:

        run_id = run.info.run_id

        mlflow.log_param(
            "algorithm",
            "LogisticRegression",
        )

        mlflow.log_param(
            "random_state",
            RANDOM_STATE,
        )

        mlflow.log_param(
            "test_size",
            TEST_SIZE,
        )

        mlflow.log_param(
            "features",
            ",".join(FEATURES),
        )

        for metric_name, metric_value in metrics.items():

            if isinstance(metric_value, (int, float)):
                mlflow.log_metric(
                    metric_name,
                    metric_value,
                )

        for artifact_path in artifact_paths.values():

            mlflow.log_artifact(artifact_path)

        signature = infer_signature(
            X_train,
            model.predict(X_train),
        )

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="student-admission-model",
            signature=signature,
            input_example=X_train.head(5),
            registered_model_name=REGISTERED_MODEL_NAME,
        )

        logger.info("MLflow run ID: %s", run_id)

        return run_id


# ---------------------------------------------------------
# COMPLETE TRAINING FUNCTION
# ---------------------------------------------------------

def train_model(
    data_path: Optional[str] = None,
    upload_to_minio: bool = True,
    use_mlflow: bool = True,
) -> dict:
    """
    Complete training function.

    This function can be called from Streamlit:

        from train import train_model

        result = train_model()

    """

    logger.info("=" * 60)
    logger.info("STUDENT ADMISSION MODEL TRAINING STARTED")
    logger.info("=" * 60)

    try:

        # 1. Load data
        df = load_training_data(data_path)

        X = df[FEATURES]
        y = df[TARGET]

        # 2. Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y,
        )

        logger.info(
            "Training rows: %s | Testing rows: %s",
            len(X_train),
            len(X_test),
        )

        # 3. Build model
        model = build_model_pipeline()

        # 4. Train
        logger.info("Training Logistic Regression model...")

        model.fit(X_train, y_train)

        # 5. Evaluate
        metrics = evaluate_model(
            model,
            X_test,
            y_test,
        )

        # 6. Save artifacts
        artifact_paths = save_model_artifacts(
            model=model,
            X_train=X_train,
            metrics=metrics,
            dataset_size=len(df),
        )

        # 7. MLflow
        run_id = None

        if use_mlflow:
            run_id = log_to_mlflow(
                model=model,
                X_train=X_train,
                metrics=metrics,
                artifact_paths=artifact_paths,
            )

        # 8. Upload to MinIO
        uploaded_artifacts = {}

        if upload_to_minio:
            uploaded_artifacts = upload_model_artifacts(
                artifact_paths
            )

        logger.info("=" * 60)
        logger.info("MODEL TRAINING COMPLETED SUCCESSFULLY")
        logger.info("=" * 60)

        return {
            "status": "success",
            "message": "Model trained successfully.",
            "model_version": MODEL_VERSION,
            "metrics": metrics,
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
            "roc_auc": metrics["roc_auc"],
            "dataset_size": len(df),
            "training_rows": len(X_train),
            "testing_rows": len(X_test),
            "run_id": run_id,
            "artifact_paths": artifact_paths,
            "uploaded_artifacts": uploaded_artifacts,
        }

    except Exception as exc:

        logger.exception("Model training failed.")

        return {
            "status": "failed",
            "message": str(exc),
            "error": repr(exc),
        }


# ---------------------------------------------------------
# COMMAND-LINE EXECUTION
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Train Student Admission Prediction Model"
    )

    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to admission training CSV",
    )

    parser.add_argument(
        "--no-minio",
        action="store_true",
        help="Skip MinIO upload",
    )

    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Skip MLflow tracking",
    )

    args = parser.parse_args()

    result = train_model(
        data_path=args.data,
        upload_to_minio=not args.no_minio,
        use_mlflow=not args.no_mlflow,
    )

    print(
        json.dumps(
            result,
            indent=4,
            default=str,
        )
    )

    if result["status"] != "success":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
