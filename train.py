
import os
import json
import tempfile
from datetime import datetime, timezone

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from storage import upload_file, ensure_bucket


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

PROJECT_NAME = "Student Admission XAI MLOps"

EXPERIMENT_NAME = "student-admission-classification"

REGISTERED_MODEL_NAME = os.getenv(
    "MLFLOW_REGISTERED_MODEL",
    "StudentAdmissionModel"
)

FEATURES = [
    "academic_score",
    "entrance_score",
    "attendance",
    "projects_completed",
    "interview_score"
]

TARGET = "admitted"

MODEL_OBJECT_KEY = "models/model.joblib"
BACKGROUND_OBJECT_KEY = "models/background.csv"
METADATA_OBJECT_KEY = "models/training_metadata.json"


# =====================================================
# 2. SYNTHETIC DATA GENERATION
# =====================================================

def make_sample_data(n=1200, seed=42):

    """
    Generate synthetic student admission data.

    Target:
        0 = Not admitted
        1 = Admitted
    """

    rng = np.random.default_rng(seed)

    academic_score = rng.normal(
        70, 12, n
    ).clip(25, 100)

    entrance_score = rng.normal(
        68, 15, n
    ).clip(10, 100)

    attendance = rng.normal(
        82, 10, n
    ).clip(40, 100)

    projects_completed = rng.poisson(
        2.5, n
    ).clip(0, 10)

    interview_score = rng.normal(
        6.5, 1.8, n
    ).clip(0, 10)

    # Synthetic admission scoring formula

    score = (
        0.035 * (academic_score - 60)
        + 0.030 * (entrance_score - 55)
        + 0.025 * (attendance - 70)
        + 0.180 * projects_completed
        + 0.220 * (interview_score - 5)
    )

    probability = 1 / (1 + np.exp(-score))

    admitted = rng.binomial(
        1,
        probability
    )

    return pd.DataFrame({

        "academic_score": academic_score,
        "entrance_score": entrance_score,
        "attendance": attendance,
        "projects_completed": projects_completed,
        "interview_score": interview_score,
        "admitted": admitted

    })


# =====================================================
# 3. LOAD AND VALIDATE DATASET
# =====================================================

def load_training_data():

    data_path = os.getenv(
        "TRAINING_DATA",
        ""
    )

    if data_path:

        if not os.path.isfile(data_path):

            raise FileNotFoundError(
                f"Dataset not found: {data_path}"
            )

        print("Loading custom dataset:", data_path)

        data = pd.read_csv(data_path)

    else:

        print("Generating synthetic dataset...")

        data = make_sample_data()

    required_columns = FEATURES + [TARGET]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    data = data[required_columns].copy()

    # Convert input features to numeric

    for column in FEATURES:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    # Convert target to numeric

    data[TARGET] = pd.to_numeric(
        data[TARGET],
        errors="coerce"
    )

    # Target cannot be missing

    data = data.dropna(
        subset=[TARGET]
    )

    if not data[TARGET].isin([0, 1]).all():

        raise ValueError(
            "Target must contain only 0 and 1."
        )

    data[TARGET] = data[TARGET].astype(int)

    # Check target class distribution

    class_counts = data[TARGET].value_counts()

    if len(class_counts) != 2:

        raise ValueError(
            "Both admission classes (0 and 1) are required."
        )

    if class_counts.min() < 2:

        raise ValueError(
            "Each target class must contain at least two records."
        )

    if len(data) < 20:

        raise ValueError(
            "At least 20 valid records are required."
        )

    print("\nDataset Shape:", data.shape)

    print("\nTarget Distribution:")

    print(class_counts.sort_index())

    print("\nMissing Feature Values:")

    print(data[FEATURES].isnull().sum())

    return data


# =====================================================
# 4. TRAIN-TEST SPLIT
# =====================================================

def split_dataset(data):

    X = data[FEATURES]

    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(

        X,
        y,

        test_size=0.20,

        random_state=42,

        stratify=y

    )

    print("\nTraining Records:", len(X_train))

    print("Testing Records:", len(X_test))

    return X_train, X_test, y_train, y_test


# =====================================================
# 5. CREATE ML PIPELINE
# =====================================================

def create_model():

    model = Pipeline([

        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),

        (
            "scaler",
            StandardScaler()
        ),

        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            )
        )

    ])

    return model


# =====================================================
# 6. TRAIN MODEL
# =====================================================

def train_model(X_train, y_train):

    model = create_model()

    print("\nTraining Logistic Regression...")

    model.fit(
        X_train,
        y_train
    )

    print("Training completed.")

    return model


# =====================================================
# 7. EVALUATE MODEL
# =====================================================

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(
        X_test
    )

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    metrics = {

        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),

        "precision": float(
            precision_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                y_test,
                probabilities
            )
        )

    }

    print("\nMODEL EVALUATION")

    print("=" * 50)

    for name, value in metrics.items():

        print(f"{name}: {value:.4f}")

    print("\nConfusion Matrix:")

    print(
        confusion_matrix(
            y_test,
            predictions
        )
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    return metrics


# =====================================================
# 8. CONFIGURE MLFLOW
# =====================================================

def configure_mlflow():

    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI"
    )

    if not tracking_uri:

        raise RuntimeError(
            "MLFLOW_TRACKING_URI is not configured."
        )

    mlflow.set_tracking_uri(
        tracking_uri
    )

    mlflow.set_experiment(
        EXPERIMENT_NAME
    )

    print("\nMLflow Tracking URI:", tracking_uri)


# =====================================================
# 9. LOG EXPERIMENT AND REGISTER MODEL
# =====================================================

def log_experiment(
    model,
    metrics,
    X_train,
    X_test
):

    with mlflow.start_run(
        run_name="StudentAdmission_LogisticRegression"
    ) as run:

        # Log model parameters

        mlflow.log_params({

            "algorithm": "LogisticRegression",

            "test_size": 0.20,

            "random_state": 42,

            "max_iter": 1000,

            "class_weight": "balanced",

            "feature_count": len(FEATURES),

            "training_rows": len(X_train),

            "testing_rows": len(X_test)

        })

        # Log feature names

        mlflow.log_param(
            "features",
            ",".join(FEATURES)
        )

        # Log evaluation metrics

        mlflow.log_metrics(
            metrics
        )

        # Log and register model
        # artifact_path supports the MLflow 2.x API.

        mlflow.sklearn.log_model(

            sk_model=model,

            artifact_path="model",

            registered_model_name=REGISTERED_MODEL_NAME

        )

        run_id = run.info.run_id

        print("\nMLflow Run ID:", run_id)

        print(
            "Registered Model:",
            REGISTERED_MODEL_NAME
        )

        return run_id


# =====================================================
# 10. SAVE MODEL LOCALLY
# =====================================================

def save_model_locally(model):

    os.makedirs(
        "artifacts",
        exist_ok=True
    )

    model_path = os.path.join(
        "artifacts",
        "model.joblib"
    )

    joblib.dump(
        model,
        model_path
    )

    print("\nLocal model saved:", model_path)

    return model_path


# =====================================================
# 11. PREPARE SHAP BACKGROUND DATA
# =====================================================

def save_background_data(X_train):

    background = X_train.sample(

        n=min(200, len(X_train)),

        random_state=42

    )

    os.makedirs(
        "artifacts",
        exist_ok=True
    )

    background_path = os.path.join(
        "artifacts",
        "background.csv"
    )

    background.to_csv(
        background_path,
        index=False
    )

    print(
        "SHAP background saved:",
        background_path
    )

    return background_path


# =====================================================
# 12. SAVE TRAINING METADATA
# =====================================================

def save_training_metadata(metrics, run_id):

    metadata = {

        "project": PROJECT_NAME,

        "algorithm": "LogisticRegression",

        "registered_model": REGISTERED_MODEL_NAME,

        "mlflow_run_id": run_id,

        "features": FEATURES,

        "target": TARGET,

        "metrics": metrics,

        "trained_at": datetime.now(
            timezone.utc
        ).isoformat()

    }

    os.makedirs(
        "artifacts",
        exist_ok=True
    )

    metadata_path = os.path.join(
        "artifacts",
        "training_metadata.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    return metadata_path


# =====================================================
# 13. UPLOAD ARTIFACTS TO MINIO
# =====================================================

def upload_artifacts(
    model_path,
    background_path,
    metadata_path
):

    print("\nUploading artifacts to MinIO...")

    upload_file(
        model_path,
        MODEL_OBJECT_KEY
    )

    upload_file(
        background_path,
        BACKGROUND_OBJECT_KEY
    )

    upload_file(
        metadata_path,
        METADATA_OBJECT_KEY
    )

    print("\nMinIO upload completed.")

    print("Model:", MODEL_OBJECT_KEY)

    print("Background:", BACKGROUND_OBJECT_KEY)

    print("Metadata:", METADATA_OBJECT_KEY)


# =====================================================
# 14. MAIN EXECUTION
# =====================================================

def main():

    print("=" * 60)

    print(PROJECT_NAME)

    print("MLflow + PostgreSQL + MinIO")

    print("=" * 60)

    # Step 1: Initialize MinIO bucket

    ensure_bucket()

    # Step 2: Load dataset

    data = load_training_data()

    # Step 3: Split dataset

    X_train, X_test, y_train, y_test = split_dataset(
        data
    )

    # Step 4: Configure MLflow

    configure_mlflow()

    # Step 5: Train model

    model = train_model(
        X_train,
        y_train
    )

    # Step 6: Evaluate model

    metrics = evaluate_model(
        model,
        X_test,
        y_test
    )

    # Step 7: Log and register model

    run_id = log_experiment(

        model,

        metrics,

        X_train,

        X_test

    )

    # Step 8: Save model

    model_path = save_model_locally(
        model
    )

    # Step 9: Save SHAP reference data

    background_path = save_background_data(
        X_train
    )

    # Step 10: Save metadata

    metadata_path = save_training_metadata(
        metrics,
        run_id
    )

    # Step 11: Upload to MinIO

    upload_artifacts(

        model_path,

        background_path,

        metadata_path

    )

    print("\n" + "=" * 60)

    print("TRAINING COMPLETED SUCCESSFULLY")

    print("=" * 60)


# =====================================================
# 15. EXECUTE
# =====================================================

if __name__ == "__main__":

    main()
