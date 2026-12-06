
"""
PragyanAI - Student Admission XAI + MLOps
==========================================

Central Configuration Management

Modules using this configuration:
    app.py
    auth.py
    database.py
    storage.py
    train.py
    predict.py
    monitoring.py
    explainability.py

Configuration sources:
    1. Streamlit secrets.toml
    2. Environment variables
    3. Default values

IMPORTANT:
    Never store real passwords, API keys or credentials
    directly in this file or commit secrets.toml to GitHub.
"""

from __future__ import annotations

import os
import logging
from pathlib import Path
from typing import Any, Optional

import streamlit as st


# =========================================================
# 1. LOGGING CONFIGURATION
# =========================================================

LOG_LEVEL = os.getenv(
    "LOG_LEVEL",
    "INFO",
).upper()

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)


# =========================================================
# 2. PROJECT PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

ARTIFACT_DIR = BASE_DIR / "artifacts"

DATA_DIR = BASE_DIR / "data"

DATABASE_DIR = BASE_DIR / "database"

ARTIFACT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# =========================================================
# 3. CONFIGURATION READER
# =========================================================

def get_setting(
    section: str,
    key: str,
    env_name: str,
    default: Any = None,
) -> Any:
    """
    Read configuration in this priority order:

        1. Streamlit secrets
        2. Environment variables
        3. Default value

    Args:
        section: Streamlit secrets section.
        key: Configuration key.
        env_name: Environment variable name.
        default: Fallback value.

    Returns:
        Configuration value.
    """

    # First: Streamlit secrets
    try:

        value = st.secrets[section][key]

        if value is not None and value != "":
            return value

    except Exception:
        pass

    # Second: Environment variables
    value = os.getenv(env_name)

    if value is not None and value != "":
        return value

    # Third: Default value
    return default


# =========================================================
# 4. APPLICATION CONFIGURATION
# =========================================================

APP_NAME = "PragyanAI Student Admission Intelligence"

APP_VERSION = "1.0.0"

APP_ENV = get_setting(
    "app",
    "environment",
    "APP_ENV",
    "development",
)

APP_DEBUG = str(
    get_setting(
        "app",
        "debug",
        "APP_DEBUG",
        "false",
    )
).lower() in ("true", "1", "yes")

APP_TIMEZONE = get_setting(
    "app",
    "timezone",
    "APP_TIMEZONE",
    "Asia/Kolkata",
)

MODEL_VERSION = str(
    get_setting(
        "app",
        "model_version",
        "MODEL_VERSION",
        "1",
    )
)

ALLOW_SYNTHETIC_DATA = str(
    get_setting(
        "app",
        "allow_synthetic_data",
        "ALLOW_SYNTHETIC_DATA",
        "true",
    )
).lower() in ("true", "1", "yes")


# =========================================================
# 5. STUDENT ADMISSION MODEL CONFIGURATION
# =========================================================

# Input features used for training and prediction.

FEATURES = [
    "academic_score",
    "entrance_score",
    "attendance",
    "projects_completed",
    "interview_score",
]

# Prediction target.

TARGET = "admitted"

# Target labels.

TARGET_LABELS = {
    0: "Not Admitted",
    1: "Admitted",
}

# Model configuration.

MODEL_NAME = "StudentAdmissionModel"

MODEL_ALGORITHM = "LogisticRegression"

MODEL_FILENAME = "model.joblib"

BACKGROUND_FILENAME = "background.csv"

METADATA_FILENAME = "metadata.json"

# MinIO object keys.

MODEL_OBJECT_KEY = "models/model.joblib"

BACKGROUND_OBJECT_KEY = "models/background.csv"

METADATA_OBJECT_KEY = "models/metadata.json"

# Training configuration.

RANDOM_STATE = int(
    get_setting(
        "training",
        "random_state",
        "RANDOM_STATE",
        42,
    )
)

TEST_SIZE = float(
    get_setting(
        "training",
        "test_size",
        "TEST_SIZE",
        0.20,
    )
)

MINIMUM_TRAINING_ROWS = int(
    get_setting(
        "training",
        "minimum_training_rows",
        "MINIMUM_TRAINING_ROWS",
        20,
    )
)

SHAP_BACKGROUND_SIZE = int(
    get_setting(
        "training",
        "shap_background_size",
        "SHAP_BACKGROUND_SIZE",
        100,
    )
)


# =========================================================
# 6. POSTGRESQL DATABASE CONFIGURATION
# =========================================================

DATABASE_URL = get_setting(
    "database",
    "url",
    "DATABASE_URL",
)

DATABASE_POOL_SIZE = int(
    get_setting(
        "database",
        "pool_size",
        "DATABASE_POOL_SIZE",
        5,
    )
)

DATABASE_MAX_OVERFLOW = int(
    get_setting(
        "database",
        "max_overflow",
        "DATABASE_MAX_OVERFLOW",
        10,
    )
)

DATABASE_POOL_TIMEOUT = int(
    get_setting(
        "database",
        "pool_timeout",
        "DATABASE_POOL_TIMEOUT",
        30,
    )
)

DATABASE_POOL_RECYCLE = int(
    get_setting(
        "database",
        "pool_recycle",
        "DATABASE_POOL_RECYCLE",
        1800,
    )
)

DATABASE_ECHO = str(
    get_setting(
        "database",
        "echo",
        "DATABASE_ECHO",
        "false",
    )
).lower() in ("true", "1", "yes")


# =========================================================
# 7. MINIO OBJECT STORAGE CONFIGURATION
# =========================================================

MINIO_ENDPOINT_URL = get_setting(
    "storage",
    "endpoint_url",
    "MINIO_ENDPOINT_URL",
)

MINIO_ACCESS_KEY = get_setting(
    "storage",
    "access_key",
    "MINIO_ACCESS_KEY",
)

MINIO_SECRET_KEY = get_setting(
    "storage",
    "secret_key",
    "MINIO_SECRET_KEY",
)

MINIO_BUCKET = get_setting(
    "storage",
    "bucket",
    "MINIO_BUCKET",
    "student-admission",
)

MINIO_REGION = get_setting(
    "storage",
    "region",
    "MINIO_REGION",
    "us-east-1",
)

MINIO_SECURE = str(
    get_setting(
        "storage",
        "secure",
        "MINIO_SECURE",
        "true",
    )
).lower() in ("true", "1", "yes")

MINIO_CONNECT_TIMEOUT = int(
    get_setting(
        "storage",
        "connect_timeout",
        "MINIO_CONNECT_TIMEOUT",
        10,
    )
)

MINIO_READ_TIMEOUT = int(
    get_setting(
        "storage",
        "read_timeout",
        "MINIO_READ_TIMEOUT",
        60,
    )
)


# =========================================================
# 8. MLFLOW CONFIGURATION
# =========================================================

MLFLOW_TRACKING_URI = get_setting(
    "mlflow",
    "tracking_uri",
    "MLFLOW_TRACKING_URI",
)

MLFLOW_EXPERIMENT_NAME = get_setting(
    "mlflow",
    "experiment_name",
    "MLFLOW_EXPERIMENT_NAME",
    "student-admission-classification",
)

MLFLOW_REGISTERED_MODEL_NAME = get_setting(
    "mlflow",
    "registered_model_name",
    "MLFLOW_REGISTERED_MODEL_NAME",
    "StudentAdmissionModel",
)

MLFLOW_TRACKING_USERNAME = get_setting(
    "mlflow",
    "username",
    "MLFLOW_TRACKING_USERNAME",
)

MLFLOW_TRACKING_PASSWORD = get_setting(
    "mlflow",
    "password",
    "MLFLOW_TRACKING_PASSWORD",
)


# =========================================================
# 9. DRIFT MONITORING CONFIGURATION
# =========================================================

DRIFT_BINS = int(
    get_setting(
        "monitoring",
        "bins",
        "DRIFT_BINS",
        10,
    )
)

# Population Stability Index thresholds.
PSI_LOW_THRESHOLD = float(
    get_setting(
        "monitoring",
        "psi_low_threshold",
        "PSI_LOW_THRESHOLD",
        0.10,
    )
)

PSI_HIGH_THRESHOLD = float(
    get_setting(
        "monitoring",
        "psi_high_threshold",
        "PSI_HIGH_THRESHOLD",
        0.25,
    )
)

# Kolmogorov-Smirnov significance threshold.
KS_ALPHA = float(
    get_setting(
        "monitoring",
        "ks_alpha",
        "KS_ALPHA",
        0.05,
    )
)

PREDICTION_LOG_LIMIT = int(
    get_setting(
        "monitoring",
        "prediction_log_limit",
        "PREDICTION_LOG_LIMIT",
        500,
    )
)


# =========================================================
# 10. AUTHENTICATION CONFIGURATION
# =========================================================

MAX_LOGIN_ATTEMPTS = int(
    get_setting(
        "auth",
        "max_login_attempts",
        "MAX_LOGIN_ATTEMPTS",
        5,
    )
)

ALLOW_USER_REGISTRATION = str(
    get_setting(
        "auth",
        "allow_registration",
        "ALLOW_USER_REGISTRATION",
        "false",
    )
).lower() in ("true", "1", "yes")


# =========================================================
# 11. STREAMLIT CONFIGURATION
# =========================================================

STREAMLIT_PAGE_TITLE = APP_NAME

STREAMLIT_PAGE_ICON = "🎓"

STREAMLIT_LAYOUT = "wide"

STREAMLIT_INITIAL_SIDEBAR_STATE = "expanded"


# =========================================================
# 12. CONFIGURATION VALIDATION
# =========================================================

def validate_model_configuration() -> None:
    """
    Validate machine learning configuration.
    """

    if not FEATURES:
        raise ValueError(
            "FEATURES cannot be empty."
        )

    if TARGET in FEATURES:
        raise ValueError(
            "TARGET must not be included in FEATURES."
        )

    if not 0 < TEST_SIZE < 1:
        raise ValueError(
            "TEST_SIZE must be between 0 and 1."
        )

    if MINIMUM_TRAINING_ROWS < 2:
        raise ValueError(
            "MINIMUM_TRAINING_ROWS must be at least 2."
        )

    if DRIFT_BINS < 2:
        raise ValueError(
            "DRIFT_BINS must be at least 2."
        )

    if PSI_LOW_THRESHOLD < 0:
        raise ValueError(
            "PSI_LOW_THRESHOLD cannot be negative."
        )

    if PSI_HIGH_THRESHOLD <= PSI_LOW_THRESHOLD:
        raise ValueError(
            "PSI_HIGH_THRESHOLD must exceed PSI_LOW_THRESHOLD."
        )

    if not 0 < KS_ALPHA < 1:
        raise ValueError(
            "KS_ALPHA must be between 0 and 1."
        )


def validate_database_configuration() -> None:
    """
    Validate PostgreSQL configuration.
    """

    if not DATABASE_URL:
        raise EnvironmentError(
            "DATABASE_URL is not configured."
        )


def validate_storage_configuration() -> None:
    """
    Validate MinIO configuration.
    """

    missing = []

    if not MINIO_ENDPOINT_URL:
        missing.append("MINIO_ENDPOINT_URL")

    if not MINIO_ACCESS_KEY:
        missing.append("MINIO_ACCESS_KEY")

    if not MINIO_SECRET_KEY:
        missing.append("MINIO_SECRET_KEY")

    if missing:
        raise EnvironmentError(
            "Missing MinIO configuration: "
            + ", ".join(missing)
        )


def validate_mlflow_configuration() -> None:
    """
    Validate MLflow tracking configuration.
    """

    if not MLFLOW_TRACKING_URI:
        raise EnvironmentError(
            "MLFLOW_TRACKING_URI is not configured."
        )


def validate_all_configuration(
    require_database: bool = True,
    require_storage: bool = True,
    require_mlflow: bool = False,
) -> dict:
    """
    Validate required application settings.

    Select which external services must be configured.
    """

    validate_model_configuration()

    if require_database:
        validate_database_configuration()

    if require_storage:
        validate_storage_configuration()

    if require_mlflow:
        validate_mlflow_configuration()

    return {
        "status": "success",
        "app_name": APP_NAME,
        "environment": APP_ENV,
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "features": FEATURES,
        "target": TARGET,
        "database_configured": bool(DATABASE_URL),
        "storage_configured": bool(
            MINIO_ENDPOINT_URL
            and MINIO_ACCESS_KEY
            and MINIO_SECRET_KEY
        ),
        "mlflow_configured": bool(MLFLOW_TRACKING_URI),
    }


# =========================================================
# 13. SAFE CONFIGURATION SUMMARY
# =========================================================

def get_config_summary() -> dict:
    """
    Return a configuration summary without credentials.
    """

    return {
        "application": {
            "name": APP_NAME,
            "version": APP_VERSION,
            "environment": APP_ENV,
            "timezone": APP_TIMEZONE,
        },
        "model": {
            "name": MODEL_NAME,
            "algorithm": MODEL_ALGORITHM,
            "version": MODEL_VERSION,
            "features": FEATURES,
            "target": TARGET,
        },
        "database": {
            "configured": bool(DATABASE_URL),
            "pool_size": DATABASE_POOL_SIZE,
        },
        "storage": {
            "configured": bool(
                MINIO_ENDPOINT_URL
                and MINIO_ACCESS_KEY
                and MINIO_SECRET_KEY
            ),
            "endpoint": MINIO_ENDPOINT_URL,
            "bucket": MINIO_BUCKET,
            "region": MINIO_REGION,
            "secure": MINIO_SECURE,
        },
        "mlflow": {
            "configured": bool(MLFLOW_TRACKING_URI),
            "tracking_uri": MLFLOW_TRACKING_URI,
            "experiment": MLFLOW_EXPERIMENT_NAME,
            "registered_model": MLFLOW_REGISTERED_MODEL_NAME,
        },
        "monitoring": {
            "psi_low_threshold": PSI_LOW_THRESHOLD,
            "psi_high_threshold": PSI_HIGH_THRESHOLD,
            "ks_alpha": KS_ALPHA,
            "bins": DRIFT_BINS,
        },
    }


# =========================================================
# 14. LOCAL CONFIGURATION TEST
# =========================================================

if __name__ == "__main__":

    print("\nPRAGYANAI APPLICATION CONFIGURATION")
    print("=" * 60)

    print(
        get_config_summary()
    )

    print("\nMODEL CONFIGURATION VALIDATION")
    print("=" * 60)

    try:

        validate_model_configuration()

        print("Model configuration: VALID")

    except Exception as exc:

        print("Model configuration: FAILED")
        print(exc)

    print("\nEXTERNAL SERVICE STATUS")
    print("=" * 60)

    print(
        "PostgreSQL:",
        "CONFIGURED" if DATABASE_URL else "NOT CONFIGURED",
    )

    print(
        "MinIO:",
        "CONFIGURED"
        if (
            MINIO_ENDPOINT_URL
            and MINIO_ACCESS_KEY
            and MINIO_SECRET_KEY
        )
        else "NOT CONFIGURED",
    )

    print(
        "MLflow:",
        "CONFIGURED"
        if MLFLOW_TRACKING_URI
        else "NOT CONFIGURED",
    )
