import os
import streamlit as st

FEATURES = ["academic_score", "entrance_score", "attendance", "projects_completed", "interview_score"]
TARGET = "admitted"

def _section(name):
    try:
        return dict(st.secrets.get(name, {}))
    except Exception:
        return {}

def setting(section, key, env, default=None):
    return _section(section).get(key, os.getenv(env, default))

def get_database_url():
    value = setting("database", "url", "DATABASE_URL")
    if not value:
        raise RuntimeError("Configure [database].url or DATABASE_URL")
    return str(value)

def get_storage_config():
    c = {k: setting("storage", k, e, d) for k, e, d in [
        ("endpoint_url", "MINIO_ENDPOINT_URL", None),
        ("access_key", "MINIO_ACCESS_KEY", None),
        ("secret_key", "MINIO_SECRET_KEY", None),
        ("bucket", "MINIO_BUCKET", "student-admission"),
        ("region", "MINIO_REGION", "us-east-1"),
        ("model_key", "MODEL_OBJECT_KEY", "models/model.joblib"),
        ("background_key", "BACKGROUND_OBJECT_KEY", "models/background.csv")]}
    missing = [k for k in ("endpoint_url", "access_key", "secret_key") if not c[k]]
    if missing:
        raise RuntimeError("Missing storage settings: " + ", ".join(missing))
    return {k: str(v) for k, v in c.items()}

def get_mlflow_tracking_uri():
    return setting("mlflow", "tracking_uri", "MLFLOW_TRACKING_URI")

def get_model_version():
    return str(setting("app", "model_version", "MODEL_VERSION", "1"))
