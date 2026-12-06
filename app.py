
"""
PragyanAI - Student Admission Prediction Dashboard
===================================================

Modules:
    auth.py
    config.py
    database.py
    storage.py
    train.py
    monitoring.py
    predict.py
    explainability.py

Features:
    1. Login and role-based access
    2. Automatic model availability check
    3. Automatic first-time model training
    4. Admin model retraining
    5. Student admission prediction
    6. SHAP explainability
    7. Model drift monitoring
    8. PostgreSQL prediction logs
    9. Admin dashboard
    10. MinIO model and background-data storage

Run:
    streamlit run app.py
"""

import os
import json
import tempfile
import logging
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import shap

from config import FEATURES, TARGET
from auth import login_form, logout, current_user
from database import (
    init_db,
    log_prediction,
    fetch_recent_predictions,
)
from storage import download_file
from train import train_model
from monitoring import (
    calculate_feature_drift,
    drift_status,
    ks_status,
)


# =========================================================
# 1. APPLICATION CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="PragyanAI | Student Admission XAI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

APP_TITLE = "PragyanAI Student Admission Intelligence"

MODEL_KEY = "models/model.joblib"
BACKGROUND_KEY = "models/background.csv"

MODEL_VERSION = str(
    st.secrets.get("app", {}).get(
        "model_version",
        os.getenv("MODEL_VERSION", "1"),
    )
) if hasattr(st, "secrets") else os.getenv("MODEL_VERSION", "1")


# =========================================================
# 2. SESSION STATE
# =========================================================

DEFAULT_STATE = {
    "last_input": None,
    "last_prediction": None,
    "last_probability": None,
    "last_explanation": None,
    "training_message": None,
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# 3. APPLICATION STYLING
# =========================================================

st.markdown(
    """
    <style>
    .main-title {
        font-size: 30px;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 5px;
    }

    .sub-title {
        font-size: 15px;
        color: #64748B;
        margin-bottom: 20px;
    }

    .metric-card {
        background-color: #F1F5F9;
        padding: 18px;
        border-radius: 10px;
        text-align: center;
    }

    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        padding: 12px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 4. DATABASE INITIALIZATION
# =========================================================

@st.cache_resource
def initialize_database():
    """
    Initialize PostgreSQL tables once per Streamlit process.
    """

    init_db()

    return True


try:
    initialize_database()

except Exception as exc:
    logger.exception("Database initialization failed.")

    st.error(
        "Unable to connect to PostgreSQL. "
        "Please check DATABASE_URL and database availability."
    )

    st.exception(exc)
    st.stop()


# =========================================================
# 5. AUTHENTICATION
# =========================================================

def show_login():

    st.markdown(
        f'<div class="main-title">{APP_TITLE}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="sub-title">'
        'AI-powered admission prediction, explainability and monitoring'
        '</div>',
        unsafe_allow_html=True,
    )

    st.divider()

    login_success = login_form()

    if not login_success:
        st.stop()

    user = current_user()

    if not user:
        st.stop()

    return user


user = show_login()

USERNAME = user.get("username", "unknown")
USER_ROLE = user.get("role", "user")

IS_ADMIN = USER_ROLE.lower() == "admin"


# =========================================================
# 6. SIDEBAR
# =========================================================

with st.sidebar:

    st.title("🎓 PragyanAI")

    st.caption("Student Admission Intelligence")

    st.divider()

    st.write("**Logged-in User**")
    st.write(USERNAME)

    st.write("**Role**")
    st.write(USER_ROLE.upper())

    st.write("**Model Version**")
    st.code(MODEL_VERSION)

    st.divider()

    if st.button("🚪 Logout", use_container_width=True):
        logout()


# =========================================================
# 7. MODEL DOWNLOAD AND LOADING
# =========================================================

def download_artifact(object_key: str, suffix: str) -> str:
    """
    Download a MinIO object to a temporary local file.

    storage.download_file(object_key, local_file_path)
    is the expected interface.
    """

    temp_file = tempfile.NamedTemporaryFile(
        suffix=suffix,
        delete=False,
    )

    temp_path = temp_file.name
    temp_file.close()

    try:
        result = download_file(
            object_key,
            temp_path,
        )

        if isinstance(result, str) and Path(result).exists():
            return result

        if Path(temp_path).exists() and Path(temp_path).stat().st_size > 0:
            return temp_path

        raise FileNotFoundError(
            f"Unable to download MinIO object: {object_key}"
        )

    except Exception:
        Path(temp_path).unlink(missing_ok=True)
        raise


@st.cache_resource(show_spinner=False)
def load_model_from_storage(model_key: str, version: str):
    """
    Download and load the trained model from MinIO.
    """

    model_path = download_artifact(
        model_key,
        ".joblib",
    )

    try:
        model = joblib.load(model_path)

    finally:
        Path(model_path).unlink(missing_ok=True)

    return model


@st.cache_data(show_spinner=False)
def load_background_data(
    background_key: str,
    version: str,
):
    """
    Download the reference dataset for explainability
    and drift monitoring.
    """

    background_path = download_artifact(
        background_key,
        ".csv",
    )

    try:
        background_df = pd.read_csv(background_path)

    finally:
        Path(background_path).unlink(missing_ok=True)

    missing = [
        feature for feature in FEATURES
        if feature not in background_df.columns
    ]

    if missing:
        raise ValueError(
            f"Background dataset is missing features: {missing}"
        )

    return background_df[FEATURES].copy()


# =========================================================
# 8. AUTOMATIC MODEL TRAINING ON FIRST LOAD
# =========================================================

def ensure_model_available():
    """
    Check if the model exists in MinIO.

    If missing, train and upload it.
    """

    try:

        model = load_model_from_storage(
            MODEL_KEY,
            MODEL_VERSION,
        )

        return model

    except Exception as load_error:

        logger.warning(
            "Model unavailable in storage: %s",
            load_error,
        )

        st.warning(
            "No usable trained model was found. "
            "Starting initial model training."
        )

        with st.spinner(
            "Training the Student Admission Prediction Model..."
        ):

            result = train_model(
                upload_to_minio=True,
                use_mlflow=True,
            )

        if result.get("status") != "success":

            st.error("Initial model training failed.")

            st.error(
                result.get("message", "Unknown training error")
            )

            st.stop()

        st.success("Initial model training completed.")

        st.write(
            "Training Accuracy:",
            f"{result['accuracy']:.2%}",
        )

        st.write(
            "Training F1 Score:",
            f"{result['f1_score']:.2%}",
        )

        # Clear cached model and reload uploaded artifact.
        load_model_from_storage.clear()

        try:

            return load_model_from_storage(
                MODEL_KEY,
                MODEL_VERSION,
            )

        except Exception as exc:

            st.error(
                "Training completed, but the model could not "
                "be loaded from MinIO."
            )

            st.exception(exc)
            st.stop()


with st.spinner("Checking trained model..."):

    model = ensure_model_available()


# =========================================================
# 9. LOAD BACKGROUND DATA
# =========================================================

try:

    background_df = load_background_data(
        BACKGROUND_KEY,
        MODEL_VERSION,
    )

except Exception as exc:

    logger.exception("Background data unavailable.")

    background_df = None

    st.warning(
        "SHAP explanations and drift monitoring require "
        "the reference background dataset."
    )

    if IS_ADMIN:
        st.caption(str(exc))


# =========================================================
# 10. HELPER FUNCTIONS
# =========================================================

def make_feature_dataframe(values: dict) -> pd.DataFrame:
    """
    Convert student input into model-ready DataFrame.
    """

    return pd.DataFrame(
        [[values[feature] for feature in FEATURES]],
        columns=FEATURES,
    )


def get_prediction(input_df: pd.DataFrame):
    """
    Generate model prediction and probability.
    """

    prediction = int(model.predict(input_df)[0])

    probability = float(
        model.predict_proba(input_df)[0][1]
    )

    return prediction, probability


def save_prediction(
    features: dict,
    prediction: int,
    probability: float,
):
    """
    Save prediction to PostgreSQL.
    """

    return log_prediction(
        username=USERNAME,
        role=USER_ROLE,
        features=features,
        prediction=prediction,
        probability=probability,
        model_version=MODEL_VERSION,
    )


def get_prediction_label(prediction: int) -> str:

    return (
        "Admitted"
        if prediction == 1
        else "Not Admitted"
    )


def get_feature_drift_data(
    logs_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Convert PostgreSQL prediction log features
    into a DataFrame for drift monitoring.
    """

    if logs_df is None or logs_df.empty:
        return pd.DataFrame(columns=FEATURES)

    if "features" not in logs_df.columns:
        return pd.DataFrame(columns=FEATURES)

    rows = []

    for item in logs_df["features"]:

        if isinstance(item, dict):
            rows.append(item)

        elif isinstance(item, str):

            try:
                rows.append(json.loads(item))

            except json.JSONDecodeError:
                continue

    if not rows:
        return pd.DataFrame(columns=FEATURES)

    current_df = pd.DataFrame(rows)

    for feature in FEATURES:

        if feature not in current_df.columns:
            current_df[feature] = None

        current_df[feature] = pd.to_numeric(
            current_df[feature],
            errors="coerce",
        )

    return current_df[FEATURES].dropna(how="all")


# =========================================================
# 11. APPLICATION HEADER
# =========================================================

st.markdown(
    f'<div class="main-title">{APP_TITLE}</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="sub-title">'
    'Student Admission Prediction | XAI | MLOps | Model Monitoring'
    '</div>',
    unsafe_allow_html=True,
)

st.divider()


# =========================================================
# 12. TABS
# =========================================================

tab_dashboard, tab_prediction, tab_xai, tab_monitoring, tab_logs = (
    st.tabs([
        "📊 Dashboard",
        "🎓 Admission Prediction",
        "🔍 Explainable AI",
        "📡 Model Monitoring",
        "📋 Prediction Logs",
    ])
)

if IS_ADMIN:
    tab_admin = st.tabs(["⚙️ Admin Dashboard"])[0]
else:
    tab_admin = None


# =========================================================
# 13. DASHBOARD
# =========================================================

with tab_dashboard:

    st.subheader("Admission Analytics Dashboard")

    try:

        logs_df = fetch_recent_predictions(
            limit=1000,
            username=None if IS_ADMIN else USERNAME,
        )

    except Exception as exc:

        logs_df = pd.DataFrame()

        st.error(f"Unable to load dashboard data: {exc}")

    if logs_df is None:
        logs_df = pd.DataFrame()

    total_predictions = len(logs_df)

    if (
        not logs_df.empty
        and "prediction" in logs_df.columns
    ):

        admitted_count = int(
            (logs_df["prediction"] == 1).sum()
        )

        not_admitted_count = int(
            (logs_df["prediction"] == 0).sum()
        )

        admission_rate = (
            admitted_count / total_predictions
            if total_predictions > 0
            else 0
        )

    else:

        admitted_count = 0
        not_admitted_count = 0
        admission_rate = 0

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Predictions",
        total_predictions,
    )

    c2.metric(
        "Admitted",
        admitted_count,
    )

    c3.metric(
        "Not Admitted",
        not_admitted_count,
    )

    c4.metric(
        "Admission Prediction Rate",
        f"{admission_rate:.1%}",
    )

    st.divider()

    if not logs_df.empty:

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("#### Admission Distribution")

            distribution = pd.DataFrame({
                "Status": [
                    "Admitted",
                    "Not Admitted",
                ],
                "Count": [
                    admitted_count,
                    not_admitted_count,
                ],
            })

            st.bar_chart(
                distribution.set_index("Status")
            )

        with col2:

            st.markdown("#### Recent Predictions")

            display_columns = [
                col for col in [
                    "created_at",
                    "username",
                    "prediction",
                    "probability",
                ]
                if col in logs_df.columns
            ]

            st.dataframe(
                logs_df[display_columns].head(10),
                use_container_width=True,
            )

    else:

        st.info(
            "No prediction records are available yet. "
            "Make your first admission prediction."
        )


# =========================================================
# 14. ADMISSION PREDICTION
# =========================================================

with tab_prediction:

    st.subheader("Student Admission Prediction")

    st.write(
        "Enter student academic and performance information "
        "to generate an admission prediction."
    )

    with st.form("admission_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            academic_score = st.number_input(
                "Academic Score",
                min_value=0.0,
                max_value=100.0,
                value=75.0,
                step=1.0,
            )

            entrance_score = st.number_input(
                "Entrance Exam Score",
                min_value=0.0,
                max_value=100.0,
                value=70.0,
                step=1.0,
            )

            attendance = st.number_input(
                "Attendance (%)",
                min_value=0.0,
                max_value=100.0,
                value=85.0,
                step=1.0,
            )

        with col2:

            projects_completed = st.number_input(
                "Projects Completed",
                min_value=0,
                max_value=100,
                value=3,
                step=1,
            )

            interview_score = st.number_input(
                "Interview Score",
                min_value=0.0,
                max_value=100.0,
                value=75.0,
                step=1.0,
            )

        submitted = st.form_submit_button(
            "Predict Admission",
            use_container_width=True,
            type="primary",
        )

    if submitted:

        input_values = {
            "academic_score": academic_score,
            "entrance_score": entrance_score,
            "attendance": attendance,
            "projects_completed": projects_completed,
            "interview_score": interview_score,
        }

        try:

            input_df = make_feature_dataframe(
                input_values
            )

            prediction, probability = get_prediction(
                input_df
            )

            st.session_state["last_input"] = input_values

            st.session_state["last_prediction"] = prediction

            st.session_state["last_probability"] = probability

            st.session_state["last_explanation"] = None

            record_id = save_prediction(
                features=input_values,
                prediction=prediction,
                probability=probability,
            )

            st.session_state["last_record_id"] = record_id

            st.success("Prediction generated and logged successfully.")

        except Exception as exc:

            logger.exception("Prediction failed.")

            st.error(f"Prediction failed: {exc}")

    # Display last prediction
    if st.session_state.get("last_prediction") is not None:

        prediction = st.session_state["last_prediction"]

        probability = st.session_state["last_probability"]

        st.divider()

        st.subheader("Prediction Result")

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            if prediction == 1:

                st.success("🎓 Predicted Status: ADMITTED")

            else:

                st.warning("Predicted Status: NOT ADMITTED")

        with result_col2:

            st.metric(
                "Admission Probability",
                f"{probability:.2%}",
            )

        st.progress(
            min(max(probability, 0.0), 1.0)
        )

        st.caption(
            "This is a model-generated prediction, not a final "
            "institutional admission decision."
        )

        st.info(
            "Open the Explainable AI tab to inspect the "
            "factors contributing to this prediction."
        )


# =========================================================
# 15. EXPLAINABLE AI - SHAP
# =========================================================

with tab_xai:

    st.subheader("Explainable AI - SHAP")

    last_input = st.session_state.get("last_input")

    if last_input is None:

        st.info(
            "Generate an admission prediction first "
            "to view its explanation."
        )

    elif background_df is None:

        st.warning(
            "Reference background data is unavailable. "
            "SHAP explanation cannot be generated."
        )

    else:

        st.write(
            "SHAP estimates how each input feature contributes "
            "to the model's predicted admission probability."
        )

        try:

            input_df = make_feature_dataframe(
                last_input
            )

            # Use a small background sample for faster explanation.
            shap_background = background_df.sample(
                n=min(50, len(background_df)),
                random_state=42,
            )

            @st.cache_resource(show_spinner=False)
            def get_shap_explainer(
                model_object,
                background_json,
            ):

                background = pd.read_json(
                    background_json,
                    orient="split",
                )

                return shap.Explainer(
                    model_object.predict_proba,
                    background,
                )

            background_json = shap_background.to_json(
                orient="split"
            )

            explainer = get_shap_explainer(
                model,
                background_json,
            )

            with st.spinner(
                "Calculating SHAP feature contributions..."
            ):

                explanation = explainer(
                    input_df,
                    max_evals=2 * len(FEATURES) + 1,
                )

            # SHAP output may have shape:
            # (samples, features, classes)
            # Select class 1 = Admitted.
            values = explanation.values

            base_values = explanation.base_values

            if values.ndim == 3:

                class_values = values[0, :, 1]

                if getattr(base_values, "ndim", 0) == 2:
                    class_base = base_values[0, 1]
                else:
                    class_base = base_values[0]

            else:

                class_values = values[0]

                class_base = (
                    base_values[0]
                    if getattr(base_values, "ndim", 0) > 0
                    else base_values
                )

            feature_explanation = shap.Explanation(
                values=class_values,
                base_values=class_base,
                data=input_df.iloc[0].values,
                feature_names=FEATURES,
            )

            st.markdown(
                "#### Feature Contribution - Admitted Class"
            )

            fig = plt.figure(figsize=(10, 5))

            shap.plots.waterfall(
                feature_explanation,
                show=False,
            )

            st.pyplot(
                plt.gcf(),
                use_container_width=True,
            )

            plt.close("all")

            shap_table = pd.DataFrame({
                "Feature": FEATURES,
                "Student Value": input_df.iloc[0].values,
                "SHAP Contribution": class_values,
            })

            shap_table["Absolute Impact"] = (
                shap_table["SHAP Contribution"].abs()
            )

            shap_table = shap_table.sort_values(
                "Absolute Impact",
                ascending=False,
            )

            st.markdown("#### Feature Impact Summary")

            st.dataframe(
                shap_table,
                use_container_width=True,
            )

            st.caption(
                "Positive SHAP values increase the model output "
                "for the admitted class; negative values decrease it."
            )

        except Exception as exc:

            logger.exception("SHAP explanation failed.")

            st.error(
                f"Unable to generate SHAP explanation: {exc}"
            )

            st.info(
                "Check your SHAP version and the model pipeline "
                "input/output compatibility."
            )


# =========================================================
# 16. MODEL MONITORING - DATA DRIFT
# =========================================================

with tab_monitoring:

    st.subheader("Model Monitoring & Data Drift")

    st.write(
        "Compare recent student prediction inputs against "
        "the reference dataset used during model training."
    )

    if background_df is None:

        st.warning(
            "Reference background dataset is not available."
        )

    else:

        try:

            recent_logs = fetch_recent_predictions(
                limit=500,
                username=None if IS_ADMIN else USERNAME,
            )

            current_df = get_feature_drift_data(
                recent_logs
            )

            if current_df.empty:

                st.info(
                    "Not enough prediction data is available "
                    "for drift analysis."
                )

            else:

                drift_report = calculate_feature_drift(
                    reference_df=background_df,
                    current_df=current_df,
                    features=FEATURES,
                    bins=10,
                )

                st.markdown("#### Feature Drift Report")

                st.dataframe(
                    drift_report,
                    use_container_width=True,
                )

                st.markdown("#### Drift Interpretation")

                if "PSI Status" in drift_report.columns:

                    for _, row in drift_report.iterrows():

                        feature = row["Feature"]
                        psi = row["PSI"]
                        status = row["PSI Status"]

                        if status == "High":

                            st.error(
                                f"{feature}: High drift "
                                f"(PSI = {psi:.4f})"
                            )

                        elif status == "Moderate":

                            st.warning(
                                f"{feature}: Moderate drift "
                                f"(PSI = {psi:.4f})"
                            )

                        else:

                            st.success(
                                f"{feature}: {status} "
                                f"(PSI = {psi:.4f})"
                            )

                st.caption(
                    "PSI and KS are statistical drift indicators. "
                    "They do not directly measure model accuracy "
                    "or prove that model performance has degraded."
                )

        except Exception as exc:

            logger.exception("Drift monitoring failed.")

            st.error(
                f"Unable to calculate data drift: {exc}"
            )


# =========================================================
# 17. PREDICTION LOGS
# =========================================================

with tab_logs:

    st.subheader("Prediction History")

    try:

        logs_df = fetch_recent_predictions(
            limit=200,
            username=None if IS_ADMIN else USERNAME,
        )

        if logs_df is None or logs_df.empty:

            st.info("No prediction logs available.")

        else:

            st.metric(
                "Total Records Displayed",
                len(logs_df),
            )

            st.dataframe(
                logs_df,
                use_container_width=True,
                hide_index=True,
            )

            csv_data = logs_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Prediction Logs CSV",
                data=csv_data,
                file_name="student_admission_prediction_logs.csv",
                mime="text/csv",
            )

    except Exception as exc:

        logger.exception("Unable to retrieve prediction logs.")

        st.error(
            f"Unable to retrieve prediction logs: {exc}"
        )


# =========================================================
# 18. ADMIN DASHBOARD
# =========================================================

if IS_ADMIN and tab_admin is not None:

    with tab_admin:

        st.subheader("Administrator - Model Management")

        st.write(
            "Manage model training, retraining and model performance."
        )

        st.divider()

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("#### Current Model")

            st.write("Model Version:", MODEL_VERSION)

            st.write("Model Storage:", MODEL_KEY)

            st.write("Reference Data:", BACKGROUND_KEY)

        with col2:

            st.markdown("#### Model Actions")

            st.warning(
                "Retraining can replace the active model artifact. "
                "Validate candidate models before promoting them."
            )

            confirm_retraining = st.checkbox(
                "I understand that retraining will upload a new model."
            )

            if st.button(
                "🚀 Train / Retrain Model",
                type="primary",
                use_container_width=True,
                disabled=not confirm_retraining,
            ):

                with st.spinner(
                    "Training a new admission prediction model..."
                ):

                    result = train_model(
                        upload_to_minio=True,
                        use_mlflow=True,
                    )

                if result.get("status") == "success":

                    st.success(
                        "Model training completed successfully."
                    )

                    metric1, metric2, metric3 = st.columns(3)

                    metric1.metric(
                        "Accuracy",
                        f"{result['accuracy']:.2%}",
                    )

                    metric2.metric(
                        "Precision",
                        f"{result['precision']:.2%}",
                    )

                    metric3.metric(
                        "F1 Score",
                        f"{result['f1_score']:.2%}",
                    )

                    st.json({
                        "model_version": result.get("model_version"),
                        "run_id": result.get("run_id"),
                        "dataset_size": result.get("dataset_size"),
                        "uploaded_artifacts": result.get(
                            "uploaded_artifacts"
                        ),
                    })

                    st.warning(
                        "The current model cache has been cleared. "
                        "Reload the application after validating and "
                        "promoting the new model."
                    )

                    load_model_from_storage.clear()
                    load_background_data.clear()

                else:

                    st.error(
                        result.get(
                            "message",
                            "Model retraining failed.",
                        )
                    )

        st.divider()

        st.markdown("#### Model Performance")

        try:

            admin_logs = fetch_recent_predictions(
                limit=1000,
                username=None,
            )

            if admin_logs is not None and not admin_logs.empty:

                if "prediction" in admin_logs.columns:

                    st.write(
                        "Prediction distribution across all users"
                    )

                    st.bar_chart(
                        admin_logs["prediction"].value_counts()
                    )

                if "username" in admin_logs.columns:

                    st.write(
                        "Predictions by application user"
                    )

                    st.bar_chart(
                        admin_logs["username"].value_counts()
                    )

            else:

                st.info("No prediction records available.")

        except Exception as exc:

            st.error(
                f"Unable to load administrator analytics: {exc}"
            )


# =========================================================
# 19. FOOTER
# =========================================================

st.divider()

st.caption(
    "PragyanAI | Student Admission Prediction | "
    "Machine Learning | Explainable AI | MLOps"
)

st.caption(
    "Model outputs are decision-support information. "
    "Final admission decisions must follow institutional "
    "policies and appropriate human review."
)
