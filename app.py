
import os
import pandas as pd
import streamlit as st
import joblib
import shap
import matplotlib.pyplot as plt

from auth import login_form, logout, current_user
from database import init_db, log_prediction, fetch_recent_predictions
from storage import download_file
from monitoring import calculate_feature_drift, drift_status


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Student Admission XAI + MLOps",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Student Admission Prediction")
st.subheader("Explainable AI + MLOps Platform")

st.caption(
    "Streamlit | PostgreSQL | MinIO | MLflow | SHAP | Model Monitoring"
)


# ==========================================
# CONFIGURATION
# ==========================================

def config_value(section, key, default=None):

    try:
        value = st.secrets[section][key]

        if value is not None:
            return value

    except Exception:
        pass

    return os.getenv(
        f"{section.upper()}_{key.upper()}",
        default
    )


MODEL_VERSION = config_value(
    "app",
    "model_version",
    "1"
)

MODEL_KEY = config_value(
    "storage",
    "model_key",
    "models/model.joblib"
)

BACKGROUND_KEY = config_value(
    "storage",
    "background_key",
    "models/background.csv"
)


# ==========================================
# DATABASE INITIALIZATION
# ==========================================

try:
    init_db()

except Exception as exc:
    st.error("PostgreSQL connection failed.")
    st.exception(exc)
    st.stop()


# ==========================================
# AUTHENTICATION
# ==========================================

if not current_user():

    login_form()

    st.stop()


user = current_user()

with st.sidebar:

    st.success(
        f"Welcome, {user['username']}"
    )

    st.write(
        f"Role: {user['role']}"
    )

    if st.button("Logout"):

        logout()

        st.rerun()


# ==========================================
# MODEL LOADING
# ==========================================

@st.cache_resource
def load_model():

    local_path = "/tmp/student_admission_model.joblib"

    download_file(
        MODEL_KEY,
        local_path
    )

    return joblib.load(local_path)


@st.cache_data
def load_background():

    local_path = "/tmp/student_admission_background.csv"

    download_file(
        BACKGROUND_KEY,
        local_path
    )

    return pd.read_csv(local_path)


try:

    model = load_model()

    background = load_background()

except Exception as exc:

    st.error(
        "Unable to load model or background dataset from MinIO. "
        "Run train.py first and verify MinIO configuration."
    )

    st.exception(exc)

    st.stop()


FEATURES = [
    "academic_score",
    "entrance_score",
    "attendance",
    "projects_completed",
    "interview_score"
]


# ==========================================
# TABS
# ==========================================

tab_names = [
    "Admission Prediction",
    "Explainable AI",
    "Model Monitoring",
    "Prediction Logs"
]

if user["role"] == "admin":

    tab_names.append("Admin Dashboard")

tabs = st.tabs(tab_names)


# ==========================================
# TAB 1 - PREDICTION
# ==========================================

with tabs[0]:

    st.header("Student Admission Prediction")

    with st.form("admission_form"):

        col1, col2 = st.columns(2)

        with col1:

            academic_score = st.number_input(
                "Academic Score",
                0.0,
                100.0,
                75.0
            )

            entrance_score = st.number_input(
                "Entrance Exam Score",
                0.0,
                100.0,
                70.0
            )

            attendance = st.number_input(
                "Attendance (%)",
                0.0,
                100.0,
                85.0
            )

        with col2:

            projects_completed = st.number_input(
                "Projects Completed",
                0,
                20,
                2
            )

            interview_score = st.number_input(
                "Interview Score",
                0.0,
                10.0,
                7.0
            )

        submitted = st.form_submit_button(
            "Predict Admission",
            type="primary"
        )

    if submitted:

        input_data = pd.DataFrame(
            [[
                academic_score,
                entrance_score,
                attendance,
                projects_completed,
                interview_score
            ]],
            columns=FEATURES
        )

        prediction = int(
            model.predict(input_data)[0]
        )

        probability = float(
            model.predict_proba(input_data)[0][1]
        )

        if prediction == 1:

            st.success(
                "Prediction: Likely to be Admitted"
            )

        else:

            st.warning(
                "Prediction: Unlikely to be Admitted"
            )

        st.metric(
            "Admission Probability",
            f"{probability:.2%}"
        )

        # Save prediction in PostgreSQL

        log_prediction(
            username=user["username"],
            role=user["role"],
            features=input_data.iloc[0].to_dict(),
            prediction=prediction,
            probability=probability,
            model_version=MODEL_VERSION
        )

        st.session_state["last_input"] = input_data


# ==========================================
# TAB 2 - EXPLAINABLE AI
# ==========================================

with tabs[1]:

    st.header("SHAP Explainable AI")

    st.write(
        "SHAP explains how individual features influence "
        "the model prediction."
    )

    input_data = st.session_state.get("last_input")

    if input_data is None:

        st.info(
            "Make a prediction first to see its explanation."
        )

    else:

        try:

            explainer = shap.Explainer(
                model,
                background[FEATURES]
            )

            explanation = explainer(
                input_data[FEATURES]
            )

            fig = plt.figure()

            shap.plots.waterfall(
                explanation[0],
                show=False
            )

            st.pyplot(
                fig,
                clear_figure=True
            )

            plt.close(fig)

            st.caption(
                "Positive SHAP values increase the model output; "
                "negative values decrease it. Interpret the values "
                "in the context of this model's output scale."
            )

        except Exception as exc:

            st.error(
                "SHAP explanation could not be generated."
            )

            st.exception(exc)


# ==========================================
# TAB 3 - MODEL MONITORING
# ==========================================

with tabs[2]:

    st.header("Data Drift Monitoring")

    st.write(
        "Compare reference training data with recent production inputs."
    )

    uploaded_file = st.file_uploader(
        "Upload production data CSV",
        type=["csv"]
    )

    if uploaded_file:

        current_data = pd.read_csv(
            uploaded_file
        )

        missing = [
            feature
            for feature in FEATURES
            if feature not in current_data.columns
        ]

        if missing:

            st.error(
                f"Missing columns: {missing}"
            )

        else:

            report = calculate_feature_drift(
                background[FEATURES],
                current_data[FEATURES]
            )

            report["status"] = report["psi"].apply(
                drift_status
            )

            st.dataframe(
                report,
                use_container_width=True
            )

            st.caption(
                "PSI: < 0.10 low, 0.10–0.25 moderate, "
                "> 0.25 high. KS p-values are statistical indicators."
            )


# ==========================================
# TAB 4 - PREDICTION LOGS
# ==========================================

with tabs[3]:

    st.header("Prediction Audit Logs")

    if user["role"] == "admin":

        logs = fetch_recent_predictions(
            limit=500
        )

    else:

        logs = fetch_recent_predictions(
            limit=500,
            username=user["username"]
        )

    if logs.empty:

        st.info(
            "No prediction records available."
        )

    else:

        st.dataframe(
            logs,
            use_container_width=True
        )


# ==========================================
# TAB 5 - ADMIN DASHBOARD
# ==========================================

if user["role"] == "admin":

    with tabs[4]:

        st.header("Administrator Dashboard")

        logs = fetch_recent_predictions(
            limit=1000
        )

        st.metric(
            "Recent Predictions",
            len(logs)
        )

        if not logs.empty:

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Predicted Admitted",
                    int((logs["prediction"] == 1).sum())
                )

            with col2:

                st.metric(
                    "Predicted Not Admitted",
                    int((logs["prediction"] == 0).sum())
                )

            st.dataframe(
                logs,
                use_container_width=True
            )

        st.warning(
            "Demo role-based interface. Production access "
            "must also be enforced by the backend and database."
        )
