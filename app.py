import tempfile
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import shap
from auth import login_form, current_user, is_admin, logout_button
from config import FEATURES, get_model_version, get_storage_config
from database import init_db, log_prediction, fetch_recent_predictions, get_prediction_summary
from explainability import explain_prediction
from monitoring import calculate_feature_drift, generate_monitoring_summary, validate_input_data
from predict import load_model, predict_admission
from storage import download_file

st.set_page_config(page_title="Student Admission XAI + MLOps",page_icon="🎓",layout="wide")
if not login_form(): st.stop()
user=current_user(); logout_button()
st.title("Student Admission – XAI + MLOps")
st.caption("Prediction | SHAP explainability | Audit logs | Data drift")
try: init_db()
except Exception as exc: st.error(f"Database initialization failed: {exc}"); st.stop()

t1,t2,t3=st.tabs(["Admission Prediction","Drift Monitoring","Prediction Logs"])
with t1:
    left,right=st.columns(2)
    with left:
        academic_score=st.slider("Academic score",0,100,75)
        entrance_score=st.slider("Entrance score",0,100,70)
        attendance=st.slider("Attendance (%)",0,100,85)
    with right:
        projects_completed=st.number_input("Projects completed",0,20,3)
        interview_score=st.slider("Interview score",0,100,72)
    values={"academic_score":academic_score,"entrance_score":entrance_score,
        "attendance":attendance,"projects_completed":projects_completed,"interview_score":interview_score}
    if st.button("Predict Admission",type="primary"):
        try:
            model=load_model(); result=predict_admission(values,model)
            log_prediction(user["username"],result["features"],result["prediction"],
                result["probability"],get_model_version())
            (st.success if result["prediction"] else st.warning)(result["label"])
            st.metric("Admission probability",f"{result['probability']:.1%}")
            cfg=get_storage_config()
            with tempfile.TemporaryDirectory() as d:
                bg_path=f"{d}/background.csv"; download_file(cfg["background_key"],bg_path)
                background=pd.read_csv(bg_path)
            exp=explain_prediction(model,pd.DataFrame([result["features"]])[FEATURES],background[FEATURES])
            st.subheader("SHAP feature impact")
            st.dataframe(exp["ranking"],use_container_width=True,hide_index=True)
            fig,ax=plt.subplots()
            shap.plots.waterfall(exp["explanation"][0],show=False)
            st.pyplot(plt.gcf()); plt.close("all")
        except Exception as exc: st.error(f"Prediction failed: {exc}")

with t2:
    st.subheader("Feature drift monitoring")
    upload=st.file_uploader("Upload current applicant data CSV",type=["csv"])
    if upload:
        try:
            current=pd.read_csv(upload); valid=validate_input_data(current,FEATURES)
            if not valid["valid"]: st.error(valid["message"])
            else:
                cfg=get_storage_config()
                with tempfile.TemporaryDirectory() as d:
                    p=f"{d}/background.csv"; download_file(cfg["background_key"],p)
                    reference=pd.read_csv(p)
                report=calculate_feature_drift(reference,current,FEATURES)
                summary=generate_monitoring_summary(report)
                a,b,c,d=st.columns(4)
                a.metric("Overall drift",summary["overall_status"])
                b.metric("Features",summary["total_features"])
                c.metric("High drift",summary["high_drift_features"])
                d.metric("Moderate drift",summary["moderate_drift_features"])
                st.dataframe(report,use_container_width=True,hide_index=True)
        except Exception as exc: st.error(f"Monitoring failed: {exc}")
    else: st.info("Upload a CSV containing the five model input features.")

with t3:
    if is_admin():
        summary=get_prediction_summary()
        a,b,c=st.columns(3)
        a.metric("Total predictions",summary.get("total_predictions") or 0)
        b.metric("Predicted admitted",summary.get("predicted_admitted") or 0)
        avg=summary.get("average_probability")
        c.metric("Average probability",f"{float(avg):.1%}" if avg is not None else "—")
        logs=fetch_recent_predictions(500)
    else: logs=fetch_recent_predictions(200,user["username"])
    if logs.empty: st.info("No prediction records yet.")
    else: st.dataframe(logs,use_container_width=True,hide_index=True)
