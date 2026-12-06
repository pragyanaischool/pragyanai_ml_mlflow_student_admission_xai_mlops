# Student Admission XAI + MLOps

Streamlit admission prediction demo with SHAP explanations, PostgreSQL audit logs, MinIO/S3 model artifacts, MLflow tracking, and PSI/KS drift monitoring.

## Setup
1. Configure `.streamlit/secrets.toml` from `.streamlit/secrets.toml.example`.
2. Create the MinIO bucket and configure read/write access.
3. Install: `pip install -r requirements.txt`
4. Train and publish: `python train.py` (or `python train.py --data data/admission.csv`).
5. Run: `streamlit run app.py`.

Training CSV columns: academic_score, entrance_score, attendance, projects_completed, interview_score, admitted. Target `admitted` must be 0/1.

Generate a demo bcrypt hash:
`python -c "from auth import generate_password_hash; print(generate_password_hash('ChangeThisPassword'))"`

MLflow is pinned below version 3 because this code uses the MLflow 2.x `artifact_path` API. Synthetic data is for demonstration only. Demo authentication is not production-grade; use Supabase Auth/OIDC and enforce authorization server-side. PSI/KS identify feature distribution changes, not model performance degradation.
