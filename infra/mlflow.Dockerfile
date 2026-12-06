
FROM python:3.11-slim

# Working directory
WORKDIR /app

# Install MLflow and S3/PostgreSQL dependencies
RUN pip install --no-cache-dir \
    "mlflow>=2.13,<4" \
    "psycopg2-binary>=2.9,<3" \
    "boto3>=1.34,<2"

# MLflow server port
EXPOSE 5000

# Start MLflow tracking server
CMD ["sh", "-c", "mlflow server \
    --host 0.0.0.0 \
    --port 5000 \
    --backend-store-uri \"$MLFLOW_BACKEND_STORE_URI\" \
    --default-artifact-root s3://mlflow-artifacts"]
