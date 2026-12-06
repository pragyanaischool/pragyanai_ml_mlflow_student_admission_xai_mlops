import json
from functools import lru_cache
import pandas as pd
from sqlalchemy import create_engine, text
from config import get_database_url

@lru_cache(maxsize=1)
def get_engine():
    return create_engine(get_database_url(), pool_pre_ping=True, pool_recycle=1800)

def init_db():
    statements = [
        """CREATE TABLE IF NOT EXISTS prediction_logs (
        id BIGSERIAL PRIMARY KEY, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        username TEXT, model_version TEXT, features JSONB NOT NULL,
        prediction SMALLINT NOT NULL CHECK (prediction IN (0,1)),
        probability DOUBLE PRECISION NOT NULL CHECK (probability BETWEEN 0 AND 1))""",
        "CREATE INDEX IF NOT EXISTS idx_prediction_logs_created_at ON prediction_logs(created_at DESC)",
        "CREATE INDEX IF NOT EXISTS idx_prediction_logs_username ON prediction_logs(username)"
    ]
    with get_engine().begin() as conn:
        for sql in statements: conn.execute(text(sql))

def log_prediction(username, features, prediction, probability, model_version="1"):
    sql = text("""INSERT INTO prediction_logs(username,model_version,features,prediction,probability)
        VALUES(:u,:v,CAST(:f AS JSONB),:p,:prob) RETURNING id""")
    with get_engine().begin() as conn:
        return int(conn.execute(sql, {"u":username,"v":str(model_version),"f":json.dumps(features,default=str),
            "p":int(prediction),"prob":float(probability)}).scalar_one())

def fetch_recent_predictions(limit=100, username=None):
    limit = max(1, min(int(limit), 5000))
    if username:
        sql = text("""SELECT id,created_at,username,model_version,features,prediction,probability
            FROM prediction_logs WHERE username=:u ORDER BY created_at DESC LIMIT :n""")
        params = {"u":username,"n":limit}
    else:
        sql = text("""SELECT id,created_at,username,model_version,features,prediction,probability
            FROM prediction_logs ORDER BY created_at DESC LIMIT :n""")
        params = {"n":limit}
    with get_engine().connect() as conn: return pd.read_sql(sql, conn, params=params)

def get_prediction_summary():
    sql = text("""SELECT COUNT(*) AS total_predictions,
        AVG(probability) AS average_probability,
        SUM(CASE WHEN prediction=1 THEN 1 ELSE 0 END) AS predicted_admitted
        FROM prediction_logs""")
    with get_engine().connect() as conn: return dict(conn.execute(sql).mappings().one())

def test_database_connection():
    try:
        with get_engine().connect() as conn: conn.execute(text("SELECT 1"))
        return {"status":"success","message":"PostgreSQL connection successful."}
    except Exception as exc: return {"status":"error","message":str(exc)}
