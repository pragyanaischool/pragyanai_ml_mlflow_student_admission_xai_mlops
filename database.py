
import os
import json
import pandas as pd
import streamlit as st

from sqlalchemy import (
    create_engine,
    text,
    exc
)

from sqlalchemy.engine import URL


# =====================================================
# 1. DATABASE CONFIGURATION
# =====================================================

def get_database_url():
    """
    Get PostgreSQL URL from:
    1. Streamlit Secrets
    2. Environment variables

    Supports Supabase and Neon PostgreSQL.
    """

    try:

        database_url = st.secrets["database"]["url"]

        if database_url:

            return database_url

    except Exception:
        pass

    database_url = os.getenv(
        "DATABASE_URL"
    )

    if not database_url:

        raise RuntimeError(
            "PostgreSQL connection URL is missing. "
            "Configure database.url in Streamlit Secrets "
            "or DATABASE_URL in environment variables."
        )

    return database_url


# =====================================================
# 2. CREATE DATABASE ENGINE
# =====================================================

_ENGINE = None


def get_engine():
    """
    Create and reuse SQLAlchemy engine.
    """

    global _ENGINE

    if _ENGINE is None:

        db_url = get_database_url()

        _ENGINE = create_engine(

            db_url,

            pool_pre_ping=True,

            pool_recycle=1800,

            pool_size=5,

            max_overflow=5,

            connect_args={
                "connect_timeout": 10
            }

        )

    return _ENGINE


# =====================================================
# 3. TEST DATABASE CONNECTION
# =====================================================

def test_connection():
    """
    Test PostgreSQL connectivity.
    """

    try:

        engine = get_engine()

        with engine.connect() as connection:

            result = connection.execute(
                text("SELECT version();")
            )

            version = result.scalar()

        return {
            "status": "success",
            "message": "PostgreSQL connection successful",
            "version": version
        }

    except Exception as error:

        return {
            "status": "error",
            "message": str(error)
        }


# =====================================================
# 4. INITIALIZE DATABASE TABLE
# =====================================================

def init_db():
    """
    Create prediction_logs table and indexes
    if they do not already exist.
    """

    query = """

    CREATE TABLE IF NOT EXISTS prediction_logs (

        id BIGSERIAL PRIMARY KEY,

        created_at TIMESTAMPTZ
            NOT NULL DEFAULT NOW(),

        username TEXT NOT NULL,

        user_role TEXT NOT NULL,

        features JSONB NOT NULL,

        prediction INTEGER NOT NULL
            CHECK (prediction IN (0, 1)),

        probability DOUBLE PRECISION,

        model_version TEXT NOT NULL,

        CHECK (
            probability IS NULL
            OR (
                probability >= 0
                AND probability <= 1
            )
        )

    );

    CREATE INDEX IF NOT EXISTS
        idx_prediction_logs_created_at

    ON prediction_logs(created_at DESC);


    CREATE INDEX IF NOT EXISTS
        idx_prediction_logs_username

    ON prediction_logs(username);


    CREATE INDEX IF NOT EXISTS
        idx_prediction_logs_prediction

    ON prediction_logs(prediction);

    """

    engine = get_engine()

    with engine.begin() as connection:

        connection.execute(
            text(query)
        )

    print(
        "PostgreSQL database initialized successfully."
    )


# =====================================================
# 5. VALIDATE PREDICTION INPUT
# =====================================================

def validate_prediction(
    username,
    role,
    features,
    prediction,
    probability,
    model_version
):
    """
    Validate values before inserting prediction logs.
    """

    if not username:

        raise ValueError(
            "Username cannot be empty."
        )

    if role not in ["admin", "user"]:

        raise ValueError(
            "Invalid user role."
        )

    if not isinstance(features, dict):

        raise ValueError(
            "Features must be a dictionary."
        )

    if prediction not in [0, 1]:

        raise ValueError(
            "Prediction must be 0 or 1."
        )

    if probability is not None:

        if not 0 <= probability <= 1:

            raise ValueError(
                "Probability must be between 0 and 1."
            )

    if not model_version:

        raise ValueError(
            "Model version is required."
        )


# =====================================================
# 6. INSERT PREDICTION LOG
# =====================================================

def log_prediction(
    username,
    role,
    features,
    prediction,
    probability,
    model_version
):
    """
    Save model prediction and student features
    into PostgreSQL JSONB column.
    """

    validate_prediction(

        username=username,

        role=role,

        features=features,

        prediction=prediction,

        probability=probability,

        model_version=model_version

    )

    query = text("""

        INSERT INTO prediction_logs (

            username,

            user_role,

            features,

            prediction,

            probability,

            model_version

        )

        VALUES (

            :username,

            :role,

            CAST(:features AS JSONB),

            :prediction,

            :probability,

            :model_version

        )

        RETURNING id;

    """)

    engine = get_engine()

    with engine.begin() as connection:

        result = connection.execute(

            query,

            {

                "username": username,

                "role": role,

                "features": json.dumps(
                    features,
                    allow_nan=False
                ),

                "prediction": int(prediction),

                "probability": probability,

                "model_version": str(model_version)

            }

        )

        record_id = result.scalar_one()

    print(
        f"Prediction logged successfully. ID: {record_id}"
    )

    return record_id


# =====================================================
# 7. FETCH RECENT PREDICTIONS
# =====================================================

def fetch_recent_predictions(
    limit=200,
    username=None
):
    """
    Fetch prediction logs.

    Admin:
        username=None retrieves all logs.

    User:
        Pass username to retrieve own logs.
    """

    limit = max(
        1,
        min(int(limit), 10000)
    )

    if username:

        query = text("""

            SELECT

                id,

                created_at,

                username,

                user_role,

                features,

                prediction,

                probability,

                model_version

            FROM prediction_logs

            WHERE username = :username

            ORDER BY created_at DESC

            LIMIT :limit

        """)

        params = {

            "username": username,

            "limit": limit

        }

    else:

        query = text("""

            SELECT

                id,

                created_at,

                username,

                user_role,

                features,

                prediction,

                probability,

                model_version

            FROM prediction_logs

            ORDER BY created_at DESC

            LIMIT :limit

        """)

        params = {

            "limit": limit

        }

    engine = get_engine()

    with engine.connect() as connection:

        result = connection.execute(

            query,

            params

        )

        records = result.mappings().all()

    return pd.DataFrame(
        [dict(record) for record in records]
    )


# =====================================================
# 8. FETCH SINGLE PREDICTION
# =====================================================

def fetch_prediction_by_id(record_id):

    query = text("""

        SELECT *

        FROM prediction_logs

        WHERE id = :record_id

    """)

    engine = get_engine()

    with engine.connect() as connection:

        result = connection.execute(

            query,

            {
                "record_id": int(record_id)
            }

        )

        record = result.mappings().first()

    if record is None:

        return None

    return dict(record)


# =====================================================
# 9. PREDICTION SUMMARY
# =====================================================

def get_prediction_summary(username=None):
    """
    Calculate prediction summary statistics.
    """

    if username:

        query = text("""

            SELECT

                COUNT(*) AS total_predictions,

                COUNT(*) FILTER (
                    WHERE prediction = 1
                ) AS predicted_admitted,

                COUNT(*) FILTER (
                    WHERE prediction = 0
                ) AS predicted_not_admitted,

                AVG(probability) AS average_probability,

                COUNT(DISTINCT model_version) AS model_versions

            FROM prediction_logs

            WHERE username = :username

        """)

        params = {
            "username": username
        }

    else:

        query = text("""

            SELECT

                COUNT(*) AS total_predictions,

                COUNT(*) FILTER (
                    WHERE prediction = 1
                ) AS predicted_admitted,

                COUNT(*) FILTER (
                    WHERE prediction = 0
                ) AS predicted_not_admitted,

                AVG(probability) AS average_probability,

                COUNT(DISTINCT model_version) AS model_versions

            FROM prediction_logs

        """)

        params = {}

    engine = get_engine()

    with engine.connect() as connection:

        result = connection.execute(
            query,
            params
        )

        record = result.mappings().first()

    return dict(record) if record else {}


# =====================================================
# 10. DAILY PREDICTION REPORT
# =====================================================

def get_daily_prediction_report(
    days=30,
    username=None
):
    """
    Retrieve daily prediction statistics.
    """

    days = max(
        1,
        min(int(days), 3650)
    )

    if username:

        query = text("""

            SELECT

                DATE(created_at) AS prediction_date,

                COUNT(*) AS total_predictions,

                COUNT(*) FILTER (
                    WHERE prediction = 1
                ) AS predicted_admitted,

                COUNT(*) FILTER (
                    WHERE prediction = 0
                ) AS predicted_not_admitted

            FROM prediction_logs

            WHERE
                created_at >= NOW() - make_interval(days => :days)
                AND username = :username

            GROUP BY DATE(created_at)

            ORDER BY prediction_date DESC

        """)

        params = {
            "days": days,
            "username": username
        }

    else:

        query = text("""

            SELECT

                DATE(created_at) AS prediction_date,

                COUNT(*) AS total_predictions,

                COUNT(*) FILTER (
                    WHERE prediction = 1
                ) AS predicted_admitted,

                COUNT(*) FILTER (
                    WHERE prediction = 0
                ) AS predicted_not_admitted

            FROM prediction_logs

            WHERE created_at >= NOW() - make_interval(days => :days)

            GROUP BY DATE(created_at)

            ORDER BY prediction_date DESC

        """)

        params = {
            "days": days
        }

    engine = get_engine()

    with engine.connect() as connection:

        result = connection.execute(
            query,
            params
        )

        records = result.mappings().all()

    return pd.DataFrame(
        [dict(record) for record in records]
    )


# =====================================================
# 11. USER ACTIVITY REPORT
# =====================================================

def get_user_activity():

    query = text("""

        SELECT

            username,

            user_role,

            COUNT(*) AS total_predictions,

            MAX(created_at) AS last_prediction_time

        FROM prediction_logs

        GROUP BY

            username,

            user_role

        ORDER BY total_predictions DESC

    """)

    engine = get_engine()

    with engine.connect() as connection:

        result = connection.execute(
            query
        )

        records = result.mappings().all()

    return pd.DataFrame(
        [dict(record) for record in records]
    )


# =====================================================
# 12. DELETE OLD PREDICTION LOGS
# =====================================================

def delete_old_predictions(days=365):
    """
    Optional retention operation.

    Restrict execution to trusted administrators.
    """

    days = max(
        1,
        int(days)
    )

    query = text("""

        DELETE FROM prediction_logs

        WHERE created_at <
            NOW() - make_interval(days => :days)

    """)

    engine = get_engine()

    with engine.begin() as connection:

        result = connection.execute(

            query,

            {
                "days": days
            }

        )

    return result.rowcount


# =====================================================
# 13. CLOSE DATABASE CONNECTION
# =====================================================

def close_database():

    global _ENGINE

    if _ENGINE is not None:

        _ENGINE.dispose()

        _ENGINE = None

        print(
            "PostgreSQL connection pool disposed."
        )


# =====================================================
# 14. RUN DATABASE TEST
# =====================================================

if __name__ == "__main__":

    print(
        "Testing PostgreSQL connection..."
    )

    status = test_connection()

    print(status)

    if status["status"] == "success":

        init_db()

        print(
            "Database is ready."
        )

    close_database()
