
import os
import streamlit as st
import boto3

from botocore.exceptions import (
    ClientError,
    BotoCoreError,
    EndpointConnectionError
)


# ============================================================
# CONFIGURATION
# ============================================================

def get_storage_config():

    """
    Read MinIO/S3 configuration from Streamlit secrets
    or environment variables.
    """

    try:
        storage_secrets = st.secrets.get("storage", {})
    except Exception:
        storage_secrets = {}

    config = {
        "endpoint_url": storage_secrets.get(
            "endpoint_url",
            os.getenv("MINIO_ENDPOINT_URL")
        ),

        "access_key": storage_secrets.get(
            "access_key",
            os.getenv("MINIO_ACCESS_KEY")
        ),

        "secret_key": storage_secrets.get(
            "secret_key",
            os.getenv("MINIO_SECRET_KEY")
        ),

        "bucket": storage_secrets.get(
            "bucket",
            os.getenv("MINIO_BUCKET", "mlflow-artifacts")
        ),

        "region": storage_secrets.get(
            "region",
            os.getenv("MINIO_REGION", "us-east-1")
        )
    }

    required = [
        "endpoint_url",
        "access_key",
        "secret_key",
        "bucket"
    ]

    missing = [
        key for key in required
        if not config.get(key)
    ]

    if missing:
        raise ValueError(
            f"Missing storage configuration: {missing}"
        )

    return config


# ============================================================
# S3 CLIENT
# ============================================================

def get_s3_client():

    """
    Create an S3-compatible client.

    Compatible with:
    - MinIO
    - AWS S3
    - Other S3-compatible object storage
    """

    config = get_storage_config()

    client = boto3.client(
        "s3",
        endpoint_url=config["endpoint_url"],
        aws_access_key_id=config["access_key"],
        aws_secret_access_key=config["secret_key"],
        region_name=config["region"]
    )

    return client


# ============================================================
# BUCKET MANAGEMENT
# ============================================================

def ensure_bucket():

    """
    Ensure that the configured bucket exists.

    The credentials must have permission to list buckets
    and create a bucket if it does not exist.
    """

    config = get_storage_config()
    client = get_s3_client()

    bucket_name = config["bucket"]

    try:

        client.head_bucket(
            Bucket=bucket_name
        )

        return True

    except ClientError as error:

        error_code = str(
            error.response.get(
                "Error", {}
            ).get("Code", "")
        )

        if error_code in ["404", "NoSuchBucket"]:

            client.create_bucket(
                Bucket=bucket_name
            )

            return True

        raise RuntimeError(
            f"Unable to access bucket: {error}"
        )


# ============================================================
# UPLOAD FILE
# ============================================================

def upload_file(
    local_file_path,
    object_key
):

    """
    Upload a local file to MinIO/S3.

    Example:
        upload_file(
            "artifacts/model.joblib",
            "models/model.joblib"
        )
    """

    if not os.path.exists(local_file_path):

        raise FileNotFoundError(
            f"File not found: {local_file_path}"
        )

    config = get_storage_config()
    client = get_s3_client()

    client.upload_file(
        local_file_path,
        config["bucket"],
        object_key
    )

    return True


# ============================================================
# UPLOAD FILE OBJECT
# ============================================================

def upload_file_object(
    file_object,
    object_key
):

    """
    Upload an in-memory file object.

    Useful for Streamlit file uploads.
    """

    config = get_storage_config()
    client = get_s3_client()

    file_object.seek(0)

    client.upload_fileobj(
        file_object,
        config["bucket"],
        object_key
    )

    return True


# ============================================================
# DOWNLOAD FILE
# ============================================================

def download_file(
    object_key,
    local_file_path
):

    """
    Download an object from MinIO/S3.

    Example:
        download_file(
            "models/model.joblib",
            "artifacts/model.joblib"
        )
    """

    config = get_storage_config()
    client = get_s3_client()

    os.makedirs(
        os.path.dirname(local_file_path) or ".",
        exist_ok=True
    )

    try:

        client.download_file(
            config["bucket"],
            object_key,
            local_file_path
        )

        return local_file_path

    except ClientError as error:

        error_code = str(
            error.response.get(
                "Error", {}
            ).get("Code", "")
        )

        if error_code in [
            "404",
            "NoSuchKey",
            "NotFound"
        ]:

            raise FileNotFoundError(
                f"Object not found: {object_key}"
            )

        raise


# ============================================================
# DOWNLOAD OBJECT INTO MEMORY
# ============================================================

def download_file_object(object_key):

    """
    Download an object into memory.

    Returns bytes.
    """

    config = get_storage_config()
    client = get_s3_client()

    response = client.get_object(
        Bucket=config["bucket"],
        Key=object_key
    )

    return response["Body"].read()


# ============================================================
# OBJECT EXISTENCE
# ============================================================

def object_exists(object_key):

    """
    Check whether an object exists in the bucket.
    """

    config = get_storage_config()
    client = get_s3_client()

    try:

        client.head_object(
            Bucket=config["bucket"],
            Key=object_key
        )

        return True

    except ClientError as error:

        error_code = str(
            error.response.get(
                "Error", {}
            ).get("Code", "")
        )

        if error_code in [
            "404",
            "NoSuchKey",
            "NotFound"
        ]:

            return False

        raise


# ============================================================
# DELETE OBJECT
# ============================================================

def delete_object(object_key):

    """
    Delete an object from MinIO/S3.
    """

    config = get_storage_config()
    client = get_s3_client()

    client.delete_object(
        Bucket=config["bucket"],
        Key=object_key
    )

    return True


# ============================================================
# LIST OBJECTS
# ============================================================

def list_objects(prefix=""):

    """
    List objects in the configured bucket.

    Example:
        list_objects("models/")
    """

    config = get_storage_config()
    client = get_s3_client()

    response = client.list_objects_v2(
        Bucket=config["bucket"],
        Prefix=prefix
    )

    objects = response.get(
        "Contents", []
    )

    return [
        {
            "key": obj["Key"],
            "size": obj["Size"],
            "last_modified": obj["LastModified"]
        }
        for obj in objects
    ]


# ============================================================
# CONNECTION TEST
# ============================================================

def test_storage_connection():

    """
    Test the connection to MinIO/S3.
    """

    try:

        config = get_storage_config()
        client = get_s3_client()

        client.head_bucket(
            Bucket=config["bucket"]
        )

        return {
            "status": "success",
            "message": "Storage connection successful",
            "bucket": config["bucket"]
        }

    except Exception as error:

        return {
            "status": "error",
            "message": str(error)
        }
