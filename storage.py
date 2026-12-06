
"""
PragyanAI - MinIO Object Storage
================================

Purpose:
    Store and retrieve Student Admission ML artifacts.

Storage structure:

    student-admission/
        models/
            model.joblib
            background.csv
            metadata.json

Features:
    1. MinIO client initialization
    2. Bucket validation and creation
    3. Upload model artifacts
    4. Download model artifacts
    5. Download object as bytes
    6. Check object existence
    7. List stored objects
    8. Delete objects
    9. Test MinIO connection

Environment variables:

    MINIO_ENDPOINT_URL
    MINIO_ACCESS_KEY
    MINIO_SECRET_KEY
    MINIO_BUCKET
    MINIO_REGION
    MINIO_SECURE

Expected function signatures:

    upload_file(local_path, object_key)
    download_file(object_key, local_file_path)
    object_exists(object_key)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import boto3
from botocore.client import Config
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    EndpointConnectionError,
    NoCredentialsError,
)

try:
    from config import (
        MINIO_ENDPOINT_URL,
        MINIO_ACCESS_KEY,
        MINIO_SECRET_KEY,
        MINIO_BUCKET,
        MINIO_REGION,
    )
except ImportError:
    # Environment-variable fallback
    MINIO_ENDPOINT_URL = os.getenv("MINIO_ENDPOINT_URL")
    MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
    MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")
    MINIO_BUCKET = os.getenv(
        "MINIO_BUCKET",
        "student-admission",
    )
    MINIO_REGION = os.getenv(
        "MINIO_REGION",
        "us-east-1",
    )


# =========================================================
# 1. CONFIGURATION
# =========================================================

logger = logging.getLogger(__name__)

BUCKET_NAME = MINIO_BUCKET or "student-admission"

ENDPOINT_URL = MINIO_ENDPOINT_URL

ACCESS_KEY = MINIO_ACCESS_KEY

SECRET_KEY = MINIO_SECRET_KEY

REGION = MINIO_REGION or "us-east-1"

# HTTPS is recommended for hosted MinIO.
# Set MINIO_SECURE=false only for local development.
MINIO_SECURE = (
    os.getenv("MINIO_SECURE", "true").lower()
    in ("true", "1", "yes")
)

CONNECTION_TIMEOUT = 10

READ_TIMEOUT = 60


# =========================================================
# 2. VALIDATE CONFIGURATION
# =========================================================

def validate_configuration() -> None:
    """
    Validate MinIO configuration before connecting.
    """

    missing = []

    if not ENDPOINT_URL:
        missing.append("MINIO_ENDPOINT_URL")

    if not ACCESS_KEY:
        missing.append("MINIO_ACCESS_KEY")

    if not SECRET_KEY:
        missing.append("MINIO_SECRET_KEY")

    if missing:

        raise EnvironmentError(
            "Missing MinIO configuration: "
            + ", ".join(missing)
        )


# =========================================================
# 3. MINIO / S3 CLIENT
# =========================================================

def get_minio_client():
    """
    Create an S3-compatible MinIO client.

    Returns:
        boto3 S3 client
    """

    validate_configuration()

    endpoint = ENDPOINT_URL.rstrip("/")

    client = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=ACCESS_KEY,
        aws_secret_access_key=SECRET_KEY,
        region_name=REGION,
        config=Config(
            signature_version="s3v4",
            connect_timeout=CONNECTION_TIMEOUT,
            read_timeout=READ_TIMEOUT,
            retries={
                "max_attempts": 3,
                "mode": "standard",
            },
        ),
        use_ssl=MINIO_SECURE,
    )

    return client


# =========================================================
# 4. BUCKET OPERATIONS
# =========================================================

def bucket_exists() -> bool:
    """
    Check whether the configured bucket exists.
    """

    client = get_minio_client()

    try:

        client.head_bucket(
            Bucket=BUCKET_NAME
        )

        return True

    except ClientError as exc:

        error_code = str(
            exc.response.get(
                "Error", {}
            ).get("Code", "")
        )

        if error_code in ("404", "NoSuchBucket", "NotFound"):
            return False

        raise


def ensure_bucket(
    create_if_missing: bool = False,
) -> bool:
    """
    Verify the configured bucket.

    By default, this function does not create buckets.
    Enable creation explicitly when the credentials
    are authorized to perform this operation.
    """

    client = get_minio_client()

    try:

        client.head_bucket(
            Bucket=BUCKET_NAME
        )

        logger.info(
            "MinIO bucket available: %s",
            BUCKET_NAME,
        )

        return True

    except ClientError as exc:

        error_code = str(
            exc.response.get(
                "Error", {}
            ).get("Code", "")
        )

        if error_code in ("404", "NoSuchBucket", "NotFound"):

            if not create_if_missing:

                raise RuntimeError(
                    f"MinIO bucket '{BUCKET_NAME}' does not exist. "
                    "Create it in MinIO or call "
                    "ensure_bucket(create_if_missing=True)."
                ) from exc

            client.create_bucket(
                Bucket=BUCKET_NAME
            )

            logger.info(
                "Created MinIO bucket: %s",
                BUCKET_NAME,
            )

            return True

        raise


def create_bucket() -> bool:
    """
    Explicitly create the configured bucket if missing.
    """

    return ensure_bucket(
        create_if_missing=True
    )


# =========================================================
# 5. UPLOAD FILE
# =========================================================

def upload_file(
    local_path: str,
    object_key: str,
    content_type: Optional[str] = None,
) -> bool:
    """
    Upload a local file to MinIO.

    Args:
        local_path:
            Local file path.

        object_key:
            Destination object key in MinIO.

        content_type:
            Optional MIME type.

    Returns:
        True when upload succeeds.

    Example:
        upload_file(
            "artifacts/model.joblib",
            "models/model.joblib"
        )
    """

    path = Path(local_path)

    if not path.exists():
        raise FileNotFoundError(
            f"File not found: {local_path}"
        )

    if not path.is_file():
        raise ValueError(
            f"Expected a file, received: {local_path}"
        )

    client = get_minio_client()

    ensure_bucket()

    extra_args = {}

    if content_type:
        extra_args["ContentType"] = content_type

    try:

        client.upload_file(
            str(path),
            BUCKET_NAME,
            object_key,
            ExtraArgs=extra_args or None,
        )

        logger.info(
            "Uploaded %s to MinIO: %s",
            local_path,
            object_key,
        )

        return True

    except (
        BotoCoreError,
        ClientError,
    ):

        logger.exception(
            "MinIO upload failed: %s",
            object_key,
        )

        raise


# =========================================================
# 6. UPLOAD BYTES
# =========================================================

def upload_bytes(
    data: bytes,
    object_key: str,
    content_type: str = "application/octet-stream",
) -> bool:
    """
    Upload bytes directly to MinIO.

    Useful for generated files or in-memory artifacts.
    """

    if not isinstance(data, bytes):
        raise TypeError(
            "data must be bytes."
        )

    client = get_minio_client()

    ensure_bucket()

    try:

        client.put_object(
            Bucket=BUCKET_NAME,
            Key=object_key,
            Body=data,
            ContentType=content_type,
        )

        logger.info(
            "Uploaded bytes to MinIO: %s",
            object_key,
        )

        return True

    except (
        BotoCoreError,
        ClientError,
    ):

        logger.exception(
            "MinIO byte upload failed: %s",
            object_key,
        )

        raise


# =========================================================
# 7. DOWNLOAD FILE
# =========================================================

def download_file(
    object_key: str,
    local_path: str,
) -> str:
    """
    Download a MinIO object to a local file.

    Args:
        object_key:
            MinIO object key.

        local_path:
            Destination local file path.

    Returns:
        Destination path.

    Example:
        download_file(
            "models/model.joblib",
            "artifacts/model.joblib"
        )
    """

    client = get_minio_client()

    destination = Path(local_path)

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:

        client.download_file(
            BUCKET_NAME,
            object_key,
            str(destination),
        )

        logger.info(
            "Downloaded %s to %s",
            object_key,
            destination,
        )

        return str(destination)

    except (
        BotoCoreError,
        ClientError,
    ):

        logger.exception(
            "MinIO download failed: %s",
            object_key,
        )

        destination.unlink(missing_ok=True)

        raise


# =========================================================
# 8. DOWNLOAD OBJECT AS BYTES
# =========================================================

def download_bytes(
    object_key: str,
) -> bytes:
    """
    Download an object directly into memory.
    """

    client = get_minio_client()

    try:

        response = client.get_object(
            Bucket=BUCKET_NAME,
            Key=object_key,
        )

        try:
            return response["Body"].read()

        finally:
            response["Body"].close()

    except (
        BotoCoreError,
        ClientError,
    ):

        logger.exception(
            "MinIO byte download failed: %s",
            object_key,
        )

        raise


# =========================================================
# 9. OBJECT EXISTENCE CHECK
# =========================================================

def object_exists(
    object_key: str,
) -> bool:
    """
    Check whether an object exists in MinIO.

    Example:
        object_exists("models/model.joblib")
    """

    client = get_minio_client()

    try:

        client.head_object(
            Bucket=BUCKET_NAME,
            Key=object_key,
        )

        return True

    except ClientError as exc:

        error_code = str(
            exc.response.get(
                "Error", {}
            ).get("Code", "")
        )

        if error_code in (
            "404",
            "NoSuchKey",
            "NotFound",
        ):
            return False

        raise


# =========================================================
# 10. LIST OBJECTS
# =========================================================

def list_objects(
    prefix: str = "",
) -> list:
    """
    List objects stored in MinIO.

    Example:
        list_objects("models/")
    """

    client = get_minio_client()

    try:

        paginator = client.get_paginator(
            "list_objects_v2"
        )

        objects = []

        for page in paginator.paginate(
            Bucket=BUCKET_NAME,
            Prefix=prefix,
        ):

            for item in page.get(
                "Contents",
                [],
            ):

                objects.append({
                    "key": item["Key"],
                    "size": item["Size"],
                    "last_modified": item["LastModified"],
                    "etag": item.get("ETag"),
                })

        return objects

    except (
        BotoCoreError,
        ClientError,
    ):

        logger.exception(
            "Unable to list MinIO objects."
        )

        raise


# =========================================================
# 11. DELETE OBJECT
# =========================================================

def delete_object(
    object_key: str,
) -> bool:
    """
    Delete a MinIO object.

    Requires delete permission for the service account.
    """

    client = get_minio_client()

    try:

        client.delete_object(
            Bucket=BUCKET_NAME,
            Key=object_key,
        )

        logger.info(
            "Deleted MinIO object: %s",
            object_key,
        )

        return True

    except (
        BotoCoreError,
        ClientError,
    ):

        logger.exception(
            "MinIO delete failed: %s",
            object_key,
        )

        raise


# =========================================================
# 12. CONNECTION TEST
# =========================================================

def test_connection() -> dict:
    """
    Test MinIO configuration and bucket access.
    """

    try:

        client = get_minio_client()

        client.head_bucket(
            Bucket=BUCKET_NAME
        )

        return {
            "status": "success",
            "message": "MinIO connection successful.",
            "endpoint": ENDPOINT_URL,
            "bucket": BUCKET_NAME,
            "region": REGION,
        }

    except Exception as exc:

        logger.exception(
            "MinIO connection test failed."
        )

        return {
            "status": "failed",
            "message": str(exc),
            "endpoint": ENDPOINT_URL,
            "bucket": BUCKET_NAME,
        }


# =========================================================
# 13. MODEL ARTIFACT HELPERS
# =========================================================

def upload_model(
    local_path: str,
    version: str = "1",
) -> bool:
    """
    Upload a versioned model artifact.

    Example:
        models/versions/v1/model.joblib
    """

    object_key = (
        f"models/versions/v{version}/model.joblib"
    )

    return upload_file(
        local_path,
        object_key,
        content_type="application/octet-stream",
    )


def download_model(
    local_path: str,
    version: str = "1",
) -> str:
    """
    Download a versioned model artifact.
    """

    object_key = (
        f"models/versions/v{version}/model.joblib"
    )

    return download_file(
        object_key,
        local_path,
    )


def upload_model_metadata(
    local_path: str,
    version: str = "1",
) -> bool:
    """
    Upload versioned model metadata.
    """

    object_key = (
        f"models/versions/v{version}/metadata.json"
    )

    return upload_file(
        local_path,
        object_key,
        content_type="application/json",
    )


# =========================================================
# 14. STORAGE SUMMARY
# =========================================================

def storage_summary() -> dict:
    """
    Return a summary of stored model artifacts.
    """

    objects = list_objects()

    total_size = sum(
        item["size"]
        for item in objects
    )

    return {
        "bucket": BUCKET_NAME,
        "total_objects": len(objects),
        "total_size_bytes": total_size,
        "objects": objects,
    }


# =========================================================
# 15. LOCAL TEST
# =========================================================

if __name__ == "__main__":

    print("\nMINIO CONNECTION TEST")
    print("=" * 50)

    result = test_connection()

    print(result)

    if result["status"] == "success":

        print("\nSTORAGE SUMMARY")
        print("=" * 50)

        summary = storage_summary()

        print(
            f"Bucket: {summary['bucket']}"
        )

        print(
            f"Total objects: {summary['total_objects']}"
        )

        print(
            f"Total size: {summary['total_size_bytes']} bytes"
        )

        print("\nSTORED OBJECTS")

        for item in summary["objects"]:
            print(
                item["key"],
                item["size"],
                "bytes",
            )

