import os
from functools import lru_cache
import boto3
from botocore.exceptions import ClientError
from config import get_storage_config

@lru_cache(maxsize=1)
def get_s3_client():
    c = get_storage_config()
    return boto3.client("s3", endpoint_url=c["endpoint_url"],
        aws_access_key_id=c["access_key"], aws_secret_access_key=c["secret_key"],
        region_name=c["region"])

def bucket_name():
    return get_storage_config()["bucket"]

def ensure_bucket(create_if_missing=False):
    client, bucket = get_s3_client(), bucket_name()
    try:
        client.head_bucket(Bucket=bucket)
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if create_if_missing and code in {"404", "NoSuchBucket", "NotFound"}:
            client.create_bucket(Bucket=bucket)
        else:
            raise RuntimeError(f"Cannot access bucket {bucket}: {exc}") from exc
    return True

def upload_file(local_file_path, object_key):
    if not os.path.isfile(local_file_path):
        raise FileNotFoundError(local_file_path)
    ensure_bucket()
    get_s3_client().upload_file(local_file_path, bucket_name(), object_key)
    return object_key

def upload_file_object(file_object, object_key):
    ensure_bucket()
    if hasattr(file_object, "seek"): file_object.seek(0)
    get_s3_client().upload_fileobj(file_object, bucket_name(), object_key)
    return object_key

def download_file(object_key, local_file_path):
    os.makedirs(os.path.dirname(local_file_path) or ".", exist_ok=True)
    try:
        get_s3_client().download_file(bucket_name(), object_key, local_file_path)
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if code in {"404", "NoSuchKey", "NotFound"}:
            raise FileNotFoundError(object_key) from exc
        raise
    return local_file_path

def download_bytes(object_key):
    try:
        return get_s3_client().get_object(Bucket=bucket_name(), Key=object_key)["Body"].read()
    except ClientError as exc:
        if str(exc.response.get("Error", {}).get("Code", "")) in {"404", "NoSuchKey", "NotFound"}:
            raise FileNotFoundError(object_key) from exc
        raise

def object_exists(object_key):
    try:
        get_s3_client().head_object(Bucket=bucket_name(), Key=object_key)
        return True
    except ClientError as exc:
        if str(exc.response.get("Error", {}).get("Code", "")) in {"404", "NoSuchKey", "NotFound"}:
            return False
        raise

def list_objects(prefix=""):
    pager = get_s3_client().get_paginator("list_objects_v2")
    return [{"key": o["Key"], "size": o["Size"], "last_modified": o["LastModified"]}
            for page in pager.paginate(Bucket=bucket_name(), Prefix=prefix)
            for o in page.get("Contents", [])]

def delete_object(object_key):
    get_s3_client().delete_object(Bucket=bucket_name(), Key=object_key)

def test_storage_connection():
    try:
        ensure_bucket()
        return {"status": "success", "bucket": bucket_name()}
    except Exception as exc:
        return {"status": "error", "message": str(exc)}
