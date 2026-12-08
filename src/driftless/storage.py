"""Local artifacts, with optional S3 publication for URL-only consumers."""

from pathlib import Path
from uuid import uuid4

import boto3

from driftless.config import get_settings


def data_path(name: str) -> Path:
    root = get_settings().data_dir.resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError("Artifact path must be inside DATA_DIR")
    return path


def save_bytes(content: bytes, name: str | None = None) -> Path:
    path = data_path(name or f"images/{uuid4().hex}.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def get_public_url(path: str | Path) -> str:
    settings = get_settings()
    local = Path(path).resolve()
    root = settings.data_dir.resolve()
    if not local.is_relative_to(root):
        raise ValueError("Only artifacts inside DATA_DIR can be uploaded")
    if not settings.s3_bucket:
        raise ValueError("S3_BUCKET is required for public URLs")
    key = local.relative_to(root).as_posix()
    client = boto3.client("s3", region_name=settings.aws_region)
    client.upload_file(str(local), settings.s3_bucket, key)
    return str(
        client.generate_presigned_url(
            "get_object", Params={"Bucket": settings.s3_bucket, "Key": key}, ExpiresIn=3600
        )
    )
