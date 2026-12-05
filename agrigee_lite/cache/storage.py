"""File-based cache storage backend.

The image/SITS ZIP cache lives on the local filesystem by default
(``~/.cache/agrigee_lite/...``), matching the DuckDB default for the SQL
cache. Setting ``AGRIGEE_S3_BUCKET`` switches it to an S3 bucket instead —
the same opt-in pattern already used for the PostGIS SQL backend
(``AGRIGEE_PG_*`` in :mod:`agrigee_lite.cache.backend`).

Byte reads/writes go through ``smart_open`` (streams to/from either backend
with the same API); listing, existence checks and deletion use ``boto3``
directly since ``smart_open`` does not cover those operations. Both are
imported lazily so the base install never requires them.
"""

from __future__ import annotations

import contextlib
import os
import pathlib
from typing import Any

LOCAL_CACHE_ROOT = pathlib.Path.home() / ".cache" / "agrigee_lite"

_S3_EXTRA_HINT = 'S3 cache backend requires the "s3" extra: pip install "agrigee_lite[s3]"'


def using_s3() -> bool:
    return bool(os.environ.get("AGRIGEE_S3_BUCKET"))


def _s3_bucket_and_prefix() -> tuple[str, str]:
    bucket = os.environ["AGRIGEE_S3_BUCKET"]
    prefix = os.environ.get("AGRIGEE_S3_PREFIX", "agrigee_lite").strip("/")
    return bucket, prefix


def cache_root() -> str:
    """Root of the file cache: an ``s3://bucket/prefix`` URI, or a local path."""
    if using_s3():
        bucket, prefix = _s3_bucket_and_prefix()
        return f"s3://{bucket}/{prefix}" if prefix else f"s3://{bucket}"
    return str(LOCAL_CACHE_ROOT)


def path(*parts: str) -> str:
    """Join path segments onto the cache root."""
    return child(cache_root(), *parts)


def child(base: str, *parts: str) -> str:
    """Join path segments onto an already-computed cache path."""
    segments = [base.rstrip("/"), *[p.strip("/") for p in parts if p]]
    return "/".join(segments)


def _s3_client() -> Any:
    try:
        import boto3  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(_S3_EXTRA_HINT) from exc
    return boto3.client("s3")


def _split_s3(uri: str) -> tuple[str, str]:
    without_scheme = uri.removeprefix("s3://")
    bucket, _, key = without_scheme.partition("/")
    return bucket, key


def ensure_dir(dir_path: str) -> None:
    """No-op on S3 (keys have no real directories); creates the dir locally."""
    if using_s3():
        return
    pathlib.Path(dir_path).mkdir(parents=True, exist_ok=True)


def exists(file_path: str) -> bool:
    if using_s3():
        from botocore.exceptions import ClientError  # pyright: ignore[reportMissingImports]

        bucket, key = _split_s3(file_path)
        try:
            _s3_client().head_object(Bucket=bucket, Key=key)
        except ClientError:
            return False
        return True
    return pathlib.Path(file_path).exists()


def write_bytes(file_path: str, data: bytes) -> None:
    try:
        from smart_open import open as smart_open_fn  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        if using_s3():
            raise ImportError(_S3_EXTRA_HINT) from exc
        raise
    if not using_s3():
        pathlib.Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    with smart_open_fn(file_path, "wb") as f:
        f.write(data)


def read_bytes(file_path: str) -> bytes:
    try:
        from smart_open import open as smart_open_fn  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        if using_s3():
            raise ImportError(_S3_EXTRA_HINT) from exc
        raise
    with smart_open_fn(file_path, "rb") as f:
        return f.read()


def list_files(dir_path: str, suffix: str = "") -> list[str]:
    """Full paths/URIs of files directly under ``dir_path`` (non-recursive)."""
    if using_s3():
        bucket, prefix = _split_s3(dir_path)
        prefix = prefix.rstrip("/") + "/"
        client = _s3_client()
        paginator = client.get_paginator("list_objects_v2")
        results: list[str] = []
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix, Delimiter="/"):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if key.endswith(suffix):
                    results.append(f"s3://{bucket}/{key}")
        return results

    dir_pathlib = pathlib.Path(dir_path)
    if not dir_pathlib.exists():
        return []
    return [str(f) for f in dir_pathlib.glob(f"*{suffix}")]


def stem(file_path: str) -> str:
    return pathlib.PurePosixPath(file_path).stem if using_s3() else pathlib.Path(file_path).stem


def name(file_path: str) -> str:
    return pathlib.PurePosixPath(file_path.rstrip("/")).name if using_s3() else pathlib.Path(file_path).name


def unlink(file_path: str) -> None:
    if using_s3():
        bucket, key = _split_s3(file_path)
        _s3_client().delete_object(Bucket=bucket, Key=key)
    else:
        pathlib.Path(file_path).unlink(missing_ok=True)


def delete_dir_contents(dir_path: str) -> int:
    """Delete everything under ``dir_path`` (recursively). Returns files removed."""
    if using_s3():
        bucket, prefix = _split_s3(dir_path)
        prefix = prefix.rstrip("/") + "/"
        client = _s3_client()
        paginator = client.get_paginator("list_objects_v2")
        count = 0
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            objects = [{"Key": obj["Key"]} for obj in page.get("Contents", [])]
            if objects:
                client.delete_objects(Bucket=bucket, Delete={"Objects": objects})
                count += len(objects)
        return count

    dir_pathlib = pathlib.Path(dir_path)
    if not dir_pathlib.exists():
        return 0
    count = 0
    for f in dir_pathlib.rglob("*"):
        if f.is_file():
            f.unlink()
            count += 1
    for d in sorted(dir_pathlib.rglob("*"), reverse=True):
        if d.is_dir():
            with contextlib.suppress(OSError):
                d.rmdir()
    return count
