"""Object storage: every file that moves between services goes through here.

`open_storage()` is a factory: DUB_STORAGE=s3 (MinIO locally, any S3 in the cloud) or local (a directory, for tests
without docker). Two buckets: `jobs` (per-job artifacts, key prefix <job_id>/) and `models` (voice registry and
mirrored engine weights, see models.py).
"""
from __future__ import annotations

import hashlib
import io
import json
import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator

from .config import Settings, settings as load_settings


class Storage(ABC):
    @abstractmethod
    def put_file(self, bucket: str, key: str, path: Path) -> None: ...
    @abstractmethod
    def get_file(self, bucket: str, key: str, path: Path) -> Path: ...
    @abstractmethod
    def put_bytes(self, bucket: str, key: str, data: bytes) -> None: ...
    @abstractmethod
    def get_bytes(self, bucket: str, key: str) -> bytes: ...
    @abstractmethod
    def exists(self, bucket: str, key: str) -> bool: ...
    @abstractmethod
    def list(self, bucket: str, prefix: str) -> list[tuple[str, int, str]]:
        """(key, size, etag) of every object under prefix."""
    @abstractmethod
    def stream(self, bucket: str, key: str, offset: int = 0, length: int | None = None) -> Iterator[bytes]: ...
    @abstractmethod
    def size(self, bucket: str, key: str) -> int: ...
    @abstractmethod
    def ensure_bucket(self, bucket: str) -> None: ...

    def put_json(self, bucket: str, key: str, obj) -> None:
        self.put_bytes(bucket, key, json.dumps(obj, ensure_ascii=False, indent=1).encode())

    def get_json(self, bucket: str, key: str):
        return json.loads(self.get_bytes(bucket, key))

    def sync_prefix(self, bucket: str, prefix: str, dest: Path) -> Path:
        """Mirror every object under prefix into dest, downloading only what changed (size + etag)."""
        dest.mkdir(parents=True, exist_ok=True)
        stamp_file = dest / ".sync.json"
        stamps = json.loads(stamp_file.read_text()) if stamp_file.exists() else {}
        for key, size, etag in self.list(bucket, prefix):
            rel = key[len(prefix):].lstrip("/")
            if not rel:
                continue
            local = dest / rel
            if stamps.get(rel) == etag and local.exists() and local.stat().st_size == size:
                continue
            self.get_file(bucket, key, local)
            stamps[rel] = etag
        stamp_file.write_text(json.dumps(stamps))
        return dest


class S3Storage(Storage):
    def __init__(self, s: Settings):
        from minio import Minio

        self.c = Minio(s.s3_endpoint, access_key=s.s3_access_key, secret_key=s.s3_secret_key, secure=s.s3_secure)

    def put_file(self, bucket, key, path):
        self.c.fput_object(bucket, key, str(path))

    def get_file(self, bucket, key, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.c.fget_object(bucket, key, str(path))
        return path

    def put_bytes(self, bucket, key, data):
        self.c.put_object(bucket, key, io.BytesIO(data), len(data))

    def get_bytes(self, bucket, key):
        r = self.c.get_object(bucket, key)
        try:
            return r.read()
        finally:
            r.close(); r.release_conn()

    def exists(self, bucket, key):
        from minio.error import S3Error

        try:
            self.c.stat_object(bucket, key)
            return True
        except S3Error:
            return False

    def list(self, bucket, prefix):
        return [(o.object_name, o.size, o.etag) for o in self.c.list_objects(bucket, prefix=prefix, recursive=True)]

    def stream(self, bucket, key, offset=0, length=None):
        r = self.c.get_object(bucket, key, offset=offset, length=length or 0)
        try:
            yield from r.stream(256 * 1024)
        finally:
            r.close(); r.release_conn()

    def size(self, bucket, key):
        return self.c.stat_object(bucket, key).size

    def ensure_bucket(self, bucket):
        if not self.c.bucket_exists(bucket):
            self.c.make_bucket(bucket)


class LocalStorage(Storage):
    def __init__(self, root: Path):
        self.root = Path(root)

    def _p(self, bucket, key) -> Path:
        p = (self.root / bucket / key).resolve()
        if not str(p).startswith(str((self.root / bucket).resolve())):
            raise ValueError(f"key escapes bucket: {key}")
        return p

    def put_file(self, bucket, key, path):
        d = self._p(bucket, key); d.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(path, d)

    def get_file(self, bucket, key, path):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(self._p(bucket, key), path)
        return path

    def put_bytes(self, bucket, key, data):
        d = self._p(bucket, key); d.parent.mkdir(parents=True, exist_ok=True); d.write_bytes(data)

    def get_bytes(self, bucket, key):
        return self._p(bucket, key).read_bytes()

    def exists(self, bucket, key):
        return self._p(bucket, key).is_file()

    def list(self, bucket, prefix):
        base = self.root / bucket
        out = []
        for p in sorted(base.rglob("*")) if base.exists() else []:
            k = p.relative_to(base).as_posix()
            if p.is_file() and k.startswith(prefix):
                st = p.stat()
                out.append((k, st.st_size, hashlib.md5(f"{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()))
        return out

    def stream(self, bucket, key, offset=0, length=None):
        left = length if length is not None else float("inf")
        with open(self._p(bucket, key), "rb") as f:
            f.seek(offset)
            while left > 0 and (chunk := f.read(int(min(256 * 1024, left)))):
                left -= len(chunk)
                yield chunk

    def size(self, bucket, key):
        return self._p(bucket, key).stat().st_size

    def ensure_bucket(self, bucket):
        (self.root / bucket).mkdir(parents=True, exist_ok=True)


def open_storage(s: Settings | None = None) -> Storage:
    s = s or load_settings()
    if s.storage == "s3":
        st: Storage = S3Storage(s)
    elif s.storage == "local":
        st = LocalStorage(s.local_storage_dir)
    else:
        raise ValueError(f"DUB_STORAGE must be s3 or local, not {s.storage!r}")
    for b in (s.bucket_jobs, s.bucket_models):
        st.ensure_bucket(b)
    return st
