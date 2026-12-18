"""Settings from the environment (and an optional .env file). One place for every variable the app reads."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def load_dotenv(path: str | os.PathLike | None = None) -> None:
    """Read KEY=VALUE lines into os.environ without overriding variables that are already set."""
    candidates = [Path(path)] if path else [Path.cwd() / ".env", Path(__file__).resolve().parents[4] / ".env"]
    for p in candidates:
        if p.is_file():
            for line in p.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
            return


@dataclass(frozen=True)
class Settings:
    database_url: str
    storage: str            # s3 | local
    s3_endpoint: str
    s3_access_key: str
    s3_secret_key: str
    s3_secure: bool
    bucket_jobs: str
    bucket_models: str
    local_storage_dir: Path
    cache_dir: Path         # local copies of models and voices
    work_dir: Path          # scratch space for steps
    max_clip_s: float


def settings() -> Settings:
    load_dotenv(os.environ.get("DUB_ENV_FILE"))
    e = os.environ.get
    return Settings(
        database_url=e("DUB_DATABASE_URL", "postgresql://dub:dub@localhost:5432/dub"),
        storage=e("DUB_STORAGE", "s3"),
        s3_endpoint=e("DUB_S3_ENDPOINT", "localhost:9000"),
        s3_access_key=e("DUB_S3_ACCESS_KEY", "dub"),
        s3_secret_key=e("DUB_S3_SECRET_KEY", "dubdubdub"),
        s3_secure=e("DUB_S3_SECURE", "0") == "1",
        bucket_jobs=e("DUB_BUCKET_JOBS", "jobs"),
        bucket_models=e("DUB_BUCKET_MODELS", "models"),
        local_storage_dir=Path(e("DUB_LOCAL_STORAGE", "/tmp/dub-storage")),
        cache_dir=Path(e("DUB_CACHE_DIR", str(Path.home() / ".cache/dub"))),
        work_dir=Path(e("DUB_WORK_DIR", "/tmp/dub-work")),
        max_clip_s=float(e("DUB_MAX_CLIP_S", "60")),
    )
