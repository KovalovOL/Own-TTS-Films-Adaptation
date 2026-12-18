"""Base of every service worker: claim a step, give it a context, report progress, devices and the result.

A service subclasses Worker, sets `service` and `steps` (step name -> handler(ctx)), and calls run().
The handler reads its inputs with ctx.fetch(), writes outputs with ctx.save(), asks ctx.device(req) for each model
it loads (the choice is logged on the step and the worker, and shown on the monitor) and calls ctx.progress().
"""
from __future__ import annotations

import logging
import os
import shutil
import signal
import socket
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Callable

from . import hardware, queue
from .dblog import DBLogHandler
from .config import Settings, settings as load_settings
from .hardware import Choice, Hardware, ModelReq
from .models import ModelStore
from .storage import Storage, open_storage

log = logging.getLogger("dub")


class StepContext:
    def __init__(self, w: "Worker", row: dict, job: dict):
        self.w, self.row, self.job = w, row, job
        self.job_id: str = row["job_id"]
        self.step: str = row["name"]
        self.settings: dict = job["settings"] or {}
        self.clip_s: float = float(job["clip_s"] or 0)
        self.storage: Storage = w.storage
        self.models: ModelStore = w.models
        # a fresh folder per step run: inputs are downloaded again, so a re-run upstream step is never stale
        self.work: Path = w.cfg.work_dir / self.job_id / self.step
        shutil.rmtree(self.work, ignore_errors=True)
        self.work.mkdir(parents=True, exist_ok=True)
        self._devices: dict[str, Choice] = {}

    # files
    def key(self, rel: str) -> str:
        return f"{self.job_id}/{rel}"

    def fetch(self, rel: str) -> Path:
        """Local copy of a job artifact (downloaded once per step run)."""
        p = self.work / rel
        if not p.exists():
            self.storage.get_file(self.w.cfg.bucket_jobs, self.key(rel), p)
        return p

    def exists(self, rel: str) -> bool:
        return self.storage.exists(self.w.cfg.bucket_jobs, self.key(rel))

    def path(self, rel: str) -> Path:
        """Local path to write an output to before save()."""
        p = self.work / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def save(self, rel: str, path: Path | None = None) -> None:
        self.storage.put_file(self.w.cfg.bucket_jobs, self.key(rel), path or self.work / rel)

    def load_json(self, rel: str):
        return self.storage.get_json(self.w.cfg.bucket_jobs, self.key(rel))

    def save_json(self, rel: str, obj) -> None:
        self.storage.put_json(self.w.cfg.bucket_jobs, self.key(rel), obj)

    # reporting
    def progress(self, frac: float | None = None, message: str | None = None) -> None:
        queue.progress(self.w.conn, self.job_id, self.step, frac, message)
        if message:
            log.info("[%s/%s] %s", self.job_id, self.step, message)

    def device(self, req: ModelReq) -> Choice:
        c = self.w.device(req)
        self._devices[req.task] = c
        text = ", ".join(f"{t}={d.device}" for t, d in self._devices.items())
        kinds = {d.kind for d in self._devices.values()}
        main = "cuda" if "cuda" in kinds else "mps" if "mps" in kinds else "cpu"
        queue.set_device(self.w.conn, self.job_id, self.step, text, main)
        return c


class Worker:
    """Load limits on one machine (all set by environment, defaults are for a laptop):
      DUB_HOST_SLOTS (1)   heavy steps that may run at the same time on this machine, across all workers.
                           A Postgres advisory lock per slot; the group is DUB_HOST_ID (default: hostname).
      DUB_KEEP_MODELS (0)  0: free the models after every step, so idle workers hold no RAM / GPU memory.
                           1: keep them loaded (a GPU server with memory to spare: faster).
      CPU threads and GPU memory share: see dubcore.hardware.
    """
    service: str = ""
    steps: dict[str, Callable[[StepContext], str | None]] = {}
    poll_s = 1.0
    heavy = True   # light services (media, localize) set False: they do not take a host slot

    def __init__(self):
        logging.basicConfig(level=os.environ.get("DUB_LOG", "INFO"), format="%(asctime)s %(levelname)s %(message)s")
        self.cfg: Settings = load_settings()
        hardware.prepare_torch_env()
        self.hw: Hardware = hardware.probe(with_torch=self.uses_torch())
        hardware.apply_limits(self.hw)
        self.storage = open_storage(self.cfg)
        self.models = ModelStore(self.storage, self.cfg)
        self.conn = queue.connect(self.cfg.database_url)
        self.hb_conn = queue.connect(self.cfg.database_url)
        self.id = f"{self.service}-{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:4]}"
        self.devices: dict[str, Choice] = {}
        self.current: tuple[str, str] | None = None
        self.stop = threading.Event()
        self._lock = threading.Lock()
        self.host_group = os.environ.get("DUB_HOST_ID") or socket.gethostname()
        self.slots = max(1, int(os.environ.get("DUB_HOST_SLOTS", "1")))
        self.keep_models = os.environ.get("DUB_KEEP_MODELS", "0") == "1"
        self._slot: int | None = None
        queue.migrate(self.conn)
        h = DBLogHandler(self.cfg.database_url, self.id, self.service, lambda: self.current)
        h.setFormatter(logging.Formatter("%(message)s"))
        logging.getLogger().addHandler(h)

    def uses_torch(self) -> bool:
        return True

    def capabilities(self) -> dict:
        """Choices this worker offers for job settings (e.g. localization models); shown on the web page."""
        return {}

    def device(self, req: ModelReq) -> Choice:
        if req.task not in self.devices:
            c = hardware.choose(req, self.hw)
            self.devices[req.task] = c
            log.info("device for %s: %s (%s)", req.task, c.device, c.reason)
            with self._lock:
                queue.worker_seen(self.hb_conn, self.id, devices={req.task: {"device": c.device, "reason": c.reason}},
                                  primary=self.primary_device())
        return self.devices[req.task]

    def primary_device(self) -> str:
        kinds = [c.kind for c in self.devices.values()] or [a.kind for a in self.hw.accelerators if a.kind in self.expected_kinds()]
        return "cuda" if "cuda" in kinds else "mps" if "mps" in kinds else "cpu"

    def expected_kinds(self) -> tuple[str, ...]:
        """Device kinds this service's models can use (for the time estimate before any model is loaded)."""
        return ("cuda", "mps", "cpu")

    def setup(self) -> None:
        """Create the (empty) model holders; models load lazily inside handlers. Called again to free them."""

    def free_models(self) -> None:
        import gc

        self.setup()  # drop references to loaded models
        self.devices.clear()
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except ImportError:
            pass

    def _take_slot(self) -> bool:
        import zlib

        for i in range(self.slots):
            key = zlib.crc32(f"dub-heavy:{self.host_group}:{i}".encode()) & 0x7FFFFFFF
            if self.conn.execute("select pg_try_advisory_lock(%s) as ok", (key,)).fetchone()["ok"]:
                self._slot = key
                return True
        return False

    def _release_slot(self) -> None:
        if self._slot is not None:
            self.conn.execute("select pg_advisory_unlock(%s)", (self._slot,))
            self._slot = None

    def _heartbeat(self) -> None:
        while not self.stop.wait(5):
            try:
                with self._lock:
                    cur = self.current
                    queue.worker_seen(self.hb_conn, self.id, "busy" if cur else "idle", *(cur or (None, None)))
                    if cur:
                        queue.progress(self.hb_conn, cur[0], cur[1])
            except Exception as e:  # never kill the worker for a heartbeat
                log.warning("heartbeat failed: %s", e)

    def run(self) -> None:
        queue.register_worker(self.conn, self.id, self.service, socket.gethostname(), os.getpid(),
                               {**self.hw.to_dict(), "capabilities": self.capabilities()})
        queue.worker_seen(self.conn, self.id, "idle", primary=self.primary_device())
        log.info("%s ready on %s; steps: %s", self.id, self.hw.summary(), ", ".join(self.steps))
        for n in self.hw.notes:
            log.warning(n)
        self.setup()
        threading.Thread(target=self._heartbeat, daemon=True).start()
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: self.stop.set())
        while not self.stop.is_set():
            if self.heavy and not self._take_slot():
                self.stop.wait(self.poll_s)  # another heavy step runs on this machine
                continue
            try:
                row = queue.claim(self.conn, self.service, self.id)
                if row:
                    self._run_step(row)
            finally:
                self._release_slot()
            if not row:
                self.stop.wait(self.poll_s)
        queue.worker_seen(self.conn, self.id, "stopped")

    def _run_step(self, row: dict) -> None:
        job = queue.job(self.conn, row["job_id"])
        with self._lock:
            self.current = (row["job_id"], row["name"])
        queue.worker_seen(self.conn, self.id, "busy", row["job_id"], row["name"])
        log.info("start %s/%s (attempt %d)", row["job_id"], row["name"], row["attempt"])
        t = time.time()
        try:
            ctx = StepContext(self, row, job)
            handler = self.steps[row["name"]]
            msg = handler(ctx)
            queue.complete(self.conn, row["job_id"], row["name"], msg)
            log.info("done %s/%s in %.1fs", row["job_id"], row["name"], time.time() - t)
        except Exception:
            err = traceback.format_exc()
            log.error("failed %s/%s:\n%s", row["job_id"], row["name"], err)
            queue.fail(self.conn, row["job_id"], row["name"], err)
        finally:
            if not self.keep_models:
                self.free_models()
            with self._lock:
                self.current = None
            queue.worker_seen(self.conn, self.id, "idle")
            if os.environ.get("DUB_KEEP_WORK") != "1":
                shutil.rmtree(self.cfg.work_dir / row["job_id"] / row["name"], ignore_errors=True)


def ffmpeg_bin() -> str:
    return os.environ.get("DUB_FFMPEG") or shutil.which("ffmpeg") or "ffmpeg"
