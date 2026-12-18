"""Log handler that writes a worker's log lines to Postgres (table `logs`) in small batches from a background
thread, tagged with the job and step running at the time. The monitor reads them per worker or per step.
Lines older than DUB_LOG_KEEP_DAYS (3) are deleted now and then."""
from __future__ import annotations

import logging
import os
import threading
import time

from . import queue


class DBLogHandler(logging.Handler):
    def __init__(self, url: str, worker_id: str, service: str, current=lambda: None):
        super().__init__(logging.INFO)
        self.url, self.worker_id, self.service, self.current = url, worker_id, service, current
        self.buf: list[tuple] = []
        self._buf_lock = threading.Lock()  # not "lock": logging.Handler uses that name for its own RLock
        self.keep_days = int(os.environ.get("DUB_LOG_KEEP_DAYS", "3"))
        threading.Thread(target=self._loop, daemon=True).start()

    def emit(self, record: logging.LogRecord) -> None:
        if record.name.startswith(("psycopg", "urllib3", "httpx")):
            return
        try:
            msg = self.format(record) if record.exc_info else record.getMessage()
            job, step = self.current() or (None, None)
            with self._buf_lock:
                if len(self.buf) < 5000:
                    self.buf.append((self.worker_id, self.service, job, step, record.levelname, msg[:4000]))
        except Exception:
            pass

    def _loop(self) -> None:
        conn, last_trim = None, 0.0
        while True:
            time.sleep(1.0)
            with self._buf_lock:
                rows, self.buf = self.buf, []
            if not rows:
                continue
            try:
                conn = conn or queue.connect(self.url)
                with conn.cursor() as cur:
                    cur.executemany("insert into logs (worker_id, service, job_id, step, level, msg) values (%s,%s,%s,%s,%s,%s)", rows)
                if time.time() - last_trim > 3600:
                    conn.execute("delete from logs where ts < now() - make_interval(days => %s)", (self.keep_days,))
                    last_trim = time.time()
            except Exception:
                conn = None  # database restarting: drop this batch, never block the worker


def logs(conn, worker: str | None = None, job: str | None = None, step: str | None = None,
         after: int = 0, limit: int = 300) -> list[dict]:
    where, args = ["id > %s"], [after]
    for col, v in (("worker_id", worker), ("job_id", job), ("step", step)):
        if v:
            where.append(f"{col} = %s"); args.append(v)
    rows = conn.execute(f"select id, ts, worker_id, service, job_id, step, level, msg from logs where {' and '.join(where)} "
                        f"order by id desc limit %s", (*args, limit)).fetchall()
    return rows[::-1]
