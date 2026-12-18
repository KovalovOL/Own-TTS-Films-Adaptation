"""Jobs, steps and workers in Postgres. The `steps` table is the work queue.

A step is `waiting` until all its deps are `done`, then `queued`; a worker of its service claims it (`running`)
with FOR UPDATE SKIP LOCKED, so several workers of one service never take the same step. A running step whose
worker stopped sending heartbeats for STALE_S is taken again (up to MAX_ATTEMPTS).
Files never go through the queue: only ids and states. Files are in object storage (storage.py).
"""
from __future__ import annotations

import json
import uuid
from importlib import resources

import psycopg
from psycopg.rows import dict_row

from .pipeline import STEPS, downstream

STALE_S = 90
MAX_ATTEMPTS = 3


def connect(url: str) -> psycopg.Connection:
    return psycopg.connect(url, autocommit=True, row_factory=dict_row)


def migrate(conn) -> None:
    """Apply schema.sql. Services start together, so one at a time (a transaction-level advisory lock):
    concurrent runs of the same DDL/backfill deadlock each other."""
    with conn.transaction():
        conn.execute("select pg_advisory_xact_lock(hashtext('dubcore.migrate'))")
        conn.execute(resources.files("dubcore").joinpath("schema.sql").read_text())


def create_job(conn, name: str, clip_s: float | None, settings: dict, job_id: str | None = None) -> str:
    job_id = job_id or uuid.uuid4().hex[:12]
    with conn.transaction():
        conn.execute("insert into jobs (id, name, clip_s, settings) values (%s, %s, %s, %s)",
                     (job_id, name, clip_s, json.dumps(settings)))
        for i, s in enumerate(STEPS):
            conn.execute("insert into steps (job_id, name, service, deps, ord, state, queued_at) values (%s,%s,%s,%s,%s,%s,%s)",
                         (job_id, s.name, s.service, list(s.deps), i, "waiting" if s.deps else "queued",
                          None if s.deps else _now(conn)))
    return job_id


def _now(conn):
    return conn.execute("select now() as t").fetchone()["t"]


def claim(conn, service: str, worker_id: str) -> dict | None:
    with conn.transaction():
        # a step whose worker died on its last attempt (e.g. killed for memory) fails instead of hanging as "running"
        dead = conn.execute(
            f"""update steps set state='failed', finished_at=now(),
                   error='the worker stopped (killed or crashed, e.g. out of memory) on every attempt'
                where service=%s and state='running' and attempt >= {MAX_ATTEMPTS}
                  and heartbeat_at < now() - interval '{STALE_S} seconds'
                returning job_id""", (service,)).fetchall()
        for d in dead:
            conn.execute("update jobs set state='failed', error='a step failed: its worker stopped', updated_at=now() "
                         "where id=%s", (d["job_id"],))
        row = conn.execute(
            f"""update steps set state='running', worker_id=%(w)s, started_at=now(), heartbeat_at=now(),
                   attempt=attempt+1, progress=0, message=null, error=null, device=null, device_kind=null
                where (job_id, name) = (
                   select s.job_id, s.name from steps s join jobs j on j.id = s.job_id
                   where s.service=%(s)s and j.state in ('queued','running')
                     and (s.state='queued' or (s.state='running' and s.heartbeat_at < now() - interval '{STALE_S} seconds'))
                     and s.attempt < {MAX_ATTEMPTS}
                   order by s.queued_at, s.ord limit 1 for update of s skip locked)
                returning *""", {"w": worker_id, "s": service}).fetchone()
        if row:
            conn.execute("update jobs set state='running', updated_at=now() where id=%s and state='queued'", (row["job_id"],))
    return row


def job(conn, job_id: str) -> dict | None:
    return conn.execute("select * from jobs where id=%s", (job_id,)).fetchone()


def steps(conn, job_id: str) -> list[dict]:
    return conn.execute("select * from steps where job_id=%s order by ord", (job_id,)).fetchall()


def jobs(conn, limit: int = 50) -> list[dict]:
    return conn.execute("select * from jobs order by created_at desc limit %s", (limit,)).fetchall()


def progress(conn, job_id: str, name: str, frac: float | None = None, message: str | None = None) -> None:
    conn.execute("""update steps set heartbeat_at=now(), progress=coalesce(%s, progress), message=coalesce(%s, message)
                    where job_id=%s and name=%s""", (frac, message, job_id, name))


def set_device(conn, job_id: str, name: str, device: str, kind: str) -> None:
    conn.execute("update steps set device=%s, device_kind=%s where job_id=%s and name=%s", (device, kind, job_id, name))


def complete(conn, job_id: str, name: str, message: str | None = None) -> None:
    with conn.transaction():
        conn.execute("""update steps set state='done', progress=1, finished_at=now(), heartbeat_at=now(),
                        message=coalesce(%s, message) where job_id=%s and name=%s""", (message, job_id, name))
        conn.execute("""insert into step_runs (job_id, name, device_kind, clip_s, dur_s)
                        select s.job_id, s.name, s.device_kind, j.clip_s, extract(epoch from s.finished_at - s.started_at)
                        from steps s join jobs j on j.id = s.job_id
                        where s.job_id=%s and s.name=%s and s.started_at is not null""", (job_id, name))
        _promote(conn, job_id)


def _promote(conn, job_id: str) -> None:
    conn.execute("""update steps s set state='queued', queued_at=now()
                    where s.job_id=%(j)s and s.state='waiting' and not exists (
                      select 1 from steps d where d.job_id=s.job_id and d.name = any(s.deps) and d.state <> 'done')""",
                 {"j": job_id})
    left = conn.execute("select count(*) as n from steps where job_id=%s and state <> 'done'", (job_id,)).fetchone()["n"]
    if left == 0:
        conn.execute("update jobs set state='done', finished_at=now(), updated_at=now() where id=%s", (job_id,))
    else:
        conn.execute("update jobs set updated_at=now() where id=%s", (job_id,))


def fail(conn, job_id: str, name: str, error: str) -> None:
    with conn.transaction():
        conn.execute("update steps set state='failed', error=%s, finished_at=now() where job_id=%s and name=%s",
                     (error[-4000:], job_id, name))
        conn.execute("update jobs set state='failed', error=%s, updated_at=now() where id=%s",
                     (f"{name}: {error.strip().splitlines()[-1] if error.strip() else error}"[:500], job_id))


def retry(conn, job_id: str, name: str) -> list[str]:
    """Run name again and invalidate everything after it."""
    names = [name] + downstream(name)
    with conn.transaction():
        conn.execute("""update steps set state='waiting', attempt=0, progress=0, error=null, message=null, worker_id=null,
                        started_at=null, finished_at=null, device=null, device_kind=null
                        where job_id=%s and name = any(%s)""", (job_id, names))
        conn.execute("update jobs set state='running', error=null, finished_at=null, updated_at=now() where id=%s", (job_id,))
        _promote(conn, job_id)
    return names


def register_worker(conn, worker_id: str, service: str, host: str, pid: int, hardware: dict) -> None:
    conn.execute("""insert into workers (id, service, host, pid, hardware, state, started_at, last_seen)
                    values (%s,%s,%s,%s,%s,'idle',now(),now())
                    on conflict (id) do update set hardware=excluded.hardware, state='idle', last_seen=now()""",
                 (worker_id, service, host, pid, json.dumps(hardware)))


def worker_seen(conn, worker_id: str, state: str | None = None, job_id: str | None = None, step: str | None = None,
                devices: dict | None = None, primary: str | None = None) -> None:
    conn.execute("""update workers set last_seen=now(), state=coalesce(%s, state), current_job=%s, current_step=%s,
                    devices = case when %s::jsonb is null then devices else devices || %s::jsonb end,
                    primary_device=coalesce(%s, primary_device) where id=%s""",
                 (state, job_id, step, json.dumps(devices) if devices else None, json.dumps(devices) if devices else None,
                  primary, worker_id))


def workers(conn, alive_s: int = 30) -> list[dict]:
    return conn.execute("""select *, extract(epoch from now()-last_seen) as age_s, (last_seen > now() - make_interval(secs => %s)) as alive
                           from workers where last_seen > now() - interval '1 day' and state <> 'stopped'
                           order by service, started_at""", (alive_s,)).fetchall()
