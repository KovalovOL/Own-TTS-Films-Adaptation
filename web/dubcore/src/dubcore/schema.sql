-- Job state and the work queue. Postgres is both: a worker takes a step with FOR UPDATE SKIP LOCKED.
create table if not exists jobs (
    id          text primary key,
    name        text not null,
    state       text not null default 'queued',      -- queued | running | done | failed
    clip_s      double precision,
    settings    jsonb not null default '{}',
    error       text,
    created_at  timestamptz not null default now(),
    updated_at  timestamptz not null default now(),
    finished_at timestamptz
);

create table if not exists steps (
    job_id        text not null references jobs(id) on delete cascade,
    name          text not null,
    service       text not null,
    deps          text[] not null,
    ord           int not null,
    state         text not null default 'waiting',  -- waiting | queued | running | done | failed
    attempt       int not null default 0,
    progress      double precision not null default 0,
    message       text,
    error         text,
    worker_id     text,
    device        text,                              -- e.g. "whisper=cpu, emotion=cuda:0"
    device_kind   text,                              -- cuda | mps | cpu: drives the time estimate
    queued_at     timestamptz,
    started_at    timestamptz,
    finished_at   timestamptz,
    heartbeat_at  timestamptz,
    primary key (job_id, name)
);
create index if not exists steps_queue on steps (service, state, queued_at);

create table if not exists workers (
    id             text primary key,
    service        text not null,
    host           text,
    pid            int,
    hardware       jsonb,
    primary_device text,
    devices        jsonb not null default '{}',   -- model -> device and the reason it was chosen
    state          text not null default 'idle',  -- idle | busy | stopped
    current_job    text,
    current_step   text,
    started_at     timestamptz not null default now(),
    last_seen      timestamptz not null default now()
);

-- Worker log lines, so the monitor can show them for native workers and containers alike. Trimmed by the writers.
create table if not exists logs (
    id         bigserial primary key,
    ts         timestamptz not null default now(),
    worker_id  text not null,
    service    text not null,
    job_id     text,
    step       text,
    level      text not null,
    msg        text not null
);
create index if not exists logs_worker on logs (worker_id, id);
create index if not exists logs_job on logs (job_id, step, id);

-- Every finished step run, for time estimates (the steps table keeps only a job's latest run, and a re-run resets it).
create table if not exists step_runs (
    id          bigserial primary key,
    job_id      text not null,
    name        text not null,
    device_kind text,
    clip_s      double precision,
    dur_s       double precision not null,
    finished_at timestamptz not null default now()
);
create index if not exists step_runs_name on step_runs (name, device_kind, id desc);
insert into step_runs (job_id, name, device_kind, clip_s, dur_s, finished_at)
    select s.job_id, s.name, s.device_kind, j.clip_s, extract(epoch from s.finished_at - s.started_at), s.finished_at
    from steps s join jobs j on j.id = s.job_id
    where s.state = 'done' and s.started_at is not null and s.finished_at is not null
      and not exists (select 1 from step_runs);
