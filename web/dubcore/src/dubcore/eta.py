"""Time estimates for the monitor page.

Per step: the median seconds-per-clip-second of the last finished runs of that step on the same device kind
(cuda/mps/cpu); without history, the defaults in pipeline.STEPS. A running step with progress > 5% is
extrapolated from its own speed. The job's remaining time is the longest remaining path through the step graph
(bed and localize run in parallel), not the sum.
"""
from __future__ import annotations

import statistics
from datetime import datetime, timezone

from .pipeline import BY_NAME, STEPS, default_estimate


def history(conn) -> dict[tuple[str, str], tuple[float, float]]:
    """(step, device_kind) -> (median seconds per clip second, n runs) over the last 20 runs."""
    rows = conn.execute("""select name, coalesce(device_kind, 'cpu') as device_kind, dur_s as dur, clip_s from step_runs
                           where clip_s > 0 order by id desc limit 2000""").fetchall()
    per: dict[tuple[str, str], list[float]] = {}
    for r in rows:
        k = (r["name"], r["device_kind"])
        if len(per.setdefault(k, [])) < 20:
            per[k].append(float(r["dur"]) / float(r["clip_s"]))
    return {k: (statistics.median(v), len(v)) for k, v in per.items()}


def estimate(name: str, kind: str, clip_s: float, hist) -> tuple[float, str]:
    h = hist.get((name, kind))
    if h:
        return h[0] * clip_s, f"history ({h[1]} runs on {kind})"
    return default_estimate(name, kind, clip_s), f"default for {kind}"


def job_eta(job: dict, steps: list[dict], workers: list[dict], hist) -> dict:
    """Adds est_s / remaining_s / eta_source to every step dict and returns the job summary."""
    now = datetime.now(timezone.utc)
    clip = float(job.get("clip_s") or 60)
    live_kind = {}
    for w in workers:
        if w["alive"] and w.get("primary_device"):
            live_kind.setdefault(w["service"], w["primary_device"].split(":")[0])
    online = {w["service"] for w in workers if w["alive"]}
    remaining = {}
    for s in steps:
        kind = (s.get("device_kind") or live_kind.get(s["service"]) or "cpu")
        est, src = estimate(s["name"], kind, clip, hist)
        s["est_s"] = round(est, 1)
        s["eta_source"] = src
        s["elapsed_s"] = None
        if s["state"] == "done":
            rem = 0.0
            if s["started_at"] and s["finished_at"]:
                s["elapsed_s"] = round((s["finished_at"] - s["started_at"]).total_seconds(), 1)
        elif s["state"] == "running" and s["started_at"]:
            el = (now - s["started_at"]).total_seconds()
            s["elapsed_s"] = round(el, 1)
            p = float(s["progress"] or 0)
            if p > 0.05:
                own = el / p - el
                w = min(1.0, p * 1.5)  # trust own speed more as progress grows
                rem = w * own + (1 - w) * max(est - el, 0)
                s["eta_source"] = f"progress {p:.0%}"
            else:
                rem = max(est - el, est * 0.1)
        else:
            rem = est
        s["remaining_s"] = round(rem, 1)
        s["worker_online"] = s["service"] in online
        remaining[s["name"]] = rem

    finish: dict[str, float] = {}
    for st in STEPS:  # STEPS is in dependency order
        finish[st.name] = max((finish[d] for d in st.deps), default=0.0) + remaining.get(st.name, 0.0)
    total_left = 0.0 if job["state"] == "done" else max(finish.values(), default=0.0)
    total = sum(s["est_s"] for s in steps) or 1
    done_w = sum(s["est_s"] * (1 if s["state"] == "done" else float(s["progress"] or 0) if s["state"] == "running" else 0)
                 for s in steps)
    started = min((s["started_at"] for s in steps if s["started_at"]), default=None)
    end = job.get("finished_at") or now
    blocked = sorted({s["service"] for s in steps if s["state"] in ("queued", "running") and not s["worker_online"]})
    # time the pipeline actually worked (sum of the steps' last runs): a step run again days later must not count
    # the days in between. Steps that ran in parallel (bed, localize) are counted once each.
    work = sum(s["elapsed_s"] or 0 for s in steps)
    return {"remaining_s": round(total_left, 1), "progress": round(done_w / total, 3),
            "elapsed_s": round(work, 1), "wall_s": round((end - started).total_seconds(), 1) if started else 0,
            "waiting_for_workers": blocked}


__all__ = ["history", "estimate", "job_eta", "BY_NAME"]
