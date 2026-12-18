"""Web interface: the page (static/index.html) and its JSON API. No heavy work here: it creates jobs, reads state and streams files.

  GET  /                          monitor page (static/index.html)
  GET  /api/workers               workers online, their hardware and the device chosen for each model
  GET  /api/voices                voice registry (models bucket)
  GET  /api/jobs                  jobs with progress and remaining time
  POST /api/jobs                  multipart: file + settings fields -> new job
  GET  /api/jobs/{id}             job, steps (state, device, progress, time estimates)
  GET  /api/jobs/{id}/lines       per-line table: English, Ukrainian, emotion, fit
  PATCH /api/jobs/{id}/lines/{line} edit one line by hand: {"uk": ..., "emotion": ...}
  POST /api/jobs/{id}/revoice     voice the edited lines again (re-runs retts -> enhance -> mix)
  POST /api/jobs/{id}/rewrite     {"ids": [...], "note": ""}: the model rewrites these lines (whole dialogue as
                                  context, each told if it was sped up or slowed down), then they are voiced again
  GET  /api/options               the per-job settings form: groups by worker, with choices (voices, models)
  GET  /api/jobs/{id}/settings    current values
  PATCH /api/jobs/{id}/settings   {"changes": {...}, "rerun": true} -> saves; re-runs from the first affected step
  PATCH /api/jobs/{id}/cast/{speaker}  {"voice": ...}: another voice for one actor (then /revoice)
  POST /api/jobs/{id}/steps/{step}/retry
  GET  /api/logs?worker=&job=&step=&after=   worker log lines (newest last)
  GET  /api/jobs/{id}/files/{key} stream an artifact (e.g. out/dubbed.mp4)
"""
from __future__ import annotations

import json
import mimetypes
import os
import re
from contextlib import contextmanager
from importlib import resources

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse

from pydantic import BaseModel

from dubcore import dblog, eta, options, queue
from dubcore.config import settings as load_settings
from dubcore.models import ModelStore
from dubcore.pipeline import BY_NAME, STEPS
from dubcore.storage import open_storage

cfg = load_settings()
storage = open_storage(cfg)
models = ModelStore(storage, cfg)
app = FastAPI(title="Dubbing")


@contextmanager
def db():
    conn = queue.connect(cfg.database_url)
    try:
        yield conn
    finally:
        conn.close()


@app.on_event("startup")
def _migrate():
    with db() as c:
        queue.migrate(c)


@app.get("/", response_class=HTMLResponse)
def page():
    # no-cache: after an update the browser must not keep showing the old page
    return HTMLResponse(resources.files("dub_web").joinpath("static/index.html").read_text(encoding="utf-8"),
                        headers={"Cache-Control": "no-cache"})


@app.get("/favicon.svg")
@app.get("/favicon.ico")
def favicon():
    from fastapi.responses import Response
    return Response(resources.files("dub_web").joinpath("static/favicon.svg").read_bytes(), media_type="image/svg+xml",
                    headers={"Cache-Control": "max-age=86400"})


@app.get("/api/health")
def health():
    with db() as c:
        c.execute("select 1")
    return {"ok": True}


@app.get("/api/pipeline")
def pipeline():
    return [{"name": s.name, "service": s.service, "deps": s.deps, "title": s.title} for s in STEPS]


@app.get("/api/workers")
def workers():
    with db() as c:
        return queue.workers(c)


@app.get("/api/voices")
def voices():
    return models.voices()


def _job_view(c, job, hist, ws):
    steps = queue.steps(c, job["id"])
    summary = eta.job_eta(job, steps, ws, hist)
    for s in steps:
        s["title"] = BY_NAME[s["name"]].title if s["name"] in BY_NAME else s["name"]
    return {"job": job, "steps": steps, **summary}


@app.get("/api/jobs")
def list_jobs():
    with db() as c:
        hist, ws = eta.history(c), queue.workers(c)
        out = []
        for j in queue.jobs(c):
            v = _job_view(c, j, hist, ws)
            out.append({**j, "progress": v["progress"], "remaining_s": v["remaining_s"], "elapsed_s": v["elapsed_s"],
                        "waiting_for_workers": v["waiting_for_workers"]})
        return out


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    with db() as c:
        j = queue.job(c, job_id)
        if not j:
            raise HTTPException(404, "no such job")
        return _job_view(c, j, eta.history(c), queue.workers(c))


@app.post("/api/jobs")
async def create_job(file: UploadFile = File(...), name: str = Form(""), start_s: float = Form(0), dur_s: float = Form(0),
                     scene_note: str = Form(""), voice_female: str = Form(""), voice_male: str = Form(""),
                     enhancer: str = Form("sidon"), asr: str = Form("local"), loc_profile: str = Form(""),
                     num_speakers: int = Form(0), settings_json: str = Form("{}")):
    import uuid

    job_id = uuid.uuid4().hex[:12]
    fname = re.sub(r"[^\w.-]", "_", os.path.basename(file.filename or "input.mp4"))[-80:]
    key = f"{job_id}/input/{fname}"
    tmp = cfg.work_dir / "uploads" / job_id / fname
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "wb") as f:
        while chunk := await file.read(1 << 20):
            f.write(chunk)
    storage.put_file(cfg.bucket_jobs, key, tmp)
    tmp.unlink()
    s = {"input_key": f"input/{fname}", "start_s": start_s, "dur_s": dur_s or None, "scene_note": scene_note,
         "voices": {k: v for k, v in (("female", voice_female), ("male", voice_male)) if v},
         "enhancer": enhancer, "asr": asr, "loc_profile": loc_profile or None, "num_speakers": num_speakers or None}
    try:  # the page sends the settings form (dubcore.options); unknown keys are kept as they are (API callers)
        extra = json.loads(settings_json or "{}")
        known = {k: v for k, v in extra.items() if k in options.BY_KEY}
        s, _ = options.apply(s, known)
        s.update({k: v for k, v in extra.items() if k not in options.BY_KEY})
    except ValueError as e:
        raise HTTPException(400, str(e))
    with db() as c:
        queue.create_job(c, name or fname, None, s, job_id)
    return {"id": job_id}


@app.post("/api/jobs/{job_id}/steps/{step}/retry")
def retry(job_id: str, step: str):
    if step not in BY_NAME:
        raise HTTPException(404, "no such step")
    with db() as c:
        return {"requeued": queue.retry(c, job_id, step)}


def _json(job_id, rel):
    try:
        return storage.get_json(cfg.bucket_jobs, f"{job_id}/{rel}")
    except Exception:
        return None


@app.get("/api/jobs/{job_id}/lines")
def lines(job_id: str):
    analysis = _json(job_id, "analysis/lines.json") or {}
    loc = _json(job_id, "loc/uk.json") or {}
    rep = {r["id"]: r for r in (_json(job_id, "tts/report.json") or [])}
    by_loc = {l["id"]: l for l in loc.get("lines", [])}
    refit = _json(job_id, "loc/refit.json") or {}
    kept = {k["id"]: k for k in refit.get("kept", []) if isinstance(k, dict)}  # picked lines the model failed on
    rows = []
    for a in analysis.get("lines", []):
        l = by_loc.get(a["id"], {})
        t = rep.get(a["id"])
        # voiced text differs from the current one: edited by hand and not voiced again yet
        pending = bool((l.get("edited") or l.get("voice_edited")) and t and "uk" in t
                       and (t["uk"], t.get("emotion"), t.get("voice")) != (l.get("uk"), l.get("emotion"), l.get("voice")))
        rows.append({"id": a["id"], "start": a["start"], "end": a["end"], "dur": a["dur"], "en": a["en"],
                     "parts": a.get("parts"), "speaker": a.get("speaker"), "nonverbal": a.get("nonverbal"),
                     "detected": a.get("emotion_auto"), "voice": l.get("voice"), "uk": l.get("uk"),
                     "uk_before_refit": l.get("uk_before_refit"), "emotion": l.get("emotion"),
                     "max_syllables": l.get("max_syllables"), "status": l.get("status"), "issues": l.get("issues"),
                     "edited": bool(l.get("edited")), "voice_edited": bool(l.get("voice_edited")),
                     "rewritten": bool(l.get("rewritten")), "rewrite_failed": kept.get(a["id"]), "pending": pending, "natural_s": t.get("natural_s") if t else None,
                     "speed": t.get("speed") if t else None, "stretch": t.get("stretch") if t else None})
    return {"speakers": analysis.get("speakers"), "cast": loc.get("cast"), "emotions": loc.get("emotions"),
            "lines": rows}


class LineEdit(BaseModel):
    uk: str | None = None
    emotion: str | None = None


@app.patch("/api/jobs/{job_id}/lines/{line_id}")
def edit_line(job_id: str, line_id: str, e: LineEdit):
    """A hand edit of the Ukrainian text or the emotion. Stored in loc/uk.json (the first version stays in
    loc/uk.v1.json); voiced again by POST /revoice."""
    doc = _json(job_id, "loc/uk.json")
    if not doc:
        raise HTTPException(409, "the job has no localization yet")
    line = next((l for l in doc["lines"] if l["id"] == line_id), None)
    if not line:
        raise HTTPException(404, "no such line")
    if e.uk is not None:
        uk = re.sub(r"\s+", " ", e.uk).strip()
        if not uk:
            raise HTTPException(400, "empty text")
        if uk != line["uk"]:
            line.setdefault("uk_original", line["uk"])
            line["uk"] = uk
    if e.emotion is not None:
        if doc.get("emotions") and e.emotion not in doc["emotions"]:
            raise HTTPException(400, f"emotion must be one of {doc['emotions']}")
        line["emotion"] = e.emotion
    line.update(edited=True, status="edited", issues=[])
    storage.put_json(cfg.bucket_jobs, f"{job_id}/loc/uk.json", doc)
    return {"ok": True}


@app.post("/api/jobs/{job_id}/revoice")
def revoice(job_id: str):
    with db() as c:
        st = {s["name"]: s["state"] for s in queue.steps(c, job_id)}
        if st.get("tts") != "done":
            raise HTTPException(409, "the lines are not voiced yet")
        return {"requeued": queue.retry(c, job_id, "retts")}


class Rewrite(BaseModel):
    ids: list[str]
    note: str = ""


@app.post("/api/jobs/{job_id}/rewrite")
def rewrite(job_id: str, body: Rewrite):
    """Runs the refit step again with the picked lines (loc/rewrite_request.json), then retts -> enhance -> mix."""
    if not body.ids:
        raise HTTPException(400, "no lines picked")
    with db() as c:
        st = {s["name"]: s["state"] for s in queue.steps(c, job_id)}
        if st.get("tts") != "done":
            raise HTTPException(409, "the lines are not voiced yet")
        if any(st.get(n) in ("queued", "running") for n in ("refit", "retts")):
            raise HTTPException(409, "lines are being rewritten or voiced right now")
        storage.put_json(cfg.bucket_jobs, f"{job_id}/loc/rewrite_request.json",
                         {"ids": body.ids, "note": body.note.strip()[:500]})
        return {"requeued": queue.retry(c, job_id, "refit")}


@app.get("/api/options")
def get_options():
    """The settings form. Choices that depend on what is installed come from the registry and the workers."""
    vs = models.voices()
    with db() as c:
        ws = queue.workers(c)
    caps = {}
    for w in ws:
        if w["alive"]:
            for k, v in ((w.get("hardware") or {}).get("capabilities") or {}).items():
                caps.setdefault(k, v)
    groups = options.schema()
    for g in groups:
        g["devices"] = sorted({d for w in ws if w["alive"] and w["service"] == g["service"]
                               for d in [w.get("primary_device")] if d})
        for o in g["options"]:
            dyn = o.get("dynamic") or ""
            if dyn.startswith("voices:"):
                gender = dyn.split(":")[1]
                o["choices"] = [[k, k] for k, m in vs.items() if m.get("gender") == gender]
                o["default"] = o["choices"][0][0] if o["choices"] else ""
            elif dyn == "loc_profiles":
                profs = caps.get("loc_profiles") or []
                o["choices"] = [["", "За замовчуванням" + (f" ({caps['loc_default']})" if caps.get("loc_default") else "")]] + \
                               [[p["name"], p["model"]] for p in profs]
    return {"groups": groups, "voices": {k: {"gender": m.get("gender"), "emotions": sorted(m.get("emotions") or {})}
                                         for k, m in vs.items()}}


@app.get("/api/jobs/{job_id}/settings")
def job_settings(job_id: str):
    with db() as c:
        j = queue.job(c, job_id)
    if not j:
        raise HTTPException(404, "no such job")
    return options.current(j["settings"] or {})


class SettingsChange(BaseModel):
    changes: dict
    rerun: bool = True


@app.patch("/api/jobs/{job_id}/settings")
def change_settings(job_id: str, body: SettingsChange):
    with db() as c:
        j = queue.job(c, job_id)
        if not j:
            raise HTTPException(404, "no such job")
        try:
            new, affected = options.apply(j["settings"] or {}, body.changes)
        except ValueError as e:
            raise HTTPException(400, str(e))
        c.execute("update jobs set settings=%s, updated_at=now() where id=%s", (json.dumps(new), job_id))
        requeued = []
        if body.rerun and affected:
            first = min(affected, key=lambda n: next(i for i, s in enumerate(STEPS) if s.name == n))
            state = {s["name"]: s["state"] for s in queue.steps(c, job_id)}
            if state.get(first) not in ("waiting", "queued"):  # a step not reached yet just reads the new value
                requeued = queue.retry(c, job_id, first)
        return {"requeued": requeued, "settings": options.current(new)}


class CastChange(BaseModel):
    voice: str


@app.patch("/api/jobs/{job_id}/cast/{speaker}")
def change_cast(job_id: str, speaker: str, body: CastChange):
    """Another voice for one actor: stored in settings.cast (kept on a re-run) and in loc/uk.json, so /revoice
    voices that actor's lines again."""
    if body.voice not in models.voices():
        raise HTTPException(400, "no such voice")
    with db() as c:
        j = queue.job(c, job_id)
        if not j:
            raise HTTPException(404, "no such job")
        s = j["settings"] or {}
        cast = dict(s.get("cast") or {})
        cast[speaker] = {**(cast.get(speaker) or {}), "voice": body.voice}
        s["cast"] = cast
        c.execute("update jobs set settings=%s, updated_at=now() where id=%s", (json.dumps(s), job_id))
    doc = _json(job_id, "loc/uk.json")
    if doc:
        doc.setdefault("cast", {}).setdefault(speaker, {})["voice"] = body.voice
        for l in doc["lines"]:
            if l.get("speaker") == speaker:
                l["voice"] = body.voice
                l["voice_edited"] = True
        storage.put_json(cfg.bucket_jobs, f"{job_id}/loc/uk.json", doc)
    return {"ok": True}


@app.get("/api/logs")
def get_logs(worker: str | None = None, job: str | None = None, step: str | None = None, after: int = 0,
             limit: int = 300):
    with db() as c:
        return dblog.logs(c, worker, job, step, after, min(limit, 2000))


@app.get("/api/jobs/{job_id}/files/{key:path}")
def file(job_id: str, key: str, request: Request):
    """Streams an artifact with HTTP Range support: browsers' video players request byte ranges and will not play
    (or seek) a response without Content-Length / 206 Partial Content."""
    if ".." in key:
        raise HTTPException(400, "bad key")
    full = f"{job_id}/{key}"
    if not storage.exists(cfg.bucket_jobs, full):
        raise HTTPException(404, "not found")
    size = storage.size(cfg.bucket_jobs, full)
    mime = mimetypes.guess_type(key)[0] or "application/octet-stream"
    headers = {"Accept-Ranges": "bytes"}
    rng = request.headers.get("range")
    m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip()) if rng else None
    if m and (m.group(1) or m.group(2)):
        if m.group(1):
            start = int(m.group(1))
            end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
        else:  # suffix range: the last N bytes
            start, end = max(0, size - int(m.group(2))), size - 1
        if start > end or start >= size:
            raise HTTPException(416, "range not satisfiable", headers={"Content-Range": f"bytes */{size}"})
        headers |= {"Content-Range": f"bytes {start}-{end}/{size}", "Content-Length": str(end - start + 1)}
        return StreamingResponse(storage.stream(cfg.bucket_jobs, full, start, end - start + 1), status_code=206,
                                 media_type=mime, headers=headers)
    headers["Content-Length"] = str(size)
    return StreamingResponse(storage.stream(cfg.bucket_jobs, full), media_type=mime, headers=headers)


def main() -> None:
    import uvicorn

    uvicorn.run(app, host=os.environ.get("DUB_WEB_HOST", "0.0.0.0"), port=int(os.environ.get("DUB_WEB_PORT", "8000")))
