"""Media service: ffmpeg work at both ends of the pipeline. CPU only (video encoding runs in ffmpeg's own threads,
capped to the same CPU share as torch elsewhere).

ingest: input/<file> -> media/clip.mp4 (h264, cut to settings.start/dur, at most DUB_MAX_CLIP_S),
        media/audio.wav (48 kHz stereo), media/meta.json; sets the job's clip length (used by time estimates).
mix:    bed/background.wav + enh/dialogue.wav (or tts/dialogue.wav) -> out/dubbed.mp4, out/dialogue.wav
"""
from __future__ import annotations

import numpy as np

from dubcore import audio, hardware
from dubcore.worker import StepContext, Worker

SR = 48000


def step_ingest(ctx: StepContext) -> str:
    src = ctx.fetch(ctx.settings["input_key"])
    meta = audio.probe(src)
    full = float(meta["format"]["duration"])
    start = float(ctx.settings.get("start_s") or 0)
    dur = min(float(ctx.settings.get("dur_s") or full - start), full - start, ctx.w.cfg.max_clip_s)
    if dur <= 0:
        raise ValueError(f"start {start}s is past the end of the input ({full:.1f}s)")
    ctx.progress(0.1, f"input {full:.1f}s; cutting {start:.1f}s + {dur:.1f}s")
    clip = ctx.path("media/clip.mp4")
    threads = hardware.cpu_threads(ctx.w.hw)
    audio.run_ffmpeg("-ss", start, "-i", src, "-t", dur, "-map", "0:v:0?", "-map", "0:a:0", "-c:v", "libx264",
                     "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                     "-threads", threads, "-movflags", "+faststart", clip)
    ctx.progress(0.7, "extracting audio")
    wav = ctx.path("media/audio.wav")
    audio.run_ffmpeg("-i", clip, "-vn", "-ac", 2, "-ar", SR, "-c:a", "pcm_s16le", wav)
    real = len(audio.load(wav, 8000)) / 8000
    streams = audio.probe(clip).get("streams", [])
    info = {"source_duration_s": full, "start_s": start, "clip_s": round(real, 3),
            "video": next(({k: s.get(k) for k in ("codec_name", "width", "height", "r_frame_rate")}
                           for s in streams if s.get("codec_type") == "video"), None)}
    ctx.save("media/clip.mp4"); ctx.save("media/audio.wav"); ctx.save_json("media/meta.json", info)
    ctx.w.conn.execute("update jobs set clip_s=%s where id=%s", (round(real, 3), ctx.job_id))
    return f"clip {real:.1f}s" + (f" (cut from {full:.1f}s)" if real < full - 0.1 else "")


def step_mix(ctx: StepContext) -> str:
    n_clip = int(float(ctx.load_json("media/meta.json")["clip_s"]) * SR)
    bed = audio.fit_length(audio.load(ctx.fetch("bed/background.wav"), SR, 2), n_clip)
    dlg_key = "enh/dialogue.wav" if ctx.exists("enh/dialogue.wav") else "tts/dialogue.wav"
    d = audio.fit_length(audio.load(ctx.fetch(dlg_key), SR), n_clip)
    orig = audio.load(ctx.fetch("sep/vocals.wav"), SR)
    # the dub keeps its per-line loudness; as a whole it gets the level of the original dialogue (speech parts only)
    gain = 10 ** (float(ctx.settings.get("dialogue_gain_db") or 0) / 20)  # user balance: dub vs background
    d = d * audio.rms(orig, 1e-3) / max(audio.rms(d, 1e-3), 1e-6) * gain
    mix = bed + d[None]
    peak = float(np.abs(mix).max())
    mix *= min(1.0, 0.98 / max(peak, 1e-9))
    ctx.progress(0.5, f"dialogue from {dlg_key}; muxing")
    wav = audio.save(ctx.path("out/mix.wav"), mix, SR)
    audio.save(ctx.path("out/dialogue.wav"), d, SR)
    out = ctx.path("out/dubbed.mp4")
    audio.run_ffmpeg("-i", ctx.fetch("media/clip.mp4"), "-i", wav, "-map", "0:v:0?", "-map", "1:a", "-c:v", "copy",
                     "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out)
    ctx.save("out/dubbed.mp4"); ctx.save("out/dialogue.wav")
    return f"out/dubbed.mp4 ({dlg_key.split('/')[0]} dialogue)"


class MediaWorker(Worker):
    service = "media"
    steps = {"ingest": step_ingest, "mix": step_mix}

    heavy = False  # no ML here: does not take the machine's heavy-step slot

    def uses_torch(self) -> bool:
        return False

    def expected_kinds(self):
        return ("cpu",)


def main() -> None:
    MediaWorker().run()
