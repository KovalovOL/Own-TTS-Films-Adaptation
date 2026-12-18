"""Analyze service (torch 2.11 "label" environment).

analyze: sep/vocals.wav -> analysis/lines.json:
  lines:    one row per phrase of the original: exact start/end (Silero VAD, pauses >= 0.2 s split phrases),
            English words inside it (Whisper word timestamps), speaker cluster, pitch, emotion label, arousal,
            and emotion_auto (the label corrected by arousal: screams). A phrase without words is nonverbal
            (scream, sob, breath): the dub keeps the original sound there.
  speakers: S1, S2, ... from ECAPA voice embeddings (agglomerative clustering), gender by median pitch.
"""
from __future__ import annotations

import numpy as np

from dubcore import audio
from dubcore.hardware import ModelReq
from dubcore.worker import StepContext, Worker

from . import asr

ECAPA = ModelReq("ecapa", ("cuda", "mps", "cpu"), min_free_gb=0.5)
EMOTION2VEC = ModelReq("emotion2vec", ("cuda", "cpu"), min_free_gb=2, why_not={"mps": "FunASR runs on CUDA or CPU only"})
AROUSAL = ModelReq("arousal", ("cuda", "mps", "cpu"), min_free_gb=1.5)
SR = 16000
LIBRARY = ("neutral", "happy", "sad", "angry", "fearful", "disgusted", "surprised")


class Models:
    def __init__(self):
        self.vad = self.ecapa = self.e2v = self.aro = None

    def get_vad(self):
        if self.vad is None:
            from silero_vad import load_silero_vad
            self.vad = load_silero_vad()  # tiny, CPU
        return self.vad

    def get_ecapa(self, ctx):
        c = ctx.device(ECAPA)
        if self.ecapa is None:
            from speechbrain.inference.speaker import EncoderClassifier
            self.ecapa = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb",
                                                        savedir=str(ctx.w.cfg.cache_dir / "ecapa"), run_opts={"device": c.device})
        return self.ecapa, c.device

    def get_e2v(self, ctx):
        c = ctx.device(EMOTION2VEC)
        if self.e2v is None:
            from funasr import AutoModel
            from huggingface_hub import hf_hub_download
            hf_hub_download("emotion2vec/emotion2vec_plus_large", "model.pt")  # FunASR runs random weights without it
            self.e2v = AutoModel(model="emotion2vec/emotion2vec_plus_large", hub="hf", disable_update=True,
                                 device=c.device)
        return self.e2v

    def get_arousal(self, ctx):
        c = ctx.device(AROUSAL)
        if self.aro is None:
            import torch
            import torch.nn as nn
            from transformers import Wav2Vec2Processor
            from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel

            class Head(nn.Module):
                def __init__(self, cfg):
                    super().__init__()
                    self.dense = nn.Linear(cfg.hidden_size, cfg.hidden_size); self.dropout = nn.Dropout(cfg.final_dropout)
                    self.out_proj = nn.Linear(cfg.hidden_size, cfg.num_labels)

                def forward(self, x):
                    return self.out_proj(self.dropout(torch.tanh(self.dense(self.dropout(x)))))

            class EmotionModel(Wav2Vec2PreTrainedModel):
                def __init__(self, cfg):
                    super().__init__(cfg)
                    self.wav2vec2 = Wav2Vec2Model(cfg); self.classifier = Head(cfg); self.post_init()

                def forward(self, x):
                    return self.classifier(self.wav2vec2(x)[0].mean(dim=1))

            name = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"  # licence likely CC BY-NC-SA: research only
            self.aro = (Wav2Vec2Processor.from_pretrained(name), EmotionModel.from_pretrained(name).eval().to(c.device), c.device)
        return self.aro


def phrases(m: Models, v16: np.ndarray) -> list[tuple[float, float]]:
    import torch
    from silero_vad import get_speech_timestamps

    ts = get_speech_timestamps(torch.from_numpy(v16), m.get_vad(), sampling_rate=SR, threshold=0.4,
                               min_silence_duration_ms=200, min_speech_duration_ms=150, speech_pad_ms=40)
    return [(t["start"] / SR, t["end"] / SR) for t in ts]


def speakers(ctx, m: Models, lines: list[dict], v16: np.ndarray) -> dict:
    import torch
    from sklearn.cluster import AgglomerativeClustering

    enc, dev = m.get_ecapa(ctx)
    embs = []
    for r in lines:
        seg = v16[int(r["start"] * SR):int(r["end"] * SR)]
        seg = np.pad(seg, (0, max(0, SR // 2 - len(seg))))
        with torch.inference_mode():
            e = enc.encode_batch(torch.from_numpy(seg)[None].to(dev)).squeeze().cpu().numpy()
        embs.append(e / (np.linalg.norm(e) + 1e-9))
    embs = np.array(embs)
    long = [i for i, r in enumerate(lines) if r["dur"] >= 0.8] or list(range(len(lines)))
    forced = ctx.settings.get("num_speakers")
    if len(long) == 1:
        labels_long = np.zeros(1, int)
    elif forced:
        labels_long = AgglomerativeClustering(n_clusters=min(int(forced), len(long)), metric="cosine",
                                              linkage="average").fit_predict(embs[long])
    else:
        # Measured on the test film (emotional, noisy, separated speech): same-speaker phrase pairs average cosine
        # similarity 0.26, different speakers 0.06. Cut the tree between (distance 0.85), then repair over-splitting.
        thr = float(ctx.settings.get("speaker_threshold", 0.85))
        labels_long = AgglomerativeClustering(n_clusters=None, distance_threshold=thr, metric="cosine",
                                              linkage="average").fit_predict(embs[long])
    lab = np.zeros(len(lines), int)
    lab[long] = labels_long
    for i in range(len(lines)):  # short phrases: nearest centroid
        if i not in long:
            lab[i] = max(set(labels_long), key=lambda k: float(embs[i] @ _centroid(embs, lab, k, long)))
    if not forced:
        lab = _merge(embs, lab, lines)
    lab = {i: int(lab[i]) for i in range(len(lines))}
    # number speakers by first appearance
    order = []
    for i in range(len(lines)):
        if lab[i] not in order:
            order.append(lab[i])
    out = {}
    for n, k in enumerate(order, 1):
        sid = f"S{n}"
        idx = [i for i in range(len(lines)) if lab[i] == k]
        for i in idx:
            lines[i]["speaker"] = sid
        f0 = [lines[i]["f0_hz"] for i in idx if lines[i]["f0_hz"] == lines[i]["f0_hz"]]  # not nan
        med = float(np.median(f0)) if f0 else None
        out[sid] = {"lines": len(idx), "f0_hz": round(med, 1) if med else None,
                    "gender": "unknown" if med is None else "female" if med >= 165 else "male",
                    "seconds": round(sum(lines[i]["dur"] for i in idx), 1)}
    return out


def _centroid(embs, lab, k, among=None):
    idx = [i for i in (among if among is not None else range(len(lab))) if lab[i] == k]
    c = embs[idx].mean(0)
    return c / (np.linalg.norm(c) + 1e-9)


def _merge(embs, lab, lines, same=0.45, small_s=3.0, small_sim=0.2):
    """Merge clusters whose centroids are close (>= same); then fold clusters with < small_s seconds of speech into
    the nearest big one unless they are clearly another voice (centroid similarity < small_sim, e.g. a second
    character with one line)."""
    lab = lab.copy()
    while True:
        ks = sorted(set(lab))
        C = {k: _centroid(embs, lab, k) for k in ks}
        pairs = [(float(C[a] @ C[b]), a, b) for i, a in enumerate(ks) for b in ks[i + 1:]]
        best = max(pairs, default=None)
        if not best or best[0] < same:
            break
        lab[lab == best[2]] = best[1]
    secs = {k: sum(lines[i]["dur"] for i in range(len(lines)) if lab[i] == k) for k in set(lab)}
    big = [k for k in secs if secs[k] >= small_s]
    for k in [k for k in secs if secs[k] < small_s and big]:
        ck = _centroid(embs, lab, k)
        sim, to = max((float(ck @ _centroid(embs, lab, b)), b) for b in big)
        if sim >= small_sim:
            lab[lab == k] = to
    return lab


def auto_emotion(r: dict) -> str:
    emo = r.get("emotion", "neutral")
    if r.get("arousal", 0) >= 0.85 and emo in ("sad", "fearful", "angry"):
        emo = "fearful"  # screaming: the label model calls it sad
    return emo if emo in LIBRARY else "neutral"


def merge_runs(lines: list[dict], speakers: dict, max_gap: float = 1.2, max_dur: float = 12.0) -> list[dict]:
    """Join neighbouring phrases of one speaker with the same detected emotion into one line (one slot to translate
    and voice): VAD cuts speech at every breath, which gave the translator fragments like "and he" / "then this".
    Kept apart: a gap over max_gap seconds (another beat of the scene) or a joined line over max_dur.
    The original pieces stay in "parts"; ids are renumbered; per-speaker line counts are updated."""
    out: list[dict] = []
    for l in lines:
        p = out[-1] if out else None
        if (p and not p["nonverbal"] and not l["nonverbal"] and p.get("speaker") == l.get("speaker")
                and p.get("emotion_auto") == l.get("emotion_auto") and l["start"] - p["end"] <= max_gap
                and l["end"] - p["start"] <= max_dur):
            n = len(p["parts"])
            p["parts"].append({"start": l["start"], "end": l["end"], "en": l["en"]})
            for k in ("arousal", "dominance", "valence"):  # duration-weighted mean
                if k in p and k in l:
                    p[k] = round((p[k] * p["dur"] + l[k] * l["dur"]) / (p["dur"] + l["dur"]), 3)
            p["en"] = (p["en"] + " " + l["en"]).strip()
            p["end"] = l["end"]
            p["dur"] = round(p["end"] - p["start"], 2)
            p["merged"] = n + 1
            continue
        out.append(dict(l, parts=[{"start": l["start"], "end": l["end"], "en": l["en"]}]))
    for i, l in enumerate(out):
        l["id"] = f"line-{i:02d}"
    for sid, sp in speakers.items():
        sp["lines"] = sum(l.get("speaker") == sid for l in out)
    return out


def _drop(ctx, what: str) -> None:
    """Free a model as soon as its phase is done (unless DUB_KEEP_MODELS=1): this step uses four big models and
    holding them all at once pushed a 16 GB laptop into swap."""
    if ctx.w.keep_models:
        return
    if what == "asr":
        asr._cache.clear()
    else:
        setattr(ctx.w.m, what, None)
    import gc
    gc.collect()
    try:  # Linux: hand freed heap back to the OS, or the next model is loaded on top of the last one's memory
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def step_analyze(ctx: StepContext) -> str:
    import librosa
    import torch

    m: Models = ctx.w.m
    v16 = audio.load(ctx.fetch("sep/vocals.wav"), SR)
    backend = asr.get(ctx.settings.get("asr"))
    ctx.progress(0.05, f"ASR: {backend.name}")
    ws = backend.words(ctx, v16)
    ctx.save_json("analysis/words.json", ws)
    _drop(ctx, "asr")
    ctx.progress(0.35, f"{len(ws)} words; VAD phrases")
    spans = phrases(m, v16)
    if not spans:
        raise RuntimeError("no speech found in the dialogue stem")
    owner = [max(range(len(spans)), key=lambda i: min(spans[i][1], w["e"]) - max(spans[i][0], w["s"])) for w in ws]
    lines = []
    for i, (s, e) in enumerate(spans):
        inside = [w for w, o in zip(ws, owner) if o == i]
        seg = v16[int(s * SR):int(e * SR)]
        f0, voiced, _ = librosa.pyin(seg, fmin=60, fmax=600, sr=SR)
        f0 = f0[voiced] if voiced is not None and voiced.any() else np.array([np.nan])
        lines.append({"id": f"line-{i:02d}", "start": round(s, 2), "end": round(e, 2), "dur": round(e - s, 2),
                      "en": "".join(w["w"] for w in inside).strip(), "nonverbal": not inside,
                      "f0_hz": round(float(np.nanmedian(f0)), 1)})
    ctx.progress(0.45, f"{len(lines)} phrases; speakers")
    spk = speakers(ctx, m, lines, v16)
    _drop(ctx, "ecapa")

    ctx.progress(0.6, "emotion labels")
    e2v = m.get_e2v(ctx)
    for r in lines:
        seg = audio.save(ctx.path(f"segments/{r['id']}.wav"), v16[int(r["start"] * SR):int(r["end"] * SR)], SR)
        res = e2v.generate(str(seg), granularity="utterance", extract_embedding=False, disable_pbar=True)[0]
        scores = {l.split("/")[-1]: round(float(x), 3) for l, x in zip(res["labels"], res["scores"])}
        r["emotion_scores"] = scores
        r["emotion"] = max(scores, key=scores.get)
    _drop(ctx, "e2v")
    ctx.progress(0.8, "arousal")
    proc, model, dev = m.get_arousal(ctx)
    for r in lines:
        seg = v16[int(r["start"] * SR):int(r["end"] * SR)]
        x = proc(seg, sampling_rate=SR, return_tensors="pt").input_values.to(dev)
        with torch.inference_mode():
            aro, dom, val = model(x)[0].float().cpu().tolist()
        r.update(arousal=round(aro, 3), dominance=round(dom, 3), valence=round(val, 3))
        r["emotion_auto"] = auto_emotion(r)
    raw = len(lines)
    if ctx.settings.get("merge_lines", True):
        lines = merge_runs(lines, spk, float(ctx.settings.get("merge_max_gap_s", 1.2)),
                           float(ctx.settings.get("merge_max_dur_s", 12.0)))
    ctx.save_json("analysis/lines.json", {"lines": lines, "speakers": spk, "phrases_before_merge": raw})
    verbal = sum(not r["nonverbal"] for r in lines)
    return f"{len(lines)} lines from {raw} phrases ({verbal} with words), speakers: " + \
        ", ".join(f"{k} {v['gender']} {v['lines']}" for k, v in spk.items())


class AnalyzeWorker(Worker):
    service = "analyze"
    steps = {"analyze": step_analyze}

    def setup(self):
        self.m = Models()


def main() -> None:
    AnalyzeWorker().run()
