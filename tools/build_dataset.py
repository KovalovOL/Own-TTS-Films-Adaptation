"""Build a labeled speech dataset of one speaker from long recordings.

  .runtime/label/bin/python -I tools/build_dataset.py data/actor
  .runtime/label/bin/python -I tools/build_dataset.py data/actor --labels-only   # re-run emotion models only
  .runtime/label/bin/python -I tools/build_dataset.py data/vitovska --speakers 2  # interviews: keep one speaker

--speakers N: split phrases by speaker (ECAPA windows clustered into N voices per recording); the target is the voice
with the most speech, or the one closest to <dir>/target.wav if that file exists. Rows get "speaker" (cluster id)
and "is_target".

Input:  <dir>/youtube/<id>.wav (original mix) and <dir>/vocals/<id>.wav (Demucs vocal stem)
Output: <dir>/segments/<id>_<nnn>.wav (24 kHz mono) and <dir>/metadata.jsonl, one line per segment:
  text (Whisper uk), speaker_sim (ECAPA cosine to the speaker centroid), music_leak (how much of the
  original mix was not voice), emotion + emotion_scores (emotion2vec+), arousal/valence/dominance
  (audeering wav2vec2 MSP-dim, 0..1), duplicate_of (same words already in another source).
"""
import difflib
import json
import os
import re
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
OPTS = sys.argv[1:]
SPEAKERS = int(OPTS[OPTS.index("--speakers") + 1]) if "--speakers" in OPTS else 0
ARGS = [a for i, a in enumerate(OPTS) if not a.startswith("--") and (i == 0 or OPTS[i - 1] != "--speakers")]
DATA = ROOT / (ARGS[0] if ARGS else "data/actor")
MODELS = ROOT / ".runtime/models"
SEG = DATA / "segments"
SEG.mkdir(exist_ok=True)
torch.set_num_threads(int(os.environ.get("TTS_THREADS", 7)))
MIN_S, MAX_S, OUT_SR = 2.0, 12.0, 24000
SPEAKER_MIN = 0.3  # below: another person (on the first batch: the ceremony hosts, by their transcripts)


def segments_from_vad(wav16):
    from silero_vad import get_speech_timestamps, load_silero_vad

    ts = get_speech_timestamps(torch.from_numpy(wav16), load_silero_vad(), sampling_rate=16000,
                               min_silence_duration_ms=250, speech_pad_ms=120, return_seconds=True)
    # merge into phrases: join pieces separated by short pauses, cut at MAX_S
    out = []
    for t in ts:
        if out and t["start"] - out[-1][1] < 0.45 and t["end"] - out[-1][0] <= MAX_S:
            out[-1][1] = t["end"]
        else:
            out.append([t["start"], t["end"]])
    final = []
    for s, e in out:
        while e - s > MAX_S:  # very long piece without pauses: hard split
            final.append([s, s + MAX_S * 0.8]); s += MAX_S * 0.8
        final.append([s, e])
    return [(s, e) for s, e in final if e - s >= MIN_S]


WIN, HOP = 1.5, 0.5  # speaker windows, seconds


def split_by_speaker(phrases, v16, ecapa, n_speakers, target_emb=None):
    """Cluster ECAPA windows of all phrases into n voices; cut phrases where the voice changes.
    Returns [(start, end, speaker, is_target)] and the target centroid."""
    from scipy.ndimage import median_filter
    from sklearn.cluster import KMeans

    wins = []  # (phrase index, start)
    for i, (s, e) in enumerate(phrases):
        t = s
        while t + WIN <= e + 1e-6:
            wins.append((i, t)); t += HOP
    X = []
    for b in range(0, len(wins), 64):
        batch = torch.stack([torch.from_numpy(v16[int(t * 16000):int(t * 16000) + int(WIN * 16000)]) for _, t in wins[b:b + 64]])
        with torch.inference_mode():
            X.append(ecapa.embed(batch).squeeze(1).numpy())
    X = np.concatenate(X); X /= np.linalg.norm(X, axis=1, keepdims=True)
    km = KMeans(n_speakers, n_init=10, random_state=0).fit(X)
    C = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    if target_emb is not None:
        target = int(np.argmax(C @ target_emb))
    else:
        target = int(np.bincount(km.labels_).argmax())
    out = []
    for i, (s, e) in enumerate(phrases):
        idx = [k for k, (j, _) in enumerate(wins) if j == i]
        if not idx:
            continue
        lab = median_filter(km.labels_[idx], size=3, mode="nearest")
        run = 0
        for k in range(1, len(idx) + 1):
            if k == len(idx) or lab[k] != lab[run]:
                a = s if run == 0 else wins[idx[run]][1] + HOP          # trim the window that straddles a change
                b = e if k == len(idx) else wins[idx[k - 1]][1] + WIN - HOP
                if b - a >= MIN_S:
                    out.append((a, b, int(lab[run]), int(lab[run]) == target))
                run = k
    return out, C[target]


def main():
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    asr_proc = AutoProcessor.from_pretrained(ROOT / ".runtime/asr-uk", local_files_only=True)
    asr = AutoModelForSpeechSeq2Seq.from_pretrained(ROOT / ".runtime/asr-uk", local_files_only=True, dtype=torch.float32).eval()
    from speechbrain.inference.speaker import EncoderClassifier

    # ECAPA on this torch build is ~30x slower on CPU than on the Mac GPU (measured: 42 s vs 1.3 s per 64 windows)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    ecapa = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", savedir=str(MODELS / "ecapa"),
                                           run_opts={"device": dev})
    ecapa.embed = lambda x: ecapa.encode_batch(x.to(dev)).cpu()

    rows = []
    for voc in sorted((DATA / "vocals").glob("*.wav")):
        sid = voc.stem
        v, sr = librosa.load(voc, sr=None, mono=True)
        mix, _ = librosa.load(DATA / "youtube" / f"{sid}.wav", sr=sr, mono=True)
        n = min(len(v), len(mix)); v, mix = v[:n], mix[:n]
        v16 = librosa.resample(v, orig_sr=sr, target_sr=16000)
        phrases = segments_from_vad(v16)
        if SPEAKERS:
            ref = DATA / "target.wav"
            temb = None
            if ref.exists():
                r16, _ = librosa.load(ref, sr=16000)
                with torch.inference_mode():
                    temb = ecapa.embed(torch.from_numpy(r16)[None]).squeeze().numpy()
                temb /= np.linalg.norm(temb)
            parts, _ = split_by_speaker(phrases, v16, ecapa, SPEAKERS, temb)
        else:
            parts = [(s, e, 0, True) for s, e in phrases]
        for k, (s, e, spk, is_target) in enumerate(parts):
            a, m = v[int(s * sr):int(e * sr)], mix[int(s * sr):int(e * sr)]
            leak = float(np.sqrt(np.mean((m - a) ** 2)) / (np.sqrt(np.mean(m ** 2)) + 1e-9))
            a16 = v16[int(s * 16000):int(e * 16000)]
            feats = asr_proc(a16, sampling_rate=16000, return_tensors="pt")
            with torch.inference_mode():
                tok = asr.generate(feats.input_features, language="uk", task="transcribe")
                emb = ecapa.embed(torch.from_numpy(a16)[None]).squeeze().numpy()
            text = asr_proc.batch_decode(tok, skip_special_tokens=True)[0].strip()
            out = librosa.resample(a, orig_sr=sr, target_sr=OUT_SR)
            out = out * (0.9 / max(1e-6, np.abs(out).max()))
            name = f"{sid}_{k:03}"
            sf.write(SEG / f"{name}.wav", out, OUT_SR, subtype="PCM_16")
            rows.append(dict(id=name, source=sid, speaker=spk, is_target=is_target,
                             start=round(s, 2), end=round(e, 2), dur=round(e - s, 2),
                             text=text, music_leak=round(leak, 3),
                             loudness_db=round(float(20 * np.log10(np.sqrt(np.mean(a ** 2)) + 1e-9)), 1), _emb=emb / np.linalg.norm(emb)))
        print(f"{sid}: {sum(r['source'] == sid for r in rows)} segments", flush=True)

    # speaker check: cosine to the centroid of the confident majority of the target speaker
    E = np.stack([r["_emb"] for r in rows])
    T = np.array([r["is_target"] for r in rows])
    c = E[T].mean(0); c /= np.linalg.norm(c)
    for _ in range(2):  # re-centre on the closest 70%
        sim = E @ c; keep = T & (sim >= np.quantile(sim[T], 0.3))
        c = E[keep].mean(0); c /= np.linalg.norm(c)
    for r, s in zip(rows, E @ c):
        r["speaker_sim"] = round(float(s), 3)

    # duplicates: same words in another (earlier) source -> keep the one with less music
    norm = lambda t: re.sub(r"[^\w ]", "", t.lower())
    rows.sort(key=lambda r: r["music_leak"])
    kept = []
    for r in rows:
        dup = next((k for k in kept if k["source"] != r["source"] and len(r["text"]) > 10 and
                    difflib.SequenceMatcher(None, norm(r["text"]), norm(k["text"])).ratio() > 0.8), None)
        r["duplicate_of"] = dup["id"] if dup else None
        r["usable"] = bool(not dup and r["is_target"] and r["speaker_sim"] >= SPEAKER_MIN)
        if not dup:
            kept.append(r)
    rows.sort(key=lambda r: r["id"])

    acoustic(rows)
    for step in (emotion2vec, dimensional):  # need model downloads; the dataset is still usable without them
        try:
            step(rows)
        except Exception as e:
            print(f"skipped {step.__name__}: {type(e).__name__}: {str(e)[:200]}", flush=True)
    with open(DATA / "metadata.jsonl", "w") as f:
        for r in rows:
            r.pop("_emb", None)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("rows", len(rows), "unique", sum(r["duplicate_of"] is None for r in rows))


def acoustic(rows):
    """Pitch level/spread, loudness and speaking rate: cheap, language-independent cues of arousal."""
    for r in rows:
        a, sr = librosa.load(SEG / f"{r['id']}.wav", sr=16000)
        f0, voiced, _ = librosa.pyin(a, fmin=60, fmax=400, sr=sr, frame_length=1024)
        f0 = f0[voiced] if voiced is not None else np.array([])
        letters = len(re.findall(r"[^\W\d_]", r["text"]))
        r.update(f0_hz=round(float(np.median(f0)), 1) if len(f0) else None,
                 f0_spread=round(float(np.std(np.log(f0))), 3) if len(f0) > 10 else None,
                 chars_per_s=round(letters / r["dur"], 1))


def emotion2vec(rows):
    from funasr import AutoModel
    from huggingface_hub import hf_hub_download

    # FunASR silently runs random weights when model.pt is missing: require the file first
    hf_hub_download("emotion2vec/emotion2vec_plus_large", "model.pt")
    model = AutoModel(model="emotion2vec/emotion2vec_plus_large", hub="hf", disable_update=True)
    for r in rows:
        res = model.generate(str(SEG / f"{r['id']}.wav"), granularity="utterance", extract_embedding=False)[0]
        labels = [l.split("/")[-1] for l in res["labels"]]
        scores = dict(zip(labels, [round(float(x), 3) for x in res["scores"]]))
        r["emotion_scores"] = scores
        r["emotion"] = max(scores, key=scores.get)


def dimensional(rows):
    import torch.nn as nn
    from transformers import Wav2Vec2Processor
    from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel

    class Head(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.dense = nn.Linear(c.hidden_size, c.hidden_size); self.dropout = nn.Dropout(c.final_dropout)
            self.out_proj = nn.Linear(c.hidden_size, c.num_labels)

        def forward(self, x):
            return self.out_proj(self.dropout(torch.tanh(self.dense(self.dropout(x)))))

    class EmotionModel(Wav2Vec2PreTrainedModel):
        def __init__(self, c):
            super().__init__(c)
            self.wav2vec2 = Wav2Vec2Model(c); self.classifier = Head(c); self.post_init()

        def forward(self, x):
            return self.classifier(self.wav2vec2(x)[0].mean(dim=1))

    name = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
    proc = Wav2Vec2Processor.from_pretrained(name); model = EmotionModel.from_pretrained(name).eval()
    for r in rows:
        a, _ = librosa.load(SEG / f"{r['id']}.wav", sr=16000)
        x = proc(a, sampling_rate=16000, return_tensors="pt").input_values
        with torch.inference_mode():
            aro, dom, val = model(x)[0].tolist()
        r.update(arousal=round(aro, 3), dominance=round(dom, 3), valence=round(val, 3))


def labels_only():
    path = DATA / "metadata.jsonl"
    rows = [json.loads(l) for l in open(path)]
    for step in (emotion2vec, dimensional):
        step(rows)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("labeled", len(rows))


if __name__ == "__main__":
    labels_only() if "--labels-only" in sys.argv else main()
