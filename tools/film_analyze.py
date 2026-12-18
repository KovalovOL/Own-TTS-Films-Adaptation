"""Analyze an English film clip for dubbing (label env).

Usage: film_analyze.py data/film/nold
Needs <dir>/clip.wav and <dir>/sep/htdemucs/clip/vocals.wav (Demucs).
Writes <dir>/segments/*.wav and <dir>/lines.json: one row per phrase of the original with exact start/end
(Silero VAD on the vocal stem, pauses >= 0.2 s split phrases), the English words inside it (Whisper word timestamps,
cached in words.json), speaker guess (by pitch), emotion label and arousal/valence. A phrase with no words
(scream, sob, breath) is marked nonverbal: the mix keeps the original sound there, since it has no language.
"""
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

DIR = Path(sys.argv[1]).resolve()
sys.argv = [sys.argv[0], str(DIR)]  # build_dataset reads its data dir from argv
sys.path.insert(0, str(Path(__file__).parent))
import build_dataset as bd  # noqa: E402

WHISPER = "openai/whisper-large-v3-turbo"


def words(v16):
    cache = DIR / "words.json"
    if cache.exists():
        return json.loads(cache.read_text())
    from transformers import pipeline

    asr = pipeline("automatic-speech-recognition", model=WHISPER, dtype=torch.float32, device="cpu")  # word timestamps hang on MPS
    out = asr(v16.copy(), return_timestamps="word", generate_kwargs={"language": "en", "task": "transcribe"},
              chunk_length_s=30)
    ws = [dict(s=w["timestamp"][0], e=w["timestamp"][1] or w["timestamp"][0] + 0.3, w=w["text"]) for w in out["chunks"]]
    cache.write_text(json.dumps(ws, ensure_ascii=False, indent=0))
    return ws


def phrases(v16):
    from silero_vad import get_speech_timestamps, load_silero_vad

    ts = get_speech_timestamps(torch.from_numpy(v16), load_silero_vad(), sampling_rate=16000, threshold=0.4,
                               min_silence_duration_ms=200, min_speech_duration_ms=150, speech_pad_ms=40)
    return [(t["start"] / 16000, t["end"] / 16000) for t in ts]


def main():
    v16, _ = librosa.load(DIR / "sep/htdemucs/clip/vocals.wav", sr=16000)
    ws, spans = words(v16), phrases(v16)
    # Whisper word times are approximate: give each word to the phrase it overlaps most, else the nearest one
    owner = [max(range(len(spans)), key=lambda i: min(spans[i][1], w["e"]) - max(spans[i][0], w["s"])) for w in ws]
    lines = []
    for i, (s, e) in enumerate(spans):
        inside = [w for w, o in zip(ws, owner) if o == i]
        lines.append(dict(start=round(s, 2), end=round(e, 2), en="".join(w["w"] for w in inside).strip(),
                          nonverbal=not inside))

    bd.SEG.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(lines):
        r["id"] = f"line-{i:02d}"
        seg = v16[int(r["start"] * 16000):int(r["end"] * 16000)]
        sf.write(bd.SEG / f"{r['id']}.wav", seg, 16000)
        f0, voiced, _ = librosa.pyin(seg, fmin=60, fmax=600, sr=16000)
        f0 = f0[voiced] if voiced.any() else np.array([np.nan])
        r["f0_hz"] = round(float(np.nanmedian(f0)), 1)
        r["speaker"] = "female" if r["f0_hz"] >= 165 else "male"  # crude, fine for one woman + one man
        r["dur"] = round(r["end"] - r["start"], 2)

    for step in (bd.emotion2vec, bd.dimensional):
        step(lines)
    json.dump(lines, open(DIR / "lines.json", "w"), ensure_ascii=False, indent=1)
    for r in lines:
        print(f"{r['id']} {r['start']:6.2f}-{r['end']:6.2f} ({r['dur']:4.2f}s) {r['speaker']:6} {r['f0_hz']:5.0f}Hz "
              f"{r['emotion']:9} aro={r['arousal']:.2f} | {r['en']}")


if __name__ == "__main__":
    main()
