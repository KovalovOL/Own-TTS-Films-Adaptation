"""Mix dubbed dialogue over the film's music/effects stem and mux with the video (any env with librosa).

  .runtime/label/bin/python tools/film_mix.py data/film/nold

For each <dir>/dub/enhanced/dialogue-<mode>.wav (falls back to dub/dialogue-<mode>.wav) writes
<dir>/dub/dubbed-<mode>.mp4. The dialogue keeps its per-line loudness and is scaled as a whole to the level of the
original vocal stem.
"""
import subprocess, sys
from pathlib import Path
import librosa, numpy as np, soundfile as sf

P = Path(__file__).resolve().parents[1]; DIR = P / sys.argv[1]; DUB = DIR / "dub"
FF = P / ".venv/bin/ffmpeg"; SR = 44100
room = DIR / "sep/room/background.wav"  # split_room_tone.py: ambience restored; else the plain Demucs stem
bed, _ = librosa.load(room if room.exists() else DIR / "sep/htdemucs/clip/no_vocals.wav", sr=SR, mono=False)
orig, _ = librosa.load(DIR / "sep/htdemucs/clip/vocals.wav", sr=SR)
rms = lambda a: float(np.sqrt(np.mean(a[np.abs(a) > 1e-3] ** 2)))  # speech parts only

for src in sorted(DUB.glob("dialogue-*.wav")):
    enh = DUB / "enhanced" / src.name
    d, _ = librosa.load(enh if enh.exists() else src, sr=SR)
    d = np.pad(d, (0, max(0, bed.shape[1] - len(d))))[:bed.shape[1]] * rms(orig) / rms(d)
    mix = bed + d[None]
    mix *= min(1.0, 0.98 / np.abs(mix).max())
    wav = DUB / f"dubbed-{src.stem.split('-', 1)[1]}.wav"; sf.write(wav, mix.T, SR)
    out = wav.with_suffix(".mp4")
    subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-y", "-i", DIR / "clip.mp4", "-i", wav, "-map", "0:v",
                    "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", out], check=True)
    wav.unlink(); print(out.relative_to(P))
