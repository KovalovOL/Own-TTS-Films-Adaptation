"""Give the film its ambience back (enhance env).

  tools/heavy.sh .runtime/enhance/bin/python tools/split_room_tone.py data/film/nold

Demucs is a music model: its "vocals" stem takes the dialogue *and* breaths, room tone, rustle and reverb, so the
"no_vocals" stem is almost silent between lines. DeepFilterNet3 (MIT) splits the vocals stem into clean speech and
the rest; the rest (vocals - clean speech) goes back into the background:
  sep/room/speech.wav      clean dialogue (used for timing/loudness only; replaced by the dub)
  sep/room/residual.wav    what DeepFilterNet removed from the vocals stem: room tone, breaths, noise, reverb tail
  sep/room/background.wav  the bed for the dub, stereo 44.1 kHz: Demucs no_vocals + residual between phrases
                           + room-tone fill under phrases
The residual still carries intelligible English inside phrases (Whisper reads it), so it is used only between the
phrases of lines.json (50 ms fades). Under each phrase a room-tone fill takes its place: noise with the average
spectrum of the quietest between-phrase residual, the way dubbing mixers fill room tone.
Needs lines.json (film_analyze.py).

If sep/bandit/ exists (separate_cinematic.py, Bandit v2 speech/music/sfx), its music+sfx is the better bed: it keeps
effects and room sound *under* the lines too. But Bandit files screams (and some whispers) under sfx, so in any
phrase where its background is not >= 10 dB below its speech the room-tone version is used instead
(on the test clip: the screams, which Whisper reads clearly from Bandit's sfx stem).
"""
import json
import os, sys
from pathlib import Path

import librosa, numpy as np, soundfile as sf, torch
from df.enhance import enhance, init_df

torch.set_num_threads(int(os.environ.get("TTS_THREADS", 7)))
D = Path(sys.argv[1]); SEP = D / "sep/htdemucs/clip"; OUT = D / "sep/room"; OUT.mkdir(parents=True, exist_ok=True)
model, state, _ = init_df()
fs = state.sr()  # 48 kHz
v, _ = librosa.load(SEP / "vocals.wav", sr=fs, mono=True)
with torch.inference_mode():
    speech = enhance(model, state, torch.from_numpy(v)[None], pad=True)[0].numpy()
speech = speech[:len(v)]
residual = v - speech
sf.write(OUT / "speech.wav", speech, fs); sf.write(OUT / "residual.wav", residual, fs)

bed, sr = librosa.load(SEP / "no_vocals.wav", sr=44100, mono=False)
res = librosa.resample(residual, orig_sr=fs, target_sr=44100)
n = bed.shape[1]; res = np.pad(res, (0, max(0, n - len(res))))[:n]

inside = np.zeros(n, np.float32)
for l in json.loads((D / "lines.json").read_text()):
    inside[int(l["start"] * 44100):int(l["end"] * 44100)] = 1
f = int(0.05 * 44100); inside = np.convolve(inside, np.ones(f) / f, mode="same")  # 50 ms fades

# room tone: average magnitude spectrum of the quietest half of the between-phrase residual, random phase
S = librosa.stft(res, n_fft=2048, hop_length=512)
frame_out = inside[::512][:S.shape[1]] < 0.01
mag = np.abs(S[:, frame_out]); quiet = mag.sum(0) <= np.median(mag.sum(0))
tone_mag = mag[:, quiet].mean(1, keepdims=True)
rng = np.random.default_rng(0)
tone = librosa.istft(tone_mag * np.exp(2j * np.pi * rng.random((S.shape[0], S.shape[1]))), hop_length=512, length=n)

background = bed + (res * (1 - inside) + tone * inside)[None]

BANDIT = D / "sep/bandit"
if (BANDIT / "background.wav").exists():
    db = lambda a: 20 * np.log10(np.sqrt(np.mean(a ** 2)) + 1e-9)
    bb, _ = librosa.load(BANDIT / "background.wav", sr=44100, mono=True)
    bs, _ = librosa.load(BANDIT / "speech.wav", sr=44100, mono=True)
    bb, bs = (np.pad(a, (0, max(0, n - len(a))))[:n] for a in (bb, bs))
    leaky = np.zeros(n, np.float32); flagged = []
    for l in json.loads((D / "lines.json").read_text()):
        a, b = int(l["start"] * 44100), int(l["end"] * 44100)
        if db(bb[a:b]) - db(bs[a:b]) > -10:
            leaky[a:b] = 1; flagged.append(l["id"])
    leaky = np.convolve(leaky, np.ones(f) / f, mode="same")
    background = background * leaky[None] + np.repeat(bb[None], background.shape[0], 0) * (1 - leaky)[None]
    print("Bandit bed; room tone in", ", ".join(flagged))
sf.write(OUT / "background.wav", background.T, 44100)
print("wrote", OUT)
