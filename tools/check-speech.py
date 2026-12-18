import math
import os
import sys
from pathlib import Path

import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor


model_dir = Path(os.environ.get("ASR_MODEL_DIR", Path(__file__).resolve().parents[1] / ".runtime/asr-uk"))
torch.set_num_threads(int(os.environ.get("TTS_THREADS", 7)))
processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_dir, local_files_only=True, dtype=torch.float32).eval()

for filename in sys.argv[1:]:
    audio, rate = sf.read(filename, dtype="float32")
    divisor = math.gcd(rate, 16000)
    audio = resample_poly(audio, 16000 // divisor, rate // divisor)
    transcription = []
    for start in range(0, len(audio), 30 * 16000):
        features = processor(
            audio[start : start + 30 * 16000],
            sampling_rate=16000,
            return_tensors="pt",
            return_attention_mask=True,
        )
        with torch.inference_mode():
            tokens = model.generate(**features, language="uk", task="transcribe")
        transcription.append(processor.batch_decode(tokens, skip_special_tokens=True)[0].strip())
    print(f"{Path(filename).name}: {' '.join(transcription)}", flush=True)
