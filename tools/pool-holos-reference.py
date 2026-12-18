import runpy
import sys

import torch
from holos import models


class PooledVoiceEncoder(models.VoiceEncoder):
    @torch.inference_mode()
    def encode(self, audio_path):
        mel = self.preprocess_audio(audio_path)
        frames_per_window = 15 * 24000 // self.to_mel.hop_length
        windows = mel.split(frames_per_window, dim=-1)
        voice_encodings = [super(PooledVoiceEncoder, self).forward(window) for window in windows]
        print(f"[holos] pooled voice encodings from {len(windows)} windows", file=sys.stderr, flush=True)
        return torch.stack(voice_encodings).mean(dim=0)


models.VoiceEncoder = PooledVoiceEncoder
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
