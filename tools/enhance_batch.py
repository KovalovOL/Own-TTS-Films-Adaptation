import sys, types
class _M(types.ModuleType):
    def __getattr__(self, n):
        if n.startswith("__"): raise AttributeError(n)
        return type(n, (), {"__init__": lambda s,*a,**k: None})
for n in ["deepspeed","deepspeed.accelerator","deepspeed.runtime","deepspeed.runtime.engine","deepspeed.runtime.utils","deepspeed.utils"]:
    m=_M(n); m.__path__=[]; sys.modules[n]=m
sys.modules["deepspeed.accelerator"].get_accelerator=lambda: None
from pathlib import Path
import os, torch, torchaudio
torch.set_num_threads(int(os.environ.get("TTS_THREADS", 7)))
from resemble_enhance.enhancer.inference import enhance
RD = Path(__file__).resolve().parents[1] / ".runtime/models/resemble-enhance/enhancer_stage2"
for src in sys.argv[1:]:
    src = Path(src); w, sr = torchaudio.load(str(src)); w = w.mean(0)
    o, r = enhance(w, sr, "cpu", nfe=64, solver="midpoint", lambd=0.5, tau=0.5, run_dir=RD)
    out = src.parent / "enhanced" / src.name; out.parent.mkdir(exist_ok=True)
    torchaudio.save(str(out), o[None], r); print(out.name, flush=True)
