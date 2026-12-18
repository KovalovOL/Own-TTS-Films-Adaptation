import json
import os
import subprocess
import sys
from pathlib import Path


project = Path(__file__).resolve().parents[1]
engine = project / ".mimvox-source/engine/src/mimvox_engine"
model_dir = project / ".runtime/models/holos"


def call_worker(worker, arguments, request):
    process = subprocess.Popen(
        [sys.executable, "-I", str(worker), *arguments],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1"),
    )
    with process:
        try:
            for line in process.stdout:
                reply = json.loads(line)
                if reply.get("event") == "ready":
                    process.stdin.write(json.dumps({"id": 1, **request}) + "\n")
                    process.stdin.flush()
                if reply.get("id") == 1:
                    if not reply.get("ok"):
                        raise RuntimeError(reply)
                    return reply["result"]
                if reply.get("event") == "fatal":
                    raise RuntimeError(reply)
            raise RuntimeError(f"Worker stopped without a response: {worker.name}")
        finally:
            process.stdin.close()


device = sys.argv[1] if len(sys.argv) > 1 else "mps"
text_path = project / (sys.argv[2] if len(sys.argv) > 2 else "texts/test-uk.txt")
output = project / (sys.argv[3] if len(sys.argv) > 3 else "samples/01-holos-baseline/holos-raw.wav")
reference = project / (sys.argv[4] if len(sys.argv) > 4 else "data/actor/reference/reference.wav")
draft = model_dir.parent / f"{output.stem}-draft.wav"
text = text_path.read_text(encoding="utf-8")
worker = engine / "backends/holos_worker.py"
worker_arguments = ["--model-dir", str(model_dir), "--device", device]
if "--pool-reference" in sys.argv[5:]:
    worker_arguments = [str(worker), *worker_arguments]
    worker = Path(__file__).with_name("pool-holos-reference.py")
result = call_worker(
    worker,
    worker_arguments,
    {"op": "synth", "text": text, "ref": str(reference), "out": str(draft)},
)
print(json.dumps(result, ensure_ascii=False), flush=True)
marked = call_worker(
    engine / "watermark_worker.py",
    [],
    {"op": "mark", "path": str(draft), "comment": "AI-generated with Mimvox"},
)
draft.replace(output)
print(json.dumps({"output": str(output), **marked}, ensure_ascii=False))
