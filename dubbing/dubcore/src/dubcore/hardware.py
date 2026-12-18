"""What hardware is there, and which device should a model run on.

Every worker calls `probe()` at start (the result is shown on the monitor page) and `choose(req)` once per model.
Rules, in order:
  1. DUB_DEVICE_<TASK> or DUB_DEVICE (cuda, cuda:1, mps, cpu) forces a device; an unavailable forced device is an error.
  2. Otherwise the first device of req.devices that exists and has enough free memory.
  3. CPU is the last resort and is always allowed.
Load limits (the laptop must stay usable): CPU threads = DUB_CPU_SHARE (default 0.8) of the physical cores, and on
Apple silicon at most P-cores - 1; CUDA memory fraction = DUB_GPU_SHARE (default 0.8); MPS memory cap DUB_MPS_SHARE
(default 0.5 of RAM, set before torch is imported). One heavy step per machine at a time: see worker.Worker.
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass, field

GB = 1024 ** 3


@dataclass
class Accelerator:
    kind: str            # cuda | mps
    index: int
    name: str
    total_gb: float
    free_gb: float | None  # None: unknown (MPS shares system RAM)


@dataclass
class Hardware:
    host: str
    os: str
    arch: str
    cpu_name: str
    cpu_physical: int
    cpu_logical: int
    cpu_performance: int | None   # Apple silicon P-cores
    ram_gb: float
    ram_free_gb: float | None
    in_container: bool
    torch: str | None
    accelerators: list[Accelerator] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        acc = ", ".join(f"{a.kind}:{a.index} {a.name} {a.total_gb:.0f}GB" for a in self.accelerators) or "no GPU"
        return f"{self.cpu_name} ({self.cpu_physical} cores), RAM {self.ram_gb:.0f}GB, {acc}"


@dataclass
class ModelReq:
    """What a model can run on, in order of preference, and how much accelerator memory it needs."""
    task: str                                # e.g. "whisper", "holos"; used for DUB_DEVICE_<TASK>
    devices: tuple[str, ...] = ("cuda", "mps", "cpu")
    min_free_gb: float = 1.0
    why_not: dict[str, str] = field(default_factory=dict)  # device -> reason it is excluded (shown in logs)


@dataclass
class Choice:
    device: str          # torch device string: cuda:0 | mps | cpu
    kind: str            # cuda | mps | cpu
    reason: str


def _sysctl(name: str) -> str | None:
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=2).stdout.strip() or None
    except Exception:
        return None


def _meminfo() -> tuple[float, float | None]:
    if os.path.exists("/proc/meminfo"):
        info = {}
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            info[k] = int(v.split()[0]) * 1024
        total = info.get("MemTotal", 0)
        # a container sees the host's meminfo: the cgroup limit is the real one
        for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
            try:
                lim = open(p).read().strip()
                if lim.isdigit() and int(lim) < total:
                    total = int(lim)
            except OSError:
                pass
        return total / GB, info.get("MemAvailable", 0) / GB
    total = _sysctl("hw.memsize")
    free = None
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=2).stdout
        page = int(out.split("page size of ")[1].split()[0])
        pages = {l.split(":")[0]: int(l.split(":")[1].strip(" .")) for l in out.splitlines()[1:] if ":" in l}
        free = (pages.get("Pages free", 0) + pages.get("Pages inactive", 0) + pages.get("Pages speculative", 0)) * page / GB
    except Exception:
        pass
    return (int(total) / GB if total else 0.0), free


def _cpu() -> tuple[str, int, int, int | None]:
    logical = os.cpu_count() or 1
    if platform.system() == "Darwin":
        name = _sysctl("machdep.cpu.brand_string") or platform.processor()
        phys = int(_sysctl("hw.physicalcpu") or logical)
        perf = _sysctl("hw.perflevel0.physicalcpu")
        return name, phys, logical, int(perf) if perf else None
    name = platform.processor() or platform.machine()
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                name = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    try:  # cgroup CPU quota inside a container
        q, p = open("/sys/fs/cgroup/cpu.max").read().split()
        if q != "max":
            logical = max(1, int(int(q) / int(p)))
    except (OSError, ValueError):
        pass
    return name, logical, logical, None


def _nvidia_smi() -> list[Accelerator]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return []
    accs = []
    for line in out.strip().splitlines():
        i, name, total, free = [x.strip() for x in line.split(",")]
        accs.append(Accelerator("cuda", int(i), name, int(total) / 1024, int(free) / 1024))
    return accs


def probe(with_torch: bool = True) -> Hardware:
    """Describe this machine. Imports torch only if it is installed and with_torch is set."""
    ram, ram_free = _meminfo()
    name, phys, logical, perf = _cpu()
    hw = Hardware(host=platform.node(), os=f"{platform.system()} {platform.release()}", arch=platform.machine(),
                  cpu_name=name, cpu_physical=phys, cpu_logical=logical, cpu_performance=perf,
                  ram_gb=round(ram, 1), ram_free_gb=round(ram_free, 1) if ram_free is not None else None,
                  in_container=os.path.exists("/.dockerenv") or bool(os.environ.get("DUB_IN_CONTAINER")), torch=None)
    torch = None
    if with_torch:
        try:
            prepare_torch_env()
            import torch  # noqa: F811
            hw.torch = torch.__version__
        except ImportError:
            torch = None
    if torch is not None and torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            hw.accelerators.append(Accelerator("cuda", i, torch.cuda.get_device_name(i), round(total / GB, 1), round(free / GB, 1)))
    else:
        hw.accelerators += _nvidia_smi()
        if hw.accelerators and torch is not None:
            hw.notes.append("nvidia-smi sees a GPU but this torch build has no CUDA")
    if torch is not None and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        hw.accelerators.append(Accelerator("mps", 0, f"Apple GPU ({name})", round(ram, 1), None))
    if hw.in_container and platform.system() == "Linux" and not any(a.kind == "cuda" for a in hw.accelerators):
        hw.notes.append("container without GPU access: CPU only (Docker on macOS cannot use the Apple GPU)")
    return hw


def prepare_torch_env() -> None:
    """Limits that must be set before torch is imported."""
    # MPS shares system RAM with everything else on the Mac: cap it lower than a dedicated GPU (DUB_MPS_SHARE)
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", os.environ.get("DUB_MPS_SHARE", "0.5"))
    os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", str(round(float(os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"]) * 0.75, 2)))
    n = str(cpu_threads())
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, n)


def cpu_threads(hw: Hardware | None = None) -> int:
    if os.environ.get("DUB_CPU_THREADS"):
        return max(1, int(os.environ["DUB_CPU_THREADS"]))
    share = float(os.environ.get("DUB_CPU_SHARE", "0.8"))
    _, phys, _, perf = (None, hw.cpu_physical, None, hw.cpu_performance) if hw is not None else _cpu()
    n = max(1, int(phys * share))
    if perf:
        # Apple silicon: torch's thread pool waits on its slowest thread; with threads on efficiency cores a large
        # matmul can stall (measured on M4: Whisper on CPU hangs with 8 threads, 12 s with 4). Use P-cores only,
        # minus one so the desktop stays responsive.
        n = min(n, max(1, perf - 1))
    return n


def apply_limits(hw: Hardware) -> None:
    """Apply CPU-thread and GPU-memory limits to the already imported torch."""
    try:
        import torch
    except ImportError:
        return
    n = cpu_threads(hw)
    torch.set_num_threads(n)
    try:  # inter-op pool: parallel branches of a graph (TorchScript models such as Sidon use it); default = all cores
        torch.set_num_interop_threads(max(1, min(2, n)))
    except RuntimeError:
        pass  # already started in this process
    share = float(os.environ.get("DUB_GPU_SHARE", "0.8"))
    for a in hw.accelerators:
        if a.kind == "cuda":
            torch.cuda.set_per_process_memory_fraction(share, a.index)


def choose(req: ModelReq, hw: Hardware) -> Choice:
    forced = os.environ.get(f"DUB_DEVICE_{req.task.upper()}") or os.environ.get("DUB_DEVICE")
    have = {a.kind for a in hw.accelerators} | {"cpu"}
    if forced:
        kind = forced.split(":")[0]
        if kind not in have:
            raise RuntimeError(f"{req.task}: device {forced} is forced but not available here ({hw.summary()})")
        if kind not in req.devices:
            raise RuntimeError(f"{req.task}: device {forced} is forced but the model does not support it "
                               f"({req.why_not.get(kind, 'supported: ' + ', '.join(req.devices))})")
        return Choice(forced if kind != "cuda" or ":" in forced else "cuda:0", kind, "forced by environment")
    skipped = []
    for kind in req.devices:
        if kind == "cpu":
            excluded = [f"{k}: {req.why_not.get(k, 'not supported by this model')}"
                        for k in ("cuda", "mps") if k in have and k not in req.devices]
            why = "; ".join(skipped + excluded)
            return Choice("cpu", "cpu", why if why else "no GPU on this machine")
        accs = [a for a in hw.accelerators if a.kind == kind]
        if not accs:
            continue
        best = max(accs, key=lambda a: a.free_gb if a.free_gb is not None else a.total_gb)
        free = best.free_gb if best.free_gb is not None else best.total_gb * 0.5
        if free < req.min_free_gb:
            skipped.append(f"{kind}:{best.index} has {free:.1f}GB free, needs {req.min_free_gb}GB")
            continue
        return Choice(f"cuda:{best.index}" if kind == "cuda" else kind, kind, f"{best.name}, {free:.1f}GB free")
    missing = [k for k in ("cuda", "mps") if k not in req.devices and k in have]
    note = "; ".join(f"{k}: {req.why_not.get(k, 'not supported by this model')}" for k in missing)
    return Choice("cpu", "cpu", "only CPU supported" + (f" ({note})" if note else ""))
