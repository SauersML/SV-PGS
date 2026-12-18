"""What a result says about the machine it was made on."""
import platform
import re
import subprocess
from pathlib import Path


def processor() -> str:
    """The processor's name. Only Linux on x86 tells the model; elsewhere it is the kind of processor."""
    known = Path("/proc/cpuinfo")
    named = re.search(r"^model name\s*:\s*(.*?)\s*$", known.read_text(), re.MULTILINE) if known.exists() else None
    return named[1] if named else platform.processor() or platform.machine()


def provenance() -> dict[str, str]:
    """What a result depends on beside its arguments: this checkout's commit, the Python version and the processor."""
    commit = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return {"commit": commit or "not a checkout", "python": platform.python_version(), "processor": processor()}


def peak_gb(start: bool = False) -> float:
    """This process's peak memory since the last call with ``start``, mapped files included."""
    if start:
        Path("/proc/self/clear_refs").write_text("5")
    return int(re.search(r"VmHWM:\s+(\d+)", Path("/proc/self/status").read_text())[1]) * 1024 / 1e9
