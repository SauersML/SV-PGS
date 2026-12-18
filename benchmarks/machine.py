"""What a result says about the machine it was made on."""
import platform
import re
from pathlib import Path


def processor() -> str:
    """The processor's name. Only Linux on x86 tells the model; elsewhere it is the kind of processor."""
    known = Path("/proc/cpuinfo")
    named = re.search(r"^model name\s*:\s*(.*?)\s*$", known.read_text(), re.MULTILINE) if known.exists() else None
    return named[1] if named else platform.processor() or platform.machine()


def peak_gb(start: bool = False) -> float:
    """This process's peak memory since the last call with ``start``."""
    if start:
        Path("/proc/self/clear_refs").write_text("5")
    return int(re.search(r"VmHWM:\s+(\d+)", Path("/proc/self/status").read_text())[1]) / 1e6
