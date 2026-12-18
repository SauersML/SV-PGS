"""Every kernel of ``sv_pgs/cuda`` compiled to machine code for each generation of cards. NVIDIA's compiler needs no card for it, so a kernel that
doesn't compile shows on any Linux machine."""

from __future__ import annotations

import ctypes
from importlib.resources import files
from types import SimpleNamespace

import pytest

from sv_pgs import cuda
from sv_pgs.compute_budget import _load_cuda_wheels

CARDS = {60: "P100", 70: "V100", 80: "A100", 90: "H100"}
# The numbers each file is compiled for: a fit's smallest and largest.
CONSTANTS: dict[str, list[dict[str, int]]] = {
    "chain": [dict(WIDTH=1024, STRETCHES=1, NODES=136), dict(WIDTH=256, STRETCHES=8, NODES=1)],
    "codes": [{}],
    "curve": [dict(COVARIATES=1), dict(COVARIATES=40)],
    "direct": [dict(COLUMNS=1, COVARIATES=1), dict(COLUMNS=8, COVARIATES=40)],
    "draw": [dict(WIDTH=1024, NODES=136, ACTING=0, NUMBERS=0, SIZES=0), dict(WIDTH=1024, NODES=136, ACTING=1, NUMBERS=4, SIZES=0), dict(WIDTH=256, NODES=1, ACTING=0, NUMBERS=0, SIZES=0),
        dict(WIDTH=1024, NODES=20, ACTING=1, NUMBERS=4, SIZES=32), dict(WIDTH=1024, NODES=136, ACTING=0, NUMBERS=0, SIZES=96)],
    "genotypes": [dict(COVARIATES=1), dict(COVARIATES=40)],
    "log_odds": [dict(COVARIATES=1), dict(COVARIATES=40)],
    "law": [dict(LAWS=4, NUMBERS=4, COLUMNS=1, PARTS=1), dict(LAWS=4, NUMBERS=4, COLUMNS=40, PARTS=6)],
    "spread": [dict(COVARIATES=1), dict(COVARIATES=40)],
    "tables": [dict(WIDTH=1024, COVARIATES=1), dict(WIDTH=256, COVARIATES=40)],
    "yes_no": [dict(SIZES=64, NODES=136, ACTING=0, NUMBERS=0), dict(SIZES=32, NODES=20, ACTING=1, NUMBERS=4)],
}


def _errors(source: str, options: list[str]) -> str:
    """What NVIDIA's compiler says against ``source``; nothing where it compiles."""
    nvrtc, program, size = ctypes.CDLL("libnvrtc.so.12"), ctypes.c_void_p(), ctypes.c_size_t()
    given = (ctypes.c_char_p * len(options))(*(option.encode() for option in options))
    nvrtc.nvrtcCreateProgram(ctypes.byref(program), source.encode(), b"kernels.cu", 0, None, None)
    failed = nvrtc.nvrtcCompileProgram(program, len(options), given)
    nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
    said = ctypes.create_string_buffer(size.value)
    nvrtc.nvrtcGetProgramLog(program, said)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(program))
    return said.value.decode() if failed else ""


@pytest.mark.parametrize("card", CARDS, ids=CARDS.values())
@pytest.mark.parametrize("file", CONSTANTS)
def test_every_kernel_of_a_card_compiles_without_a_card(monkeypatch: pytest.MonkeyPatch, file: str, card: int) -> None:
    _load_cuda_wheels()
    try:
        ctypes.CDLL("libnvrtc.so.12")
    except OSError:
        pytest.skip("NVIDIA's compiler is not installed (nvidia-cuda-nvrtc-cu12, which the dev group brings on Linux)")
    # ``kernel`` puts the text and the options together as for a card; the stand-in for CuPy only compiles them, for ``card``.
    stand_in = SimpleNamespace(
        cuda=SimpleNamespace(Device=lambda: SimpleNamespace(id=card)), RawKernel=lambda source, _name, options: _errors(source, [*options, f"-arch=sm_{card}"]),
    )
    monkeypatch.setattr(cuda, "_try_import_cupy", lambda: stand_in)
    monkeypatch.setattr(cuda, "_KERNELS", {})
    for constants in CONSTANTS[file]:
        assert cuda.kernel(file, "all of them", **constants) == ""


def test_no_file_of_kernels_is_left_out() -> None:
    assert {path.name for path in files(cuda).iterdir() if path.name.endswith(".cu")} == {f"{file}.cu" for file in CONSTANTS}
