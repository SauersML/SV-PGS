"""What each workspace step and each restart unit holds on synthetic inputs, against what its version held when recorded.

A key holds a version and no source (``all_of_us.run.STEP_VERSIONS``, ``stage2_wiring.UNIT_VERSIONS``), so a step or
unit that came out otherwise under the same version would have an earlier run's read as its own. ``python -m
tests.test_step_outputs`` records them again; its difference then shows which arrays the raised versions changed. The
measurement model is the real one; the fit step's is the tests' stand-in, whose models the later steps read. The run is of
popped batches, and the store of plain ones is held beside it. The units are a fit's up to its engine on the band route, on
the CPU: a block's prepared codes, which only a device's fit keeps, are not among them."""

from __future__ import annotations

import dataclasses
import gc
import gzip
import hashlib
import json
import re
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from all_of_us.config import WorkspaceConfig, workspace_bindings
from all_of_us.pipeline import run_pipeline
from all_of_us.run import COMPLETE_FILE, KEY_FILE, STEP_NAMES, STEP_VERSIONS
from sv_pgs import stage2_wiring
from sv_pgs.config import TraitType
from sv_pgs.dosage_store import CodeArray, open_column
from sv_pgs.fit_model import FitRequest, fit
from sv_pgs.stage2_wiring import UNIT_VERSIONS
from sv_pgs.units import RECORD
from tests.test_full_data_fit import _store
from tests.test_genotype_statistics import _cpu_budget
from tests.test_workspace_pipeline import BUDGET, _Recorder, _bindings, make_workspace
from tests.test_workspace_plain_vcf import split_glimpse2

RECORDED = Path(__file__).parent / "data/step_outputs.json"
MEASUREMENT = (
    "calibration_moments", "concatenate_calibration_moments", "calibration_pairs", "fit_measurement_model", "pooled_measurement_model", "load_measurement_model",
)


def _arrays(directory: Path, of_the_run: Sequence[str]) -> Iterator[tuple[str, np.ndarray]]:
    """Every array under a step's output, a text file as its words without those ``of_the_run`` (its directory, its keys, and
    the digests of its floats, which another processor rounds otherwise);
    not the stand-in's models (``model.pickle``), nor the ``batches`` the step's own files are made from."""
    for path in sorted(path for path in directory.rglob("*") if path.is_file()):
        name = path.relative_to(directory).as_posix()
        if name.startswith("batches/"):
            continue
        if path.name == "zarr.json":
            shape = json.loads(path.read_text()).get("shape", ())
            if len(shape) == 2:
                codes = np.empty(shape, dtype=np.uint8)
                stored = CodeArray(path.parent)
                stored.read_rows_into(0, shape[0], codes)
                stored.close()
                yield name.removesuffix("/zarr.json"), codes
            elif shape:
                yield name.removesuffix("/zarr.json"), np.asarray(open_column(path.parent)[0])
        elif path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as arrays:
                yield from ((f"{name}:{key}", arrays[key]) for key in arrays.files)
        elif path.suffix == ".npy":
            yield name, np.load(path, allow_pickle=False)
        elif path.suffix in (".f32", ".f64"):
            yield name, np.fromfile(path, dtype={".f32": np.float32, ".f64": np.float64}[path.suffix])
        elif name not in (COMPLETE_FILE, KEY_FILE) and path.name != "model.pickle" and "/c/" not in name:
            text = (gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()).decode()
            if path.name == RECORD:
                text = json.dumps(json.loads(text)["values"], sort_keys=True)
            for word in of_the_run:
                text = text.replace(word, "")
            yield name, np.array(re.split(r"[\s,:\"'\[\]{}()]+", text))


def _described(array: np.ndarray) -> list[Any]:
    """An array's exact part as a digest, and its finite floating-point values' sum of magnitudes and a weighted sum."""
    flat = array.ravel()
    if array.dtype.kind == "U":
        number = np.array([bool(re.fullmatch(r"-?\d+(\.\d*(e[+-]?\d+)?|e[+-]?\d+)", word)) for word in flat], dtype=bool)
        exact, values = "\0".join(np.where(number, "", flat).tolist()).encode(), flat[number].astype(np.float64)
    elif array.dtype.kind == "f":
        finite = np.isfinite(flat)
        exact, values = np.where(finite, np.zeros((), dtype=array.dtype), flat).tobytes(), np.where(finite, flat, 0.0).astype(np.float64)
    else:
        exact, values = flat.tobytes(), np.zeros(0)
    sums = (np.abs(values).sum(), values @ np.sin(np.arange(1, values.size + 1))) if values.size else ()
    return [hashlib.sha256(f"{array.dtype.kind}{array.shape}".encode() + exact).hexdigest()[:12], *(float(f"{value:.9g}") for value in sums)]


def _outputs(directory: Path) -> dict[str, dict[str, list[Any]]]:
    with pytest.MonkeyPatch.context() as patch:
        synthetic, client = make_workspace(directory, patch)
        config = WorkspaceConfig.from_mapping({**synthetic.raw, "direct_sv": {"gatksv_calls": synthetic.gatksv_pattern}})
        real = workspace_bindings()
        bindings = dataclasses.replace(_bindings(_Recorder(), client), **{name: getattr(real, name) for name in MEASUREMENT})
        run_pipeline(config, bindings, BUDGET)
        plain = WorkspaceConfig.from_mapping({**split_glimpse2(synthetic).raw, "run_directory": str(directory / "plain")})
        run_pipeline(plain, _bindings(_Recorder(), client), BUDGET, through="store")
    made = {**{step: config.run_directory / step for step in STEP_NAMES}, "store of plain_batches": plain.run_directory / "store"}
    values = json.loads(next((config.run_directory / "fit/models").glob(f"*/*/{RECORD}")).read_text())["values"]
    of_the_run = [str(directory), *((output / KEY_FILE).read_text() for output in made.values()), *values["offset_digests"].values()]
    return {name: {part: _described(array) for part, array in _arrays(output, of_the_run)} for name, output in made.items()}


def _units(directory: Path) -> dict[str, dict[str, list[Any]]]:
    store, covariate, targets, _genetic = _store(directory / "store", 7)
    training = np.arange(targets.shape[0]) < targets.shape[0] * 4 // 5
    request = FitRequest(
        store=store, store_columns=np.arange(targets.shape[0]), covariates=covariate[:, None], covariate_names=("covariate",), covariate_columns=np.ones((1, 1), dtype=bool),
        targets=np.where(training, targets, np.nan)[:, None], training=training[:, None], model_names=("trait",), trait_types=(TraitType.QUANTITATIVE,),
        research_ids=tuple(f"person{index}" for index in range(targets.shape[0])), log_variance_offset=None, budget=_cpu_budget(),
        work_dir=directory / "work", restart_dir=directory / "restart", seed=3,
    )
    request.work_dir.mkdir()
    with store, pytest.MonkeyPatch.context() as patch:
        patch.setattr(stage2_wiring, "pass_costs", lambda band, source, xp: (np.inf, 0.0))
        patch.setattr(stage2_wiring, "fit_empirical_bayes", lambda *arguments, **options: (_ for _ in ()).throw(InterruptedError))
        with pytest.raises(InterruptedError):
            fit(request)
    return {
        kind: {name: _described(array) for name, array in _arrays(directory / "restart" / "model0" / kind, ()) if name != RECORD}
        for kind in UNIT_VERSIONS
    }


def _check(recorded: dict[str, Any], found: dict[str, dict[str, list[Any]]], versions: dict[str, int]) -> None:
    assert recorded["versions"] == versions, "a version was raised: record what is held again (python -m tests.test_step_outputs)"
    for made, now in found.items():
        before = recorded["held"][made]
        differ = sorted(before.keys() ^ now.keys()) + [
            name for name in sorted(before.keys() & now.keys())
            if before[name][0] != now[name][0] or not np.allclose(before[name][1:], now[name][1:], rtol=0.0, atol=1e-6 * sum(before[name][1:2]))
        ]
        assert not differ, f"{made} holds other values than its version did: raise the version if that is meant ({differ[:8]})"


def test_a_step_writes_what_its_version_wrote(tmp_path: Path) -> None:
    _check(json.loads(RECORDED.read_text())["steps"], _outputs(tmp_path), STEP_VERSIONS)


def test_a_restart_unit_holds_what_its_version_held(tmp_path: Path) -> None:
    _check(json.loads(RECORDED.read_text())["units"], _units(tmp_path), UNIT_VERSIONS)


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        (steps := Path(directory) / "steps").mkdir()
        (units := Path(directory) / "units").mkdir()
        recorded = json.dumps({
            "steps": {"versions": STEP_VERSIONS, "held": _outputs(steps)}, "units": {"versions": UNIT_VERSIONS, "held": _units(units)},
        }, sort_keys=True)
        RECORDED.write_text(recorded.replace("], ", "],\n").replace("}, ", "},\n") + "\n")  # a line an array
        gc.collect()  # the interrupted fit maps its files until then, and on a network disk a mapped file keeps its folder
