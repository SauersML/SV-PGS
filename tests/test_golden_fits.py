"""Small fits from the command line, compared with the predictions kept in ``golden_fits.json``.

They guard changes of structure: a commit that only moves or rewrites code leaves every prediction where it was. A
commit that means to change the numbers makes the file again and says why:

    uv run python -m tests.test_golden_fits

A fit without a binary trait can run over the samples or over the summary band, and it takes the route it times as the
faster one. Each case names its route, so that the clock does not choose what is compared.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from sv_pgs import stage2_wiring
from sv_pgs.cli import main
from sv_pgs.config import VariantClass
from sv_pgs.copy_number import allele_count_decode
from sv_pgs.dosage_store import VARIANT_CLASSES, VariantTable, code_sums, encode_dosage_milli, write_dosage_store

GOLDEN = Path(__file__).with_name("golden_fits.json")
PREDICTIONS = ("genetic_mean", "genetic_variance", "predictive_mean", "predictive_variance")
PEOPLE, TRAINING, RECORDS = 260, 200, 60
CASES = ("quantitative", "binary", "annotated")
SECONDS_PER_PASS = {"samples": (0.0, np.inf), "band": (np.inf, 0.0)}
FITS = ("quantitative-samples", "quantitative-band", "binary-samples", "annotated-samples", "annotated-band")


def _dosages(rng: np.random.Generator) -> np.ndarray:
    """Hard calls [records, people] whose neighbours are correlated, as linkage makes them, with one record repeated."""
    latent = rng.normal(size=(2, RECORDS, PEOPLE))
    for record in range(1, RECORDS):
        latent[:, record] = 0.8 * latent[:, record - 1] + 0.6 * latent[:, record]
    dosages = (latent > rng.uniform(-0.2, 1.2, RECORDS)[None, :, None]).sum(axis=0)
    dosages[21] = dosages[20]
    return dosages


def write_inputs(case: str, directory: Path) -> None:
    """``store``, ``cohort.npz`` and ``people.npz`` of one case, the same on every machine."""
    rng = np.random.default_rng(CASES.index(case) + 1)
    dosages = _dosages(rng)
    codes = encode_dosage_milli(1000 * dosages)
    sum_code, sum_code2 = code_sums(codes)
    codes_per_unit, value_origin = allele_count_decode(RECORDS)
    structural = np.arange(RECORDS) % 5 == 0 if case == "annotated" else np.zeros(RECORDS, dtype=bool)
    length = np.where(structural, np.geomspace(50, 20_000, RECORDS).astype(np.int64), 1)
    annotations = {"quality": np.where(np.arange(RECORDS) % 7 == 0, 0.7, 1.0)}
    if case == "annotated":
        annotations |= {"sv_length": length.astype(float), "conservation": rng.normal(size=RECORDS)}
    ids = [f"variant{record}".encode() for record in range(RECORDS)]
    table = VariantTable(
        chromosome=np.repeat(np.array([21, 22], dtype=np.int8), RECORDS // 2),
        position=20_000_000 + 10_000 * np.arange(RECORDS),
        genetic_position_cm=0.01 * np.arange(RECORDS),
        ref_length=np.where(structural, length + 1, 1).astype(np.int32),
        alt_length=np.ones(RECORDS, dtype=np.int32),
        variant_class=np.where(
            structural, VARIANT_CLASSES.index(VariantClass.DELETION), VARIANT_CLASSES.index(VariantClass.SNV),
        ).astype(np.uint8),
        codes_per_unit=codes_per_unit,
        value_origin=value_origin,
        group_first=np.arange(RECORDS),
        sum_code=sum_code,
        sum_code2=sum_code2,
        annotations=annotations,
        annotation_legends={},
        id_bytes=np.frombuffer(b"".join(ids), dtype=np.uint8),
        id_offsets=np.cumsum([0, *map(len, ids)]),
    )
    write_dosage_store(directory / "store", PEOPLE, table, [codes], codec="zstd")

    effects = np.where(rng.random(RECORDS) < 0.2, rng.normal(size=RECORDS), 0.0) + np.where(structural, 1.0, 0.0)
    genetic = effects @ dosages
    age = rng.normal(size=PEOPLE)
    liability = (genetic - genetic.mean()) / genetic.std() + 0.3 * age + rng.normal(size=PEOPLE)
    target = (liability > 0.5).astype(float) if case == "binary" else liability
    training = np.arange(PEOPLE) < TRAINING
    np.savez(
        directory / "cohort.npz",
        research_ids=np.array([f"person{person}" for person in range(PEOPLE)]),
        store_columns=np.arange(PEOPLE),
        covariates=age[:, None],
        covariate_names=np.array(["age"]),
        covariate_columns=np.array([[True]]),
        targets=target[:, None],
        training=training[:, None],
        model_names=np.array(["trait"]),
        trait_types=np.array(["binary" if case == "binary" else "quantitative"]),
    )
    np.savez(
        directory / "people.npz",
        sample_indices=np.flatnonzero(~training),
        covariates=age[~training, None],
        covariate_names=np.array(["age"]),
    )


def predictions(fit: str, directory: Path) -> dict[str, list[float]]:
    """The held-out people's predictions of one case on one route, from ``sv-pgs fit`` and ``sv-pgs score``."""
    case, route = fit.split("-")
    write_inputs(case, directory)
    store, model, scores = (str(directory / name) for name in ("store", "model", "scores.npz"))
    with patch.object(stage2_wiring, "pass_costs", return_value=SECONDS_PER_PASS[route]):
        assert main(["fit", store, str(directory / "cohort.npz"), model]) == 0
    assert main(["score", model, store, str(directory / "people.npz"), scores]) == 0
    with np.load(scores) as arrays:
        return {name: arrays[name][:, 0].tolist() for name in PREDICTIONS}


@pytest.mark.parametrize("fit", FITS)
def test_the_fit_predicts_what_it_did(fit: str, tmp_path: Path) -> None:
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))[fit]
    for name, values in predictions(fit, tmp_path).items():
        np.testing.assert_allclose(values, golden[name], rtol=1e-6, atol=1e-9, err_msg=f"{fit}: {name}")


if __name__ == "__main__":
    made = {}
    for name in FITS:
        started = time.perf_counter()
        # The fit still maps the store's files here, and a network disk keeps a mapped file's folder.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
            made[name] = predictions(name, Path(scratch))
        print(f"golden {name}: {time.perf_counter() - started:.1f} s", file=sys.stderr)
    GOLDEN.write_text(json.dumps(made, indent=1) + "\n", encoding="utf-8")
