"""What must not change a score: the same trait fitted as it is and after a change that says nothing about it.

    uv run python benchmarks/harmless.py OUT --draws 0 10 --at-once 8

Each draw of ``correctness.py`` goes through the public fit once as it is and once after every change; the scores of 500 other people are
compared. ``CHANGES`` says what each change may do to a measured trait, whose law is learned from draws, and to a yes/no trait, whose prior is searched for:

``rounding``  The numbers of the fit are the same: no score may move by more than 1e-4 of the scores' spread.
``redrawn``   The likelihood is the same and the draws take another way, for which a last digit is enough: no person's score may move further than another
              seed moves one, half a posterior standard deviation (the largest change in the study's traits).
``bounded``   The search may end at another state it certifies. It stops within 1 / (2 K) nats of its optimum, K = 64 draws; two of them are
              then at most sqrt(2 * 2 / (2 K)) = .18 posterior standard deviations apart for any one person.
``measured``  The change says something, so the scores may move. How far is the result.
``wrong``     Wrong on purpose. A comparison that doesn't notice it notices nothing."""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import correctness, judge  # noqa: E402

DRAWS = 64
LIMITS = {"rounding": 1e-4, "redrawn": 0.5, "bounded": float(np.sqrt(2.0 / DRAWS))}
"""``rounding`` of the scores' spread, the others of a person's posterior standard deviation."""


@dataclasses.dataclass(frozen=True)
class Given:
    """A fit's input, and how its score is read back into the unchanged trait's units."""

    dosage: np.ndarray  # records x people, the trained ones first
    is_sv: np.ndarray
    position: np.ndarray
    covariates: np.ndarray  # without the intercept
    traits: np.ndarray  # people x models; the first is compared
    threads: int = 2
    seed: int = 0
    reloaded: bool = False
    back: float = 1.0


def _mirrored(given: Given, _rng) -> Given:
    return dataclasses.replace(given, dosage=given.dosage[::-1], is_sv=given.is_sv[::-1], position=1 + given.position[-1] - given.position[::-1])


def _people(given: Given, rng) -> Given:
    order = np.concatenate([rng.permutation(correctness.TRAINED), np.arange(correctness.TRAINED, given.dosage.shape[1])])
    return dataclasses.replace(given, dosage=given.dosage[:, order], covariates=given.covariates[order], traits=given.traits[order])


def _other_allele(given: Given, rng) -> Given:
    chosen = rng.random(given.dosage.shape[0]) < 0.5
    return dataclasses.replace(given, dosage=np.where(chosen[:, None], 2.0 - given.dosage, given.dosage))


def _binary(given: Given) -> bool:
    return np.unique(given.traits[:, 0]).size == 2


def _units(given: Given, _rng) -> Given:
    """Other units and another zero; for a yes/no trait cases and controls change places."""
    if _binary(given):
        return dataclasses.replace(given, traits=1.0 - given.traits, back=-1.0)
    return dataclasses.replace(given, traits=1000.0 * given.traits + 50.0, back=1e-3)


def _last_digit(given: Given, rng) -> Given:
    """Half the people's traits move by one unit in the last place; a yes/no trait has none to move, so one covariate's do."""
    values = given.covariates if _binary(given) else given.traits
    moved = values * (1.0 + rng.integers(2, size=values.shape) * np.finfo(np.float64).eps)
    return dataclasses.replace(given, **{"covariates" if _binary(given) else "traits": moved})


def _covariates(given: Given, _rng) -> Given:
    """The same covariates in other units, and a second time as a sum."""
    return dataclasses.replace(given, covariates=np.column_stack([3.0 * given.covariates + 5.0, 1.0 - given.covariates]))


def _inserted(records: Callable) -> Callable:
    """Another record behind each block's first one. The others stay where they are."""
    def change(given: Given, rng) -> Given:
        at = np.arange(1, given.dosage.shape[0], correctness.BLOCK)
        return dataclasses.replace(
            given, dosage=np.insert(given.dosage, at, records(given.dosage[at - 1], rng), axis=0),
            is_sv=np.insert(given.is_sv, at, given.is_sv[at - 1]), position=np.insert(given.position, at, given.position[at - 1] + 1000),
        )
    return change


def _near_copy(record: np.ndarray, rng) -> np.ndarray:
    """One person in a hundred gets another person's dosage: a correlation of about .99."""
    changed = rng.random(record.shape) < 0.01
    return np.where(changed, rng.permuted(record, axis=1), record)


def _no_signal(given: Given, rng) -> Given:
    order = np.concatenate([rng.permutation(correctness.TRAINED), np.arange(correctness.TRAINED, given.dosage.shape[1])])
    return dataclasses.replace(given, traits=given.traits[order])


def _beside(given: Given, rng) -> Given:
    noise = rng.standard_normal(given.dosage.shape[1])
    return dataclasses.replace(given, traits=np.column_stack([given.traits, (noise > 0.0).astype(np.float64) if _binary(given) else noise]))


def kind_of(name: str, given: Given) -> str:
    measured, yes_no = CHANGES[name][0]
    return yes_no if _binary(given) else measured


def holds(kind: str, apart: np.ndarray, spread: float, deviation: np.ndarray) -> bool | None:
    """Whether people's scores ``apart`` by this much keep the rule of the ``kind``; None where it has none."""
    return bool((apart / (spread if kind == "rounding" else deviation)).max() <= LIMITS[kind]) if kind in LIMITS else None


CHANGES: dict[str, tuple[tuple[str, str], Callable[[Given, np.random.Generator], Given]]] = {
    "again": (("rounding", "rounding"), lambda given, _rng: given),
    "saved and loaded": (("rounding", "rounding"), lambda given, _rng: dataclasses.replace(given, reloaded=True)),
    "one thread": (("rounding", "rounding"), lambda given, _rng: dataclasses.replace(given, threads=1)),
    "the last digit of the trait": (("redrawn", "rounding"), _last_digit),
    "people in another order": (("redrawn", "rounding"), _people),
    "the other allele counted": (("redrawn", "rounding"), _other_allele),
    "other units": (("redrawn", "rounding"), _units),
    "covariates in other units, and twice": (("redrawn", "rounding"), _covariates),
    "records that don't vary": (("rounding", "rounding"), _inserted(lambda record, _rng: np.ones_like(record))),
    "records in another order": (("redrawn", "bounded"), _mirrored),
    "another seed": (("redrawn", "bounded"), lambda given, _rng: dataclasses.replace(given, seed=1)),
    "beside a trait of noise": (("rounding", "bounded"), _beside),
    "twice in a group": (("rounding", "bounded"), lambda given, _rng: dataclasses.replace(given, traits=np.column_stack([given.traits, given.traits]))),
    "exact copies of records": (("measured", "bounded"), _inserted(lambda record, _rng: record)),
    "near copies of records": (("measured", "measured"), _inserted(_near_copy)),
    "records of noise": (("measured", "measured"), _inserted(lambda record, rng: rng.permuted(record, axis=1))),
    "the trait given to other people": (("measured", "measured"), _no_signal),
    "the trait's sign lost": (("wrong", "wrong"), lambda given, _rng: dataclasses.replace(given, traits=(1.0 if _binary(given) else 0.0) - given.traits)),
}


def as_drawn(draw: correctness.Draw) -> Given:
    position = 1 + 2000 * np.arange(draw.is_sv.size, dtype=np.int64)
    return Given(dosage=draw.dosage, is_sv=draw.is_sv, position=position, covariates=draw.covariates[:, 1:], traits=draw.trait[:, None])


def scored(given: Given) -> tuple[np.ndarray, np.ndarray, dict]:
    """The other people's scores and their posterior standard deviations by the public fit, and what the fit says of itself."""
    from benchmarks import fitting
    from benchmarks.run_commit import made_up_alleles
    from sv_pgs.artifact import load_model, save_model
    from sv_pgs.compute_budget import ComputeBudget
    from sv_pgs.config import VariantClass
    from sv_pgs.code_arrays import code_sums
    from sv_pgs.dosage_store import CODES_PER_DOSAGE, VARIANT_CLASSES, DosageStore, VariantTable, write_dosage_store
    from sv_pgs.fit_model import fit

    trained, (records, people) = correctness.TRAINED, given.dosage.shape
    codes = np.rint(given.dosage[:, :trained] * CODES_PER_DOSAGE).astype(np.uint8)
    names, sums = [f"v{record}".encode() for record in range(records)], code_sums(codes)
    kinds = [VARIANT_CLASSES.index(kind) for kind in (VariantClass.SNV, VariantClass.DELETION)]
    table = VariantTable(
        chromosome=np.full(records, 22, dtype=np.int8), position=given.position, genetic_position_cm=given.position / 1e6, ref_length=np.where(given.is_sv, 1000, 1).astype(np.int32),
        alt_length=np.ones(records, dtype=np.int32), variant_class=np.where(given.is_sv, kinds[1], kinds[0]).astype(np.uint8), codes_per_unit=np.full(records, CODES_PER_DOSAGE, dtype=np.uint8),
        value_origin=np.zeros(records, dtype=np.int64), group_first=np.arange(records, dtype=np.int64), sum_code=sums[0], sum_code2=sums[1], annotations={"quality": np.ones(records)},
        annotation_legends={}, id_bytes=np.frombuffer(b"".join(names), dtype=np.uint8), id_offsets=np.cumsum([0, *map(len, names)]).astype(np.int64),
    )
    budget = ComputeBudget(device_kind="cpu", device_ids=(), device_names=(), device_bytes=(), host_bytes=2 << 30, cpu_threads=given.threads)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        folder = Path(directory)
        write_dosage_store(folder / "store", trained, table, made_up_alleles(table), iter([codes]), genome_build="made-up", codec="raw")
        (folder / "fit").mkdir()
        with DosageStore.open(folder / "store") as store:
            model = fit(fitting.request(store, given.covariates[:trained], given.traits[:trained], np.ones(trained, dtype=bool), budget=budget, work_dir=folder / "fit", seed=given.seed))
            if given.reloaded:
                save_model(folder / "model", model)
                model = load_model(folder / "model")
            scoring = model.scoring[0]
            value = given.dosage[np.asarray(scoring.store_rows), trained:] * CODES_PER_DOSAGE
            standardized = (value - np.asarray(scoring.signed_means)[:, None] - 127.0) / np.asarray(scoring.signed_scales)[:, None]
            effects, draws = np.asarray(scoring.coefficients), scoring.posterior_draws.tile(0, scoring.coefficients.size)
            score = standardized.T @ effects
            spread = np.sqrt(np.square(standardized.T @ (draws - effects[:, None])).mean(axis=1))
    # ``prior_settled``: the search ended by its own criterion. ``outer_criterion_met`` also asks that it tried every penalty weight.
    said = {"converged": bool(model.certificate["prior_settled"][0]), "open_gain": float(model.certificate["remaining_gain"][0])}
    return given.back * (score - score.mean()), abs(given.back) * spread, said


def one(out: Path, setting: str, seed: int) -> None:
    """A draw's fits in this process, each change against the fit as it is."""
    draw = correctness.drawn(correctness.SETTINGS[setting], seed)
    given = as_drawn(draw)
    true = draw.effects @ draw.dosage[:, correctness.TRAINED :]
    base, deviation, said = scored(given)
    rows = []
    for name, (_kinds, change) in CHANGES.items():
        began, kind = time.time(), kind_of(name, given)
        row = {"scenario": setting, "seed": seed, "change": name, "kind": kind}
        try:
            values, _spread, says = scored(change(given, np.random.default_rng([correctness.SEED, seed, 5])))
        except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            rows.append(row | {"note": f"no fit: {type(error).__name__}: {error}"[:200]})
            continue
        apart = np.abs(values - base)
        off = {"spread": float(apart.max() / base.std()), "deviations": float((apart / deviation).max())}
        rows.append(row | {
            "largest_of_spread": off["spread"], "root_mean_square_of_spread": float(np.sqrt(np.square(apart).mean()) / base.std()), "largest_in_deviations": off["deviations"],
            "holds": holds(kind, apart, base.std(), deviation), "spread_changed": float(values.std() / base.std()), "r2": judge.accuracy(true, base)[0], "r2_changed": judge.accuracy(true, values)[0],
            "converged": said["converged"], "converged_changed": says["converged"], "seconds": round(time.time() - began, 1),
        })
    (out / f"{setting}.{seed}.json").write_text(json.dumps(rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--settings", nargs="+", choices=list(correctness.SETTINGS), default=list(correctness.SETTINGS))
    parser.add_argument("--draws", type=int, nargs=2, default=(0, 10), metavar=("FIRST", "END"))
    parser.add_argument("--at-once", type=int, default=1)
    parser.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    given = parser.parse_args()
    out = given.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if given.one:
        return one(out, given.settings[0], given.draws[0])

    def run(part: tuple[int, str]) -> None:
        if (out / f"{part[1]}.{part[0]}.json").exists():
            return
        command = [sys.executable, os.path.abspath(__file__), str(out), "--settings", part[1], "--draws", str(part[0]), str(part[0] + 1), "--one"]
        threads = {name: "1" for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")} | {"NUMBA_NUM_THREADS": "2"}
        with open(out / f"{part[1]}.{part[0]}.log", "w") as log:
            ended = subprocess.run(command, env=os.environ | threads, stderr=log).returncode
        if ended:
            print(f"{part[1]}, draw {part[0]}: ended with {ended}, no rows", file=sys.stderr)

    with ThreadPoolExecutor(given.at_once) as pool:
        list(pool.map(run, itertools.product(range(*given.draws), given.settings)))
    rows = [row for path in sorted(out.glob("*.json")) for row in json.loads(path.read_text())]
    columns = list(dict.fromkeys(name for row in rows for name in row))
    (out / "changes.tsv").write_text("\n".join(["\t".join(columns), *("\t".join("" if row.get(name) is None else f"{row[name]:.3g}" if isinstance(row[name], float) else str(row[name]) for name in columns) for row in rows)]) + "\n")
    print("how often each rule holds, and the median and largest change, where both fits converged and where one didn't")
    for name, kind in dict.fromkeys((row["change"], row["kind"]) for row in rows):
        shown, unit = [], "largest_of_spread" if kind == "rounding" else "largest_in_deviations"
        for settled in (True, False):
            mine = [row for row in rows if (row["change"], row["kind"]) == (name, kind) and "holds" in row and (row["converged"] and row["converged_changed"]) == settled]
            sizes = [row[unit] for row in mine]
            shown.append(f"{sum(row['holds'] is True for row in mine)} of {len(mine)}, {np.median(sizes):.1e}, {max(sizes):.1e}" if mine else "none")
        print(f"{kind:9} {name:38} converged {shown[0]:28} not {shown[1]}")


if __name__ == "__main__":
    main()
