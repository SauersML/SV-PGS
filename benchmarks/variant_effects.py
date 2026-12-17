"""How far a fit's report on types of variants (``sv_pgs.effects_by_type``) can be trusted: each number against the truth of the simulated
studies of ``benchmarks.drivers``.

    uv run --with msprime python -m benchmarks.variant_effects KEPT ROWS --out FOLDER --workers 8

KEPT is the folder that ``drivers --keep`` filled with each fit's posterior law and ROWS the file it wrote with ``--out``. No model
is fitted: a study is simulated again from its point and seed. The true effects go through the same functions as the fit's
draws. What is about these people comes from the effects that were drawn; the ratio and the slopes, which are about where
effects come from, from the law they were drawn from.

FOLDER gets ``summary.tsv``, a row for each type, quantity and group of studies; ``traits.tsv``, rows for each trait with its
genetic variance and the SVs' share and ratio; ``knobs.tsv``, the same three over the studies in each third of each knob and of ``TAGGED``, which
shows what fools the report; and ``counts.tsv``, how many fits stopped, gave a trait no model, found nothing they can measure or did
not converge. Only the last have effects to report on, but no intervals: they are in ``traits.tsv`` alone. ``benchmarks/results/variant_effects`` says what is judged and how."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from scipy.stats import norm

from benchmarks import drivers
from benchmarks.simulate import CLASSES, CODES_PER_ALLELE
from sv_pgs.draw_laws import ProductMixtureDraws
from sv_pgs.effects_by_type import ALL_STRUCTURAL, SMALL, UNKNOWN, Layout, Tally, drawn, finding, quantities, variant_types

WORKING_BYTES = 500_000_000
SOURCE = ("ratio_to_small", "slope_with_frequency", "slope_with_length")
"""The quantities that are about where effects come from."""
OVER_PEOPLE = ("genetic_variance", "share")
"""How the names of the quantities begin that are variances over people."""
TAGGED = "best_r2_with_a_small_variant"
"""How well small variants tell a trait's SVs: the mean over them of each one's largest r2 with an SNV or short indel, weighted by its true variance."""
THIRDS = ("weakest third", "middle third", "strongest third")
COVARIATES = 0.2**2 + 0.2**2 / 4
"""The variance age and sex give a trait in ``drivers.simulate``."""
JUDGED = ("traits", "coverage", "coverage_se", "mean_estimate", "mean_truth", "median_estimate_over_truth", "wholly_above_1", "cannot_tell")
SUMMARY = ("fit", "people", "studies", "strength", "type", "quantity", *JUDGED)
BY_KNOB = ("knob", "from", "to", "fit", "people", "type", "quantity", *JUDGED)
COUNTS = ("fit", "studies", "stopped", "traits", "without_a_model", "found_nothing", "not_converged")
TRAITS = ("point", "seed", "moved", "fit", "people", "trait", "settled", "alike", "strength", "cases", "tagged", "quantity", "estimate", "low", "high", "says", "truth")


class Row(NamedTuple):
    """One quantity of one type in one trait's fit, with its truth."""

    point: int
    seed: int
    moved: str
    fit: str
    people: str
    trait: int
    settled: bool
    alike: bool
    strength: float
    cases: float
    tagged: float
    kind: str
    quantity: str
    estimate: float
    low: float
    high: float
    says: str
    truth: float


def study_of(line: Mapping[str, Any]) -> tuple[int, int, str]:
    """What names a study: its point, its seed and the knobs that were moved."""
    return line["point"], line["seed"], ",".join(line["moved"])


def known(layout: Layout, variance: np.ndarray, square: np.ndarray, values: np.ndarray) -> dict[tuple[str, str], float]:
    """The quantities where the effects, or their expected squares, are known: ``variance`` and ``square`` as ``Tally.add`` takes them, one
    number for each record, and ``values`` [types, people]."""
    tally = Tally(layout, 1)
    tally.add(0, variance[:, None], square[:, None], np.ones((variance.size, 1)))
    with np.errstate(divide="ignore", invalid="ignore"):
        return {key: float(found[0]) for key, found in quantities(tally, values[:, :, None]).items()}


def best_r2(codes: np.ndarray, asked: np.ndarray, small: np.ndarray) -> np.ndarray:
    """The largest r2 of each ``asked`` record with a ``small`` one; 0 for a record that doesn't vary."""
    centred = codes.astype(np.float32)
    centred -= centred.mean(axis=1, keepdims=True)
    lengths = np.linalg.norm(centred, axis=1, keepdims=True)
    centred /= np.where(lengths > 0, lengths, np.inf)
    return np.square(centred[asked] @ centred[small].T).max(axis=1, initial=0.0)


def studied(path: Path, line: Mapping[str, Any]) -> list[Row]:
    """The rows of one kept fit, ``line`` the study's own from the file of the fits."""
    kept, knobs, method = np.load(path), line["knobs"], path.stem.split("_", 2)[2]
    fit = "without_svs" if method.startswith("without_svs") else "package"
    study = drivers.simulate(knobs, line["seed"])
    training, records, rows = study.training, study.records, []
    if not np.allclose(kept["effects"], study.effects, rtol=1e-6, atol=0.0):
        raise ValueError(f"{path.name}: the study did not come out as it was fitted")
    classes = np.array(CLASSES)[records["kind"]]
    classes = np.char.replace(classes.astype(str), "sv_", "").astype(object)
    for trait in range(study.traits.shape[1]):
        ending = line[fit][trait]
        if not ending["components"] or ending["found_nothing"] == "yes":
            continue
        names = [name.removeprefix(f"trait{trait}_") for name in kept.files if name.startswith(f"trait{trait}_")]
        arrays = {name: kept[f"trait{trait}_{name}"] for name in names}
        fitted, scales = arrays.pop("store_rows"), arrays.pop("signed_scales").astype(np.float64)
        del arrays["coefficients"]
        arrays["weights"] = arrays["weights"] / arrays["weights"].sum(dtype=np.float64)
        law = ProductMixtureDraws.from_arrays({name: values.astype(np.float64) if values.dtype == np.float32 else values for name, values in arrays.items()})
        frequency, length = records["frequency"][fitted], records["sv_length"][fitted].astype(np.float64)
        layout = Layout.of(variant_types(classes[fitted], length), records["chromosome"][fitted], records["position"][fitted], frequency, length)

        outcome = study.traits[:training, trait]
        if knobs["cases"]:
            cases = float(outcome.mean())
            size, liability = cases * (1 - cases) / norm.pdf(norm.isf(cases)), np.sqrt(1 - knobs["heritability"] + COVARIATES + study.genetic[:training, trait].var())
        else:
            liability = outcome.std()
            size = 1.0 / liability

        def genotypes(start: int, stop: int) -> np.ndarray:
            codes = study.codes[fitted[start:stop]].astype(np.float32)
            return (codes - codes[:, :training].mean(axis=1, keepdims=True)) / scales[start:stop, None].astype(np.float32)

        tally, everybody = drawn(law, CODES_PER_ALLELE / scales, layout, genotypes, study.codes.shape[1], WORKING_BYTES, 1)
        effects = study.effects[trait][fitted] / liability
        expected = (study.causal * study.variance)[fitted] / liability**2
        structural = np.isin(layout.index, layout.groups().get(ALL_STRUCTURAL, []))
        weight = (effects**2 * study.spread[fitted])[structural]
        tagged = float(weight @ best_r2(study.codes[fitted, :training], structural, np.isin(np.array(layout.types)[layout.index], SMALL)) / weight.sum()) if weight.any() else np.nan
        strength = training * knobs["heritability"] / max(int(np.count_nonzero(study.effects[trait])), 1)
        about = (trait, ending["converged"] == "yes", knobs["sv_variance"] is None, strength, knobs["cases"], tagged)
        for people, chosen in (("in training", slice(0, training)), ("new", slice(training, None))):
            values = np.array([effects[layout.index == kind] @ study.genotypes[fitted[layout.index == kind], chosen] for kind in range(len(layout.types))])
            here = known(layout, effects**2 * study.spread[fitted], effects**2, values)
            source = known(layout, expected * study.spread[fitted], expected, values)
            for (kind, quantity), over_draws in quantities(tally, everybody[:, chosen], size).items():
                if people == "new" and not quantity.startswith(OVER_PEOPLE):
                    continue  # the others are sums over records alone
                found, truth = finding(quantity, over_draws), (source if quantity in SOURCE else here)[kind, quantity]
                rows.append(Row(*study_of(line), fit, people, *about, kind, quantity, found.estimate, found.low, found.high, found.verdict, truth))
    return rows


def judged(members: Sequence[Row]) -> tuple[object, ...]:
    """``JUDGED`` over some traits. The standard error takes the traits of one study together."""
    held = defaultdict(list)
    for row in members:
        held[row.point, row.seed, row.moved].append(row.low <= row.truth <= row.high)
    means = np.array([np.mean(values) for values in held.values()])
    truth, estimate = (np.array([getattr(row, name) for row in members]) for name in ("truth", "estimate"))
    ratios = estimate[truth != 0] / truth[truth != 0]
    return (
        len(members), np.mean([row.low <= row.truth <= row.high for row in members]), means.std(ddof=1) / np.sqrt(means.size) if means.size > 1 else np.nan,
        estimate.mean(), truth.mean(), np.median(ratios) if ratios.size else np.nan, np.mean([row.low > 1.0 for row in members]), np.mean([row.says == UNKNOWN for row in members]),
    )


def by_knob(rows: Iterable[Row], knobs: Mapping[tuple[int, int, str], Mapping[str, float | None]]) -> list[dict[str, object]]:
    """``BY_KNOB`` for the studies in each third of each of their ``knobs``, and for the traits in each third of ``TAGGED``. Those with measured
    traits (``cases`` 0), those whose SVs act like the others (``sv_variance`` None) and traits without an SV that matters are a group of their
    own there."""
    rows, made = list(rows), []
    for knob in (*drivers.KNOBS, TAGGED):
        values = [(0.0 if np.isnan(row.tagged) else row.tagged) if knob == TAGGED else knobs[row[:3]][knob] for row in rows]
        edges = np.quantile([value for _study, value in {(row[:3], value) for row, value in zip(rows, values)} if value] or [0.0], (1 / 3, 2 / 3))
        groups: dict[tuple[Any, ...], list[tuple[Row, float | None]]] = defaultdict(list)
        for row, value in zip(rows, values):
            groups[1 + int(np.searchsorted(edges, value)) if value else 0, row.fit, row.people, row.kind, row.quantity].append((row, value))
        for (third, *key), pairs in sorted(groups.items()):
            members = [row for row, _value in pairs]
            here = [value for _row, value in pairs] if third or knob == "cases" else [np.nan]
            made.append(dict(zip(BY_KNOB, (knob, float(min(here)), float(max(here)), *key, *judged(members)))))
    return made


def summary(rows: Sequence[Row]) -> list[dict[str, object]]:
    """``SUMMARY`` for each fit, kind of study, third by strength, type and quantity."""
    edges = np.quantile([row.strength for row in {(*row[:3], row.fit, row.trait): row for row in rows}.values()], (1 / 3, 2 / 3))
    groups: dict[tuple[str, ...], list[Row]] = defaultdict(list)
    for row in rows:
        for strength in ("all", THIRDS[int(np.searchsorted(edges, row.strength))]):
            groups[row.fit, row.people, "SVs like small variants" if row.alike else "the others", strength, row.kind, row.quantity].append(row)
    return [dict(zip(SUMMARY, (*key, *judged(members)))) for key, members in sorted(groups.items())]


def counts(studies: Sequence[Mapping[str, Any]]) -> list[dict[str, object]]:
    """``COUNTS`` for each fit that was asked for, a trait under the first ending that fits; all but ``stopped`` are about the studies whose fit
    did not stop."""
    made = []
    for fit in ("package", "without_svs"):
        ended = [line[fit] for line in studies if fit in line]
        stopped = sum(fit not in line and not {fit, "point"}.isdisjoint(line["failed"]) for line in studies)
        traits = [trait for fitted in ended for trait in fitted]
        if ended or stopped:
            made.append(dict(zip(COUNTS, (
                fit, len(ended) + stopped, stopped, len(traits), sum(not trait["components"] for trait in traits),
                sum(bool(trait["components"]) and trait["found_nothing"] == "yes" for trait in traits),
                sum(bool(trait["components"]) and trait["found_nothing"] == "no" and trait["converged"] == "no" for trait in traits),
            ))))
    return made


def table(columns: Sequence[str], rows: Iterable[Mapping[str, object]]) -> str:
    def cell(value: object) -> str:
        if isinstance(value, (bool, np.bool_)):
            return "yes" if value else "no"
        return ("" if np.isnan(value) else f"{value:.4g}") if isinstance(value, float) else str(value)

    return "".join("\t".join(line) + "\n" for line in [columns, *[[cell(row[column]) for column in columns] for row in rows]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kept", type=Path)
    parser.add_argument("rows", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    arguments = parser.parse_args()
    studies = [json.loads(line) for path in arguments.rows for line in path.read_text(encoding="utf-8").splitlines()]
    lines = {"_".join([str(line["point"]), str(line["seed"]), fit, *line["moved"]]): line for line in studies for fit in ("package", "without_svs") if fit in line}
    files = sorted(path for path in arguments.kept.glob("*.npz"))
    if missing := sorted(set(lines) - {path.stem for path in files}):
        print(f"{len(missing)} fits have no kept posterior: {' '.join(missing[:20])}", file=sys.stderr)
    rows, failed = [], []
    with ProcessPoolExecutor(arguments.workers) as pool:
        waiting = {pool.submit(studied, path, lines[path.stem]): path.stem for path in files if path.stem in lines}
        for done in as_completed(waiting):
            try:
                rows += done.result()
            except Exception as error:  # one study that can't be read is named and counted, the others go on
                failed.append(waiting[done])
                print(f"FAILED {waiting[done]}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
    if not rows:
        raise SystemExit(f"none of {len(lines)} fits could be read")
    rows.sort()
    arguments.out.mkdir(parents=True, exist_ok=True)
    (arguments.out / "counts.tsv").write_text(table(COUNTS, counts(studies)), encoding="utf-8")
    chosen = [row for row in rows if row.quantity == "genetic_variance" or row.kind == ALL_STRUCTURAL and row.quantity in ("share", "ratio_to_small")]
    (arguments.out / "traits.tsv").write_text(table(TRAITS, [row._asdict() for row in chosen]), encoding="utf-8")
    settled = [row for row in rows if row.settled]
    valued, named = ([row for row in some if row.settled and np.isfinite(row.truth) and np.isfinite(row.estimate)] for some in (rows, chosen))
    print(f"{len(settled) - len(valued)} of {len(settled)} numbers of converged fits have no value or no truth and are left out of the tables of groups")
    (arguments.out / "summary.tsv").write_text(table(SUMMARY, summary(valued)), encoding="utf-8")
    (arguments.out / "knobs.tsv").write_text(table(BY_KNOB, by_knob(named, {study_of(line): line["knobs"] for line in lines.values()})), encoding="utf-8")
    print(f"{len(waiting) - len(failed)} fits read, {len(failed)} failed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
