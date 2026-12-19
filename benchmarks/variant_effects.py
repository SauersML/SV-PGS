"""How far a fit's report on types of variants (``sv_pgs.effects_by_type``) can be trusted: each number against the truth of the simulated
studies of ``benchmarks.drivers``.

    uv run --with msprime python -m benchmarks.variant_effects RUN ... --out FOLDER --workers 8

RUN is a folder that ``benchmarks.run drivers --keep`` filled: each fit's scores, and its posterior law or the exact posterior's draws. No model
is fitted: a study is simulated again from its point and seed. The true effects go through the same functions as the fit's
draws. What is about these people comes from the effects that were drawn; the ratio and the slopes, which are about where
effects come from, from the law they were drawn from. A variance over people has a second truth, ``typed``: the same for the effects that predict
the true genetic values best from the variants as they were typed (``benchmarks.as_typed``). There a small variant that stands in for a badly typed SV
counts as a small variant.

FOLDER gets ``summary.tsv``, a row for each type, quantity and group of studies; ``traits.tsv``, rows for each trait with its
genetic variance and the SVs' share and ratio; ``knobs.tsv``, the same three over the studies in each third of each knob and of ``TAGGED``, which
shows what fools the report; ``links.tsv``, the bias of each type's variance and share for its variants in each bin of ``LINKS``, also of
fits that did not converge, whose estimates the report gives as well; and ``counts.tsv``, how many fits stopped, gave a trait no model, found nothing they can measure or did
not converge. Only the last have effects to report on, but no intervals: they are in ``traits.tsv`` alone. ``benchmarks/results/variant_effects`` says what is judged and how."""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from scipy.stats import norm

from benchmarks import as_typed, drivers, panel_people, run, side_by_side
from benchmarks.drivers_map import APART
from benchmarks.simulate import CODES_PER_ALLELE
from sv_pgs.draw_laws import STORED, SampledDraws
from sv_pgs.effects_by_type import ALL, ALL_STRUCTURAL, SMALL, UNKNOWN, Fitted, Layout, Tally, covariances, drawn, finding, quantities, variant_types

WORKING_BYTES = 1_000_000_000
SOURCE = ("ratio_to_small", "variance_beyond_small", "slope_with_frequency", "slope_with_length")
"""The quantities that are about where effects come from."""
OVER_PEOPLE = ("genetic_variance", "share")
"""How the names of the quantities begin that are variances over people. They have a second truth, about the variants as they were typed (``as_typed``)."""
REACH = 2.0
"""How far links count for that one, in centimorgans: the width of the taper that predicts best in people it wasn't made from."""
TAGGED = "best_r2_with_a_small_variant"
"""How well small variants tell a trait's SVs: the mean over them of each one's largest r2 with an SNV or short indel, weighted by its true variance."""
LINKS = (0.0, 0.2, 0.5, 0.8, 1.0)
"""The bins of a variant's largest r2 with one of the other kind: an SV's or a repeat's with an SNV or short indel, and theirs with an SV. They
don't depend on which variants have an effect, so a posterior that is right has no bias in any."""
BIAS = 0.1
"""The largest bias that is allowed."""
REAL = "real haplotypes"
FITS = "package", "without_svs", "best"
"""The posteriors: a fit with and without the SVs, and the exact one under the true prior."""
THIRDS = ("weakest third", "middle third", "strongest third")
COVARIATES = 0.2**2 + 0.2**2 / 4
"""The variance age and sex give a trait in ``drivers.simulate``."""
JUDGED = ("traits", "coverage", "coverage_se", "mean_estimate", "mean_truth", "median_estimate_over_truth", "wholly_above_1", "cannot_tell", "mean_typed", "coverage_of_typed")
SUMMARY = ("moved", "fit", "people", "studies", "strength", "type", "quantity", *JUDGED)
BY_KNOB = ("knob", "from", "to", "moved", "fit", "people", "type", "quantity", *JUDGED)
BY_LINK = ("moved", "fit", "settled", "type", "r2_from", "r2_to", "quantity", "traits", "studies", "mean_estimate", "mean_truth", "bias", "bias_low", "bias_high", "says")
COUNTS = ("moved", "fit", "studies", "stopped", "traits", "without_a_model", "found_nothing", "not_settled")
TRAITS = ("point", "seed", "moved", "fit", "people", "trait", "settled", "alike", "strength", "cases", "tagged", "quantity", "estimate", "low", "high", "says", "truth", "typed")


class Row(NamedTuple):
    """One quantity of one type in one trait's fit, with its truth."""

    point: int
    seed: int
    moved: str
    fit: str
    people: str
    trait: int
    settled: bool  # the search for the prior ended where it wanted to: what a score's variances also ask for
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
    typed: float  # the truth about the variants as they were typed, NaN for a quantity that has none


class Part(NamedTuple):
    """What the variants of one type in bin ``link`` of LINKS, or in all of them (-1), carry in one trait's fit, and in truth."""

    point: int
    seed: int
    moved: str
    fit: str
    trait: int
    settled: bool
    kind: str
    link: int
    quantity: str
    estimate: float
    truth: float


@dataclass(frozen=True)
class Drawn:
    """Draws of the ``effects`` [records, draws] per allele, with what ``effects_by_type.drawn`` asks of a fit's."""

    effects: np.ndarray
    genes: None = None

    @property
    def shape(self) -> tuple[int, ...]:
        return self.effects.shape

    @property
    def draw_count(self) -> int:
        return self.shape[1]

    def tile(self, start: int, stop: int) -> np.ndarray:
        return self.effects[start:stop]

    def random_weights(self, start: int, stop: int) -> np.ndarray:
        return np.random.default_rng([start, stop]).exponential(size=(stop - start, self.shape[1]))


def study_of(line: Mapping[str, Any]) -> tuple[int, int, str]:
    """What names a study: its point, its seed and what was moved, its knobs or the haplotypes its people are made of."""
    return line["point"], line["seed"], ",".join([*([REAL] if line.get("haplotypes") == "real" else []), *line["moved"]])


def known(layout: Layout, variance: np.ndarray, square: np.ndarray, covariance: np.ndarray, size: float = 1.0) -> dict[tuple[str, str], float]:
    """The quantities where the effects, or their expected squares, are known: ``variance`` and ``square`` as ``Tally.add`` takes them, one
    number for each record, and the ``covariance`` [types, types] between what the types give the people; one unit of an effect is ``size`` standard deviations of the trait."""
    tally = Tally(layout, 1)
    tally.add(0, variance[:, None], square[:, None], np.ones((variance.size, 1)))
    with np.errstate(divide="ignore", invalid="ignore"):
        return {key: float(found[0]) for key, found in quantities(tally, covariance[:, :, None], size).items()}


def best_r2(codes: np.ndarray, asked: np.ndarray, small: np.ndarray) -> np.ndarray:
    """The largest r2 of each ``asked`` record with a ``small`` one; 0 for a record that doesn't vary."""
    centred = codes.astype(np.float32)
    centred -= centred.mean(axis=1, keepdims=True)
    lengths = np.linalg.norm(centred, axis=1, keepdims=True)
    centred /= np.where(lengths > 0, lengths, np.inf)
    return np.square(centred[asked] @ centred[small].T).max(axis=1, initial=0.0)


def carried(values: np.ndarray, groups: Mapping[tuple[str, int], np.ndarray], size: float) -> dict[tuple[str, int, str], np.ndarray]:
    """What each group of sets of variants carries, in every draw: Cov(g_c, g) in variances of the trait, and its share of Var(g). ``values``
    [sets, people, draws] are the genetic values that each set gives the people, of which one unit is ``size`` standard deviations of the trait."""
    centred = values - values.mean(axis=1, keepdims=True)
    whole, found = centred.sum(axis=0), {}
    total = np.mean(whole * whole, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        for (kind, link), members in groups.items():
            held = np.mean(centred[members].sum(axis=0) * whole, axis=0)
            found[kind, link, "variance"], found[kind, link, "share"] = held * size**2, held / total
    return found


def linked(layout: Layout, nearest: np.ndarray) -> tuple[Layout, dict[tuple[str, int], np.ndarray]]:
    """The layout with each type split by the bins of LINKS its records' ``nearest`` r2 are in, and the sets that make up each type in each
    bin and in all (-1), as well as the SVs, the small variants and all records together."""
    bins = len(LINKS) - 1
    sets, index = np.unique(layout.index * bins + np.searchsorted(LINKS[1:-1], nearest, side="right"), return_inverse=True)
    groups = {(ALL, -1): np.arange(sets.size)}
    for kind, places in layout.groups().items():
        here = np.isin(sets // bins, places)
        groups |= {(kind, link): np.flatnonzero(here & ((link < 0) | (sets % bins == link))) for link in range(-1, bins)}
    return replace(layout, types=tuple(map(str, sets)), index=index), {key: members for key, members in groups.items() if members.size}


def studied(path: Path, line: Mapping[str, Any], fit: str, panel: Path | None) -> tuple[list[Row], list[Part]]:
    """The rows of the posterior that ``fit`` kept in ``path``, ``line`` the study's own (``drivers.gathered``). The exact one is settled where its chains agree."""
    kept, knobs = np.load(path), line["knobs"]
    if (real := line.get("haplotypes") == "real") and panel is None:
        raise ValueError("this study's people are made of real haplotypes: --panel says where they are")
    study = drivers.simulate(knobs, line["seed"], panel_people.Panel(panel) if real else None)
    training, records, rows, by_link = study.training, study.records, [], []
    if not np.allclose(kept["effects"], study.effects, rtol=1e-6, atol=0.0):
        raise ValueError(f"{path.name}: the study did not come out as it was fitted")
    classes = records["class_names"][records["kind"]]
    classes = np.char.replace(classes.astype(str), "sv_", "").astype(object)
    quality = records["quality"].astype(np.float64)
    genotyped = as_typed.linked(study.genotypes, quality, records["frequency"].astype(np.float64), study.covariates[:, 2:])
    genotyped = genotyped._replace(covariance=genotyped.covariance * as_typed.taper(records["centimorgans"].astype(np.float64), REACH))
    for trait in range(study.traits.shape[1]):
        ending = line[fit][trait]
        if fit == "best":
            settled, law = ending["apart"] <= APART, Drawn(kept[f"trait{trait}_effects"].T.astype(np.float64))
            fitted, scales = np.arange(law.shape[0]), np.full(law.shape[0], float(CODES_PER_ALLELE))
        elif not kept[f"trait{trait}_store_rows"].size or ending["found_nothing"] == "yes":
            continue
        else:
            fitted, scales, settled = kept[f"trait{trait}_store_rows"], kept[f"trait{trait}_signed_scales"].astype(np.float64), ending["settled"] == "yes"
            law = SampledDraws.from_arrays({name: kept[key] for name in STORED if (key := f"trait{trait}_{name}") in kept})
        frequency, length = records["frequency"][fitted], records["sv_length"][fitted].astype(np.float64)
        types = variant_types(classes[fitted], length)
        layout = Layout.of(types, records["chromosome"][fitted], records["position"][fitted], frequency, length)

        outcome = study.traits[:training, trait]
        liability = np.sqrt(1 - knobs["heritability"] + COVARIATES + study.genetic[:training, trait].var()) if knobs["cases"] else outcome.std()
        size = 1.0 / liability
        if knobs["cases"] and fit != "best":  # its effects are log odds
            cases = float(outcome.mean())
            size = cases * (1 - cases) / norm.pdf(norm.isf(cases))

        def centred(rows: np.ndarray) -> np.ndarray:
            codes = study.codes[rows].astype(np.float32)
            return codes - codes[:, :training].mean(axis=1, keepdims=True)

        per_unit = np.full(len(study.codes), float(CODES_PER_ALLELE))
        (tally, everybody), = drawn([Fitted(law, fitted, scales, layout)], centred, per_unit, study.codes.shape[1], WORKING_BYTES, 1)
        effects = study.effects[trait][fitted] / liability
        expected = (study.causal * study.variance)[fitted] / liability**2
        among = as_typed.Linked(genotyped.covariance[np.ix_(fitted, fitted)], genotyped.lost[fitted])
        typed = as_typed.best_effects(among, quality[fitted], effects[:, None])[:, 0]
        structural, small, nearest = np.isin(layout.index, layout.groups().get(ALL_STRUCTURAL, [])), np.isin(types, SMALL), np.zeros(fitted.size)
        for asked, others in ((~small, small), (small, structural)):
            nearest[asked] = best_r2(study.codes[fitted, :training], asked, others)
        weight = (effects**2 * study.spread[fitted])[structural]
        tagged = float(weight @ nearest[structural] / weight.sum()) if weight.any() else np.nan
        strength = training * knobs["heritability"] / max(int(np.count_nonzero(study.effects[trait])), 1)
        about = (trait, settled, knobs["sv_variance"] is None, strength, knobs["cases"], tagged)
        for people, chosen in (("in training", slice(0, training)), ("new", slice(training, None))):
            values = np.array([effects[layout.index == kind] @ study.genotypes[fitted[layout.index == kind], chosen] for kind in range(len(layout.types))])
            true = covariances(values[:, :, None])[:, :, 0]
            here = known(layout, effects**2 * study.spread[fitted], effects**2, true)
            source = known(layout, expected * study.spread[fitted], expected, true)
            values = np.array([typed[layout.index == kind] @ study.codes[fitted[layout.index == kind], chosen] for kind in range(len(layout.types))]) / CODES_PER_ALLELE
            read = known(layout, typed**2 * study.spread[fitted], typed**2, covariances(values[:, :, None])[:, :, 0])
            for (kind, quantity), over_draws in quantities(tally, covariances(everybody[:, chosen]), size).items():
                if people == "new" and not quantity.startswith(OVER_PEOPLE):
                    continue  # the others are sums over records alone
                found, truth = finding(quantity, over_draws), (source if quantity in SOURCE else here)[kind, quantity]
                as_read = read[kind, quantity] if quantity.startswith(OVER_PEOPLE) else np.nan
                rows.append(Row(*study_of(line), fit, people, *about, kind, quantity, found.estimate, found.low, found.high, found.verdict, truth, as_read))

        split, groups = linked(layout, nearest)
        (_tally, fine), = drawn([Fitted(law, fitted, scales, split)], lambda rows: centred(rows)[:, :training], per_unit, training, WORKING_BYTES, 1)
        true = np.array([effects[split.index == place] @ study.genotypes[fitted[split.index == place], :training] for place in range(len(split.types))])
        by_draw, truths = carried(fine, groups, size), carried(true[:, :, None], groups, 1.0)
        by_link += [Part(*study_of(line), fit, trait, settled, *key, float(np.mean(values)), float(truths[key][0])) for key, values in by_draw.items()]
    return rows, by_link


def bias(members: Sequence[Part]) -> tuple[float, float, float, str]:
    """The mean estimate over the mean truth, less 1; the 95% interval of that, in which the traits of one study count together; and whether
    all of it lies within BIAS or beyond."""
    estimate, truth = (sum(getattr(row, name) for row in members) for name in ("estimate", "truth"))
    if not truth:
        return np.nan, np.nan, np.nan, ""
    off: dict[tuple[Any, ...], float] = defaultdict(float)
    for row in members:
        off[row[:3]] += row.estimate - estimate / truth * row.truth
    value, count = estimate / truth - 1, len(off)
    if count < 2:
        return value, np.nan, np.nan, ""
    reach = 1.96 * float(np.sqrt(count / (count - 1) * sum(each**2 for each in off.values()))) / abs(truth)
    return value, value - reach, value + reach, "within" if abs(value) + reach <= BIAS else "beyond" if abs(value) - reach > BIAS else "not clear"


def by_links(parts: Iterable[Part]) -> list[dict[str, object]]:
    """``BY_LINK`` for each fit, type and bin, and once more for the studies whose settings were also given to people of real haplotypes."""
    parts = [part for part in parts if np.isfinite(part.estimate) and np.isfinite(part.truth)]
    real = {part[:2] for part in parts if part.moved == REAL}
    groups: dict[tuple[Any, ...], list[Part]] = defaultdict(list)
    for part in parts:
        for moved in (part.moved, *(["the settings of those with real haplotypes"] if not part.moved and part[:2] in real else [])):
            groups[moved, part.fit, part.settled, part.kind, part.link, part.quantity].append(part)
    made = []
    for (moved, fit, settled, kind, link, quantity), members in sorted(groups.items()):
        ends = (LINKS[0], LINKS[-1]) if link < 0 else LINKS[link : link + 2]
        means = (float(np.mean([getattr(part, name) for part in members])) for name in ("estimate", "truth"))
        made.append(dict(zip(BY_LINK, (moved, fit, settled, kind, *ends, quantity, len(members), len({part[:3] for part in members}), *means, *bias(members)))))
    return made


def judged(members: Sequence[Row]) -> tuple[object, ...]:
    """``JUDGED`` over some traits. The standard error takes the traits of one study together."""
    held = defaultdict(list)
    for row in members:
        held[row.point, row.seed, row.moved].append(row.low <= row.truth <= row.high)
    means = np.array([np.mean(values) for values in held.values()])
    truth, estimate = (np.array([getattr(row, name) for row in members]) for name in ("truth", "estimate"))
    ratios = estimate[truth != 0] / truth[truth != 0]
    typed = [row for row in members if np.isfinite(row.typed)]
    return (
        len(members), np.mean([row.low <= row.truth <= row.high for row in members]), means.std(ddof=1) / np.sqrt(means.size) if means.size > 1 else np.nan,
        estimate.mean(), truth.mean(), np.median(ratios) if ratios.size else np.nan, np.mean([row.low > 1.0 for row in members]), np.mean([row.says == UNKNOWN for row in members]),
        np.mean([row.typed for row in typed]) if typed else np.nan, np.mean([row.low <= row.typed <= row.high for row in typed]) if typed else np.nan,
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
            groups[1 + int(np.searchsorted(edges, value)) if value else 0, row.moved, row.fit, row.people, row.kind, row.quantity].append((row, value))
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
            groups[row.moved, row.fit, row.people, "SVs like small variants" if row.alike else "the others", strength, row.kind, row.quantity].append(row)
    return [dict(zip(SUMMARY, (*key, *judged(members)))) for key, members in sorted(groups.items())]


def counts(studies: Sequence[Mapping[str, Any]]) -> list[dict[str, object]]:
    """``COUNTS`` for each fit that was asked for, a trait under the first ending that fits; all but ``stopped`` are about the studies whose fit
    did not stop."""
    made = []
    for moved, fit in product(sorted({study_of(line)[2] for line in studies}), ("package", "without_svs")):
        here = [line for line in studies if study_of(line)[2] == moved]
        ended = [line[fit] for line in here if fit in line]
        stopped = sum(fit in line["failed"] for line in here)
        traits = [trait for fitted in ended for trait in fitted]
        if ended or stopped:
            made.append(dict(zip(COUNTS, (
                moved, fit, len(ended) + stopped, stopped, len(traits), sum(not trait["components"] for trait in traits),
                sum(bool(trait["components"]) and trait["found_nothing"] == "yes" for trait in traits),
                sum(bool(trait["components"]) and trait["found_nothing"] == "no" and trait["settled"] == "no" for trait in traits),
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
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--panel", type=Path, help="the folder that panel_people prepared, for studies on people of real haplotypes")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    arguments = parser.parse_args()
    of_run = {folder: drivers.gathered(side_by_side.read(folder / run.LINES)) for folder in arguments.runs}
    studies = [study for found in of_run.values() for study in found]
    fits = {run.kept(folder, study["setting"], study["seed"] - study["point"], fit): (study, fit) for folder, found in of_run.items() for study in found for fit in FITS if fit in study}
    if missing := sorted(path.stem for path in fits if not path.exists()):
        print(f"{len(missing)} fits have no kept posterior: {' '.join(missing[:20])}", file=sys.stderr)
    rows, parts, failed = [], [], []
    with ProcessPoolExecutor(arguments.workers) as pool:
        waiting = {pool.submit(studied, path, *fit, arguments.panel): path.stem for path, fit in sorted(fits.items(), key=lambda item: item[0]) if path.exists()}
        for done in as_completed(waiting):
            try:
                found = done.result()
                rows += found[0]
                parts += found[1]
            except Exception as error:  # one study that can't be read is named and counted, the others go on
                failed.append(waiting[done])
                print(f"FAILED {waiting[done]}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
    if not rows:
        raise SystemExit(f"none of {len(fits)} fits could be read")
    rows.sort()
    arguments.out.mkdir(parents=True, exist_ok=True)
    (arguments.out / "counts.tsv").write_text(table(COUNTS, counts(studies)), encoding="utf-8")
    chosen = [row for row in rows if row.quantity == "genetic_variance" or row.kind == ALL_STRUCTURAL and row.quantity in ("share", "ratio_to_small")]
    (arguments.out / "traits.tsv").write_text(table(TRAITS, [row._asdict() for row in chosen]), encoding="utf-8")
    settled = [row for row in rows if row.settled]
    valued, named = ([row for row in some if row.settled and np.isfinite(row.truth) and np.isfinite(row.estimate)] for some in (rows, chosen))
    print(f"{len(settled) - len(valued)} of {len(settled)} numbers of settled fits have no value or no truth and are left out of the tables of groups")
    (arguments.out / "summary.tsv").write_text(table(SUMMARY, summary(valued)), encoding="utf-8")
    (arguments.out / "knobs.tsv").write_text(table(BY_KNOB, by_knob(named, {study_of(study): study["knobs"] for study in studies})), encoding="utf-8")
    (arguments.out / "links.tsv").write_text(table(BY_LINK, by_links(parts)), encoding="utf-8")
    print(f"{len(waiting) - len(failed)} fits read, {len(failed)} failed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
