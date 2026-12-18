"""The held-out comparisons of all traits together: the report's main number, whom it leaves out, and the tables of ACROSS_TRAITS, TRAIT_COVARIANCE
and HETEROGENEITY."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import Any, Container, Mapping, Sequence

import numpy as np
from scipy import stats

from all_of_us import held_out_comparison
from all_of_us.config import WorkspaceConfig
from all_of_us.held_out_comparison import Measured, correlation_of, covariance, hommel_adjusted, relative_gain, weighted_sum, with_interval
from all_of_us.output_tables import ACROSS_TRAITS, ALL_TRAITS, HETEROGENEITY, Rows, TRAIT_COVARIANCE, number_text
from all_of_us.people import Cohort
from sv_pgs._typing import BoolArray

MAIN, EVERYBODY = "main", "everybody"
"""Whom a row of ACROSS_TRAITS is about: the people of the main number, all but the config's ``left_out_people``, or everybody."""


def listed_people(path: str | Path) -> set[str]:
    """The research IDs of a list: one a line, or a tab-separated table's column ``research_id``."""
    with Path(path).open(encoding="utf-8") as handle:
        rows = [line.rstrip("\n").split("\t") for line in handle if line.strip()]
    if rows and "research_id" in rows[0]:
        column = rows[0].index("research_id")
        return {row[column] for row in rows[1:]}
    return {row[0] for row in rows}


def main_people(config: WorkspaceConfig, cohort: Cohort) -> tuple[BoolArray | None, str]:
    """Who of the cohort counts in the main number, all but the config's ``left_out_people``, and what the report says of that list: never one of
    its IDs or how many there are. Nobody counts (None) without a list that names somebody of this run: a missing or wrong list would leave
    nobody out, and the number would look right."""
    path, again = config.left_out_people, "and start the run again with the same commit: only the report and the export are made again"
    if path is None:
        return None, f"no main number: the run config's left_out_people is null. Put the path of a list of research IDs there {again}"
    if not path.is_file():
        return None, f"no main number: the run config's left_out_people is no file on this machine. Correct the path {again}"
    listed = listed_people(path)
    main = np.array([one not in listed for one in cohort.research_ids], dtype=bool)
    if main.all():
        return None, f"no main number: nobody of this run is on the list left_out_people. Give it research IDs {again}"
    found = "" if listed <= set(cohort.research_ids) else " Some IDs of the list weren't found in this run."
    return main, "The people of the run config's left_out_people are left out." + found


@dataclass(frozen=True, slots=True)
class Tested:
    """Two methods' partial r^2 of one trait on the same ``people``, in one report cell, each as a sum over traits takes it (``summand``), and the trait's
    ``weight`` in the relative gain of the sums: its people over its ``liability_scale``, which is the precision that its number of people and its share of
    cases give a gain, whatever the gain is. Both are everybody's, whose counts the report shows, also for MAIN: a reader finds the weights from the
    shares, and from other weights how many people are left out. ``not_counted`` is why a number for all traits doesn't take the trait."""

    pair: tuple[str, str]
    cell: tuple[str, str]
    trait: str
    people: str
    weight: float
    candidate: Measured
    baseline: Measured
    not_counted: tuple[str, ...] = ()

    @property
    def gain(self) -> Measured:
        return self.candidate - self.baseline


UNREAD = Measured(math.nan, np.zeros(1, dtype=np.int64), np.full(1, math.nan))
"""A partial r^2 that nobody may see or that there is none of."""
CANNOT_BE_SCORED = "cannot be scored"
"""Why a quarantined trait doesn't count (QUARANTINED)."""
OWN_GAIN_ERROR = 0.05
"""How often the second number may name any trait that doesn't gain: 5%, the usual rate, over all the traits together (``_own_gains``)."""
TOO_FEW = "too few people to show"
"""Why a trait doesn't count whose people in a cell are 1 to 20, or would give the number of 1 to 20 others away."""


def _leaders(shares: Mapping[str, float]) -> str:
    """The fewest traits that have more than half of the summed r^2, in words."""
    names, held = [], 0.0
    for name, share in sorted(shares.items(), key=lambda item: -item[1]):
        names.append(f"{name} ({share:.0%})")
        held += share
        if held > 0.5:
            break
    return f"{', '.join(names)} of {len(shares)} traits: more than half of the baseline's weighted sum, and so of the relative gain"


def _own_gains(counted: Sequence[Tested]) -> dict[str, float]:
    """Each trait's one-sided p-value that the candidate predicts it no better, corrected for the number of traits (Hommel 1988). The traits at most at
    OWN_GAIN_ERROR are the second number: a gain that only a few badly predicted traits have is lost in the sum of all, which others lead. The gain is
    read on r and not on r^2, whose test is too strict near 0: of made-up studies where 3 of 20 badly predicted traits gain, it sees one in 32 to 61% and
    the test on r in 56 to 75%."""
    z_scores = [(correlation_of(one.candidate) - correlation_of(one.baseline)).z_score for one in counted]
    return dict(zip((one.trait for one in counted), hommel_adjusted(stats.norm.sf(z_scores)).tolist()))


def _across_row(
    tested: Tested, fold: int, relative: tuple[float, float, float], share: float, counted: str, led_by: str = "", own_p: float = math.nan, own_gains: str = "",
) -> tuple[Any, ...]:
    gain = tested.gain
    return ACROSS_TRAITS.row(
        *tested.pair, *tested.cell, tested.trait, tested.people, fold, *relative, *with_interval(gain.estimate, gain.standard_error),
        gain.z_score, 2.0 * stats.norm.sf(abs(gain.z_score)), tested.baseline.estimate, share, own_p, notes=(counted, led_by, own_gains),
    )


def _all_traits(traits: Sequence[Tested], fold: int) -> tuple[tuple[Any, ...], dict[str, float], dict[str, float], list[Tested]]:
    """The row of ``traits`` together, each one's share of its weighted sum (none where the sum may be 0: they would say nothing) and its own gain's
    p-value (``_own_gains``), and the mean of their gains, none where no trait counts."""
    # In one order, so that the last digit and the reasons are the same however the traits are listed.
    first, traits = traits[0], sorted(traits, key=lambda one: one.trait)
    counted = [one for one in traits if not one.not_counted]
    reasons = Counter(why for one in traits for why in one.not_counted)
    said = "; ".join([f"{len(counted)} of {len(traits)} traits", *(f"{why}: {number}" for why, number in reasons.items())])
    if not counted:
        return ACROSS_TRAITS.row(*first.pair, *first.cell, ALL_TRAITS, first.people, fold, notes=(said, "", "")), {}, {}, []
    candidates, baselines = [one.candidate for one in counted], [one.baseline for one in counted]
    whole = sum(one.weight for one in counted)
    weights, equal = [one.weight / whole for one in counted], [1.0 / len(counted)] * len(counted)
    mean = replace(first, trait=ALL_TRAITS, weight=whole, candidate=weighted_sum(candidates, equal), baseline=weighted_sum(baselines, equal), not_counted=())
    summed = weighted_sum(baselines, weights)
    relative = relative_gain(weighted_sum(candidates, weights), summed)
    known = np.isfinite(relative[0])
    shares = {one.trait: weight * one.baseline.estimate / summed.estimate for one, weight in zip(counted, weights)} if known else {}
    own = _own_gains(counted)
    named = [trait for trait, p_value in own.items() if p_value <= OWN_GAIN_ERROR]
    found = f"{len(named)} of {len(counted)} traits" + (f": {', '.join(named)}" if named else "")
    return _across_row(mean, fold, relative, 1.0, said, _leaders(shares) if known else "", own_gains=found), shares, own, [mean]


def across_traits(tested: Sequence[Tested], fold: int, no_main: str, few_apart: Container[tuple[str, str]] = ()) -> dict[str, Rows]:
    """The rows of ACROSS_TRAITS, TRAIT_COVARIANCE and HETEROGENEITY by file name, of tests that were all read on the test ``fold``. Every error is the sum of what each family adds to it
    (``Measured``), so the correlation of two traits on the same people is in it, and that of two groups with relatives in both.

    The number for all traits is the relative gain of the weighted sums, and beside it stands the plain mean of the traits' gains. The weights
    (``Tested``) never read a result. Unweighted, the rarest diseases have the largest errors by far on the scale of the liability and drown what
    the others gain. And weighted by the errors that were found (a fixed effect), a trait that nothing predicts, or whose two scores are nearly
    the same, has the smallest error, so that such traits take nearly all of the weight.

    Which traits count is the pre-registration's rule (benchmarks/bench_real/SV_GAIN_PRESPEC.txt): not one with a fit that didn't converge
    (amendment 8), since its gain measures where the optimizer stopped, nor, between the two arms, one where an arm found no genetic signal
    (amendment 2). Each keeps its own row.

    The second number, ``own_gains``, counts and names the traits whose own gain is seen (``_own_gains``). It was chosen on made-up data for the gain that
    the first misses, one that only a few badly predicted traits have.

    Where ``tested`` has nobody of MAIN, ``no_main`` says why. In a cell of ``few_apart`` everybody and the main people differ by so few that only
    the main number is given."""
    tables: dict[str, Rows] = {table.name: [] for table in (ACROSS_TRAITS, TRAIT_COVARIANCE, HETEROGENEITY)}
    by_comparison: dict[tuple[tuple[str, str], tuple[str, str]], dict[str, list[Tested]]] = {}
    for one in tested:
        by_comparison.setdefault((one.pair, one.cell), {}).setdefault(one.people, []).append(one)
    singles, means = [], []
    for (pair, cell), groups in by_comparison.items():
        def unsaid(people: str, why: str) -> tuple[Any, ...]:
            return ACROSS_TRAITS.row(*pair, *cell, ALL_TRAITS, people, fold, notes=(why, "", ""))

        traits = groups.get(MAIN, groups[EVERYBODY])
        together, shares, own, mean = _all_traits(traits, fold)
        if MAIN not in groups:
            both = unsaid(MAIN, no_main), together
        elif cell in few_apart:
            both = together, unsaid(EVERYBODY, "not shown: too few people make the difference")
        else:
            both = together, _all_traits(groups[EVERYBODY], fold)[0]
        tables[ACROSS_TRAITS.name] += both
        tables[ACROSS_TRAITS.name] += [
            _across_row(
                one, fold, relative_gain(one.candidate, one.baseline), shares.get(one.trait, math.nan), f"no: {', '.join(one.not_counted)}" if one.not_counted else "yes",
                own_p=own.get(one.trait, math.nan), own_gains="" if one.not_counted else "yes" if own[one.trait] <= OWN_GAIN_ERROR else "no",
            )
            for one in traits
        ]
        read = [one for one in traits if np.isfinite(one.gain.estimate)]
        singles += read
        means += mean
        between = covariance([one.gain for one in read]) if read else None
        tables[TRAIT_COVARIANCE.name] += [
            TRAIT_COVARIANCE.row(*pair, *cell, read[first].trait, read[second].trait, between[first, second])
            for first in range(len(read)) for second in range(first, len(read))
        ]
    # A grouping's levels against each other, for each trait and for the traits' mean gain; the cell "all" has one level.
    by_level: dict[tuple[str, ...], dict[str, Measured]] = {}
    for one in (*singles, *means):
        by_level.setdefault((one.trait, *one.pair, one.cell[0]), {})[one.cell[1]] = one.gain
    for key, gains in by_level.items():
        if len(gains) > 1:
            estimates = [gain.estimate for gain in gains.values()]
            found = held_out_comparison.meta_analysis(np.array(estimates), covariance(list(gains.values())))
            tables[HETEROGENEITY.name].append(HETEROGENEITY.row(
                *key, ";".join(gains), ";".join(map(number_text, estimates)), found.heterogeneity_q, len(gains) - 1, found.heterogeneity_p,
            ))
    return tables
