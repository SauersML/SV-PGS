"""Which penalty weights at infinity should a search try, in what order, and from where? Whole fits by several rules, without LD.

    python -m benchmarks.prior_study.closed_weights --seeds 0 16 --workers 15 > rows.tsv

A problem has 3,000 records in four classes (70%, 20%, 7% and 3% of them) and eight annotations, six of one column and two of four: 14 penalty
weights. A record's effect is zero, or with probability ``share`` normal with variance .01 exp(a class's shift + the annotations'
part). Each class but the largest has a shift of log 4 with probability 1/4, and each annotation a part with probability 1/4. As in
``unlinked`` an effect's estimate has a precision uniform on [100, 800], and the r2 with the genetic value of new people is exact.

The rules by which a search tries the weights that are at infinity:

    package     the package's: those to which the quadratic model of the log likelihood promises more than the tolerance, the highest promise first,
                each by following V uphill from the model's place (``engine._promised_gains``, ``engine._release``)
    package N   the same, but a round ends after N weights that were tried in vain
    centre      every weight in its order, at the middle of its range, from three starts (the package's until 2026-12-16)
    nine        every weight at nine places over its range from the upper end down, x from place to place and from the flat start, and the best
                of all is taken: the thorough reference

"then all" goes on where such a fit ended: every weight that is still at infinity is tried once more by the rule ``centre`` (or ``nine``), and
if one opens, the fit continues by its own rule from there. ``missed`` names the weights at infinity at the fit's end for which V is higher by more than the
tolerance at one of nine places over their range, and ``hidden`` is the largest such gain; what it takes to find that is not counted.
"""
from __future__ import annotations

import argparse
import inspect
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from functools import partial
from itertools import product

import numpy as np

from benchmarks.prior_study import unlinked
from sv_pgs import scale_mixture_ep as engine

RECORDS, CLASS_SHARES, COLUMNS = 3000, (0.7, 0.2, 0.07, 0.03), (1, 1, 1, 1, 1, 1, 4, 4)
BYTES, TOLERANCE = unlinked.WORKING_BYTES, unlinked.TOLERANCE
SHARES = (0.05, 0.2, 1.0)
FIELDS = (
    "share", "seed", "stage", "rule", "evidence", "r2", "r2_true_prior", "objectives", "objectives_in_trials", "values", "seconds", "plans", "tried", "opened",
    "certified", "open", "missed", "hidden",
)


def problem(share: float, seed: int) -> tuple[list[engine.ScaleMixturePrior], engine.Cavity, np.ndarray, np.ndarray]:
    """As ``unlinked.problem``: the prior without and with the annotations, the estimates, the effects and their variances."""
    rng = np.random.default_rng([seed, round(100 * share)])
    classes = np.repeat(np.arange(len(CLASS_SHARES)), np.round(np.array(CLASS_SHARES) * RECORDS).astype(np.int64))
    design = rng.standard_normal((RECORDS, sum(COLUMNS)))
    ends = np.cumsum(COLUMNS)
    groups = tuple(engine.AnnotationGroup(columns=np.arange(end - size, end), penalty=np.eye(size), name=f"annotation {i}") for i, (end, size) in enumerate(zip(ends, COLUMNS)))
    slopes = np.concatenate([(rng.random() < 0.25) * rng.standard_normal(size) / np.sqrt(size) for size in COLUMNS])
    shifts = np.where(np.arange(len(CLASS_SHARES)) > 0, (rng.random(len(CLASS_SHARES)) < 0.25) * np.log(4.0), 0.0)
    variance = 0.01 * np.exp(shifts[classes] + design @ slopes)
    effect = np.where(rng.random(RECORDS) < share, np.sqrt(variance) * rng.standard_normal(RECORDS), 0.0)
    precision = rng.uniform(100.0, 800.0, RECORDS)
    cavity = engine.Cavity(precision=precision, shift=precision * effect + np.sqrt(precision) * rng.standard_normal(RECORDS))
    offset = np.zeros(RECORDS)
    nodes, floor, top = engine.derived_lattice(cavity.precision, cavity.shift, offset, unlinked.LATTICE_ERROR)
    prior = engine.scale_mixture_prior(
        class_index=classes, log_variance_offset=offset, annotation_design=design, annotation_groups=groups, nodes=nodes, floor=floor, top=top,
    )
    return [engine.without_annotations(prior), prior], cavity, effect, variance


@dataclass
class Search:
    """What a rule is given: a place of the search with the weights ``edges`` at infinity, of which ``open_to`` may be tried."""

    prior: engine.ScaleMixturePrior
    weights: np.ndarray
    edges: frozenset[int]
    open_to: list[int]
    coefficients: np.ndarray
    structural: list[np.ndarray]
    value: float
    lower: np.ndarray
    upper: np.ndarray
    cavity: engine.Cavity
    correction: engine.CurvatureCorrection

    def at(self, position: int, log_weight: float, starts: Sequence[np.ndarray]) -> tuple | None:
        """(position, weights, edges, x, V) with weight ``position`` at ``log_weight``, where V is higher by more than the tolerance."""
        COUNTS["tried"] += 1
        weights = self.weights.copy()
        weights[position] = log_weight
        edges = self.edges - {position}
        bar = self.value + TOLERANCE
        found = engine._edge_evidence(self.prior, weights, edges, starts, self.cavity, self.correction, BYTES, TOLERANCE)
        return (position, weights, edges, found[0] @ found[1].coefficients, found[1].value) if found is not None and found[1].value > bar else None


def package(search: Search, misses: float = np.inf) -> tuple | None:
    if not search.open_to:
        return None
    here = search.prior, search.weights, search.edges
    missed = 0
    for promised, position, place in engine._promised_gains(*here, search.open_to, search.coefficients, search.cavity, BYTES, search.lower, search.upper):
        if promised <= TOLERANCE or missed >= misses:
            return None
        COUNTS["tried"] += 1
        found = engine._release(
            *here, position, place, search.coefficients, search.value, search.cavity, search.correction, BYTES, TOLERANCE,
            float(search.lower[position]), float(search.upper[position]),
        )
        if found is not None:
            weights = search.weights.copy()
            weights[position] = found[0]
            return position, weights, search.edges - {position}, found[1], np.nan
        missed += 1
    return None


def centre(search: Search) -> tuple | None:
    for position in search.open_to:
        found = search.at(position, 0.5 * (search.lower[position] + search.upper[position]), [search.coefficients, *search.structural])
        if found is not None:
            return found
    return None


def nine(search: Search) -> tuple | None:
    best = None
    for position in search.open_to:
        near = search.coefficients
        for place in np.linspace(search.upper[position], search.lower[position], 9):
            found = search.at(position, place, [near, search.structural[0]])
            if found is not None:
                near = found[3]
                best = found if best is None or found[4] > best[4] else best
    return best


Rule = Callable[[Search], "tuple | None"]
RULES: dict[str, Rule] = {
    "package": package, "package 1": partial(package, misses=1), "package 3": partial(package, misses=3), "centre": centre, "nine": nine,
}
COUNTS = dict.fromkeys(("objective", "in_trials", "value", "plans", "tried", "opened"), 0)
STATE: dict[str, object] = {"rule": centre, "trying": False}


def tried(prior, weights, edges, released, coefficients, flat, log_normal, value, lower, upper, cavity, correction):
    """The package's loop over the weights at infinity, by the rule in force."""
    search = Search(prior, weights, edges, [k for k in sorted(edges) if k not in released], coefficients, [flat, log_normal], value, lower, upper, cavity, correction)
    STATE["trying"] = True
    try:
        found = STATE["rule"](search)
    finally:
        STATE["trying"] = False
    COUNTS["opened"] += found is not None
    return found


def install() -> None:
    """Put ``tried`` in the place of the package's own loop, and count evaluations."""
    source = inspect.getsource(engine._maximize_evidence)
    start = source.index("            asked = sorted(edges - released_once)\n")
    end = source.index("        if not moved:\n            log_smoothing = weights.copy()")
    call = (
        "            found = _tried(prior, weights, edges, released_once, coefficients, flat, log_normal, current_value, lower, upper, cavity, correction)\n"
        "            if found is not None:\n"
        "                position, weights, infinite, coefficients, _value = found\n"
        "                released_once.add(position)\n"
        "                moved = True\n"
    )
    vars(engine)["_tried"] = tried
    exec(compile(source[:start] + call + source[end:], "the search with a rule of its own", "exec"), vars(engine))

    def counted(name: str, function: Callable) -> Callable:
        def call(*arguments, **named):
            COUNTS[name] += 1
            COUNTS["in_trials"] += name == "objective" and bool(STATE["trying"])
            return function(*arguments, **named)
        return call

    engine._data_objective = counted("objective", engine._data_objective)
    engine._data_value = counted("value", engine._data_value)
    engine.hyper_step = counted("plans", engine.hyper_step)


def begin() -> None:
    unlinked.one_thread()
    install()


def hidden(prior: engine.ScaleMixturePrior, cavity: engine.Cavity, end: engine.MixtureHyperparameters, value: float) -> dict[int, float]:
    """For each weight at infinity at a fit's ``end``, how much higher V is at the best of nine places over its range, where by more than the tolerance."""
    none = engine.CurvatureCorrection()
    prior = engine._anchored(prior, none, prior.coefficient_map @ end.coefficients)
    lower, upper = (np.array(ends) for ends in zip(*engine._smoothing_bounds(prior, engine._data_objective(prior, end.coefficients, cavity, BYTES))))
    edges = frozenset(int(k) for k in np.flatnonzero(end.log_smoothing == np.inf))
    flat = engine.initial_hyperparameters(prior).coefficients
    search = Search(prior, np.where(np.isinf(end.log_smoothing), upper, end.log_smoothing), edges, sorted(edges), end.coefficients, [flat], value, lower, upper, cavity, none)
    gains = {}
    for i in sorted(edges):
        near, best = end.coefficients, 0.0
        for place in np.linspace(upper[i], lower[i], 9):
            found = search.at(i, place, [near, flat])
            if found is not None:
                near, best = found[3], max(best, found[4] - value)
        if best > TOLERANCE:
            gains[i] = best
    return gains


def study(task: tuple[float, int], rules: Sequence[str]) -> list[dict[str, object]]:
    share, seed = task
    priors, cavity, effect, variance = problem(share, seed)

    def r2(mean: np.ndarray) -> float:
        size = float(mean @ mean)
        return float(effect @ mean) ** 2 / (float(effect @ effect) * size) if size else 0.0

    reachable = r2(unlinked.true_means(variance, share, cavity))
    second = float(np.mean(np.square(cavity.shift / cavity.precision) - 1.0 / cavity.precision))
    (place,) = engine.fit_place(priors[:1], [max(second, float(np.exp(priors[0].log_variance_grid[0])))], partial(unlinked.fixed_points, priors[0], cavity), BYTES, TOLERANCE)
    rows: list[dict[str, object]] = []
    seen: list[tuple[str, engine.MixtureHyperparameters, dict[int, float]]] = []

    def record(stage: str, rule: str, prior: engine.ScaleMixturePrior, fit: engine.OuterFit, spent: dict[str, float]) -> None:
        end = fit.hyperparameters
        kept = COUNTS.copy()
        for name, other, gains in seen:
            if name == stage and np.array_equal(np.isinf(other.log_smoothing), np.isinf(end.log_smoothing)) and np.allclose(other.coefficients, end.coefficients, atol=1e-6):
                break
        else:
            token = engine._STEP_CACHE.set({})
            try:
                gains = hidden(prior, cavity, end, float(fit.step.evidence))
            finally:
                engine._STEP_CACHE.reset(token)
            seen.append((stage, end, gains))
        COUNTS.update(kept)
        names = [block.name.replace(" ", "_") for block in prior.smoothing_blocks]
        rows.append({
            "share": share, "seed": seed, "stage": stage, "rule": rule, "evidence": float(fit.step.evidence), "r2": r2(engine.tilted_moments(prior, end, cavity, BYTES).mean),
            "r2_true_prior": reachable, "objectives": spent["objective"], "objectives_in_trials": spent["in_trials"], "values": spent["value"], "seconds": spent["seconds"],
            "plans": spent["plans"], "tried": spent["tried"], "opened": spent["opened"], "certified": "yes" if fit.certified else "no",
            "open": ",".join(name for name, weight in zip(names, end.log_smoothing) if np.isfinite(weight)) or "none",
            "missed": ",".join(names[i] for i in sorted(gains)) or "none", "hidden": max(gains.values(), default=0.0),
        })

    def fitted(prior: engine.ScaleMixturePrior, start: engine.MixtureHyperparameters, rule: Rule, spent: dict[str, float]) -> engine.OuterFit:
        before, began, STATE["rule"] = COUNTS.copy(), time.perf_counter(), rule
        (fit,) = engine.fit_hyperparameters([prior], [start], partial(unlinked.fixed_points, prior, cavity), BYTES, TOLERANCE)
        charge(spent, before, began)
        return fit

    def charge(spent: dict[str, float], before: dict[str, int], began: float) -> None:
        for name, count in COUNTS.items():
            spent[name] = spent.get(name, 0) + count - before[name]
        spent["seconds"] = spent.get("seconds", 0.0) + time.perf_counter() - began

    def continued(prior: engine.ScaleMixturePrior, fit: engine.OuterFit, rule: Rule, last: Rule, spent: dict[str, float]) -> engine.OuterFit:
        """The fit continued until one plan in which ``last`` tries every weight at infinity opens none."""
        while True:
            before, began, STATE["rule"] = COUNTS.copy(), time.perf_counter(), last
            end = fit.hyperparameters
            step = engine.hyper_step(prior, end, cavity, engine.CurvatureCorrection(), BYTES, TOLERANCE, release_provisional=True)
            charge(spent, before, began)
            if not np.any(np.isinf(end.log_smoothing) & np.isfinite(step.hyperparameters.log_smoothing)):
                return fit
            further = fitted(prior, step.hyperparameters, rule, spent)
            if not further.step.evidence > fit.step.evidence + TOLERANCE:
                return fit
            fit = further

    # Both stages of a fit are made by one rule; the second starts where the first one ended after its last round.
    for name, rule in ((name, RULES[name]) for name in rules):
        for last_name, last in (("centre", centre), ("nine", nine)) if name == "package" else (("centre", centre),):
            start = place
            for stage, prior in zip(("classes", "annotations"), priors):
                if stage == "annotations":
                    start = engine.embed_hyperparameters(priors[0], prior, start)
                spent: dict[str, float] = {}
                try:
                    fit = fitted(prior, start, rule, spent)
                    if last_name == "centre":
                        record(stage, name, prior, fit, spent)
                    fit = continued(prior, fit, rule, last, spent)
                    record(stage, f"{name}, then all by {last_name}", prior, fit, spent)
                except (FloatingPointError, np.linalg.LinAlgError) as error:
                    print(f"share {share:g} seed {seed} {stage} {name}: {error}", file=sys.stderr, flush=True)
                    break
                start = fit.hyperparameters
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs=2, required=True, help="the first seed, and the one after the last")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rules", nargs="+", choices=RULES, default=list(RULES))
    arguments = parser.parse_args()
    print(*FIELDS, sep="\t", flush=True)
    with ProcessPoolExecutor(arguments.workers, initializer=begin) as pool:
        waiting = {pool.submit(study, task, arguments.rules): task for task in product(SHARES, range(*arguments.seeds))}
        for done in as_completed(waiting):
            for row in done.result():
                print(*(f"{row[name]:.7g}" if isinstance(row[name], float) else row[name] for name in FIELDS), sep="\t", flush=True)


if __name__ == "__main__":
    main()
