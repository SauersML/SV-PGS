"""Which penalty weights at infinity should a search try, in what order, and from where? Whole fits by several rules, without LD.

    python -m benchmarks.prior_study.closed_weights --seeds 0 16 --workers 15 > rows.tsv

A problem has 3,000 records in four classes (70%, 20%, 7% and 3% of them) and eight annotations, six of one column and two of four: 14 penalty
weights. A record's effect is zero, or with probability ``share`` normal with variance .01 exp(a class's shift + the annotations'
part). Each class but the largest has a shift of log 4 with probability 1/4, and each annotation a part with probability 1/4. As in
``unlinked`` an effect's estimate has a precision uniform on [100, 800], and the r2 with the genetic value of new people is exact.

At a place whose weight i is at infinity, the quadratic model of the log likelihood gives the criterion V over the whole range of weight i in
closed form (``proposals``), all weights from one evaluation: the gain it promises, where, and x there. The rules:

    centre      every weight in its order, at the middle of its range, from three starts (what the package does)
    model N     the weights in the order of the promised gain, each at its promised place from its promised x alone; the round ends after N
                that bring nothing (``all``: after the last)
    promising   as ``model all``, but only the weights whose promised gain is above the tolerance
    asked       only the weights whose promised gain is above the tolerance, each as in ``centre``
    walk        the same weights, the highest promise first; the model only decides whether to try. From its place V is followed uphill along the
                weight by its own slope (``engine._uphill``), with x from place to place, beginning at the x of the closed place
    nine        every weight, at nine places over its range from the upper end down, x from place to place and from the flat start: the thorough reference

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
        """(position, weights, edges, (restriction, evidence)) with weight ``position`` at ``log_weight``, where V is higher by more than the tolerance."""
        COUNTS["tried"] += 1
        weights = self.weights.copy()
        weights[position] = log_weight
        edges = self.edges - {position}
        bar = self.value + TOLERANCE
        found = engine._edge_evidence(self.prior, weights, edges, starts, self.cavity, self.correction, BYTES, TOLERANCE, screen=bar)
        return (position, weights, edges, found) if found is not None and found[1].value > bar else None


def proposals(search: Search) -> list[tuple[float, int, float, np.ndarray]]:
    """(promised gain, weight, its logarithm, x) for each weight that may be tried, the highest gain first.

    With g and B the gradient and the curvature of the log likelihood on the penalized directions of weight i, all that stays free
    profiled out, in coordinates in which its penalty is lambda I, and b_k, c_k the eigenvalues of B and g along them:
    V(lambda) - V(infinity) = 1/2 sum c_k^2 / (b_k + lambda) - 1/2 sum log(1 + b_k / lambda), and x moves by c_k / (b_k + lambda)."""
    prior, x = search.prior, search.coefficients
    finite = [k for k in range(len(prior.smoothing_blocks)) if k not in search.edges]
    free = replace(prior, smoothing_blocks=tuple(prior.smoothing_blocks[k] for k in finite))
    objective = engine._data_objective(free, x, search.cavity, BYTES)
    _value, gradient, hessian = engine._penalized(free, objective, search.weights[finite], engine._penalty_matrix(free, search.weights[finite]), x)
    found = []
    for i in search.open_to:
        rest = search.edges - {i}
        view, allowed = engine._restricted_prior(prior, rest)
        factor = view.smoothing_blocks[[k for k in range(len(prior.smoothing_blocks)) if k not in rest].index(i)].factor
        curvature, slope = -allowed.T @ hessian @ allowed, allowed.T @ gradient
        _left, sizes, right = np.linalg.svd(factor)
        rank = int(np.sum(sizes > engine._HALF_PRECISION * sizes[0]))
        # Coordinates in which the penalty is lambda I, with the free directions following: x = moves y.
        penalized, kept = right[:rank].T / sizes[:rank], right[rank:].T
        moves = penalized - kept @ np.linalg.lstsq(kept.T @ curvature @ kept, kept.T @ curvature @ penalized, rcond=None)[0]
        b, axes = np.linalg.eigh(moves.T @ curvature @ moves)
        c = axes.T @ (moves.T @ slope)
        places = np.linspace(search.lower[i], search.upper[i], 400)
        weights = np.exp(places)[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            gains = 0.5 * np.sum(c * c / (b + weights), axis=1) - 0.5 * np.sum(np.log1p(b / weights), axis=1)
        gains[np.any(b + weights <= 0.0, axis=1)] = -np.inf
        best = int(np.argmax(gains))
        found.append((float(gains[best]), i, float(places[best]), x + allowed @ (moves @ (axes @ (c / (b + weights[best]))))))
    return sorted(found, key=lambda proposal: -proposal[0])


def centre(search: Search) -> tuple | None:
    for position in search.open_to:
        found = search.at(position, 0.5 * (search.lower[position] + search.upper[position]), [search.coefficients, *search.structural])
        if found is not None:
            return found
    return None


def model(search: Search, misses: float = np.inf, least: float = -np.inf) -> tuple | None:
    missed = 0
    for gain, position, log_weight, x in proposals(search) if search.open_to else []:
        if gain <= least or missed >= misses:
            return None
        found = search.at(position, log_weight, [x])
        if found is not None:
            return found
        missed += 1
    return None


def asked(search: Search) -> tuple | None:
    promised = {position for gain, position, _log_weight, _x in (proposals(search) if search.open_to else []) if gain > TOLERANCE}
    return centre(replace(search, open_to=[position for position in search.open_to if position in promised]))


def walk(search: Search) -> tuple | None:
    for gain, position, log_weight, x in proposals(search) if search.open_to else []:
        if gain <= TOLERANCE:
            return None
        view, allowed = engine._restricted_prior(search.prior, search.edges - {position})
        finite = [k for k in range(len(search.weights)) if k == position or k not in search.edges]
        lower, upper = search.lower[position], search.upper[position]
        # One unit of a log weight is a factor of e: the scale on which a penalty's hold on x changes.
        way = engine._uphill(float(log_weight), float(lower), float(upper), 1.0, TOLERANCE)
        place, starts, best = next(way), [allowed.T @ search.coefficients, allowed.T @ x], None
        while True:
            weights = search.weights.copy()
            weights[position] = place
            found = [engine._evidence(view, weights[finite], start, search.cavity, search.correction, BYTES, TOLERANCE) for start in starts]
            here = max((evidence for evidence in found if evidence is not None), key=lambda evidence: evidence.value, default=None)
            if here is None:
                break
            starts = [here.coefficients]
            if best is None or here.value > best[0]:
                best = here.value, place, allowed @ here.coefficients
            try:
                place = way.send((here.value, float(here.gradient[finite.index(position)])))
            except StopIteration:
                break
        # The certified V, with its line integrals, decides.
        opened = search.at(position, best[1], [best[2]]) if best is not None and best[0] > search.value + TOLERANCE else None
        if opened is not None:
            return opened
    return None


def nine(search: Search) -> tuple | None:
    best = None
    for position in search.open_to:
        near = search.coefficients
        for place in np.linspace(search.upper[position], search.lower[position], 9):
            found = search.at(position, place, [near, search.structural[0]])
            if found is not None:
                near = found[3][0] @ found[3][1].coefficients
                best = found if best is None or found[3][1].value > best[3][1].value else best
    return best


Rule = Callable[[Search], "tuple | None"]
RULES: dict[str, Rule] = {
    "centre": centre, "model 1": partial(model, misses=1), "model 2": partial(model, misses=2), "model 3": partial(model, misses=3), "model all": model,
    "promising": partial(model, least=TOLERANCE), "asked": asked, "walk": walk, "nine": nine,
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
    start = source.index("            for position in sorted(edges):\n")
    end = source.index("        if not moved:\n            log_smoothing = weights.copy()")
    call = (
        "            found = _tried(prior, weights, edges, released_once, coefficients, flat, log_normal, current_value, lower, upper, cavity, correction)\n"
        "            if found is not None:\n"
        "                position, weights, infinite, trial = found\n"
        "                released_once.add(position)\n"
        "                moved, coefficients = True, trial[0] @ trial[1].coefficients\n"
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
    for _gain, i, log_weight, x in proposals(search) if edges else []:
        near, best = end.coefficients, 0.0
        for place in sorted({log_weight, *np.linspace(lower[i], upper[i], 9)}, reverse=True):
            found = search.at(i, place, [near, x, flat])
            if found is not None:
                near, best = found[3][0] @ found[3][1].coefficients, max(best, found[3][1].value - value)
        if best > TOLERANCE:
            gains[i] = best
    return gains


def study(task: tuple[float, int]) -> list[dict[str, object]]:
    share, seed = task
    priors, cavity, effect, variance = problem(share, seed)

    def r2(mean: np.ndarray) -> float:
        size = float(mean @ mean)
        return float(effect @ mean) ** 2 / (float(effect @ effect) * size) if size else 0.0

    reachable = r2(unlinked.true_means(variance, share, cavity))
    second = float(np.mean(np.square(cavity.shift / cavity.precision) - 1.0 / cavity.precision))
    (place,) = engine.fit_place(priors[0], [max(second, float(np.exp(priors[0].log_variance_grid[0])))], partial(unlinked.fixed_points, priors[0], cavity), BYTES, TOLERANCE)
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
        (fit,) = engine.fit_hyperparameters(prior, [start], partial(unlinked.fixed_points, prior, cavity), BYTES, TOLERANCE)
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
    for name, rule in RULES.items():
        for last_name, last in (("centre", centre), ("nine", nine)) if name == "walk" else (("centre", centre),):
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
    arguments = parser.parse_args()
    print(*FIELDS, sep="\t", flush=True)
    with ProcessPoolExecutor(arguments.workers, initializer=begin) as pool:
        waiting = {pool.submit(study, task): task for task in product(SHARES, range(*arguments.seeds))}
        for done in as_completed(waiting):
            for row in done.result():
                print(*(f"{row[name]:.7g}" if isinstance(row[name], float) else row[name] for name in FIELDS), sep="\t", flush=True)


if __name__ == "__main__":
    main()
