"""Why empirical Bayes stops settling once a penalty weight is released: a real fit is stopped there and its state examined.

    SVPGS_DUAL_RESPONSE=1 python -m benchmarks.release_probe DIR OUT --people 5000 [--calls 12]

The fit runs as it is (``scale_fit``'s first ``--people`` people, its sweeps over the samples) until its fixed points have been solved ``--calls`` times at
a finite weight. At that x, with the weights held, three explanations of a decrement that does not fall are separated:

1. The solve's tolerance: the decrement again with only the fixed point solved tighter.
2. The curvature: B along the Newton step and along its penalized part, by the dual route, by ``band_solve`` and by differences
   of the gradient with the fixed point solved again.
3. Several fixed points: the penalized evidence and its slope along the whole Newton step, there and back without a restart.

Last, Newton from that state with the weights held and B taken again at every step, halved only while the penalized evidence
does not rise: if it settles, the state is no harder than its steps, and what does not settle is the outer loop's control.

With ``--refusals N`` the fit runs on instead until its Nth state without a certified value. Every state says which test it failed,
and every step what the quadratic model promised for it. ``--start`` and ``--width`` are ``scale_fit``'s.

With ``--steps N`` the first N steps the outer loop refuses are solved again from the state they left, at fractions of their length:
the evidence at each one's own fixed point beside the loop's own test, the mean of the slopes at both ends. A step that passes when it
is repeated was refused for its order; one whose evidence rises while the test is negative was refused by the test.
"""
import argparse
import cProfile
import itertools
import json
import os
import pstats
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from benchmarks import scale_fit
from sv_pgs import full_data_fit, stage2_wiring
from sv_pgs import scale_mixture_ep as ep


def say(kind: str, **values) -> None:
    print("PROBE", kind, json.dumps({name: float(value) if np.ndim(value) == 0 and not isinstance(value, (str, int, dict)) else value for name, value in values.items()}), flush=True)


def examine(oracle, call, start, band) -> None:
    prior, bytes_, production = oracle.prior, oracle.working_bytes, oracle.draw_count
    oracle.pass_allowance = None
    weights = np.asarray(start.log_smoothing, dtype=np.float64)
    if np.any(weights == -np.inf):
        raise ValueError(f"a weight is at its lower limit, which this probe does not place: {weights}")
    view, allowed = ep._restricted_prior(prior, frozenset(int(k) for k in np.flatnonzero(weights == np.inf)))
    finite = weights[np.isfinite(weights)]
    penalty, mapping = ep._penalty_matrix(view, finite), prior.coefficient_map @ allowed
    origin = allowed.T @ start.coefficients
    say("state", weights=[str(w) for w in weights], free=int(allowed.shape[1]), outside=np.linalg.norm(start.coefficients - allowed @ origin), size=np.linalg.norm(origin))

    def solve(place, draws, banded=True):
        oracle.draw_count, oracle.solver_band = draws, band if banded else None
        passes, started = int(oracle.model_passes[0]), time.time()
        (point,) = call(oracle, [ep.MixtureHyperparameters(coefficients=allowed @ place, log_smoothing=start.log_smoothing)])
        if point is None:
            raise RuntimeError(f"no fixed point: {oracle.refusals[-1:]}")
        data = ep._data_objective(prior, allowed @ place, point.cavity, bytes_)
        return SimpleNamespace(
            point=point, place=place, data_gradient=mapping.T @ data.gradient, gradient=mapping.T @ data.gradient - penalty @ place,
            fixed=-(mapping.T @ data.hessian @ mapping), evidence=float(oracle.elbo[0]) - 0.5 * float(place @ penalty @ place),
            sweeps=int(oracle.model_passes[0]) - passes, seconds=time.time() - started,
        )

    def curvature(at, relative):
        oracle.solver_band = band
        correction = ep.curvature_correction(prior, allowed @ at.place, at.point.cavity, at.point.posterior, bytes_, relative * prior.coefficient_size)
        return at.fixed + correction.on(mapping)

    def decrement(gradient, total):
        return 0.5 * float(gradient @ np.linalg.solve(total + penalty, gradient))

    # 1. The same x, only the fixed point solved tighter. Each B is taken by the production tolerance and by a tight one.
    first = solve(origin, production, banded=False)
    engine = ep._outer_state(prior, start, first.point, ep.curvature_correction(prior, start.coefficients, first.point.cavity, first.point.posterior, bytes_, 0.5 / production), bytes_, 0.5 / production)
    loose = curvature(first, 0.5 / production / prior.coefficient_size)
    say("engine", decrement=np.nan if engine is None else engine.decrement, error=np.nan if engine is None else engine.error, mine=decrement(first.gradient, loose),
        smallest=np.linalg.eigvalsh(loose + penalty)[0], largest=np.linalg.eigvalsh(loose + penalty)[-1])
    levels = [first]
    for power in (12, 20, 32):
        at = solve(origin, 2**power)
        levels.append(at)
        say("solved", nats=0.5 / 2**power, sweeps=at.sweeps, seconds=at.seconds, evidence=at.evidence - first.evidence, decrement=decrement(at.gradient, loose),
            change=decrement(at.gradient - first.gradient, loose))
    tight = levels[-1]
    started = time.time()
    dual_at = solve(origin, 2**32, banded=False)
    dual = curvature(dual_at, 1e-9)
    say("dual", seconds=time.time() - started, decrement=decrement(tight.gradient, dual), first=decrement(first.gradient, dual))
    started = time.time()
    banded = curvature(tight, 1e-9)
    say("band", seconds=time.time() - started, decrement=decrement(tight.gradient, banded), first=decrement(first.gradient, banded))
    for draws, at in zip([production] + [2**power for power in (12, 20, 32)], levels):
        say("tolerance", nats=0.5 / draws, sweeps=at.sweeps, seconds=at.seconds, evidence_short=tight.evidence - at.evidence,
            move=float(np.asarray(tight.point.precision_norm(at.point.mean - tight.point.mean)).sum()), decrement=decrement(at.gradient, banded),
            gradient_error=decrement(at.gradient - tight.gradient, banded))
    size = np.linalg.norm(dual)
    say("B", dual_against_band=np.linalg.norm(dual - banded) / size, loose_against_tight=np.linalg.norm(loose - dual) / size)

    # 2. B along the Newton step from the production solve, and along its part the released penalty sees.
    newton = np.linalg.solve(dual + penalty, first.gradient)
    values, vectors = np.linalg.eigh(penalty)
    seen = vectors[:, values > 1e-10 * values[-1]]
    amplify = np.linalg.eigvals(np.linalg.solve(dual + penalty, tight.fixed + penalty)).real
    say("amplification", largest=np.max(amplify), newton=float(newton @ (tight.fixed + penalty) @ newton) / float(newton @ (dual + penalty) @ newton))
    for name, direction in (("newton", newton), ("penalized", seen @ (seen.T @ newton))):
        direction = direction / np.sqrt(abs(float(direction @ (dual + penalty) @ direction)))
        products = []
        for step in (0.02, 0.01):
            ends = []
            for sign in (1.0, -1.0):
                tight.point.restore()
                ends.append(solve(origin + sign * step * direction, 2**32))
            products.append((ends[1].data_gradient - ends[0].data_gradient) / (2.0 * step))
        numeric = products[1] + (products[1] - products[0]) / 3.0
        say("differences", direction=name, along=direction @ numeric, dual=direction @ dual @ direction, band=direction @ banded @ direction, loose=direction @ loose @ direction,
            steps_differ=np.linalg.norm(products[1] - products[0]) / np.linalg.norm(numeric), dual_error=np.linalg.norm(dual @ direction - numeric) / np.linalg.norm(numeric),
            band_error=np.linalg.norm(banded @ direction - numeric) / np.linalg.norm(numeric))

    # 3. The whole Newton step and back, each solve started where the last ended.
    tight.point.restore()
    slope, before = float(newton @ tight.gradient), tight
    grid = [0.0, 0.01, 0.03, 0.1, 0.25, 0.5, 1.0]
    for way, fractions in (("out", grid), ("back", grid[::-1])):
        for fraction in fractions:
            at = solve(origin + fraction * newton, 2**20)
            say("line", way=way, fraction=fraction, evidence=at.evidence - tight.evidence, model=slope * (fraction - 0.5 * fraction**2), slope=(at.gradient @ newton) / slope,
                sweeps=at.sweeps, jump=float(np.asarray(tight.point.precision_norm(at.point.mean - before.point.mean)).sum()))
            before = at

    # 4. Newton with the weights held.
    at = tight
    for step in range(20):
        values, vectors = np.linalg.eigh(curvature(at, 1e-6) + penalty)
        along = vectors.T @ at.gradient
        move, left = vectors @ (along / np.abs(values)), 0.5 * float(np.sum(np.square(along) / np.abs(values)))
        say("newton", step=step, evidence=at.evidence - tight.evidence, decrement=left, length=np.linalg.norm(move), smallest=values[0], negative=int(np.sum(values < 0.0)))
        if left <= 1e-6:
            break
        fraction = 1.0
        while True:
            at.point.restore()
            try:
                trial = solve(at.place + fraction * move, 2**20)
            except RuntimeError as refused:
                trial = None
                print("PROBE refused", refused, flush=True)
            if trial is not None and trial.evidence > at.evidence:
                break
            fraction *= 0.5
            if fraction < 2.0**-20:
                say("newton", stopped=fraction)
                return
        say("moved", fraction=fraction, sweeps=trial.sweeps, gain=trial.evidence - at.evidence, model=2.0 * left * (fraction - 0.5 * fraction**2))
        at = trial


def widths(prior, coefficients) -> dict:
    """Each class density's standard deviation and centre in lattice spacings (the centre counted from the first node)."""
    nodes = prior.log_variance_grid
    places, masses = (nodes - nodes[0]) / np.diff(nodes).mean(), np.exp(ep.class_log_density(prior, coefficients))
    centres = masses @ places
    return {"spacings": np.round(np.sqrt(np.maximum(masses @ places**2 - centres**2, 0.0)), 3).tolist(), "centres": np.round(centres, 1).tolist()}


def refused_steps(oracle_call, count):
    """The oracle's call and ``_predicted_gain`` and ``_penalized_gradient`` as the outer loop calls them, watched for refused steps."""
    promised, slopes, solved, trial, seen = ep._predicted_gain, ep._penalized_gradient, [], {}, [0]

    def call(oracle, hyperparameters):
        points = oracle_call(oracle, hyperparameters)
        if points[0] is not None:
            solved.append((oracle, hyperparameters[0], points[0], float(oracle.elbo[0])))
            del solved[:-12]
        return points

    def gradient(view, weights, coefficients, cavity, bytes_):
        trial["gradient"] = slopes(view, weights, coefficients, cavity, bytes_)
        return trial["gradient"]

    def told(newton, proposal):
        gain, end = promised(newton, proposal), trial.pop("gradient", None)
        if end is None:
            return gain
        test, length = 0.5 * float((newton.gradient + end) @ proposal), np.linalg.norm(proposal)
        oracle, there = solved[-1][:2]
        origin = newton.allowed @ newton.origin
        weights = newton.log_smoothing[np.isfinite(newton.log_smoothing)]
        penalty, base = ep._penalty_matrix(newton.view, weights), None

        def evidence_of(entry):
            place = newton.allowed.T @ entry[1].coefficients
            return entry[3] - 0.5 * float(place @ penalty @ place)

        left = [entry for entry in solved if np.linalg.norm(entry[1].coefficients - origin) <= 1e-9 * (1.0 + np.linalg.norm(origin))]
        # A step the test accepts while the evidence falls has crossed a cliff the slopes at its two ends do not show.
        say("trial", length=length, promised=gain, test=test, start=newton.gradient @ proposal, end=end @ proposal,
            rise=evidence_of(solved[-1]) - evidence_of(left[-1]) if left else np.nan, **widths(oracle.prior, there.coefficients))
        if test > 0.0:
            return gain
        if not left:
            say("refused", origin="not found")
            return gain
        start = left[-1][2]
        for order, fractions in (("again", (0.0, 1.0)), ("out", (0.0, 0.25, 0.5, 0.75, 0.9, 0.97, 1.0)), ("beyond", (1.03, 1.1, 1.25)), ("back", (1.0, 0.97, 0.9, 0.75, 0.5, 0.0))):
            if order != "back":
                start.restore()
            for fraction in fractions:
                passes = int(oracle.model_passes[0])
                place = newton.origin + fraction * proposal
                (point,) = oracle_call(oracle, [ep.MixtureHyperparameters(coefficients=newton.allowed @ place, log_smoothing=there.log_smoothing)])
                if point is None:
                    say("refused", order=order, fraction=fraction, solved=0)
                    continue
                evidence = float(oracle.elbo[0]) - 0.5 * float(place @ penalty @ place)
                base = evidence if base is None else base
                slope = float(slopes(newton.view, weights, place, point.cavity, oracle.working_bytes) @ proposal)
                say("refused", order=order, fraction=fraction, evidence=evidence - base, model=float(newton.gradient @ proposal) * fraction - 0.5 * fraction**2 * float(proposal @ newton.total @ proposal),
                    test=0.5 * fraction * (float(newton.gradient @ proposal) + slope), slope=slope, sweeps=int(oracle.model_passes[0]) - passes,
                    moved=float(np.asarray(start.precision_norm(point.mean - start.mean)).sum()), **widths(oracle.prior, newton.allowed @ place))
        start.restore()
        seen[0] += 1
        if seen[0] == count:
            print("PROBE finished", flush=True)
            os._exit(0)
        return gain

    return call, told, gradient


def searches(oracle_call, folder: Path, last: int, states: int):
    """Each of the fit's searches announced, a planning round of a minute or more profiled by function, and the ``last`` search's first ``states`` states
    judged (``verdict``) and saved in ``folder``: x, the weights and the mean-field state's arrays."""
    search, planned, stated, count, solved = full_data_fit.fit_hyperparameters, ep.hyper_step, ep._outer_state, [0, 0], []

    def call(oracle, hyperparameters):
        points = oracle_call(oracle, hyperparameters)
        solved[:] = [oracle]
        return points

    def begun(prior, starts, *rest):
        count[0] += 1
        say("search", number=count[0], blocks=len(prior.smoothing_blocks), size=prior.coefficient_size, annotations=len(prior.annotation_groups))
        return search(prior, starts, *rest)

    def profiled(*arguments, **named):
        profile, began = cProfile.Profile(), time.time()
        try:
            return profile.runcall(planned, *arguments, **named)
        finally:
            if time.time() - began > 60.0:
                say("planning", seconds=time.time() - began)
                for order in ("tottime", "cumulative"):
                    pstats.Stats(profile, stream=sys.stdout).strip_dirs().sort_stats(order).print_stats(28)
                sys.stdout.flush()

    def judged(prior, hyperparameters, point, *rest):
        state = stated(prior, hyperparameters, point, *rest)
        if count[0] < last:
            return state
        count[1] += 1
        say("state", number=count[1], certified=int(state is not None), **verdict(prior, hyperparameters, point, *rest))
        arrays = {name: value for name, value in vars(solved[0]._at[0]).items() if isinstance(value, np.ndarray)}
        np.savez(folder / f"search{last}-state{count[1]}.npz", x=hyperparameters.coefficients, log_smoothing=hyperparameters.log_smoothing, noise_variance=solved[0].noise, **arrays)
        if count[1] == states:
            print("PROBE finished", flush=True)
            os._exit(0)
        return state

    return call, begun, profiled, judged


def promises():
    """``hyper_step`` watched: each plan's promised evidence by its parts, against the parts at the state it leaves."""
    corrected, planned, found = ep._corrected, ep.hyper_step, []

    def watched(prior, log_smoothing, evidence, *rest):
        answer = corrected(prior, log_smoothing, evidence, *rest)
        if answer is not None:
            found.append(SimpleNamespace(value=answer.value, penalized_value=answer.penalized_value, laplace_value=answer.laplace_value))
            del found[:-400]
        return answer

    def told(prior, hyperparameters, *rest, **named):
        before = found[-1] if found else None
        step = planned(prior, hyperparameters, *rest, **named)
        end = next((entry for entry in reversed(found) if step is not None and entry.value == step.evidence), None)
        for name, entry in (("state", before), ("plan", end)):
            if entry is not None:
                say("promise", at=name, value=entry.value, penalized=entry.penalized_value, determinants=entry.laplace_value - entry.penalized_value, lines=entry.value - entry.laplace_value)
        return step

    return watched, told


def refused_path(oracle_call, fractions, genetic_variances):
    """The oracle's call and ``_outer_state``, watched for the first refused joint trial. The way to it is solved at ``fractions`` of the step, each point
    from the state the step left (afresh) and then from the point before it (onward), with the gain promised at the first state's cavities. Then densities
    that give all variants each of ``genetic_variances``: the state's own with a share of the variants moved to a bump."""
    solved, stated, left = [], ep._outer_state, []

    def call(oracle, hyperparameters):
        points = oracle_call(oracle, hyperparameters)
        if points[0] is not None:
            solved.append((oracle, hyperparameters[0], points[0], float(oracle.elbo[0])))
            del solved[:-2]
        return points

    def judged(prior, hyperparameters, point, correction, bytes_, tolerance):
        state = stated(prior, hyperparameters, point, correction, bytes_, tolerance)
        oracle, _at, _point, elbo = solved[-1]
        if state is not None:
            left[:] = [(hyperparameters, point, elbo)]
            return state
        if not left or np.any(np.isfinite(hyperparameters.log_smoothing)):
            return state
        origin, first, base = left[0]
        solved_trial = point
        move = hyperparameters.coefficients - origin.coefficients
        say("path", length=np.linalg.norm(move), start=float(first.effective_effects), trial=elbo - base,
            slope=ep._data_objective(prior, origin.coefficients, first.cavity, bytes_).gradient @ prior.coefficient_map @ move)
        oracle.pass_allowance = None
        promise = ep._data_objective(prior, origin.coefficients, first.cavity, bytes_).value
        for order in ("afresh", "onward"):
            first.restore()
            for fraction in fractions:
                if order == "afresh":
                    first.restore()
                passes, began = int(oracle.model_passes[0]), time.time()
                x = origin.coefficients + fraction * move
                (there,) = oracle_call(oracle, [ep.MixtureHyperparameters(coefficients=x, log_smoothing=origin.log_smoothing)])
                if there is None:
                    say("path", order=order, fraction=fraction, solved=0)
                    continue
                say("path", order=order, fraction=fraction, evidence=float(oracle.elbo[0]) - base,
                    promised=ep._data_objective(prior, x, first.cavity, bytes_).value - promise, effective=float(there.effective_effects),
                    slope=ep._data_objective(prior, x, there.cavity, bytes_).gradient @ prior.coefficient_map @ move,
                    sweeps=int(oracle.model_passes[0]) - passes, seconds=time.time() - began, **{name: value[0] for name, value in widths(prior, x).items()})
        nodes = prior.log_variance_grid
        basis = prior.coefficient_map[: prior.grid_size, : prior.pooled_size]
        own = ep.class_log_density(prior, origin.coefficients)[0]
        scale = float(np.sum(np.exp(prior.log_variance_offset)))
        say("simulated", scale=scale, own_mean=float(np.exp(own) @ np.exp(nodes)), nodes=[nodes[0], nodes[-1], nodes[1] - nodes[0]])
        for share, size in itertools.product((1.0, 0.1, 0.01, 0.001), genetic_variances):
            bump = -0.5 * np.square((nodes - np.log(size / scale / share)) / (1.5 * (nodes[1] - nodes[0])))
            bump -= np.log(np.sum(np.exp(bump)))
            density = bump if share == 1.0 else np.logaddexp(np.log1p(-share) + own, np.log(share) + bump)
            x = np.zeros_like(origin.coefficients)
            x[: prior.pooled_size] = np.linalg.lstsq(basis, density - density.mean(), rcond=None)[0]
            for begun, point in (("empty", first), ("trial", solved_trial)):
                point.restore()
                passes, began = int(oracle.model_passes[0]), time.time()
                (there,) = oracle_call(oracle, [ep.MixtureHyperparameters(coefficients=x, log_smoothing=origin.log_smoothing)])
                if there is None:
                    say("simulated", share=share, size=size, begun=begun, solved=0)
                    continue
                say("simulated", share=share, size=size, begun=begun, evidence=float(oracle.elbo[0]) - base, effective=float(there.effective_effects),
                    promised=ep._data_objective(prior, x, first.cavity, bytes_).value - promise, sweeps=int(oracle.model_passes[0]) - passes, seconds=time.time() - began,
                    **{name: value[0] for name, value in widths(prior, x).items()})
        print("PROBE finished", flush=True)
        os._exit(0)

    return call, judged


def verdict(prior, hyperparameters, point, correction, bytes_, tolerance) -> dict:
    """The test of V's formula a state fails, which ``_outer_state`` does not say, with the figures the tests read."""
    x = hyperparameters.coefficients
    lowest = np.array([bound[0] for bound in ep._smoothing_bounds(prior, ep._data_objective(prior, x, point.cavity, bytes_))])
    weights = np.where(hyperparameters.log_smoothing == -np.inf, lowest, hyperparameters.log_smoothing)
    view, allowed = ep._restricted_prior(prior, frozenset(int(k) for k in np.flatnonzero(weights == np.inf)))
    view, finite, place = ep._anchored(view, correction, prior.coefficient_map @ x), weights[np.isfinite(weights)], allowed.T @ x
    penalty = ep._penalty_matrix(view, finite)
    data = ep._data_objective(view, place, point.cavity, bytes_)
    _value, gradient, hessian = ep._penalized(view, data, finite, penalty, place)
    values, vectors = np.linalg.eigh(-hessian)
    figures = {
        "weights": [str(w) for w in weights], "free": int(allowed.shape[1]), "size": np.linalg.norm(x), "x": np.round(place[:8], 4).tolist(),
        "evidence": data.value + float(point.evidence_offset) - 0.5 * float(place @ penalty @ place), "effective": float(point.effective_effects),
        "B_plus_S": values[:4].tolist(), "negative": int(np.sum(values <= 0.0)), "directions": values.size,
        # Where in x the lowest direction lies: its squared length in each block's coordinates.
        "lowest_in": {block.name: round(float(np.sum(np.square((allowed @ vectors[:, 0])[block.coordinates]))), 3) for block in prior.smoothing_blocks},
        "A_plus_S": np.linalg.eigvalsh(penalty - view.coefficient_map.T @ data.hessian @ view.coefficient_map)[:4].tolist(),
        "gradient_along": (vectors.T @ gradient)[:4].tolist(), "anchor_term": abs(ep._anchor_value(view, place)[0]), "ceiling_left": ep._data_ceiling(point.cavity) - data.value, **widths(prior, x),
    }
    try:
        rounding = 0.5 * ep._profiled_factor(-hessian, view.null_basis, ep._null_complement(view.null_basis)).rounding
        evidence = ep._evidence(view, finite, place, point.cavity, correction, bytes_, tolerance, maximize=False)
        if evidence is None:
            return {**figures, "failed": f"the determinant's rounding {rounding:.3g} against {tolerance:.3g}, or the anchor's term"}
        ep._laplace_corrections(view, finite, evidence, point.cavity, correction, bytes_, tolerance)
    except (np.linalg.LinAlgError, FloatingPointError) as error:
        return {**figures, "failed": str(error)}
    return {**figures, "failed": "none"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--people", type=int, required=True)
    parser.add_argument("--calls", type=int, default=12)
    parser.add_argument("--refusals", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--start", type=float, default=1.0)
    parser.add_argument("--width", type=float)
    parser.add_argument("--path", type=float, nargs="*", metavar="FRACTION")
    parser.add_argument("--searches", type=Path, help="the folder for the last search's saved states")
    given = parser.parse_args()
    call, bands, solved = full_data_fit._FullDataMeanField.__call__, [], [0]

    class Band(stage2_wiring.GramBand):
        def __init__(self, *arguments, **named) -> None:
            super().__init__(*arguments, **named)
            bands.append(self)

    def watched(oracle, hyperparameters):
        points = call(oracle, hyperparameters)
        if points[0] is not None and np.any(np.isfinite(hyperparameters[0].log_smoothing)):
            solved[0] += 1
            if solved[0] == given.calls:
                examine(oracle, call, hyperparameters[0], bands[-1])
                # The fit's own clean-up expects its files closed.
                print("PROBE finished", flush=True)
                os._exit(0)
        return points

    stated, refused = ep._outer_state, [0]

    def judged(*arguments):
        state = stated(*arguments)
        try:
            say("state", certified=int(state is not None), **verdict(*arguments))
        except Exception:
            # The fit's own answer stands; only its reason is missing.
            traceback.print_exc()
        refused[0] += state is None
        if refused[0] == given.refusals:
            print("PROBE finished", flush=True)
            os._exit(0)
        return state

    promised = ep._predicted_gain

    def told(newton, proposal):
        gain = promised(newton, proposal)
        say("step", length=np.linalg.norm(proposal), promised=gain, slope=newton.gradient @ proposal)
        return gain

    if given.steps:
        full_data_fit._FullDataMeanField.__call__, ep._predicted_gain, ep._penalized_gradient = refused_steps(call, given.steps)
    elif given.searches:
        given.searches.mkdir(parents=True, exist_ok=True)
        full_data_fit._FullDataMeanField.__call__, full_data_fit.fit_hyperparameters, ep.hyper_step, ep._outer_state = searches(call, given.searches, 3, 6)
    elif given.path is not None:
        cohort = given.folder / "cohort"
        people, traits = np.load(cohort / "people.npz"), np.load(cohort / "traits.npz")
        training = np.flatnonzero(people["training"])[: given.people]
        covariates = np.column_stack([np.ones(training.size), people["covariates"][training]])
        values = np.column_stack([traits["genetic"], traits["quantitative"]])[training]
        genetic, trait = np.var(values - covariates @ np.linalg.lstsq(covariates, values, rcond=None)[0], axis=0)
        say("variances", genetic_with_covariates=np.var(values[:, 0]), genetic=genetic, trait=trait)
        full_data_fit._FullDataMeanField.__call__, ep._outer_state = refused_path(call, given.path, [*(trait * np.array([0.001, 0.0025, 0.005, 0.01, 0.015])), genetic])
        ep._corrected, ep.hyper_step = promises()
    elif given.refusals:
        ep._corrected, ep.hyper_step = promises()
        ep._outer_state, ep._predicted_gain = judged, told
    else:
        stage2_wiring.GramBand = Band
        full_data_fit._FullDataMeanField.__call__ = watched
    scale_fit.fit(given.folder, given.out, given.people, "quantitative", given.start, None, "samples", width=given.width)
    print(f"PROBE never reached: the fit ended after {solved[0]} fixed points at a finite weight", flush=True)


if __name__ == "__main__":
    main()
