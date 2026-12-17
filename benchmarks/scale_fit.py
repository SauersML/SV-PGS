"""How a fit's time, memory and empirical Bayes steps grow with people, on one simulated cohort (``simulate``).

    python -m benchmarks.scale_fit cohort DIR --people 6000 --test 2000 --records 20000 --megabases 6 --causal 300 --heritability 0.05
    python -m benchmarks.scale_fit fit DIR OUT --people 5000 --route samples [--trait binary [--cases 0.01]] [--start 10]
    python -m benchmarks.scale_fit compare OUT_A OUT_B

``fit`` trains on the cohort's first ``--people`` training people through the command line's own entry and scores the test
people. ``--start`` multiplies the moment start's prior variance and ``--width`` replaces its log-normal's width, in steps of
the lattice, for a second starting point. ``--route`` says where a
quantitative fit's sweeps run (a clock must not choose what is compared); both routes' measured pass times are printed. ``--cap`` is
the widest LD block, in variants, where the machine would allow a wider one. ``--blas-threads`` is for the few
large BLAS calls, the band's factor and its solves: the fit's many small ones are fastest on one. ``compare`` says how far
two fits' scores and hyperparameters are apart. ``--dual`` leaves the curvature to the dual solver, as where the host has no room for
the band's factor. ``--save-plans`` keeps the inputs of every plan that took ``--plans-from`` seconds (``planned``), so that it can be made again without the
genotypes. PASSES lines count the passes over the genotypes (``count_passes``), FACTOR lines say what slowed the band's factor (``explain_factors``). ``--rounds`` keeps each search's best place, prints V and the memory at every round, and goes on from the places it
finds in that folder, so that a time limit costs little (``keep_rounds``). ``--saddles`` starts again from both sides of every saddle (``watch_saddles``). ``--thin`` fits every so many
stretches of records only, and ``--seed-model`` starts from a saved model (``warm_seeds``), such as a thinned fit's: the prior is learned on
few records first. The progress log on stderr holds the times by phase; the band's factor and its solves are summed at the end.
"""
import argparse
import functools
import json
import os
import pickle
import resource
import time
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import run_commit, simulate


def cohort(folder: Path, arguments) -> None:
    size = simulate.Size(
        training=arguments.people, test=arguments.test, records=arguments.records, chromosomes=1, megabases=arguments.megabases,
        causal=arguments.causal, heritability=arguments.heritability,
    )
    started = time.time()
    print(said(simulate.simulate(size, arguments.seed, folder / "cohort")), f"simulated in {time.time() - started:.0f} s", flush=True)
    started = time.time()
    run_commit.store(folder / "cohort", folder)
    print(f"store written in {time.time() - started:.0f} s", flush=True)


STRETCH = 2000
"""The neighbouring records ``--thin`` keeps or leaves out together: 2 Mb of this cohort's 100."""


def said(values) -> str:
    """``values`` as JSON; a number, truth value or array of NumPy's as Python's own."""
    return json.dumps(values, default=lambda value: value.tolist() if hasattr(value, "tolist") else str(value))


def watching(work):
    """``work``, which only watches a fit: what goes wrong in it is printed as a WATCHER line, and the fit goes on."""
    @functools.wraps(work)
    def run(*given, **named):
        try:
            return work(*given, **named)
        except Exception:
            print("WATCHER", work.__name__, said(traceback.format_exc()[-1500:]), flush=True)
            return None
    return run


SEARCH = {"now": "before the searches"}
"""The search that runs, for ``count_passes``; ``keep_rounds`` keeps it."""


def count_passes() -> None:
    """Prints, once a minute and at the end of the process, how often each search has gone through the people's genotypes so far, by the kind of
    pass and its columns, with the seconds: "X v" and "X'u" are the products, "sweep" one sweep of the means over the genotypes (those over
    the band are not passes), "X X'u" the dual solver's."""
    import atexit

    from sv_pgs import dual_solve

    totals: dict[tuple, list] = {}
    said_at = [time.time()]

    def say() -> None:
        said_at[0] = time.time()
        print("PASSES", said([[*key, count, round(seconds, 1)] for key, (count, seconds) in totals.items()]), flush=True)

    kinds = {"_products": "X v", "_transposed_products": "X'u", "_sweep_each": "sweep", "_operator_images": "X X'u"}

    @watching
    def note(work, request, seconds: float) -> None:
        name = work.__name__
        first = request[0] if isinstance(request, tuple) else request
        columns = len(request[1]) if name == "_sweep_each" else int(first.shape[1]) if getattr(first, "ndim", 0) > 1 else 1
        entry = totals.setdefault((SEARCH["now"], kinds.get(name, name.strip("_")), columns), [0, 0.0])
        entry[0] += 1
        entry[1] += seconds
        if time.time() - said_at[0] > 60.0:
            say()

    alone = dual_solve.DualTileSource.together

    def together(source, work, request):
        begun = time.perf_counter()
        try:
            return alone(source, work, request)
        finally:
            note(work, request, time.perf_counter() - begun)

    dual_solve.DualTileSource.together = together
    atexit.register(say)


def explain_factors() -> None:
    """A FACTOR line for each factor of the band: its seconds, the processor seconds it used, the seconds in each BLAS call and the slowest
    single one, how often its threads lost their processor, new pages, the machine's load and the memory in huge pages before and after."""
    from types import SimpleNamespace

    from sv_pgs import band_solve

    calls: dict[str, list[float]] = {}

    def clocked(name, work):
        @functools.wraps(work)
        def run(*given, **named):
            begun = time.perf_counter()
            try:
                return work(*given, **named)
            finally:
                calls.setdefault(name, []).append(time.perf_counter() - begun)
        return run

    band_solve.blas = SimpleNamespace(strsm=clocked("strsm", band_solve.blas.strsm), ssyrk=clocked("ssyrk", band_solve.blas.ssyrk))
    band_solve.lapack = SimpleNamespace(spotrf=clocked("spotrf", band_solve.lapack.spotrf))
    begin = band_solve.BandFactor.__init__

    def huge_gb() -> float:
        for line in Path("/proc/self/smaps_rollup").read_text().splitlines():
            if line.startswith("AnonHugePages:"):
                return round(int(line.split()[1]) / 2**20, 2)
        return -1.0

    def explained(self, *given, **named):
        calls.clear()
        huge, before, begun = huge_gb(), resource.getrusage(resource.RUSAGE_SELF), time.perf_counter()
        try:
            return begin(self, *given, **named)
        finally:
            seconds, after = time.perf_counter() - begun, resource.getrusage(resource.RUSAGE_SELF)
            print("FACTOR", said({
                "seconds": round(seconds, 2), "user": round(after.ru_utime - before.ru_utime, 1), "system": round(after.ru_stime - before.ru_stime, 1),
                "calls": {name: [len(spent), round(sum(spent), 2), round(max(spent), 2)] for name, spent in calls.items()},
                "lost_processor": after.ru_nivcsw - before.ru_nivcsw, "waited": after.ru_nvcsw - before.ru_nvcsw, "new_pages": after.ru_minflt - before.ru_minflt,
                "load": [round(value) for value in os.getloadavg()], "processors": len(os.sched_getaffinity(0)), "huge_gb": [huge, huge_gb()],
            }), flush=True)

    band_solve.BandFactor.__init__ = explained


def forbidden_share(prior, hyperparameters) -> float:
    """The share of the coefficients' length that lies where an infinite penalty weight allows none. The search never leaves any there,
    so a share above rounding says that the coefficients were written in another basis. LAPACK picks the basis among equal singular
    values, and does so differently on another type of processor. V is then taken at other coefficients than the fixed point's."""
    from sv_pgs.scale_mixture_ep import _restricted_prior

    coefficients = np.asarray(hyperparameters.coefficients)
    _view, allowed = _restricted_prior(prior, frozenset(int(at) for at in np.flatnonzero(np.asarray(hyperparameters.log_smoothing) == np.inf)))
    return float(np.linalg.norm(coefficients - allowed @ (allowed.T @ coefficients)) / np.linalg.norm(coefficients))


def _with_densities(prior, log_smoothing: np.ndarray, densities: np.ndarray) -> np.ndarray:
    """The coefficients that give ``densities``, among those the infinite weights allow the ones with the least penalty: a shift all
    classes share can sit in the pooled part or in every class's own, and V is taken where the penalty is least."""
    from sv_pgs.scale_mixture_ep import _restricted_prior

    _view, allowed = _restricted_prior(prior, frozenset(int(at) for at in np.flatnonzero(log_smoothing == np.inf)))
    view = prior.coefficient_map @ allowed
    left, singular, right = np.linalg.svd(view, full_matrices=True)
    rank = int(np.sum(singular > 1e-10 * singular[0]))
    one, free = right[:rank].T @ (left[:, :rank].T @ densities / singular[:rank]), right[rank:].T
    if not np.allclose(view @ one, densities, rtol=0.0, atol=1e-6 * np.abs(densities).max()):
        raise SystemExit("the kept densities aren't among those the weights allow here: it isn't the same prior")
    rows = []
    for weight, block in zip(log_smoothing, prior.smoothing_blocks):
        if np.isfinite(weight):
            embedded = np.zeros((block.factor.shape[0], prior.coefficient_size))
            embedded[:, block.coordinates] = np.exp(0.5 * weight) * block.factor
            rows.append(embedded @ allowed)
    if free.shape[1] and rows:
        penalty = np.vstack(rows)
        one = one - free @ np.linalg.lstsq(penalty @ free, penalty @ one, rcond=None)[0]
    return allowed @ one


def in_basis(prior, place: dict):
    """The kept place's hyperparameters in this process's basis. One kept without its densities can only be checked, and is refused
    where it was written in another basis."""
    found = place["hyperparameters"]
    same = None
    if "densities" in place:
        kept = np.asarray(place["densities"])
        same = kept.shape[0] == prior.coefficient_map.shape[0] and np.allclose(prior.coefficient_map @ found.coefficients, kept, rtol=0.0, atol=1e-8 * np.abs(kept).max())
        if not same:
            found = replace(found, coefficients=_with_densities(prior, np.asarray(found.log_smoothing), kept))
    share = forbidden_share(prior, found)
    print("PLACE", said({"kept_with_densities": "densities" in place, "same_basis": same, "forbidden_share": share}), flush=True)
    if share > 1e-6:
        raise SystemExit("the kept place was written in another basis: it isn't the same prior here")
    return found


def keep_rounds(folder: Path) -> None:
    """Every search of the fits that follow keeps the place of the highest V it has certified, less V's error, in ``folder``, one file a
    search, in the order the fit runs them ("base1" before the annotations, "annotated1" with them, "annotated2" the band fit's
    closing pass), and begins at that file's place where there is one. A search that goes on so has the place alone: which moves were
    refused before, its trust radius and its budget of trials begin anew, and its end is judged as any other's. At each call of its
    oracle it prints the last V it read. It asks of a loop only that it reads V by ``_outer_state``."""
    from sv_pgs import full_data_fit, scale_mixture_ep

    folder.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    current: dict = {}
    begun = time.time()
    loop, state_of = full_data_fit._timed_hyperparameters, scale_mixture_ep._outer_state

    def read(prior, hyperparameters, point, *given):
        state = state_of(prior, hyperparameters, point, *given)
        keep(state, prior, hyperparameters, point)
        return state

    @watching
    def keep(state, prior, hyperparameters, point) -> None:
        if state is None or "oracle" not in current or not np.isfinite(state.value + state.offset - state.error):
            return
        value = state.value + state.offset
        current["last"] = {"V": value, "elbo": value - state.rest, "error": state.error, "decrement": state.decrement, "log_smoothing": np.round(hyperparameters.log_smoothing, 3).tolist()}
        if value - state.error > current["height"]:
            current["height"] = value - state.error
            noise = float(np.median(current["oracle"].member_squares[:, 0] / point.cavity.precision))
            partial = folder / f"{current['name']}.partial"
            partial.write_bytes(pickle.dumps({"hyperparameters": hyperparameters, "densities": prior.coefficient_map @ hyperparameters.coefficients, "mean": np.array(point.mean), "noise": noise}))
            partial.replace(folder / f"{current['name']}.pickle")

    @watching
    def write(timed) -> None:
        if not current:
            # The stage that learns one variance, before the searches: it reads no V by ``_outer_state``.
            SEARCH["now"] = "one variance"
            print("ROUND", said({"search": "one variance", "round": timed.rounds, "seconds": round(time.time() - begun)}), flush=True)
            return
        pages = int(Path("/proc/self/statm").read_text().split()[1])
        print("ROUND", said({
            "search": current["name"], "round": timed.rounds, "seconds": round(time.time() - begun), "sweeps": int(current["oracle"].model_passes[0]),
            "highest": current["height"], **current.get("last", {}),
            "peak_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1), "now_gib": round(pages * os.sysconf("SC_PAGE_SIZE") / 2**30, 1),
        }), flush=True)

    class Kept(full_data_fit.TimedOracle):
        def __call__(self, hyperparameters):
            write(self)
            return super().__call__(hyperparameters)

        def close(self) -> None:
            write(self)
            super().close()

    def resumed(prior, starts, oracle, *given):
        # A newer loop takes a prior for each model; a fit here has one.
        own = prior[0] if isinstance(prior, (list, tuple)) else prior
        kind = "annotated" if own.annotation_groups else "base"
        counts[kind] = counts.get(kind, 0) + 1
        current.clear()
        current.update(name=f"{kind}{counts[kind]}", oracle=oracle, height=-np.inf)
        SEARCH["now"] = current["name"]
        file = folder / f"{current['name']}.pickle"
        if file.exists():
            place = pickle.loads(file.read_bytes())
            starts = [in_basis(own, place)]
            # The oracle as its constructor leaves it when it is given this mean and this noise.
            oracle.noise[:] = place["noise"]
            oracle.mean[:, 0] = place["mean"]
            oracle.residual[0] = oracle._residual_of(0)
            oracle._cold_noise, oracle._cold_mean, oracle._cold_residual = oracle.noise.copy(), oracle.mean.copy(), [oracle.residual[0].copy()]
            print("RESUMED", current["name"], said({"noise": place["noise"]}), flush=True)
        try:
            return loop(prior, starts, oracle, *given)
        finally:
            SEARCH["now"] = f"after {current['name']}"
            current.clear()

    scale_mixture_ep._outer_state = read
    full_data_fit.TimedOracle = Kept
    full_data_fit._timed_hyperparameters = resumed


def search_from(file: Path) -> None:
    """The fit that follows is one search alone: over the prior with annotations, from the place in ``file`` (``keep_rounds``), with
    nothing before or after it."""
    from sv_pgs import stage2_wiring

    place, whole = pickle.loads(file.read_bytes()), stage2_wiring.fit_empirical_bayes

    def searched(**problem):
        own = problem["prior"] if "prior" in problem else problem["priors"][0]
        found = whole(**(problem | {"starts": [in_basis(own, place)], "start_noise": np.array([place["noise"]]), "start_mean": np.asarray(place["mean"])[:, None]}))
        weights = np.asarray(found.hyperparameters[0].log_smoothing)
        print("SEARCHED", said({
            "certified": bool(found.certified[0]), "finite_weights": {int(at): round(float(weights[at]), 4) for at in np.flatnonzero(np.isfinite(weights))},
            "noise": float(found.noise[0]), "notes": [str(note) for note in found.courses[0].open],
        }), flush=True)
        raise SystemExit(0)

    stage2_wiring.fit_empirical_bayes = searched


def keep_orders() -> dict:
    """The search for other solutions of the fits that follow keeps every place its solves reached: the main fixed point, the ridge
    start's and each order's, each distinct one once (within the draws' resolution, 1/K, of one another; ``apart`` has every pair's distance, for another limit)."""
    from sv_pgs import full_data_fit

    search, found = full_data_fit._mode_mixture, {}

    def recorded(main, *given, **named):
        kind, reached = type(main), []
        begin, solve = kind.__init__, kind._solved

        def begun(oracle, *arguments, order_seed=None, **keywords):
            begin(oracle, *arguments, order_seed=order_seed, **keywords)
            oracle.told_order = order_seed

        def solved(oracle, hyperparameters, solving):
            done = solve(oracle, hyperparameters, solving)
            reached.append((oracle.told_order, (oracle.mean[:, 0].copy(), oracle.residual[0].copy(), float(oracle.elbo[0]), float(oracle.noise[0])) if 0 in done else None))
            return done

        states, places = [(main.mean[:, 0].copy(), main.residual[0].copy(), float(main.elbo[0]), float(main.noise[0]))], []
        kind.__init__, kind._solved = begun, solved
        try:
            whole = search(main, *given, **named)
        finally:
            kind.__init__, kind._solved = begin, solve
        for order, state in reached:
            if state is None:
                places.append((order, -1))
                continue
            for index, other in enumerate(states):
                if main._move_square(state[0] - other[0], state[1] - other[1], 0) / float(main.noise[0]) <= 1.0 / main.draw_count:
                    break
            else:
                index = len(states)
                states.append(state)
            places.append((order, index))
        found.update(places=places, means=np.array([state[0] for state in states]), elbo=[state[2] for state in states], noise=[state[3] for state in states],
                     apart=[main._move_square(one[0] - other[0], one[1] - other[1], 0) / float(main.noise[0]) for place, one in enumerate(states) for other in states[place:]], variance=np.array(main.variance[:, 0]), draws=main.draw_count)
        return whole

    full_data_fit._mode_mixture = recorded
    return found


def orders_on(found: dict, model, codes, test: np.ndarray, clean, score: np.ndarray, genetic: np.ndarray, outcome: np.ndarray, out: Path) -> None:
    """An ORDERS line: where each order ended, each solution's ELBO, and the covariances of their scores in the held-out people, as they
    are and beyond the covariates. ``like_the_package`` checks the scores made here: the scored model's, against the scorer's."""
    scoring = model.scoring[0]
    rows, vectors = np.asarray(scoring.store_rows), np.vstack([found["means"], np.asarray(scoring.coefficients)])
    scores, within = np.zeros((len(vectors), test.size)), np.zeros(test.size)
    for start in range(0, rows.size, 4096):
        part = slice(start, start + 4096)
        # The store's values are its codes less 127.
        values = (codes[rows[part]][:, test].astype(np.float64) - 127.0 - scoring.signed_means[part, None]) / scoring.signed_scales[part, None]
        scores += vectors[:, part] @ values
        within += found["variance"][part] @ np.square(values)
    *_solutions, whole = scores
    scores = scores[:-1] - scores[:-1].mean(axis=1, keepdims=True)
    beyond, truth = np.array([clean(values) for values in scores]), clean(genetic)
    digits = lambda values: [float(f"{value:.6g}") for value in np.ravel(values)]
    upper = np.triu_indices(len(scores))
    line = {
        "people": int(test.size), "draws": int(found["draws"]), "place": found["places"], "elbo": [value - found["elbo"][0] for value in found["elbo"]], "apart": digits(found["apart"]), "within": float(within.mean()),
        "like_the_package": float(np.corrcoef(whole, score)[0, 1]), "size_against_the_package": float(whole.std() / score.std()),
        "covariance": digits((scores @ scores.T / test.size)[upper]), "covariance_beyond": digits((beyond @ beyond.T / test.size)[upper]),
        "truth_beyond": digits(beyond @ truth / test.size), "truth_variance_beyond": float(np.mean(truth**2)), "trait_beyond": digits(beyond @ clean(outcome) / test.size), "trait_variance_beyond": float(np.mean(clean(outcome) ** 2)),
    }
    (out / "orders.json").write_text(said(line))
    np.savez(out / "orders.npz", scores=scores, means=found["means"].astype(np.float32), store_rows=rows, elbo=found["elbo"], noise=found["noise"], variance=found["variance"])
    print("ORDERS", said(line), flush=True)


def watch_halves(folder: Path) -> dict:
    """The searches for other solutions of the fits that follow say where a search would end that stops once two halves of its orders agree
    (1319b76f), and go on as they are. After a quarter, half and all of the K orders, with one early look at a sixteenth, a HALVES line has
    how far the averages over the even and the odd orders are apart, as a share of the posterior's spread, and the seconds until then. The
    average the search held there is kept for ``stopped_on``, and with the main solution alone (0 orders) written to ``folder`` at once, one
    file a look, with all that a score needs: a fit that ends early leaves them. Every solution goes there too, as it is found: a row of
    ``solutions.tsv`` and one of each raw file of float64, its members' means and shifts and its people's predictor."""
    from sv_pgs import full_data_fit

    search, kept, started = full_data_fit._mode_mixture, {}, time.time()

    def watched(main, *given, **named):
        kind, begun, draws, noise = type(main), time.time(), main.draw_count, float(main.noise[0])
        begin, solve = kind.__init__, kind._solved
        held: list[list] = []
        tried = admitted = 0
        stopped = False

        def square(mean, residual) -> float:
            return main._move_square(mean, residual, 0) / noise

        def admit(oracle, found: set[int]) -> None:
            state = [oracle.mean[:, 0].copy(), np.array(oracle._predictor(oracle.residual[0], 0)), float(oracle.elbo[0]), float(oracle.effective[0])]
            for other in held:
                if square(state[0] - other[0], state[1] - other[1]) <= 4.0 / draws:
                    if state[2] > other[2]:
                        other[:4] = state
                    other[4] |= found
                    return
            held.append([*state, set(found)])

        def share(inside) -> np.ndarray:
            values = np.array([state[2] for state in held])
            weights = np.exp(np.where(inside, values - values[inside].max(), -np.inf))
            return weights / weights.sum()

        def look() -> None:
            nonlocal stopped
            means, residuals = np.array([state[0] for state in held]), np.array([state[1] for state in held])
            whole = share(np.ones(len(held), dtype=bool))
            mean, residual = whole @ means, whole @ residuals
            sides = [share(np.array([half in state[4] for state in held])) for half in range(2)]
            difference = sides[0] - sides[1]
            between = sum(weight * square(one - mean, other - residual) for weight, one, other in zip(whole, means, residuals))
            distance = square(difference @ means, difference @ residuals) / (float(whole @ np.array([state[3] for state in held])) + between) if difference.any() else 0.0
            stops = not stopped and tried >= draws // 4 and admitted >= max(draws // 4, 2) and distance <= 1.0 / draws
            stopped = stopped or stops
            line = {
                "orders": tried, "admitted": admitted, "solutions": len(held), "apart": float(np.sqrt(distance)), "limit": float(np.sqrt(1.0 / draws)), "rule_would_stop_here": stops,
                "search_seconds": round(time.time() - begun, 1), "fit_seconds": round(time.time() - started, 1), "largest_weight": float(whole.max()),
                "highest_elbo_over_the_first": max(state[2] for state in held) - held[0][2],
            }
            kept[tried] = {"mean": mean, **line}
            print("HALVES", said(line), flush=True)
            write(mean, line)

        def write(mean: np.ndarray, line: dict) -> None:
            statistics = named.get("statistics", given[1] if len(given) > 1 else None)
            partial = folder / f"look{line['orders']}.partial.npz"
            np.savez(partial, mean=mean, rows=statistics.active_rows, means=statistics.means, scales=statistics.scales, line=said(line))
            partial.replace(folder / f"look{line['orders']}.npz")

        @watching
        def keep(oracle, start: str) -> None:
            table = folder / "solutions.tsv"
            if not table.exists():
                table.write_text("start\telbo\tnoise\teffective\tseconds\n")
            for name, values in (("means", oracle.mean[:, 0]), ("shifts", oracle.shift[:, 0]), ("predictors", oracle._predictor(oracle.residual[0], 0))):
                with (folder / f"{name}.f64").open("ab") as raw:
                    raw.write(np.ascontiguousarray(values, dtype=np.float64).tobytes())
            with table.open("a") as rows:
                rows.write(f"{start}\t{float(oracle.elbo[0])!r}\t{float(oracle.noise[0])!r}\t{float(oracle.effective[0])!r}\t{time.time() - begun:.1f}\n")

        @watching
        def shared() -> None:
            """What every solution shares: a member's omega there is its square over that solution's noise, and the residual is the outcome less root times
            the predictor."""
            np.savez(folder / "shared.npz", squares=main.member_squares[:, 0], outcome=main.projected_targets[0], root=main.root[:, 0], noise=main.noise[0])
            prior, hyperparameters = (named.get(name, given[at] if len(given) > at else None) for name, at in (("prior", 2), ("hyperparameters", 6)))
            (folder / "prior.pickle").write_bytes(pickle.dumps((prior, hyperparameters[0])))

        @watching
        def first() -> None:
            keep(main, "main")
            admit(main, {0, 1})
            write(held[0][0], {"orders": 0, "solutions": 1, "search_seconds": 0.0, "fit_seconds": round(time.time() - started, 1)})

        def started_with(oracle, *arguments, order_seed=None, **keywords):
            begin(oracle, *arguments, order_seed=order_seed, **keywords)
            oracle.order_watched = order_seed

        def solved(oracle, hyperparameters, solving):
            done = solve(oracle, hyperparameters, solving)
            follow(oracle, done)
            return done

        @watching
        def follow(oracle, done) -> None:
            nonlocal tried, admitted
            if 0 in done:
                keep(oracle, "ridge" if oracle.order_watched is None else str(oracle.order_watched))
            if oracle.order_watched is None:
                if 0 in done:
                    admit(oracle, {0, 1})
                return
            tried += 1
            if 0 in done:
                admit(oracle, {admitted % 2})
                admitted += 1
            if tried in (draws // 16, draws // 4, draws // 2, draws) and admitted:
                look()

        kept.clear()
        folder.mkdir(parents=True, exist_ok=True)
        shared()
        first()
        kind.__init__, kind._solved = started_with, solved
        try:
            return search(main, *given, **named)
        finally:
            kind.__init__, kind._solved = begin, solve

    full_data_fit._mode_mixture = watched
    return kept


@watching
def stopped_on(kept: dict, model, codes, test: np.ndarray, clean, score: np.ndarray, variance: np.ndarray, genetic: np.ndarray, outcome: np.ndarray) -> None:
    """A STOPPED line for each look of ``watch_halves``: the r2 of the average the search held there, and how far it is from the fit's own
    scores in posterior standard deviations. After the last order both are the same model, which checks the scores made here."""
    scoring, looks = model.scoring[0], sorted(kept)
    if not looks:
        return
    rows, vectors, scores = np.asarray(scoring.store_rows), np.array([kept[at]["mean"] for at in looks]), np.zeros((len(looks), test.size))
    for start in range(0, rows.size, 4096):
        part = slice(start, start + 4096)
        # The store's values are its codes less 127.
        scores += vectors[:, part] @ ((codes[rows[part]][:, test].astype(np.float64) - 127.0 - scoring.signed_means[part, None]) / scoring.signed_scales[part, None])
    correlation = lambda left, right: float(np.corrcoef(clean(left), clean(right))[0, 1])
    for at, values in zip(looks, scores):
        moves = np.abs((values - values.mean()) - (score - score.mean())) / np.sqrt(variance)
        print("STOPPED", said({
            **{name: kept[at][name] for name in ("orders", "rule_would_stop_here", "fit_seconds", "search_seconds")},
            "r2_trait": correlation(values, outcome) ** 2, "r2_genetic": correlation(values, genetic) ** 2, "correlation_with_the_fit": float(np.corrcoef(values, score)[0, 1]),
            "largest_move_in_posterior_sd": float(moves.max()), "mean_move_in_posterior_sd": float(moves.mean()), "people_over_an_eighth": int(np.sum(moves > 0.125)), "people": int(test.size),
        }), flush=True)


def watch_saddles() -> None:
    """Where the curvature's solves meet a direction u with u'R u < 0, the fixed point is a saddle of the ELBO in the means. Its
    line then has the least Ritz value, the variants that carry u with their variance times omega, and the ELBO after
    solves a thousand times as tight from the means m, m + c u and m - c u, c u at most half a posterior standard deviation. The
    fit goes on from the state it was in."""
    from sv_pgs import full_data_fit

    solver, form = full_data_fit.inverse_form, full_data_fit._FullDataMeanField._inverse_form
    kept: list[tuple[np.ndarray, np.ndarray]] = []
    asked = {"points": 0, "indefinite": 0}

    def recording(product, solve, right, tolerance):
        kept.clear()

        def recorded(values):
            image = product(values)
            kept.append((values, image))
            return image

        return solver(recorded, solve, right, tolerance)

    def restarted(oracle, right, split, omega, noise, model, metric, tolerance):
        answer = form(oracle, right, split, omega, noise, model, metric, tolerance)
        directions, images = (np.hstack(part) for part in zip(*kept))
        kept.clear()
        products = directions.T @ images
        values, vectors = np.linalg.eigh(0.5 * (products + products.T))
        asked["points"] += 1
        if values[0] >= 0.0:
            return answer
        asked["indefinite"] += 1
        line = {"asked": dict(asked), "least_ritz": float(values[0]), "columns": right.shape[1]}
        held, at = oracle._held[model], oracle._at[model]
        if held is None or not np.array_equal(oracle._sites(model)[0], omega):
            print("SADDLE", said(line | {"restarts": "none: the oracle stands elsewhere"}), flush=True)
            return answer
        entry = oracle._state(model)
        deviation = np.sqrt(entry.variance)
        unit = split.weight * (directions @ vectors[:, 0])[oracle.ties.group]
        relative = np.where(deviation > 0.0, np.abs(unit) / np.where(deviation > 0.0, deviation, 1.0), 0.0)
        unit = unit / np.max(relative)
        image = oracle._image(unit[:, None], model)
        curvature = float(np.sum(np.where(entry.variance > 0.0, 1.0 / np.where(entry.variance > 0.0, entry.variance, 1.0) - omega, 0.0) * unit * unit) + np.sum(image * image) / noise)
        carriers = np.argsort(relative)[::-1][:6]
        reached, passes, draws = {}, oracle.model_passes.copy(), oracle.draw_count
        oracle.draw_count = 1000 * draws
        try:
            for name, length in (("m", 0.0), ("m + c u", 0.5), ("m - c u", -0.5)):
                oracle.mean[:, model] = entry.mean + length * unit
                oracle.residual[model] = oracle._residual_of(model)
                try:
                    oracle._solve_model(model, held[0])
                    moved = (oracle.mean[:, model] - entry.mean) / np.where(deviation > 0.0, deviation, 1.0)
                    reached[name] = {"elbo_gain": float(oracle.elbo[model] - entry.elbo), "largest_move_in_sd": float(np.max(np.abs(moved)))}
                except (FloatingPointError, ZeroDivisionError) as error:
                    reached[name] = {"refused": str(error)[:120]}
                oracle._restore_state(entry, model)
        finally:
            oracle.draw_count = draws
            oracle.model_passes[:] = passes
            oracle._at[model] = at
        print("SADDLE", said(line | {
            "curvature_along_u": curvature, "elbo": entry.elbo, "variance_times_omega": (entry.variance * omega)[carriers].round(4).tolist(),
            "share_in_sd": (unit / np.where(deviation > 0.0, deviation, 1.0))[carriers].round(3).tolist(), "variants": carriers.tolist(), "reached": reached,
        }), flush=True)
        return answer

    full_data_fit.inverse_form = recording
    full_data_fit._FullDataMeanField._inverse_form = restarted


def fit(folder: Path, out: Path, count: int, trait: str, start: float, heritability: float | None, route: str, cap: int | None = None, width: float | None = None,
        blas_threads: int | None = None, dual: bool = False, plans: Path | None = None, rounds: Path | None = None, saddles: bool = False, thin: int = 1, seed_model: Path | None = None, orders: int | None = None, cases: float | None = None, every_order: bool = False, plans_from: float = 0.0, place: Path | None = None, halves: bool = False) -> None:
    from threadpoolctl import ThreadpoolController

    from sv_pgs import band_solve, fit_model, full_data_fit, scale_mixture_ep, stage2_wiring, warm_seeds
    from sv_pgs.artifact import load_model
    BandFactor = getattr(band_solve, "BandFactor", None)  # a package from 8367a624 on has no factor of the band
    from sv_pgs.cli import main
    from sv_pgs.progress import sample_quiet_stacks

    out.mkdir(parents=True)
    people, traits = np.load(folder / "cohort" / "people.npz"), np.load(folder / "cohort" / "traits.npz")
    training, test = np.flatnonzero(people["training"])[:count], np.flatnonzero(~people["training"])
    if training.size < count:
        raise ValueError(f"the cohort has {training.size} training people")
    covariates = people["covariates"]
    targets = traits[trait]
    if heritability is not None:
        # The cohort's own trait with its genetic part rescaled; its cases keep their share.
        genetic, simulated = traits["genetic"], json.loads((folder / "cohort" / "summary.json").read_text())["heritability"]
        liability = genetic * np.sqrt(heritability / simulated) + (traits["quantitative"] - genetic) * np.sqrt((1 - heritability) / (1 - simulated))
        targets = liability if trait == "quantitative" else (liability > np.quantile(liability, 1 - simulate.PREVALENCE)).astype(float)
    if cases is not None:
        # The disease of those whose quantitative trait is largest: the same causes as the quantitative fit's.
        if trait != "binary" or heritability is not None:
            raise ValueError("a share of cases needs --trait binary and the cohort's own heritability")
        targets = (traits["quantitative"] > np.quantile(traits["quantitative"], 1 - cases)).astype(float)
    np.savez(
        out / "cohort.npz", research_ids=np.array([f"person{person}" for person in training]), store_columns=training, covariates=covariates[training],
        covariate_names=people["covariate_names"], covariate_columns=np.ones((1, covariates.shape[1]), dtype=bool), targets=targets[training][:, None],
        training=np.ones((count, 1), dtype=bool), model_names=np.array([trait]), trait_types=np.array([trait]),
    )
    np.savez(out / "test.npz", sample_indices=test, covariates=covariates[test], covariate_names=people["covariate_names"])
    moments = full_data_fit.moment_starts
    full_data_fit.moment_starts = lambda *given: [replace(moment, mean_variance=start * moment.mean_variance) for moment in moments(*given)]
    if width is not None:
        begin = full_data_fit.initial_hyperparameters

        def narrower(prior, mean_variance):
            nodes = prior.log_variance_grid
            deviation = width * (nodes[1] - nodes[0])
            # A log-normal's mean is e^(centre + deviation^2 / 2).
            quadratic = -0.5 * np.square((nodes - np.log(mean_variance) + 0.5 * deviation**2) / deviation)
            hyperparameters = begin(prior, mean_variance)
            coefficients = np.zeros_like(hyperparameters.coefficients)
            coefficients[: prior.pooled_size] = prior.coefficient_map[: prior.grid_size, : prior.pooled_size].T @ (quadratic - quadratic.mean())
            print("START", said({"mean_variance": float(mean_variance), "width": width}), flush=True)
            return replace(hyperparameters, coefficients=coefficients)

        full_data_fit.initial_hyperparameters = narrower
    # A package that always sweeps the genotypes has no pass costs, and no route to pin.
    measured = getattr(stage2_wiring, "pass_costs", None)

    def forced(*given) -> tuple[float, float]:
        samples, band = measured(*given)
        print("ROUTE", said({"forced": route, "samples_seconds": samples, "band_seconds": band}), flush=True)
        return (0.0, 1.0) if route == "samples" else (1.0, 0.0)

    if measured is not None:
        stage2_wiring.pass_costs = forced
    if cap is not None:
        widest = stage2_wiring._block_cap
        stage2_wiring._block_cap = lambda *given: min(cap, widest(*given))
    if blas_threads is not None and BandFactor is not None:
        libraries = ThreadpoolController()

        def threaded(work):
            @functools.wraps(work)
            def run(*given, **named):
                with libraries.limit(limits=blas_threads, user_api="blas"):
                    return work(*given, **named)
            return run

        for name in ("__init__", "solve"):
            setattr(BandFactor, name, threaded(getattr(BandFactor, name)))
    if dual:
        full_data_fit._FullDataMeanField.factor_band = lambda oracle, band: None
    if plans is not None:
        plans.mkdir(parents=True)
        plan = scale_mixture_ep.hyper_step

        def kept(prior, hyperparameters, cavity, correction, working_bytes, tolerance, **named):
            begun = time.perf_counter()
            try:
                return plan(prior, hyperparameters, cavity, correction, working_bytes, tolerance, **named)
            finally:
                seconds = time.perf_counter() - begun
                if seconds >= plans_from:
                    whole = scale_mixture_ep.CurvatureCorrection(coefficient_map=prior.coefficient_map, matrix=correction.on(prior.coefficient_map))
                    file = plans / f"plan{len(list(plans.iterdir()))}.pickle"
                    file.write_bytes(pickle.dumps(((prior, hyperparameters, cavity, whole, working_bytes, tolerance), named)))
                    print("PLAN", said({"file": file.name, "seconds": round(seconds, 1), "mib": round(file.stat().st_size / 2**20, 1)}), flush=True)

        scale_mixture_ep.hyper_step = kept
    count_passes()
    if BandFactor is not None:
        explain_factors()
    if rounds is not None:
        keep_rounds(rounds)
    if place is not None:
        search_from(place)
    if saddles:
        watch_saddles()
    if thin > 1:
        candidates = stage2_wiring.stage0_candidates

        def thinned(*given):
            # Stretches of neighbours, so that each keeps its own LD.
            rows = candidates(*given)
            rows = rows[np.arange(rows.size) // STRETCH % thin == 0]
            print("THIN", said({"records": int(rows.size), "stretch": STRETCH, "every": thin}), flush=True)
            return rows

        stage2_wiring.stage0_candidates = thinned
    if seed_model is not None:
        models = fit_model.fit_models
        seeds = warm_seeds.read_seeds(seed_model, 2**30)
        fit_model.fit_models = lambda *given, **named: models(*given, **(named | {"seeds": [seeds[trait]]}))
    if orders is not None:
        whole = fit_model.fit_models
        fit_model.fit_models = lambda *given, **named: whole(*given, **(named | {"mode_orders": orders}))
    reached = keep_orders() if every_order else None
    looks = watch_halves(out / "looks") if halves else None
    spent: dict[str, list] = {}

    def clocked(name, work):
        @functools.wraps(work)
        def run(*given, **named):
            begun = time.perf_counter()
            try:
                return work(*given, **named)
            finally:
                spent.setdefault(name, []).append(round(time.perf_counter() - begun, 3))
        return run

    for name, label in () if BandFactor is None else (("__init__", "factor"), ("solve", "solve")):
        setattr(BandFactor, name, clocked(label, getattr(BandFactor, name)))
    # A stretch without a line says where it is, once a minute.
    sample_quiet_stacks(60.0)
    started = time.time()
    failed = main(["fit", str(folder / "store"), str(out / "cohort.npz"), str(out / "model")])
    seconds = time.time() - started
    print("BAND", said({name: {"calls": len(values), "seconds": round(sum(values), 1), "median": float(np.median(values)), "largest": max(values)} for name, values in spent.items()}), flush=True)
    if failed:
        raise SystemExit(failed)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    model = load_model(out / "model")
    report = {
        "people": count, "trait": trait, "route": route, "start": start, "width": width, "cap": cap, "blas_threads": blas_threads, "heritability": heritability, "orders": orders, "cases": int(targets[training].sum()) if trait == "binary" else None, "fit_seconds": round(seconds), "peak_gib": round(peak, 2),
        "noise": float(np.asarray(model.noise_variance)[0]), "refusals": list(model.refusals), "counts": dict(model.fit_counts),
        "certificate": {name: np.asarray(value)[0].tolist() for name, value in model.certificate.items() if np.asarray(value).ndim and np.asarray(value)[0].size <= 80 and "digest" not in name},
        "log_smoothing": np.asarray(model.hyperparameters[0].log_smoothing).tolist(),
    }
    # Before the scores: a model may be refused by the scorer where its fit did not converge.
    print("FIT", said(report), flush=True)
    (out / "report.json").write_text(said(report))
    if main(["score", str(out / "model"), str(folder / "store"), str(out / "test.npz"), str(out / "scores.npz")]):
        raise SystemExit("the model was not scored")
    scores = np.load(out / "scores.npz")
    score = scores["genetic_mean"][:, 0]
    design = np.column_stack([np.ones(test.size), covariates[test]])
    clean = lambda values: values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
    correlation = lambda left, right: float(np.corrcoef(clean(left), clean(right))[0, 1])
    report |= {"r2_trait": correlation(score, targets[test]) ** 2, "r2_genetic": correlation(score, traits["genetic"][test]) ** 2}
    np.savez(out / "result.npz", score=score, genetic_variance=scores["genetic_variance"][:, 0], coefficients=model.hyperparameters[0].coefficients, log_smoothing=model.hyperparameters[0].log_smoothing)
    (out / "report.json").write_text(said(report))
    print("REPORT", said(report), flush=True)
    if looks:
        stopped_on(looks, model, np.load(folder / "cohort" / "codes.npy", mmap_mode="r"), test, clean, score, scores["genetic_variance"][:, 0], traits["genetic"][test], targets[test])
    if reached is not None:
        orders_on(reached, model, np.load(folder / "cohort" / "codes.npy", mmap_mode="r"), test, clean, score, traits["genetic"][test], targets[test], out)


def planned(file: Path):
    """The step of a plan kept by ``--save-plans``, made again."""
    from sv_pgs.scale_mixture_ep import hyper_step

    given, named = pickle.loads(file.read_bytes())
    return hyper_step(*given, **named)


def compare(left: Path, right: Path) -> None:
    a, b = np.load(left / "result.npz"), np.load(right / "result.npz")
    same = a["coefficients"].shape == b["coefficients"].shape
    print("COMPARE", said({
        "score_correlation": float(np.corrcoef(a["score"], b["score"])[0, 1]),
        "score_distance": float(np.linalg.norm(a["score"] - b["score"]) / np.linalg.norm(a["score"] - a["score"].mean())),
        "log_smoothing": [a["log_smoothing"].tolist(), b["log_smoothing"].tolist()],
        "largest_coefficient_change": float(np.max(np.abs(a["coefficients"] - b["coefficients"]))) if same else None,
    }), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    making = commands.add_parser("cohort")
    making.add_argument("folder", type=Path)
    for name, kind in (("people", int), ("test", int), ("records", int), ("megabases", float), ("causal", int), ("heritability", float)):
        making.add_argument(f"--{name}", type=kind, required=True)
    making.add_argument("--seed", type=int, default=1)
    fitting = commands.add_parser("fit")
    fitting.add_argument("folder", type=Path)
    fitting.add_argument("out", type=Path)
    fitting.add_argument("--people", type=int, required=True)
    fitting.add_argument("--trait", choices=["quantitative", "binary"], default="quantitative")
    fitting.add_argument("--start", type=float, default=1.0)
    fitting.add_argument("--width", type=float)
    fitting.add_argument("--heritability", type=float)
    fitting.add_argument("--route", choices=["samples", "band"], required=True)
    fitting.add_argument("--cap", type=int)
    fitting.add_argument("--blas-threads", type=int)
    fitting.add_argument("--dual", action="store_true")
    fitting.add_argument("--save-plans", type=Path)
    fitting.add_argument("--plans-from", type=float, default=0.0, help="keep only the plans that took this many seconds or longer")
    fitting.add_argument("--rounds", type=Path)
    fitting.add_argument("--place", type=Path, help="run the search with annotations alone, from this place that --rounds kept, and stop at its end")
    fitting.add_argument("--saddles", action="store_true")
    fitting.add_argument("--thin", type=int, default=1)
    fitting.add_argument("--seed-model", type=Path)
    fitting.add_argument("--orders", type=int, help="orders the search for other modes tries (all 64 where it is left out); the model then says that its search was short")
    fitting.add_argument("--cases", type=float, help="the share of people with the disease, for --trait binary (0.15 where it is left out)")
    fitting.add_argument("--keep-orders", action="store_true", help="say where each order of the search for other solutions ended, and how the solutions' scores vary together")
    fitting.add_argument("--halves", action="store_true", help="say where the search for other solutions would end if it stopped once two halves of its orders agree; it goes on")
    comparing = commands.add_parser("compare")
    comparing.add_argument("left", type=Path)
    comparing.add_argument("right", type=Path)
    given = parser.parse_args()
    if given.command == "cohort":
        cohort(given.folder, given)
    elif given.command == "fit":
        fit(given.folder, given.out, given.people, given.trait, given.start, given.heritability, given.route, given.cap, given.width, given.blas_threads, given.dual, given.save_plans, given.rounds, given.saddles, given.thin, given.seed_model, given.orders, given.cases, given.keep_orders, given.plans_from, given.place, given.halves)
    else:
        compare(given.left, given.right)
