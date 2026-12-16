"""How a fit's time, memory and empirical Bayes steps grow with people, on one simulated cohort (``simulate``).

    python -m benchmarks.scale_fit cohort DIR --people 6000 --test 2000 --records 20000 --megabases 6 --causal 300 --heritability 0.05
    python -m benchmarks.scale_fit fit DIR OUT --people 5000 --route samples [--trait binary] [--start 10]
    python -m benchmarks.scale_fit compare OUT_A OUT_B

``fit`` trains on the cohort's first ``--people`` training people through the command line's own entry and scores the test
people. ``--start`` multiplies the moment start's prior variance and ``--width`` replaces its log-normal's width, in steps of
the lattice, for a second starting point. ``--route`` says where a
quantitative fit's sweeps run (a clock must not choose what is compared); both routes' measured pass times are printed. ``--cap`` is
the widest LD block, in variants, where the machine would allow a wider one. ``--blas-threads`` is for the few
large BLAS calls, the band's factor and its solves: the fit's many small ones are fastest on one. ``compare`` says how far
two fits' scores and hyperparameters are apart. ``--dual`` leaves the curvature to the dual solver, as where the host has no room for
the band's factor. ``--save-plans`` keeps every plan's inputs (``planned``), so that it can be made again without the
genotypes. ``--rounds`` keeps each search's place at every round, prints V, what is left and the memory there, and goes on from the places it
finds in that folder, so that a time limit costs one round (``keep_rounds``). ``--saddles`` starts again from both sides of every saddle (``watch_saddles``). ``--thin`` fits every so many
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
    print(json.dumps(simulate.simulate(size, arguments.seed, folder / "cohort")), f"simulated in {time.time() - started:.0f} s", flush=True)
    started = time.time()
    run_commit.store(folder / "cohort", folder)
    print(f"store written in {time.time() - started:.0f} s", flush=True)


STRETCH = 2000
"""The neighbouring records ``--thin`` keeps or leaves out together: 2 Mb of this cohort's 100."""


def keep_rounds(folder: Path) -> None:
    """Every search of the fits that follow writes its accepted place to ``folder`` at each call of its oracle, one file a
    search, in the order the fit runs them ("base1" before the annotations, "annotated1" with them, "annotated2" the band
    fit's closing pass), and begins at that file's place where there is one. A search that goes on so has the place alone: which
    moves were refused before, its trust radius and its budget of trials begin anew, and its end is judged as any other's. Every V a
    search reads is also printed in its parts, and every joint trial refused at a fixed point is kept beside its start, one file each."""
    from sv_pgs import full_data_fit, scale_mixture_ep

    folder.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    current: dict = {}
    begun = time.time()
    loop, make = full_data_fit._timed_hyperparameters, scale_mixture_ep._Search.__init__

    def made(search, *given, **named) -> None:
        make(search, *given, **named)
        current["search"] = search

    def placed(hyperparameters, point) -> dict:
        noise = float(np.median(current["oracle"].member_squares[:, 0] / point.cavity.precision))
        return {"hyperparameters": hyperparameters, "mean": np.array(point.mean), "noise": noise}

    def write(timed) -> None:
        search = current.get("search")
        if search is None:
            return
        place, state, oracle = search.place, search.place.state, timed._oracle
        pages = int(Path("/proc/self/statm").read_text().split()[1])
        line = json.dumps({
            "search": current["name"], "round": timed.rounds, "seconds": round(time.time() - begun), "plans": len(search.history),
            "V": None if state is None else state.value + state.offset, "error": None if state is None else state.error,
            "decrement": None if state is None else state.decrement, "polished": state is not None and state.polished,
            "remaining": float(search.history[-1]) if search.history else None, "tolerance": search.tolerance, "accepted": search.accepted,
            "halvings": search.halvings, "sweeps": int(oracle.model_passes[0]),
            "log_smoothing": np.round(place.hyperparameters.log_smoothing, 3).tolist(),
            "peak_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1), "now_gib": round(pages * os.sysconf("SC_PAGE_SIZE") / 2**30, 1),
        })
        print("ROUND", line, flush=True)
        with (folder / "rounds.jsonl").open("a") as file:
            file.write(line + "\n")
        if current.get("saved") is place:
            return
        partial = folder / f"{current['name']}.partial"
        partial.write_bytes(pickle.dumps(placed(place.hyperparameters, place.point)))
        partial.replace(folder / f"{current['name']}.pickle")
        current["saved"] = place

    class Kept(full_data_fit.TimedOracle):
        def __call__(self, hyperparameters):
            write(self)
            return super().__call__(hyperparameters)

        def close(self) -> None:
            write(self)
            super().close()

    def resumed(prior, starts, oracle, *given):
        kind = "annotated" if prior.annotation_groups else "base"
        counts[kind] = counts.get(kind, 0) + 1
        current.clear()
        current["name"], current["oracle"] = f"{kind}{counts[kind]}", oracle
        file = folder / f"{current['name']}.pickle"
        if file.exists():
            place = pickle.loads(file.read_bytes())
            starts = [place["hyperparameters"]]
            # The oracle as its constructor leaves it when it is given this mean and this noise.
            oracle.noise[:] = place["noise"]
            oracle.mean[:, 0] = place["mean"]
            oracle.residual[0] = oracle._residual_of(0)
            oracle._cold_noise, oracle._cold_mean, oracle._cold_residual = oracle.noise.copy(), oracle.mean.copy(), [oracle.residual[0].copy()]
            print("RESUMED", current["name"], json.dumps({"noise": place["noise"]}), flush=True)
        return loop(prior, starts, oracle, *given)

    judge = scale_mixture_ep._Search._judge_joint

    def judged(search, plan, trial, point, *given):
        verdict = judge(search, plan, trial, point, *given)
        if verdict is not None and point is not None:
            start = search.place
            file = folder / f"{current['name']}-refused{len(list(folder.glob('*-refused*')))}.pickle"
            file.write_bytes(pickle.dumps({"start": placed(start.hyperparameters, start.point), "trial": placed(trial, point), "predicted": plan.predicted}))
            print("KEPT", file.name, flush=True)
        return verdict

    state_of, correct = scale_mixture_ep._outer_state, scale_mixture_ep._corrected
    reading: list = []

    def read(prior, hyperparameters, point, *given):
        reading.append(point)
        try:
            return state_of(prior, hyperparameters, point, *given)
        finally:
            reading.pop()

    def split(view, weights, evidence, *given):
        corrected = correct(view, weights, evidence, *given)
        if reading and corrected is not None:
            print("PARTS", json.dumps({
                "search": current.get("name"), "e_less_p": evidence.penalized_value + reading[-1].evidence_offset,
                "determinants": evidence.laplace_value - evidence.penalized_value, "lines": corrected.value - evidence.laplace_value,
                "error_of_x": evidence.inner_error, "error_of_lines": corrected.error - evidence.error, "decrement": evidence.inner_decrement,
            }), flush=True)
        return corrected

    scale_mixture_ep._Search.__init__, scale_mixture_ep._Search._judge_joint = made, judged
    scale_mixture_ep._outer_state, scale_mixture_ep._corrected = read, split
    full_data_fit.TimedOracle = Kept
    full_data_fit._timed_hyperparameters = resumed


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
            print("SADDLE", json.dumps(line | {"restarts": "none: the oracle stands elsewhere"}), flush=True)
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
        print("SADDLE", json.dumps(line | {
            "curvature_along_u": curvature, "elbo": entry.elbo, "variance_times_omega": (entry.variance * omega)[carriers].round(4).tolist(),
            "share_in_sd": (unit / np.where(deviation > 0.0, deviation, 1.0))[carriers].round(3).tolist(), "variants": carriers.tolist(), "reached": reached,
        }), flush=True)
        return answer

    full_data_fit.inverse_form = recording
    full_data_fit._FullDataMeanField._inverse_form = restarted


def fit(folder: Path, out: Path, count: int, trait: str, start: float, heritability: float | None, route: str, cap: int | None = None, width: float | None = None,
        blas_threads: int | None = None, dual: bool = False, plans: Path | None = None, rounds: Path | None = None, saddles: bool = False, thin: int = 1, seed_model: Path | None = None) -> None:
    from threadpoolctl import ThreadpoolController

    from sv_pgs import fit_model, full_data_fit, scale_mixture_ep, stage2_wiring, warm_seeds
    from sv_pgs.artifact import load_model
    from sv_pgs.band_solve import BandFactor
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
            print("START", json.dumps({"mean_variance": float(mean_variance), "width": width}), flush=True)
            return replace(hyperparameters, coefficients=coefficients)

        full_data_fit.initial_hyperparameters = narrower
    measured = stage2_wiring.pass_costs

    def forced(*given) -> tuple[float, float]:
        samples, band = measured(*given)
        print("ROUTE", json.dumps({"forced": route, "samples_seconds": samples, "band_seconds": band}), flush=True)
        return (0.0, 1.0) if route == "samples" else (1.0, 0.0)

    stage2_wiring.pass_costs = forced
    if cap is not None:
        widest = stage2_wiring._block_cap
        stage2_wiring._block_cap = lambda *given: min(cap, widest(*given))
    if blas_threads is not None:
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
            whole = scale_mixture_ep.CurvatureCorrection(coefficient_map=prior.coefficient_map, matrix=correction.on(prior.coefficient_map))
            with (plans / f"plan{len(list(plans.iterdir()))}.pickle").open("wb") as file:
                pickle.dump(((prior, hyperparameters, cavity, whole, working_bytes, tolerance), named), file)
            return plan(prior, hyperparameters, cavity, correction, working_bytes, tolerance, **named)

        scale_mixture_ep.hyper_step = kept
    if rounds is not None:
        keep_rounds(rounds)
    if saddles:
        watch_saddles()
    if thin > 1:
        candidates = stage2_wiring.stage0_candidates

        def thinned(*given):
            # Stretches of neighbours, so that each keeps its own LD.
            rows = candidates(*given)
            rows = rows[np.arange(rows.size) // STRETCH % thin == 0]
            print("THIN", json.dumps({"records": int(rows.size), "stretch": STRETCH, "every": thin}), flush=True)
            return rows

        stage2_wiring.stage0_candidates = thinned
    if seed_model is not None:
        models = fit_model.fit_models
        seeds = warm_seeds.read_seeds(seed_model, 2**30)
        fit_model.fit_models = lambda *given, **named: models(*given, **(named | {"seeds": [seeds[trait]]}))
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

    for name, label in (("__init__", "factor"), ("solve", "solve")):
        setattr(BandFactor, name, clocked(label, getattr(BandFactor, name)))
    # A stretch without a line says where it is, once a minute.
    sample_quiet_stacks(60.0)
    started = time.time()
    failed = main(["fit", str(folder / "store"), str(out / "cohort.npz"), str(out / "model")])
    seconds = time.time() - started
    print("BAND", json.dumps({name: {"calls": len(values), "seconds": round(sum(values), 1), "median": float(np.median(values)), "largest": max(values)} for name, values in spent.items()}), flush=True)
    if failed:
        raise SystemExit(failed)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    model = load_model(out / "model")
    report = {
        "people": count, "trait": trait, "route": route, "start": start, "width": width, "cap": cap, "blas_threads": blas_threads, "heritability": heritability, "fit_seconds": round(seconds), "peak_gib": round(peak, 2),
        "noise": float(np.asarray(model.noise_variance)[0]), "refusals": list(model.refusals), "counts": dict(model.fit_counts),
        "certificate": {name: np.asarray(value)[0].tolist() for name, value in model.certificate.items() if np.asarray(value).ndim and np.asarray(value)[0].size <= 80 and "digest" not in name},
        "log_smoothing": np.asarray(model.hyperparameters[0].log_smoothing).tolist(),
    }
    # Before the scores: a model may be refused by the scorer where its fit did not converge.
    print("FIT", json.dumps(report), flush=True)
    (out / "report.json").write_text(json.dumps(report))
    if main(["score", str(out / "model"), str(folder / "store"), str(out / "test.npz"), str(out / "scores.npz")]):
        raise SystemExit("the model was not scored")
    scores = np.load(out / "scores.npz")
    score = scores["genetic_mean"][:, 0]
    design = np.column_stack([np.ones(test.size), covariates[test]])
    clean = lambda values: values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
    correlation = lambda left, right: float(np.corrcoef(clean(left), clean(right))[0, 1])
    report |= {"r2_trait": correlation(score, targets[test]) ** 2, "r2_genetic": correlation(score, traits["genetic"][test]) ** 2}
    np.savez(out / "result.npz", score=score, coefficients=model.hyperparameters[0].coefficients, log_smoothing=model.hyperparameters[0].log_smoothing)
    (out / "report.json").write_text(json.dumps(report))
    print("REPORT", json.dumps(report), flush=True)


def planned(file: Path):
    """The step of a plan kept by ``--save-plans``, made again."""
    from sv_pgs.scale_mixture_ep import hyper_step

    given, named = pickle.loads(file.read_bytes())
    return hyper_step(*given, **named)


def compare(left: Path, right: Path) -> None:
    a, b = np.load(left / "result.npz"), np.load(right / "result.npz")
    same = a["coefficients"].shape == b["coefficients"].shape
    print("COMPARE", json.dumps({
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
    fitting.add_argument("--rounds", type=Path)
    fitting.add_argument("--saddles", action="store_true")
    fitting.add_argument("--thin", type=int, default=1)
    fitting.add_argument("--seed-model", type=Path)
    comparing = commands.add_parser("compare")
    comparing.add_argument("left", type=Path)
    comparing.add_argument("right", type=Path)
    given = parser.parse_args()
    if given.command == "cohort":
        cohort(given.folder, given)
    elif given.command == "fit":
        fit(given.folder, given.out, given.people, given.trait, given.start, given.heritability, given.route, given.cap, given.width, given.blas_threads, given.dual, given.save_plans, given.rounds, given.saddles, given.thin, given.seed_model)
    else:
        compare(given.left, given.right)
