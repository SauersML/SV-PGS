"""Which pieces of the genome never move in a fit, and what do they cost? The rows of ``results/quiet_pieces``.

    uv run python -m benchmarks.quiet_pieces HOME OUT --people 30000 --every 5 --causal 200 --heritability 0.03 [--cases 0.01] [--route samples]

HOME holds a cohort of ``benchmarks.simulate`` (HOME/cohort) and its store (HOME/store, written where it isn't there). The trait is new: CAUSAL
records among the ones fitted, by the simulator's rule, or everybody's where CAUSAL is 0. The fit has every EVERY-th stretch of 2,000 neighbouring records.

The fit is the package's own; it is only watched. For each sweep and each cell of 256 neighbouring records OUT keeps what the sweep gained there,
sum (change of the mean)^2 / (2 variance), in nats. For each form of the curvature it keeps the cell's part of the form's diagonal. Of the search
for other solutions it keeps every order's means. Then it is counted

``quiet``     how many cells, and which part of the work, gained less than their share of the tolerance;
``modes``     in how many cells the orders end apart at all, and the r^2 with the genetic value of people held out for the main solution, for one weight
              per solution, and for one weight per piece and solution, after the first 1 to 64 orders. With the other pieces at the main solution m, its
              residual r and noise s, solution c with d = m_c - m on piece b has the evidence
                  E_bc = (r'X_b d - |X_b d|^2 / 2) / s - sum_{j in b} [|x_j|^2 (v_cj - v_j) / (2 s) + KL_cj - KL_j].
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path

import numpy as np

from benchmarks import run_commit, simulate

CELL, STRETCH = 256, 2000
PIECES = (1, 2, 4, 8, 16)
"""Cells to a piece, for the weights per piece."""
ORDERS = (1, 2, 4, 8, 16, 32, 64)
now = {"stage": "", "solve": 0}
sweeps: list[tuple[str, int, float, np.ndarray]] = []
forms: list[tuple[str, int, float, np.ndarray]] = []
solutions: list[dict] = []
kept: dict = {}


def by_cell(values: np.ndarray) -> np.ndarray:
    return np.add.reduceat(values, np.arange(0, values.shape[0], CELL))


def watch(route: str | None, cap: int | None, every: int, orders: int | None) -> None:
    """Hooks into the fit that read and change nothing, but for the route, the widest LD block, the records and the number of orders asked for."""
    from sv_pgs import fit_model, full_data_fit, stage2_wiring

    samples, band = full_data_fit._FullDataMeanField, full_data_fit._GramMeanField

    def gained(before: np.ndarray, after: np.ndarray, variance: np.ndarray, seconds: float) -> None:
        live = variance > 0
        sweeps.append((now["stage"], now["solve"], seconds, by_cell(np.where(live, (after - before) ** 2 / (2 * np.where(live, variance, 1.0)), 0.0)).astype(np.float32)))

    over_samples, over_band, steps, solved, form = samples._sweeps, band._sweep, samples._solve_steps, samples._solved, samples._inverse_form

    @functools.wraps(over_samples)
    def sweep_samples(oracle, requests):
        before = oracle._swept[1].moments()["mean"][:, 0] if oracle._swept is not None else oracle.mean[:, 0].copy()
        begun = time.perf_counter()
        totals = over_samples(oracle, requests)
        seconds, moments = time.perf_counter() - begun, oracle._swept[1].moments()
        gained(before, moments["mean"][:, 0], moments["variance"][:, 0], seconds)
        return totals

    @functools.wraps(over_band)
    def sweep_band(oracle, model, hyperparameters):
        before, begun = oracle.mean[:, model].copy(), time.perf_counter()
        totals = over_band(oracle, model, hyperparameters)
        gained(before, oracle.mean[:, model], oracle.variance[:, model], time.perf_counter() - begun)
        return totals

    @functools.wraps(steps)
    def step(*given, **named):
        now["solve"] += 1
        return steps(*given, **named)

    @functools.wraps(solved)
    def solve(oracle, *given):
        result = solved(oracle, *given)
        if now["stage"] == "modes" and result:
            keep(oracle)
        return result

    @functools.wraps(form)
    def curve(oracle, right, split, omega, *given):
        parts, begun = oracle.variance[:, 0][:, None] * right**2, time.perf_counter()
        result = form(oracle, right, split, omega, *given)
        whole = parts.sum(axis=0)
        forms.append((now["stage"], right.shape[1], time.perf_counter() - begun, np.mean(np.add.reduceat(parts, np.arange(0, right.shape[0], CELL), axis=0)[:, whole > 0] / whole[whole > 0], axis=1).astype(np.float32)))
        return result

    def keep(oracle) -> None:
        solutions.append({
            "mean": oracle.mean[:, 0].copy(), "variance": oracle.variance[:, 0].copy(), "shift": oracle.shift[:, 0].copy(), "noise": float(oracle.noise[0]), "elbo": float(oracle.elbo[0]),
            "squares": oracle.member_squares[:, 0].copy(), "weights": None if oracle.sites[0] is None else np.array(oracle.sites[0].weights),
        })

    samples._sweeps, band._sweep, samples._solve_steps, samples._solved, samples._inverse_form = sweep_samples, sweep_band, step, solve, curve

    def staged(name: str, stage) -> None:
        work = getattr(full_data_fit, name)

        @functools.wraps(work)
        def run(*given, **named):
            before, now["stage"] = now["stage"], stage(*given)
            try:
                return work(*given, **named)
            finally:
                now["stage"] = before
        setattr(full_data_fit, name, run)

    staged("fit_place", lambda *given: "one variance")
    staged("_timed_hyperparameters", lambda prior, *rest: "annotated" if prior.annotation_groups else "base")
    search = full_data_fit._mode_mixture

    @functools.wraps(search)
    def searched(main, gaussian, statistics, prior, draw_count, working_bytes, seed, hyperparameters, *given, **named):
        solutions.clear()
        now["stage"] = "modes"
        keep(main)
        kept.update(rows=np.asarray(statistics.active_rows, dtype=np.int64), prior=prior, hyperparameters=hyperparameters[0], class_index=main.class_index, draws=draw_count, residual=main.residual[0].copy())
        try:
            mixture = search(main, gaussian, statistics, prior, draw_count, working_bytes, seed, hyperparameters, *given, **named)
        finally:
            now["stage"] = "closing"
        kept.update(average=mixture.mean[:, 0].copy(), modes=int(mixture.counts[0]), components=[part[:, 0].copy() for part in mixture.component_means], shares=mixture.weights[:, 0].copy())
        return mixture

    full_data_fit._mode_mixture = searched
    if route is not None:
        stage2_wiring.pass_costs = lambda *given: run_commit.PASS_COSTS[route]
    if cap is not None:
        widest = stage2_wiring._block_cap
        stage2_wiring._block_cap = lambda *given: min(cap, widest(*given))
    if orders is not None:
        whole = fit_model.fit_models
        fit_model.fit_models = lambda *given, **named: whole(*given, **(named | {"mode_orders": orders}))
    candidates = stage2_wiring.stage0_candidates
    stage2_wiring.stage0_candidates = lambda *given: (lambda rows: rows[np.isin(rows, stretches(int(rows[-1]) + 1, every))])(candidates(*given))


def stretches(records: int, every: int) -> np.ndarray:
    return np.flatnonzero(np.arange(records) // STRETCH % every == 0)


def trait_of(home: Path, rows: np.ndarray, causal: int, heritability: float, cases: float | None, seed: int) -> dict[str, np.ndarray]:
    """The trait of everybody: ``causal`` of the records ``rows`` by the simulator's rule, or all of them with equal weight."""
    records, side = np.load(home / "cohort" / "records.npz"), np.load(home / "cohort" / "people.npz")["covariates"]
    codes, rng = np.load(home / "cohort" / "codes.npy", mmap_mode="r"), np.random.default_rng([seed, causal])
    kind, frequency = records["kind"][rows], records["frequency"][rows]
    weight = simulate.CAUSAL_WEIGHT[kind] * np.where(records["in_exon"][rows], 5.0, 1.0)
    chosen = np.sort(rng.choice(rows.size, causal, replace=False, p=weight / weight.sum())) if causal else np.arange(rows.size)
    # The simulator's rule: variance per allele (2 p q)^alpha, larger for structural records.
    effect = rng.normal(size=chosen.size) * simulate.EFFECT_SCALE[kind[chosen]] * (2 * frequency[chosen] * (1 - frequency[chosen])) ** (simulate.FREQUENCY_POWER / 2)
    genetic = np.zeros(codes.shape[1])
    for start in range(0, chosen.size, 512):
        genetic += effect[start : start + 512] @ codes[rows[chosen[start : start + 512]]].astype(np.float32)
    genetic = np.sqrt(heritability) * (genetic - genetic.mean()) / genetic.std()
    trait = genetic + 0.2 * side[:, 0] + 0.2 * (side[:, 1] - 0.5) + np.sqrt(1 - heritability) * rng.normal(size=genetic.size)
    if cases is not None:
        trait = (trait > np.quantile(trait, 1 - cases)).astype(float)
    return {"trait": trait, "genetic": genetic, "causal": rows[chosen]}


def quiet(out: Path) -> dict:
    """The part of the cell-sweeps and of the forms' columns that a rule leaving out settled cells would have skipped."""
    tolerance, answer = 0.5 / kept["draws"], {}
    for stage in dict.fromkeys(entry[0] for entry in sweeps):
        chosen = [entry for entry in sweeps if entry[0] == stage]
        gains = np.stack([entry[3] for entry in chosen])
        solve = np.array([entry[1] for entry in chosen])
        cells = gains.shape[1]
        line = {"sweeps": len(chosen), "solves": int(np.unique(solve).size), "seconds": round(sum(entry[2] for entry in chosen), 1)}
        for factor in (1, 10, 100):
            small, needed = factor * tolerance / cells, 0
            for one in np.unique(solve):
                moving = gains[solve == one] >= small
                # A cell is swept until its last gain above ``small`` and once more, which shows that it has settled.
                last = np.where(moving.any(axis=0), moving.shape[0] - np.argmax(moving[::-1], axis=0), 0)
                needed += int(np.minimum(last + 1, moving.shape[0]).sum())
            line[f"needed_{factor}"] = round(needed / gains.size, 3)
        line["never_moved"] = round(float(np.mean(gains.sum(axis=0) < tolerance / cells)), 3)
        line["half_of_the_gain_in"] = round(float(np.searchsorted(np.cumsum(np.sort(gains.sum(axis=0))[::-1]), 0.5 * gains.sum()) + 1) / cells, 3)
        answer[stage] = line
    if forms:
        parts = np.stack([entry[3] for entry in forms])
        order = np.sort(parts, axis=1)[:, ::-1].cumsum(axis=1)
        answer["forms"] = {"count": len(forms), "seconds": round(sum(entry[2] for entry in forms), 1), "cells_with_90%_of_the_diagonal": round(float(np.mean(np.argmax(order >= 0.9, axis=1) + 1)) / parts.shape[1], 3),
                           "cells_with_99%": round(float(np.mean(np.argmax(order >= 0.99, axis=1) + 1)) / parts.shape[1], 3)}
    np.savez_compressed(out / "watched.npz", gains=np.stack([entry[3] for entry in sweeps]), stages=np.array([entry[0] for entry in sweeps]), solves=np.array([entry[1] for entry in sweeps]),
                        sweep_seconds=np.array([entry[2] for entry in sweeps]), forms=np.stack([entry[3] for entry in forms]) if forms else np.zeros((0, 1)), form_columns=np.array([entry[1] for entry in forms]))
    return answer


def modes(home: Path, training: np.ndarray, test: np.ndarray, trait: dict[str, np.ndarray], binary: bool) -> list[dict]:
    """The cells in which the orders end apart, and the accuracy of the ways to average over them."""
    from sv_pgs.mean_field import law_moments, node_terms
    from sv_pgs.scale_mixture_ep import class_log_density, log_scale

    rows, prior, place = kept["rows"], kept["prior"], kept["hyperparameters"]
    codes, side = np.load(home / "cohort" / "codes.npy", mmap_mode="r"), np.load(home / "cohort" / "people.npz")["covariates"]
    basis = np.linalg.qr(np.column_stack([np.ones(training.size), side[training]]))[0]
    grid, density, scales = np.asarray(prior.log_variance_grid, dtype=np.float64), np.ascontiguousarray(class_log_density(prior, place.coefficients)), log_scale(prior, place.coefficients)
    main, count = solutions[0], len(solutions)
    divergences = np.empty((rows.size, count))
    for column, solution in enumerate(solutions):
        omega = solution["squares"] / solution["noise"]
        base, conditional = np.empty((2, rows.size, grid.size))
        node_terms(np.ascontiguousarray(scales), grid, omega, np.ascontiguousarray(kept["class_index"]), density, base, conditional)
        scratch = np.empty(grid.size)
        normalizer = np.array([law_moments(solution["shift"][member], base[member], conditional[member], scratch)[0] for member in range(rows.size)])
        divergences[:, column] = solution["shift"] * solution["mean"] - 0.5 * omega * (solution["mean"] ** 2 + solution["variance"]) - normalizer
    cells = -(-rows.size // CELL)
    moves = np.stack([solution["mean"] - main["mean"] for solution in solutions], axis=1)
    fitted, scored = np.empty((cells, training.size, count), dtype=np.float32), np.empty((cells, test.size, count), dtype=np.float32)
    own = np.zeros((cells, training.size), dtype=np.float32)
    base_score, engine_score = np.zeros(test.size), np.zeros(test.size)
    for cell in range(cells):
        chosen = slice(cell * CELL, min((cell + 1) * CELL, rows.size))
        part = codes[rows[chosen]]
        known, new = part[:, training].astype(np.float64), part[:, test].astype(np.float64)
        mean, spread = known.mean(axis=1, keepdims=True), known.std(axis=1, keepdims=True)
        known, new = (known - mean) / spread, (new - mean) / spread
        known -= (known @ basis) @ basis.T
        fitted[cell], scored[cell] = known.T @ moves[chosen], new.T @ moves[chosen]
        own[cell] = known.T @ main["mean"][chosen]
        base_score += new.T @ main["mean"][chosen]
        engine_score += new.T @ kept["average"][chosen]
    noise, draws = main["noise"], kept["draws"]
    lengths = np.sum(fitted.astype(np.float64) ** 2, axis=1) / noise
    if binary:
        # A yes/no trait's solutions have weights of their own per person: only where they end apart is counted.
        weights = main["weights"]
        lengths = np.einsum("ijk,j->ik", fitted.astype(np.float64) ** 2, weights)
    explained = np.sum(own.astype(np.float64) ** 2, axis=1) / training.size
    answer = [{
        "solutions": count, "held": kept["modes"], "largest_share": round(float(kept["shares"].max()), 4), "cells": cells,
        "cells_where_orders_differ": [round(float(np.mean(lengths.max(axis=1) > limit)), 3) for limit in (1 / draws / cells, 1 / draws, 4 / draws)],
        "cells_with_90%_of_the_score": round(float(np.searchsorted(np.cumsum(np.sort(explained)[::-1]), 0.9 * explained.sum()) + 1) / cells, 3),
        "elbos": [round(solution["elbo"] - main["elbo"], 3) for solution in solutions],
    }]
    design = np.column_stack([np.ones(test.size), side[test]])
    clean = lambda values: values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
    truth, spread = clean(trait["genetic"][test]), clean(base_score).std()

    def judged(way: str, orders: int, cells_a_piece: int, score: np.ndarray, reference: np.ndarray | None = None, **more) -> dict:
        cleaned = clean(score)
        return {"way": way, "orders": orders, "piece": cells_a_piece * CELL, "r2_genetic": round(float(np.corrcoef(cleaned, truth)[0, 1] ** 2), 5),
                "slope": round(float(cleaned @ truth / (cleaned @ cleaned)), 4), **({} if reference is None else {"off": round(float((cleaned - reference).std() / spread), 4)}), **more}

    answer += [judged("main", 0, cells, base_score), judged("package", count - 2, cells, engine_score)]
    if binary:
        return answer
    residual = trait["trait"][training] - trait["trait"][training].mean()
    residual = residual - basis @ (basis.T @ residual) - own.sum(axis=0)
    # The fit's own residual: were the columns here not the fit's, it would show.
    answer[0]["residual_off"] = float(np.abs(residual - kept["residual"]).max() / residual.std())
    local = np.empty((cells, count))
    for cell in range(cells):
        chosen = slice(cell * CELL, min((cell + 1) * CELL, rows.size))
        extra = np.stack([main["squares"][chosen] * (solution["variance"][chosen] - main["variance"][chosen]) for solution in solutions], axis=1).sum(axis=0) / (2 * noise)
        local[cell] = (residual @ fitted[cell]) / noise - extra - (divergences[chosen] - divergences[chosen, :1]).sum(axis=0)

    # E_bc over the whole genome as one piece against the fit's own ELBO, which has each solution at its own noise.
    images = fitted.sum(axis=0, dtype=np.float64)
    whole = local.sum(axis=0) - 0.5 * np.sum(images**2, axis=0) / noise
    # What the pieces' evidence leaves out: the products of two pieces' moves.
    split = local.sum(axis=0) - 0.5 * lengths.sum(axis=0)
    answer[0]["evidence_less_elbo"] = [round(float(value), 3) for value in whole - np.array([solution["elbo"] - main["elbo"] for solution in solutions])]
    answer[0]["pieces_less_whole"] = [round(float(value), 3) for value in split - whole]
    answer[0]["noises"] = [round(solution["noise"] / noise, 5) for solution in solutions]

    def averaged(chosen: list[int], cells_a_piece: int) -> tuple[np.ndarray, float]:
        """The score with each piece's solutions weighted by their evidence there, copies counted once, and the mean number of solutions that count."""
        score, effective = base_score.copy(), []
        for start in range(0, cells, cells_a_piece):
            piece = slice(start, min(start + cells_a_piece, cells))
            images = fitted[piece].sum(axis=0, dtype=np.float64)[:, chosen]
            square = images.T @ images / noise
            evidence = local[piece][:, chosen].sum(axis=0) - 0.5 * np.diag(square)
            held: list[int] = []
            for one in np.argsort(-evidence, kind="stable"):
                if all(square[one, one] + square[other, other] - 2 * square[one, other] > 4 / draws for other in held):
                    held.append(int(one))
            weights = np.exp(evidence[held] - evidence[held].max())
            weights /= weights.sum()
            effective.append(1 / np.sum(weights**2))
            score += scored[piece].sum(axis=0, dtype=np.float64)[:, [chosen[one] for one in held]] @ weights
        return score, float(np.mean(effective))

    # Solution 0 is the main one, 1 the ridge start's, then the orders.
    for cells_a_piece in (*PIECES, cells):
        full = clean(averaged(list(range(count)), cells_a_piece)[0])
        for orders in ORDERS:
            if orders <= count - 2:
                score, effective = averaged(list(range(2 + orders)), cells_a_piece)
                answer.append(judged("one weight" if cells_a_piece == cells else "per piece", orders, cells_a_piece, score, full, count_that_counts=round(effective, 2)))
    return answer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("home", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--people", type=int, required=True)
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--causal", type=int, required=True)
    parser.add_argument("--heritability", type=float, required=True)
    parser.add_argument("--cases", type=float)
    parser.add_argument("--route", choices=tuple(run_commit.PASS_COSTS))
    parser.add_argument("--cap", type=int)
    parser.add_argument("--orders", type=int)
    parser.add_argument("--seed", type=int, default=1)
    given = parser.parse_args()
    from sv_pgs.cli import main as command

    given.out.mkdir(parents=True)
    if not (given.home / "store").exists():
        run_commit.store(given.home / "cohort", given.home)
    people = np.load(given.home / "cohort" / "people.npz")
    training, test = np.flatnonzero(people["training"])[: given.people], np.flatnonzero(~people["training"])
    records = int(np.load(given.home / "cohort" / "records.npz")["position"].size)
    trait = trait_of(given.home, stretches(records, given.every), given.causal, given.heritability, given.cases, given.seed)
    kind = "quantitative" if given.cases is None else "binary"
    side = people["covariates"][training]
    np.savez(
        given.out / "cohort.npz", research_ids=np.array([f"person{person}" for person in training]), store_columns=training, covariates=side, covariate_names=people["covariate_names"],
        covariate_columns=np.ones((1, side.shape[1]), dtype=bool), targets=trait["trait"][training][:, None], training=np.ones((training.size, 1), dtype=bool), model_names=np.array([kind]),
        trait_types=np.array([kind]),
    )
    watch(given.route, given.cap, given.every, given.orders)
    begun = time.time()
    failed = command(["fit", str(given.home / "store"), str(given.out / "cohort.npz"), str(given.out / "model")])
    setting = {"people": given.people, "causal": given.causal, "heritability": given.heritability, "cases": given.cases, "route": given.route, "seed": given.seed, "fit_seconds": round(time.time() - begun)}
    print("FIT", json.dumps(setting | {"failed": failed}), flush=True)
    if not sweeps or "average" not in kept:
        sys.exit(failed or 1)
    print("QUIET", json.dumps(setting | quiet(given.out)), flush=True)
    np.savez_compressed(given.out / "solutions.npz", means=np.stack([solution["mean"] for solution in solutions]).astype(np.float32), rows=kept["rows"], causal=trait["causal"], average=kept["average"])
    for line in modes(given.home, training, test, trait, given.cases is not None):
        print("MODES", json.dumps(setting | line), flush=True)


if __name__ == "__main__":
    main()
