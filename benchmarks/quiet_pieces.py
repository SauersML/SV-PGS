"""Which pieces of the genome never move in a fit, and what do they cost? The rows of ``results/quiet_pieces``.

    uv run python -m benchmarks.quiet_pieces HOME OUT --people 30000 --every 5 --causal 200 --heritability 0.03 [--cases 0.01] [--route samples]

HOME holds a cohort of ``benchmarks.simulate`` (HOME/cohort) and its store (HOME/store, written where it isn't there). The trait is new: CAUSAL
records among the ones fitted, by the simulator's rule, or everybody's where CAUSAL is 0. The fit has every EVERY-th stretch of 2,000 neighbouring records.
To see what more records do to one and the same trait, ``--among E --within N`` draws the causal ones from every E-th stretch of the first N records,
whatever the fit has, ``--first N`` fits none beyond the first N, and ``--count`` leaves out the scores.

The fit is the package's own; it is only watched. For each sweep and each cell of 256 neighbouring records OUT keeps what the sweep gained there,
sum (change of the mean)^2 / (2 variance), in nats. For each form of the curvature it keeps the cell's part of the form's diagonal. Of the search
for other solutions it keeps every order's means. Then it is counted

``quiet``     how many cells, and which part of the work, gained less than their share of the tolerance;
``modes``     in how many cells the orders end apart at all, and the r^2 with the genetic value of people held out for the main solution, for one weight
              per solution, and for one weight per piece and solution, after the first 1 to 64 orders. With the other pieces at the main solution m, its
              residual r and noise s, solution c with d = m_c - m on piece b has the evidence
                  E_bc = (r'X_b d - |X_b d|^2 / 2) / s - sum_{j in b} [|x_j|^2 (v_cj - v_j) / (2 s) + KL_cj - KL_j].
              A piece is a run of neighbouring records among the ones fitted, cut at the ends of the chromosomes: equal widths, or the cuts
              between which the least LD lies. At the noise s the ELBO of any choice of one solution per piece is
                  sum_b E_b(c_b) - sum_{b < b'} J_bb',    J_bb' = (X_b d_c)'(X_b' d_c') / s.
              Weights "alone" drop J; ``settled`` ones see r less the other pieces' average moves, until they agree; ``chain`` sums over all
              choices of neighbouring pieces and takes the averages of the farther ones only.
              ``sets`` are the 64 orders in separate sets of 4, 8 and 16: were 4 enough, each set would give the score of all. In ``more where they
              differ`` the pieces in which the first 4 orders differ get all 64, the others keep the 4. ``se`` is the standard error, over the
              people held out, of the r^2 less that of all orders.
              ``between`` is the size of J, less its weighted row and column means: root mean squares over the pairs of pieces, in nats, beside what
              pieces without LD would have, sqrt(D_b D_b' / n), D_b the weighted variance of X_b d_c / sqrt(s).
              ``WIDE`` pieces ask whether the weight piles up on one solution as the genome gets longer. They cross the ends of chromosomes.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import pickle
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks import ld_pieces, run_commit, simulate

CELL, STRETCH = 256, 2000
WIDTHS = (512, 1024, 2048, 4096)
"""Records to a piece, for the weights per piece: that many each, or that many in the mean, cut where the least LD lies between them (``ld_pieces``)."""
WIDE = (10_000, 20_000, 50_000)
ORDERS = (1, 4, 8, 16, 64)
SETS = (4, 8, 16)
WAYS = ("alone", "settled", "chain")
SOUNDED = 5000
"""People whose LD decides where the pieces are cut."""
now = {"stage": "", "solve": 0}
sweeps: list[tuple[str, int, float, np.ndarray]] = []
forms: list[tuple[str, int, float, np.ndarray]] = []
solutions: list[dict] = []
kept: dict = {}


def by_cell(values: np.ndarray) -> np.ndarray:
    return np.add.reduceat(values, np.arange(0, values.shape[0], CELL))


def watch(route: str | None, cap: int | None, every: int, orders: int | None, first: int | None = None) -> None:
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
        kept.update(average=mixture.mean[:, 0].copy(), modes=int(mixture.counts[0]), shares=mixture.weights[:, 0].copy())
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
    stage2_wiring.stage0_candidates = lambda *given: (lambda rows: rows[np.isin(rows, stretches(min(int(rows[-1]) + 1, first or int(rows[-1]) + 1), every))])(candidates(*given))


class Orders:
    """The codes of a cohort whose chromosomes are one cohort's records, each with the people in another order (``orders.npz``): read from that cohort."""

    def __init__(self, folder: Path) -> None:
        kept = np.load(folder / "orders.npz")
        self.codes, self.orders = np.load(str(kept["codes"]), mmap_mode="r"), kept["orders"]
        self.shape = (self.orders.shape[0] * self.codes.shape[0], self.codes.shape[1])

    def __getitem__(self, rows: np.ndarray) -> np.ndarray:
        copy, row = np.divmod(np.asarray(rows), self.codes.shape[0])
        out = np.empty((copy.size, self.shape[1]), dtype=self.codes.dtype)
        for one in np.unique(copy):
            out[copy == one] = np.take(self.codes[row[copy == one]], self.orders[one], axis=1)
        return out


def codes_of(home: Path) -> np.ndarray | Orders:
    return Orders(home / "cohort") if (home / "cohort" / "orders.npz").exists() else np.load(home / "cohort" / "codes.npy", mmap_mode="r")


def stretches(records: int, every: int) -> np.ndarray:
    return np.flatnonzero(np.arange(records) // STRETCH % every == 0)


def trait_of(home: Path, rows: np.ndarray, causal: int, heritability: float, cases: float | None, seed: int) -> dict[str, np.ndarray]:
    """The trait of everybody: ``causal`` of the records ``rows`` by the simulator's rule, or all of them with equal weight."""
    records, side = np.load(home / "cohort" / "records.npz"), np.load(home / "cohort" / "people.npz")["covariates"]
    codes, rng = codes_of(home), np.random.default_rng([seed, causal])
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


def separated(sounded: np.ndarray, reach: int = 4096) -> np.ndarray:
    """C(k) for each cut k as in ``ld_pieces.cut_costs``, from the columns of a few people, without the whole matrix of the LD."""
    sounded = sounded / np.linalg.norm(sounded, axis=0)
    count = sounded.shape[1]
    change = np.zeros(count + 1)
    for start in range(0, count, reach):
        stop, last = min(start + reach, count), min(start + 2 * reach, count)
        excess = (sounded[:, start:stop].T @ sounded[:, start:last]) ** 2 - np.float32(1 / sounded.shape[0])
        lag = np.arange(last - start)[None, :] - np.arange(stop - start)[:, None]
        excess[(lag <= 0) | (lag > reach)] = 0.0
        change[start + 1 : stop + 1] += excess.sum(axis=1, dtype=np.float64)
        change[start + 1 : last + 1] -= excess.sum(axis=0, dtype=np.float64)
    return np.maximum(np.cumsum(change), 0.0)


def in_chromosomes(ends: np.ndarray, cut) -> np.ndarray:
    """The cuts ``cut(first, last)`` of each chromosome by itself, with the ends of all of them."""
    return np.unique(np.concatenate([cut(int(first), int(last)) for first, last in zip(ends[:-1], ends[1:])]))


def chain_weights(alone: list[np.ndarray], ties: list[np.ndarray]) -> list[np.ndarray]:
    """The weights of each piece's solutions where p(c) ~ exp(sum_b alone_b(c_b) - sum_b ties_b(c_b, c_b+1)): forward and backward along the genome."""
    ahead, behind = [np.zeros(alone[0].size)], [np.zeros(alone[-1].size)]
    for here, tie in zip(alone[:-1], ties):
        ahead.append(np.logaddexp.reduce((ahead[-1] + here)[:, None] - tie, axis=0))
    for here, tie in zip(alone[:0:-1], ties[::-1]):
        behind.append(np.logaddexp.reduce((behind[-1] + here)[None, :] - tie, axis=1))
    whole = [first + here + last for first, here, last in zip(ahead, alone, behind[::-1])]
    return [np.exp(each - np.logaddexp.reduce(each)) for each in whole]


def joined(cuts: np.ndarray, narrowest: int) -> np.ndarray:
    """The cuts without those that end a piece narrower than ``narrowest``: single records without LD are no pieces of their own."""
    held = [int(cuts[0])]
    for cut in cuts[1:-1]:
        if cut - held[-1] >= narrowest and cuts[-1] - cut >= narrowest:
            held.append(int(cut))
    return np.array([*held, int(cuts[-1])])


def modes(home: Path, training: np.ndarray, test: np.ndarray, trait: dict[str, np.ndarray], binary: bool, count_only: bool) -> Iterator[dict]:
    """The cells in which the orders end apart, and the accuracy of the ways to average over them."""
    from sv_pgs.mean_field import law_moments, node_terms
    from sv_pgs.scale_mixture_ep import class_log_density, log_scale

    rows, prior, place = kept["rows"], kept["prior"], kept["hyperparameters"]
    codes, side = codes_of(home), np.load(home / "cohort" / "people.npz")["covariates"]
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
    noise, draws, binary_weights = main["noise"], kept["draws"], main["weights"]
    moves = np.stack([solution["mean"] - main["mean"] for solution in solutions], axis=1)
    # What a solution's spread and prior cost it beside the main one, per record.
    costs = np.stack([main["squares"] * (solution["variance"] - main["variance"]) for solution in solutions], axis=1) / (2 * noise) + divergences - divergences[:, :1]

    def columns(chosen: slice) -> tuple[np.ndarray, np.ndarray]:
        """The standardized records ``chosen`` of the training people, less their covariates, and of the people held out."""
        part = codes[rows[chosen]]
        known, new = part[:, training].astype(np.float32), part[:, test].astype(np.float32)
        mean, spread = known.mean(axis=1, keepdims=True, dtype=np.float64).astype(np.float32), known.std(axis=1, keepdims=True, dtype=np.float64).astype(np.float32)
        known, new = (known - mean) / spread, (new - mean) / spread
        return known - ((known @ basis) @ basis.T).astype(np.float32), new

    cells = -(-rows.size // CELL)
    own, lengths, explained = np.zeros(training.size), np.zeros((cells, count)), np.zeros(cells)
    base_score, engine_score, sounded = np.zeros(test.size), np.zeros(test.size), np.empty((min(SOUNDED, training.size), 0 if count_only else rows.size), dtype=np.float32)
    for cell in range(cells):
        chosen = slice(cell * CELL, min((cell + 1) * CELL, rows.size))
        known, new = columns(chosen)
        if not count_only:
            sounded[:, chosen] = known[:, :SOUNDED].T
        image, part = (known.T @ moves[chosen]) ** 2, known.T @ main["mean"][chosen]
        lengths[cell] = image.sum(axis=0) / noise if binary_weights is None else binary_weights @ image
        explained[cell], own = float(part @ part), own + part
        base_score += new.T @ main["mean"][chosen]
        engine_score += new.T @ kept["average"][chosen]
    answer = [{
        "solutions": count, "held": kept["modes"], "largest_share": round(float(kept["shares"].max()), 4), "cells": cells,
        "cells_where_orders_differ": [round(float(np.mean(lengths.max(axis=1) > limit)), 3) for limit in (1 / draws / cells, 1 / draws, 4 / draws)],
        "cells_with_90%_of_the_score": round(float(np.searchsorted(np.cumsum(np.sort(explained)[::-1]), 0.9 * explained.sum()) + 1) / cells, 3),
        "elbo_range": [round(float(value) - main["elbo"], 3) for value in np.quantile([solution["elbo"] for solution in solutions], (0, 0.5, 1))],
    }]
    design = np.column_stack([np.ones(test.size), side[test]])
    clean = lambda values: values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
    truth, spread = clean(trait["genetic"][test]), clean(base_score).std()

    def judged(way: str, orders: int, score: np.ndarray, reference: np.ndarray | None = None, **more) -> dict:
        cleaned = clean(score)
        return {"way": way, "orders": orders, "r2_genetic": round(float(np.corrcoef(cleaned, truth)[0, 1] ** 2), 5), "slope": round(float(cleaned @ truth / (cleaned @ cleaned)), 4),
                **({} if reference is None else {"off": round(float((cleaned - reference).std() / spread), 4)}), **more}

    def loss(score: np.ndarray, reference: np.ndarray) -> dict:
        """The r^2 less that of ``reference`` in the same people, with its standard error from resampling them."""
        cleaned, picks = clean(score), np.random.default_rng(1)
        less = lambda who: np.corrcoef(cleaned[who], truth[who])[0, 1] ** 2 - np.corrcoef(reference[who], truth[who])[0, 1] ** 2
        return {"r2_less_all": round(float(less(slice(None))), 5), "se": round(float(np.std([less(picks.integers(test.size, size=test.size)) for _ in range(200)])), 5)}

    answer += [judged("main", 0, base_score), judged("package", count - 2, engine_score)]
    if binary or count_only:
        yield from answer
        return
    residual = trait["trait"][training] - trait["trait"][training].mean()
    residual = residual - basis @ (basis.T @ residual) - own
    # The fit's own residual: were the columns here not the fit's, it would show.
    answer[0]["residual_off"] = float(np.abs(residual - kept["residual"]).max() / residual.std())
    between = separated(sounded)
    del sounded
    named = np.load(home / "cohort" / "records.npz")["chromosome"][rows]
    ends = np.concatenate([[0], np.flatnonzero(named[1:] != named[:-1]) + 1, [rows.size]])
    equal = lambda width, ends: in_chromosomes(ends, lambda first, last: np.linspace(first, last, max(1, round((last - first) / width)) + 1).astype(int))
    whole_genome = np.array([0, rows.size])
    ways = [("one weight", whole_genome)] + [(f"wide {width}", equal(width, whole_genome)) for width in WIDE if 2 * width <= rows.size]
    for width in WIDTHS:
        natural = ld_pieces.priced(between, float(rows.size) * width)[0]
        inside = lambda first, last: joined(np.unique([first, *natural[(natural > first) & (natural < last)], last]), width // 8)
        ways += [(f"equal {width}", equal(width, ends)), (f"natural {width}", in_chromosomes(ends, inside))]
    for way, cuts in ways:
        pieces = [slice(int(first), int(last)) for first, last in zip(cuts[:-1], cuts[1:])]
        fitted, scored = np.zeros((len(pieces), training.size, count), dtype=np.float32), np.zeros((len(pieces), test.size, count), dtype=np.float32)
        for place, piece in enumerate(pieces):
            for first in range(piece.start, piece.stop, 1024):
                chosen = slice(first, min(first + 1024, piece.stop))
                known, new = columns(chosen)
                fitted[place] += known.T @ moves[chosen].astype(np.float32)
                scored[place] += new.T @ moves[chosen].astype(np.float32)
        charge = np.stack([costs[piece].sum(axis=0) for piece in pieces])
        squares = np.stack([image.T @ image for image in (part.astype(np.float64) for part in fitted)]) / noise
        alone = np.stack([(residual @ image) / noise for image in fitted]) - 0.5 * np.einsum("ijj->ij", squares) - charge
        if way == "one weight":
            # The evidence of a whole solution at the main one's noise, against the fit's own ELBO, which has each at its own noise.
            answer[0]["evidence_less_elbo"] = round(float(np.abs(alone[0] - np.array([solution["elbo"] - main["elbo"] for solution in solutions])).max()), 4)

        def solutions_in(place: int, chosen: np.ndarray) -> np.ndarray:
            """The solutions among ``chosen`` that differ in this piece, the likeliest of each kind."""
            mine: list[int] = []
            for one in chosen[np.argsort(-alone[place, chosen], kind="stable")]:
                if all(squares[place, one, one] + squares[place, other, other] - 2 * squares[place, one, other] > 4 / draws for other in mine):
                    mine.append(int(one))
            return np.array(mine)

        ties = [(here.T @ there).astype(np.float64) / noise for here, there in zip(fitted[:-1], fitted[1:])]

        def between_pieces(chosen: np.ndarray) -> dict:
            """The size of J between neighbours and between farther pieces, with the weights each piece has alone."""
            held = [solutions_in(place, chosen) for place in range(len(pieces))]
            owners, images, own_size = [], [], np.zeros(len(pieces))
            for place, mine in enumerate(held):
                if mine.size > 1:
                    evidence = alone[place, mine]
                    weights = np.exp(evidence - np.logaddexp.reduce(evidence)).astype(np.float32)
                    image = fitted[place][:, mine]
                    images.append((image - (image @ weights)[:, None]) * np.sqrt(weights / np.float32(noise)))
                    owners += [place] * mine.size
                    own_size[place] = float(np.sum(images[-1].astype(np.float64) ** 2))
            if not images:
                return {"way": way, "between": "no piece has a choice"}
            gathered, owners = np.concatenate(images, axis=1), np.array(owners)
            firsts = np.flatnonzero(np.append(True, owners[1:] != owners[:-1]))
            choosing = owners[firsts]
            squared = np.add.reduceat(np.add.reduceat((gathered.T @ gathered).astype(np.float64) ** 2, firsts, axis=0), firsts, axis=1)
            chance = np.outer(own_size[choosing], own_size[choosing]) / training.size
            apart = np.abs(choosing[:, None] - choosing[None, :])
            answer = {"way": way, "between": "J in nats", "pieces": len(pieces), "with_a_choice": int(choosing.size), "own_mean": round(float(own_size[choosing].mean()), 4)}
            for name, pairs in (("neighbours", np.triu(apart == 1)), ("farther", np.triu(apart > 1))):
                if pairs.any():
                    answer |= {f"{name}_pairs": int(pairs.sum()), f"{name}_rms": round(float(np.sqrt(squared[pairs].mean())), 4), f"{name}_largest": round(float(np.sqrt(squared[pairs].max())), 4),
                               f"{name}_by_chance": round(float(np.sqrt(chance[pairs].mean())), 4), f"{name}_together": round(float(np.sqrt(squared[pairs].sum())), 4)}
            return answer

        def averaged(chosen: np.ndarray, how: str, more_where_they_differ: bool = False) -> tuple[np.ndarray, dict]:
            """The score with each piece's solutions weighted by their evidence there, copies counted once."""
            held = [solutions_in(place, chosen) for place in range(len(pieces))]
            if more_where_they_differ:
                held = [solutions_in(place, np.arange(count)) if mine.size > 1 else mine for place, mine in enumerate(held)]
            weigh = lambda evidence: np.exp(evidence - evidence.max()) / np.exp(evidence - evidence.max()).sum()
            weights = [weigh(alone[place, mine]) for place, mine in enumerate(held)]
            parts = np.stack([fitted[place][:, mine] @ weights[place] for place, mine in enumerate(held)])
            rounds = 0
            near = [tie[np.ix_(mine, after)] for tie, mine, after in zip(ties, held[:-1], held[1:])]
            while how == "chain" and rounds < 50:
                rounds, total, farther = rounds + 1, parts.sum(axis=0), []
                for place, mine in enumerate(held):
                    others = total - parts[max(place - 1, 0) : place + 2].sum(axis=0)
                    farther.append(alone[place, mine] - (others @ fitted[place][:, mine]) / noise)
                new = chain_weights(farther, near)
                largest = max(float(np.abs(one - other).max()) for one, other in zip(new, weights))
                weights, parts = new, np.stack([fitted[place][:, mine] @ new[place] for place, mine in enumerate(held)])
                if largest < 1e-3:
                    break
            while how == "settled" and rounds < 50:
                largest, rounds, total = 0.0, rounds + 1, parts.sum(axis=0)
                for place, mine in enumerate(held):
                    if mine.size > 1:
                        others = total - parts[place]
                        new = weigh(alone[place, mine] - (others @ fitted[place][:, mine]) / noise)
                        largest = max(largest, float(np.abs(new - weights[place]).max()))
                        weights[place], parts[place] = new, fitted[place][:, mine] @ new
                        total = others + parts[place]
                if largest < 1e-3:
                    break
            score = base_score + sum(scored[place][:, mine] @ weights[place] for place, mine in enumerate(held))
            whole = parts.sum(axis=0)
            return score, {
                "pieces": len(pieces), "with_a_choice": sum(mine.size > 1 for mine in held), "that_count": round(float(np.mean([1 / np.sum(weight**2) for weight in weights])), 2), "rounds": rounds,
                "largest_weight": round(float(np.mean([weight.max() for weight in weights])), 4), "evidence_sd": round(float(alone[:, chosen[chosen > 1]].std(axis=1).mean()), 3),
                "between_pieces": round(float(whole @ whole - np.sum(parts.astype(np.float64) ** 2)) / (2 * noise), 3),
            }

        if len(pieces) > 1:
            answer.append(between_pieces(np.arange(count)))
        for how in WAYS[: 1 if way == "one weight" or way.startswith("wide") else None]:
            name = way + ("" if how == "alone" else f", {how}")
            full = clean(averaged(np.arange(count), how)[0])
            for orders in ORDERS:
                if orders <= count - 2:
                    # Solution 0 is the main one, 1 the ridge start's, then the orders.
                    score, more = averaged(np.arange(2 + orders), how)
                    answer.append(judged(name, orders, score, full, **more, **loss(score, full)))
            if count >= 2 + 2 * SETS[0]:
                score, more = averaged(np.arange(2 + SETS[0]), how, more_where_they_differ=True)
                answer.append(judged(name + ", more where they differ", SETS[0], score, full, **more, **loss(score, full)))
            for size in SETS:
                sets = [np.concatenate([[0, 1], np.arange(first, first + size)]) for first in range(2, count - size + 1, size)]
                if len(sets) > 1:
                    each = [judged("", size, averaged(one, how)[0], full) for one in sets]
                    losses = np.array([row["r2_genetic"] for row in each]) - judged("", 0, full)["r2_genetic"]
                    answer.append({
                        "way": name, "sets": len(sets), "orders": size, "r2_less_all_mean": round(float(losses.mean()), 5), "r2_less_all_sd": round(float(losses.std(ddof=1)), 5),
                        "r2_less_all_worst": round(float(losses.min()), 5), "off_mean": round(float(np.mean([row["off"] for row in each])), 4), "off_most": max(row["off"] for row in each),
                    })
        yield from answer
        answer = []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("home", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--people", type=int, required=True)
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--first", type=int)
    parser.add_argument("--causal", type=int, required=True)
    parser.add_argument("--among", type=int)
    parser.add_argument("--within", type=int)
    parser.add_argument("--count", action="store_true")
    parser.add_argument("--heritability", type=float, required=True)
    parser.add_argument("--cases", type=float)
    parser.add_argument("--route", choices=tuple(run_commit.PASS_COSTS))
    parser.add_argument("--cap", type=int)
    parser.add_argument("--orders", type=int)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--trait", type=Path, help="a trait made elsewhere: trait, genetic and causal (records) in an .npz")
    given = parser.parse_args()
    from sv_pgs.cli import main as command

    given.out.mkdir(parents=True)
    if not (given.home / "store").exists():
        run_commit.store(given.home / "cohort", given.home)
    people = np.load(given.home / "cohort" / "people.npz")
    training, test = np.flatnonzero(people["training"])[: given.people], np.flatnonzero(~people["training"])
    records = int(np.load(given.home / "cohort" / "records.npz")["position"].size)
    first = min(records, given.first or records)
    trait = dict(np.load(given.trait)) if given.trait else trait_of(given.home, stretches(min(first, given.within or first), given.among or given.every), given.causal, given.heritability, given.cases, given.seed)
    kind = "quantitative" if given.cases is None else "binary"
    side = people["covariates"][training]
    np.savez(
        given.out / "cohort.npz", research_ids=np.array([f"person{person}" for person in training]), store_columns=training, covariates=side, covariate_names=people["covariate_names"],
        covariate_columns=np.ones((1, side.shape[1]), dtype=bool), targets=trait["trait"][training][:, None], training=np.ones((training.size, 1), dtype=bool), model_names=np.array([kind]),
        trait_types=np.array([kind]),
    )
    watch(given.route, given.cap, given.every, given.orders, given.first)
    begun = time.time()
    failed = command(["fit", str(given.home / "store"), str(given.out / "cohort.npz"), str(given.out / "model")])
    setting = {"people": given.people, "every": given.every, "first": given.first, "causal": given.causal, "heritability": given.heritability, "cases": given.cases, "route": given.route, "seed": given.seed, "fit_seconds": round(time.time() - begun)}
    print("FIT", json.dumps(setting | {"failed": failed}), flush=True)
    if not sweeps or "average" not in kept:
        sys.exit(failed or 1)
    print("QUIET", json.dumps(setting | quiet(given.out)), flush=True)
    np.savez(given.out / "trait.npz", quantitative=trait["trait"], genetic=trait["genetic"])
    (given.out / "main.pickle").write_bytes(pickle.dumps({"mean": solutions[0]["mean"], "noise": solutions[0]["noise"]}))
    np.savez_compressed(given.out / "solutions.npz", means=np.stack([solution["mean"] for solution in solutions]).astype(np.float32), rows=kept["rows"], causal=trait["causal"], average=kept["average"],
                        **{name: np.stack([solution[name] for solution in solutions]).astype(np.float32) for name in ("variance", "shift", "squares")},
                        noises=np.array([solution["noise"] for solution in solutions]), elbos=np.array([solution["elbo"] for solution in solutions]))
    with threadpool_limits(int(os.environ.get("NUMBA_NUM_THREADS", "1"))):
        for line in modes(given.home, training, test, trait, given.cases is not None, given.count):
            print("MODES", json.dumps(setting | line), flush=True)


if __name__ == "__main__":
    main()
