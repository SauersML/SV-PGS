"""Which closed penalty weights can be ruled out without the posterior's response to all of their directions? One whole fit; every trial is judged in several ways.

    python -m benchmarks.closed_weights COHORT WORK PEOPLE TRAIT        TRAIT: weak (quantitative), yesno (10 % cases) or strong (quantitative, half of the variance is genetic)

At each plan a fit tries to open every closed penalty weight. For each it asks for the response C of the posterior to that weight's directions, about 130
at a time, and then most often leaves the weight closed. The columns of C for the open weights' directions are always there, and with them the rows. Only
the block between closed directions is missing. Here every trial's value V is computed with the exact C, as the fit does, and with that block

    none     set to zero
    share    set to the same multiple of the prior's own curvature A as on the open directions
    kept     left as it was when last solved at an earlier plan of the same fit
    1e-1     solved, but only to a tenth
    1e-2     solved, but only to a hundredth (the fit asks for about 1e-5)

The fit itself goes on with the exact values, so it is the same fit as without this script. Printed are values above the bar that a weight has to pass to be
opened. Each cheaper way starts from the maxima that the exact way found."""
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from sv_pgs import scale_mixture_ep as engine
from sv_pgs import stage2_wiring
from sv_pgs.cli import main

root, work, count, kind = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
make_correction, best_certified, columns_of = engine.curvature_correction, engine._best_certified, engine._total_curvature_columns
GROUP, WAYS = 132, ("none", "share", "kept", "1e-1", "1e-2")


def laid_over(base, directions, columns):
    """The symmetric matrix that has ``columns`` as its image of the orthonormal ``directions`` and is ``base`` between all others."""
    change = columns - base @ directions
    across = change @ directions.T
    return base + across + across.T - directions @ (directions.T @ across)


class Plan:
    """What is known of C at one fixed point: the columns the fit has solved, and those of its open directions."""

    number, known = 0, None

    def __init__(self, correction):
        Plan.number += 1
        self.correction, self.asked, self.mapping = correction, correction._columns, correction._mapping
        self.within = self.mapping.T @ correction._fixed @ self.mapping
        self.open, _images = self.solved()
        if Plan.known is not None and Plan.known.shape != self.within.shape:
            Plan.known = None
        rest = np.linalg.svd(self.open, full_matrices=True)[0][:, self.open.shape[1]:]
        self.coarse = {name: self.solve(rest, float(name)) for name in ("1e-1", "1e-2")}
        print(f"PLAN {Plan.number}: {self.open.shape[1]} of {self.within.shape[0]} directions open; kept from before: {Plan.known is not None}", flush=True)

    def solved(self):
        directions = np.column_stack([found[0] for found in self.correction._solved])
        total = np.column_stack([found[1] for found in self.correction._solved])
        return directions, self.mapping.T @ (total - self.correction._fixed @ (self.mapping @ directions))

    def solve(self, rest, tolerance):
        prior, coefficients, cavity, posterior, working_bytes = self.asked.given
        derivatives = engine._variant_derivatives(prior, coefficients, cavity, working_bytes)
        started, parts = time.perf_counter(), []
        token = engine.solve_key.set(None)  # nothing is held for the fit's own solves, and nothing of theirs is used
        for first in range(0, rest.shape[1], GROUP):
            some = self.mapping @ rest[:, first:first + GROUP]
            total, reached = columns_of(prior, coefficients, cavity, posterior, working_bytes, tolerance, some, derivatives=derivatives, fixed_cavity=self.correction._fixed)
            parts.append(self.mapping.T @ (total - self.correction._fixed @ some))
            print(f"SOLVED {some.shape[1]} directions to {reached:.2g} of {tolerance:g} asked, {time.perf_counter() - started:.1f} s so far", flush=True)
        engine.solve_key.reset(token)
        return laid_over(np.zeros_like(self.within), rest, np.column_stack(parts))

    def ways(self):
        directions, images = self.solved()
        images = images @ (directions.T @ self.open)
        share = np.sum(self.open * images) / np.sum(self.open * (self.within @ self.open))
        bases = dict(none=np.zeros_like(self.within), share=share * self.within, kept=Plan.known, **self.coarse)
        return {name: None if bases[name] is None else laid_over(bases[name], self.open, images) for name in WAYS}

    def opened(self, view):
        added = np.linalg.lstsq(self.mapping, view.coefficient_map, rcond=None)[0]
        vectors, sizes, _right = np.linalg.svd(np.column_stack([self.open, added]), full_matrices=False)
        self.open = vectors[:, sizes > 1e-8 * sizes[0]]
        directions = self.solved()[0]
        assert np.linalg.norm(self.open - directions @ (directions.T @ self.open)) < 1e-6, "a weight was opened whose directions were never solved"

    def closed(self):
        directions, images = self.solved()
        base = self.ways()["share"] if Plan.known is None else Plan.known
        Plan.known = laid_over(base, directions, images)


here, rows = None, []


def highest(view, weights, starts, cavity, correction, working_bytes, tolerance):
    found = [engine._evidence_once(view, weights, start, cavity, correction, working_bytes, tolerance, True, -np.inf) for start in starts]
    found = [evidence for evidence in found if evidence is not None]
    return max((evidence.value for evidence in found), default=np.nan), [evidence.coefficients for evidence in found]


def examined(view, weights, starts, cavity, correction, working_bytes, tolerance, screen=None):
    global here
    if screen is None or correction._columns is None:
        return best_certified(view, weights, starts, cavity, correction, working_bytes, tolerance, screen)
    if here is None or here.asked is not correction._columns:
        if here is not None:
            here.closed()
        here = Plan(correction)
    here.correction = correction
    before, started = sum(found[0].shape[1] for found in correction._solved), time.perf_counter()
    exact, maxima = highest(view, weights, starts, cavity, correction, working_bytes, tolerance)
    seconds, new = time.perf_counter() - started, sum(found[0].shape[1] for found in correction._solved) - before
    row = dict(new=new, exact=exact - screen)
    started = time.perf_counter()
    for name, matrix in here.ways().items():
        if matrix is not None:
            given = engine.CurvatureCorrection(coefficient_map=here.mapping, matrix=matrix)
            other = view if view.anchor is None else replace(view, anchor=engine._Anchor(given, view.anchor.center, view.coefficient_map))
            row[name] = highest(other, weights, maxima or starts, cavity, given, working_bytes, tolerance)[0] - screen
    beside = time.perf_counter() - started
    result = best_certified(view, weights, starts, cavity, correction, working_bytes, tolerance, screen)
    row["opened"] = result is not None and result.value > screen
    if row["opened"]:
        here.opened(view)
    rows.append(row)
    print(
        f"TRIAL plan {Plan.number}\t{new} new directions\t{seconds:.1f} s\texact {row['exact']:.4g}\t" + "\t".join(f"{name} {row.get(name, np.nan):.4g}" for name in WAYS)
        + f"\t{'opened' if row['opened'] else 'stays closed'}\t({beside:.1f} s beside)", flush=True,
    )
    return result


def watched(prior, coefficients, cavity, posterior, working_bytes, tolerance):
    correction = make_correction(prior, coefficients, cavity, posterior, working_bytes, tolerance)
    if correction._columns is not None:
        correction._columns.given = prior, coefficients, cavity, posterior, working_bytes
    return correction


engine.curvature_correction, engine._best_certified = watched, examined
widest = stage2_wiring._block_cap
stage2_wiring._block_cap = lambda *given: min(8192, widest(*given))
people, traits = np.load(root / "people.npz"), np.load(root / "traits.npz")
chosen = np.flatnonzero(people["training"])[:count]
covariates, genetic = people["covariates"][chosen], traits["genetic"][chosen]
target, noise = traits["quantitative"][chosen], np.random.default_rng(7).normal(size=chosen.size)
effect = 0.2 * covariates[:, 0] + 0.2 * (covariates[:, 1] - 0.5)
if kind == "yesno":
    liability = genetic + effect + np.sqrt(0.95) * noise
    target = (liability > np.quantile(liability, 0.9)).astype(float)
elif kind == "strong":
    target = np.sqrt(0.5) * (genetic / genetic.std() + noise) + effect
np.savez(
    work / "cohort.npz", research_ids=np.array([f"person{person}" for person in chosen]), store_columns=chosen, covariates=covariates,
    covariate_names=people["covariate_names"], covariate_columns=np.ones((1, covariates.shape[1]), dtype=bool), targets=target[:, None],
    training=np.ones((chosen.size, 1), dtype=bool), model_names=np.array([kind]), trait_types=np.array(["binary" if kind == "yesno" else "quantitative"]),
)
began = time.perf_counter()
code = main(["fit", str(work / "store"), str(work / "cohort.npz"), str(work / "model")])
passing, failing = [row for row in rows if row["exact"] > 0.0], [row for row in rows if not row["exact"] > 0.0]
print(f"TRIALS {len(rows)} at {Plan.number} plans, {len(passing)} exact values above the bar, {sum(row['opened'] for row in rows)} opened; the fit's code {code}, {time.perf_counter() - began:.0f} s")
for name in WAYS:
    off = [abs(row[name] - row["exact"]) for row in rows if np.isfinite(row.get(name, np.nan)) and np.isfinite(row["exact"])]
    lowest = min((row.get(name, np.nan) for row in passing), default=np.nan)
    counts = " ".join(f"{sum(not row.get(name, np.inf) <= -margin for row in failing)} at {margin:g}" for margin in (0.0, 1.0, 3.0))
    print(f"WAY {name}\tcompared {len(off)}\tlargest difference {max(off, default=np.nan):.3g}\tlowest value of one that passes {lowest:.3g}\tof {len(failing)} that fail, still to be solved: {counts}")
print("MEASURED", flush=True)
sys.exit(code)
