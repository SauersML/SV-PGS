"""Diseases with few cases: does a chain that draws the overall size of its effects do as well as the package's average over sizes?

    python -m benchmarks.averages.few_cases COHORT STORE OUT [--cases .005 .01 .03] [--heritability .3] [--workers 5]
    python -m benchmarks.averages.few_cases COHORT STORE OUT --traits sparse5_0 --workers 1        the cohort's own diseases

``COHORT`` is a folder of ``law_test``'s, ``STORE`` its genotypes as a store. A disease has the genetic value of one of the cohort's measured traits, at the given heritability on the liability scale,
and the given share of cases. One fit gives every way its law, its people's weights and its start: the package's average over orders, sizes and one variance for every effect; the chains at the fit's own
size; and the chains that draw it. ``OUT`` keeps a row for each."""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import tempfile
import time
import traceback
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from benchmarks.compare_commits import beyond, score_beyond

KINDS = ("measured", "published", "sparse", "dense")
DRAWS = 8
AVERAGE, FIXED, DRAWN = "the package's average", "chains, the fit's size", "chains, size drawn"


def disease(genetic: np.ndarray, cases: float, heritability: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Who is ill, and the genetic liability."""
    liability = (genetic - genetic.mean()) * np.sqrt(heritability) / genetic.std()
    whole = liability + np.sqrt(1.0 - heritability) * np.random.default_rng(seed).standard_normal(genetic.size)
    return (whole > np.quantile(whole, 1.0 - cases)).astype(np.float64), liability


def one(task: tuple[Path, Path, Path, str, float, float, int]) -> list[dict]:
    cohort, store_folder, out, name, cases, heritability, seed = task  # no cases: the cohort's own disease
    kept = out / (f"{name}.{cases:g}.{heritability:g}.jsonl" if cases else f"{name}.jsonl")
    if kept.exists():
        return [json.loads(line) for line in kept.read_text().splitlines()]
    try:
        rows = fitted(cohort, store_folder, name, cases, heritability, seed)
    except Exception:  # one failed fit is a row, not the end of the others
        return [{"trait": name, "cases": cases, "way": "failed", "said": traceback.format_exc()[-600:]}]
    part = kept.with_suffix(".new")
    part.write_text("".join(json.dumps(row) + "\n" for row in rows))
    part.replace(kept)
    return rows


def fitted(cohort: Path, store_folder: Path, name: str, cases: float, heritability: float, seed: int) -> list[dict]:
    from sv_pgs import full_data_fit, posterior_chains, stage2_wiring
    from sv_pgs.compute_budget import detect_compute_budget
    from sv_pgs.config import TraitType
    from sv_pgs.dosage_store import DosageStore
    from sv_pgs.fit_model import DRAW_COUNT

    people, average, scoring = np.load(cohort / "people.npz"), full_data_fit._average_priors, stage2_wiring.scoring_models
    training, covariates = people["training"], people["covariates"]
    traits = np.load(cohort / "traits.npz")
    ill, liability = disease(traits[f"genetic_{name}"], cases, heritability, seed) if cases else (traits[name], traits[f"genetic_{name}"])
    truth = beyond(covariates[~training], liability[~training])
    held = np.take(np.load(cohort / "codes.npy", mmap_mode="r"), np.flatnonzero(~training), axis=1).astype(np.float32)
    ways: dict[str, tuple[np.ndarray, float]] = {}
    laws: list[Any] = []

    def averaged(main: Any, statistics: Any, given_seed: int, mixture: Any, models: Any, peaks: Any, own: Any = None) -> Any:
        began = time.perf_counter()
        result = average(main, statistics, given_seed, mixture, models, peaks, own)
        ways[AVERAGE] = result.mean[:, 0].copy(), time.perf_counter() - began
        for way, more in ((FIXED, {"rescaled": lambda *_arguments: None}), (DRAWN, {})):
            draws, began = np.empty((len(main.mean), DRAW_COUNT), dtype=np.float32), time.perf_counter()
            with patch.multiple(posterior_chains, **more) if more else nullcontext():
                posterior = posterior_chains.sample_posterior(main, 0, peaks[0].given[0], draws, seed)
            ways[way] = posterior.mean, time.perf_counter() - began
        return result

    def scored(*arguments: Any, **options: Any) -> Any:
        laws.extend(scoring(*arguments, **options))
        return laws

    with (
        DosageStore.open(store_folder) as store, tempfile.TemporaryDirectory(prefix="few_cases_", ignore_cleanup_errors=True) as place,
        patch.object(full_data_fit, "_average_priors", averaged), patch.object(stage2_wiring, "scoring_models", scored),
    ):
        inside = np.flatnonzero(training)
        fit = stage2_wiring.fit_models(
            store=store, store_columns=inside, covariates=np.column_stack([np.ones(inside.size), covariates[inside]]), covariate_columns=np.ones((1, 1 + covariates.shape[1]), dtype=bool),
            targets=ill[inside][:, None], training=np.ones((inside.size, 1), dtype=bool), trait_types=[TraitType.BINARY], log_variance_offset=None, budget=detect_compute_budget(), work_dir=Path(place),
            seed=0, draw_count=DRAW_COUNT, mode_orders=None,
        )
    rows = []
    for way, (mean, seconds) in ways.items():
        effects = np.zeros(len(held), dtype=np.float32)
        effects[np.asarray(laws[0].store_rows)] = mean / laws[0].signed_scales
        score = score_beyond(covariates[~training], effects @ held)
        both, own = float(score @ truth), float(score @ score)
        rows.append({
            "trait": name, "cases": cases or round(float(ill.mean()), 4), "ill": int(ill[inside].sum()), "way": way, "r2": both**2 / own / float(truth @ truth) if own > 0.0 else 0.0, "slope": both / own if own > 0.0 else None,
            "seconds": round(seconds, 1), "converged": bool(fit.certificate.outer_criterion_met[0]),
        })
    return rows


def compared(rows: list[dict]) -> None:
    found = {(row["trait"], row["cases"], row["way"]): row for row in rows if row["way"] != "failed"}
    for title, shares in [("all", sorted({row["cases"] for row in rows})), *((f"{share:.1%} cases", [share]) for share in sorted({row["cases"] for row in rows}))]:
        each = [(trait, share) for trait, share, way in found if way == DRAWN and share in shares]
        if len(each) < 2:
            continue
        r2 = {way: np.array([found[*one, way]["r2"] for one in each]) for way in (AVERAGE, FIXED, DRAWN)}
        print(f"{title}, {len(each)} diseases: " + "; ".join(f"{way} {values.mean():.4f}, {np.mean([found[*one, way]['seconds'] for one in each]):.0f} s" for way, values in r2.items()))
        for first, second in ((DRAWN, AVERAGE), (DRAWN, FIXED), (FIXED, AVERAGE)):
            change = r2[first] - r2[second]
            print(f"    {first} less {second}: {change.mean():+.4f} ({change.std(ddof=1) / np.sqrt(change.size):.4f}), {np.sum(change < -0.005)} lose more than .005, {np.sum(change > 0.005)} gain more")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("store", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cases", type=float, nargs="+", default=[0.005, 0.01, 0.03])
    parser.add_argument("--heritability", type=float, default=0.3)
    parser.add_argument("--traits", nargs="+", help="diseases of the cohort, as they are")
    parser.add_argument("--workers", type=int, default=5)
    asked = parser.parse_args()
    asked.out.mkdir(parents=True, exist_ok=True)
    traits = np.load(asked.cohort / "traits.npz").files
    names = [f"{kind}_{draw}" for draw in range(DRAWS) for kind in KINDS if f"genetic_{kind}_{draw}" in traits]
    tasks = [(asked.cohort, asked.store, asked.out, name, share, asked.heritability, 1_000 * index + position) for index, name in enumerate(names) for position, share in enumerate(asked.cases)]
    if asked.traits:
        tasks = [(asked.cohort, asked.store, asked.out, name, 0.0, 0.0, 1_000 * index) for index, name in enumerate(asked.traits)]
    rows: list[dict] = []
    with multiprocessing.get_context("spawn").Pool(asked.workers, maxtasksperchild=1) as pool:
        for count, more in enumerate(pool.imap_unordered(one, tasks), 1):
            rows += more
            for row in more:
                if row["way"] == "failed":
                    print("FAILED", json.dumps(row), flush=True)
            if asked.traits:
                print(*map(json.dumps, more), sep="\n", flush=True)
            if count % 12 == 0:
                print(f"{count} of {len(tasks)} diseases on {os.uname().nodename}", flush=True)
                compared(rows)
    compared(rows)


if __name__ == "__main__":
    main()
