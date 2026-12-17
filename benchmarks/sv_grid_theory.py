"""What theory expects of every trait of ``sv_grid``, written before any fit is read.

    uv run --with msprime python -m benchmarks.sv_grid_theory FOLDER/panel --places PLACES --out benchmarks/results/sv_grid/predicted.tsv

An SV's strength s is people x explained variance / noise, and T is its largest r2 with one other record, both in the training people. ``learned`` is the
part of an effect that a score gets at a strength, read off earlier fits with a learned prior. The gain is the sum over the acting SVs, each with
what it explains in the people held out, over the genetic variance there:

- ``simple``: (1 - T) learned(s), what the neighbours miss.
- ``neighbour``: learned(s) - T learned(T s). What the neighbours have of the SV has to be learned as well, from a weaker signal.
- ``calculated``, for the exact posterior alone: each acting SV among the other records of its place, as if everything else that acts were known. The
  effects are sampled under the prior they came from, with the SV and without it, in the mean over ``DRAWS`` noises that aren't the study's.

No rule counts what SVs without an effect cost.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks import panel_people, sv_grid
from benchmarks.sv_pays import learned
from benchmarks.sv_study_by_trait import few_large

DRAWS, SWEEPS = 8, 1_200
RULES = {"simple": lambda strength, told: (1.0 - told) * learned(strength), "neighbour": lambda strength, told: learned(strength) - told * learned(told * strength)}
COLUMNS = ["study", "trait", "score", "rule", "gain"]


def by_rule(traits: pd.DataFrame, acting: pd.DataFrame) -> pd.DataFrame:
    """Both rules for every trait, the same for the package and for the exact posterior."""
    svs = acting[acting["kind"] == "SV"].merge(traits[["study", "trait", "noise", "genetic_held_out"]], on=["study", "trait"])
    strength, told = sv_grid.TRAINING * svs["explains_training"] / svs["noise"], svs["best_r2"].clip(0.0, 1.0)
    found = []
    for name, rule in RULES.items():
        part = svs.assign(gain=rule(strength.to_numpy(), told.to_numpy()) * svs["explains_held_out"] / svs["genetic_held_out"])
        gains = traits[["study", "trait"]].merge(part.groupby(["study", "trait"], as_index=False)["gain"].sum(), how="left").fillna({"gain": 0.0})
        found += [gains.assign(score=score, rule=name) for score in ("package", "best")]
    return pd.concat(found)[COLUMNS]


def calculated(number: int, folder: Path, places: pd.DataFrame) -> pd.DataFrame:
    """The third rule for the traits of one study."""
    studies, structural = sv_grid.simulate(panel_people.Panel(folder), places, number)
    first, rng = studies[0], np.random.default_rng([sv_grid.SEED, number, len(COLUMNS)])
    position, people, gains = first.records["position"], sv_grid.TRAINING / first.noise, np.zeros(len(studies))
    for sv in np.flatnonzero(structural):
        where = [place for place, study in enumerate(studies) if study.effects[0][sv] != 0]
        if not where:
            continue
        rows = np.append(sv, np.flatnonzero(~structural & (np.abs(position - position[sv]) <= sv_grid.REACH)))
        rows = rows[np.ptp(first.genotypes[rows, :sv_grid.TRAINING], axis=1) > 0]
        taught, held = (part - part.mean(axis=1, keepdims=True) for part in np.split(first.genotypes[rows].astype(np.float32), [sv_grid.TRAINING], axis=1))
        size = taught.std(axis=1)
        gram = (taught @ taught.T / taught.shape[1] / np.outer(size, size)).astype(np.float64)
        shared = held @ held[0] / held.shape[1] / size / size[0]
        noise = np.linalg.cholesky(gram + 1e-4 * np.eye(rows.size)) @ rng.standard_normal((rows.size, DRAWS))
        effects = np.repeat([studies[place].effects[0][sv] * size[0] * np.sqrt(people) for place in where], DRAWS)
        data = gram[:, :1] * effects + np.tile(noise, len(where))
        chances, variances = (np.repeat(np.column_stack(values), DRAWS, axis=1)[:, None]
                              for values in ([studies[place].causal[rows] for place in where], [studies[place].variance[rows] * size**2 * people for place in where]))
        with_it = shared @ few_large(gram, data, chances, variances, SWEEPS)
        without = shared[1:] @ few_large(gram[1:, 1:], data[1:], chances[1:], variances[1:], SWEEPS)
        gains[where] += (effects * (with_it - without)).reshape(len(where), DRAWS).mean(axis=1) / people
    genetic = [study.genetic[sv_grid.TRAINING:].var() for study in studies]
    return pd.DataFrame({"study": number, "trait": range(len(studies)), "score": "best", "rule": "calculated", "gain": gains / genetic})[COLUMNS]


def expected(number: int, folder: Path, places: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A study's traits, and what every rule expects of them."""
    traits, acting, _links = sv_grid.truth(number, folder, places)
    return traits, pd.concat([by_rule(traits, acting), calculated(number, folder, places)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--places", type=Path, required=True)
    parser.add_argument("--studies", type=int, nargs=2, metavar=("FIRST", "END"), default=(0, len(sv_grid.CELLS) * sv_grid.SETS))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    with ProcessPoolExecutor(arguments.workers) as pool:
        traits, found = map(pd.concat, zip(*pool.map(partial(expected, folder=arguments.panel, places=pd.read_csv(arguments.places, sep="\t")), range(*arguments.studies))))
    found = found.sort_values(["study", "trait", "score", "rule"])
    found.to_csv(arguments.out, sep="\t", index=False, float_format="%.4g")
    table = found.merge(traits, on=["study", "trait"])
    table = table[table["share"] > 0].assign(per_share=lambda rows: rows["gain"] / rows["share"])
    print(table.pivot_table("per_share", ["carried", "times"], ["score", "rule"]).round(3).to_string())
    print(table[table["rule"] == "calculated"].pivot_table("per_share", ["times", "share"], "frequency_bin").round(3).to_string())


if __name__ == "__main__":
    main()
