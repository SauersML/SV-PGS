"""A folder like ``law_test``'s for a trait that ``prior_regions traits`` drew on the same people and records: its values, its true law and its products.

    python -m benchmarks.averages.another_trait COHORT SOURCE TRAITS.npz OUT NAME ACTING

COHORT is ``law_test``'s with its products, which OUT shares by links; SOURCE is the cohort that both were made from. The trait's effects came from ``simulate.causal_effects`` with ACTING records and one factor for all."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from benchmarks import simulate
from benchmarks.law_test import acting_law, shared


def main() -> None:
    cohort, source, drawn, out = map(Path, sys.argv[1:5])
    name, acting = sys.argv[5], int(sys.argv[6])
    out.mkdir(parents=True, exist_ok=True)
    for file in ("codes.npy", "gram.npy", "people.npz", "records.npz", "spreads.npz"):
        if not (out / file).exists():
            (out / file).symlink_to((cohort / file).resolve())
    people, first, records = np.load(cohort / "people.npz"), np.load(source / "people.npz"), np.load(source / "records.npz")
    mine, traits = np.load(cohort / "records.npz"), np.load(drawn)
    if not (np.array_equal(people["training"], first["training"]) and np.array_equal(people["covariates"], first["covariates"]) and np.array_equal(mine["kind"], records["kind"]) and np.array_equal(mine["frequency"], records["frequency"])):
        raise ValueError("not the same people and records")
    kind, frequency, scale = records["kind"], records["frequency"], float(traits[f"scale_{name}"])
    weight = simulate.causal_weight(kind, records["in_exon"])
    acting_law(
        out / "laws" / f"{name}.true.npz", np.minimum(1.0, acting * weight / weight.sum()), np.square(simulate.EFFECT_SCALE[kind] * scale) * (2.0 * frequency * (1.0 - frequency)) ** simulate.FREQUENCY_POWER, "trait", "true",
    )
    (out / "laws" / "quantitative.true.npz").write_bytes((cohort / "laws" / "quantitative.true.npz").read_bytes())
    own = np.load(cohort / "traits.npz")
    np.savez(out / "traits.npz", **{name: traits[name], f"genetic_{name}": traits[f"genetic_{name}"], f"slope_{name}": 1.0}, **{key: own[key] for key in ("quantitative", "genetic_quantitative", "slope_quantitative")})
    shared(out)


if __name__ == "__main__":
    main()
