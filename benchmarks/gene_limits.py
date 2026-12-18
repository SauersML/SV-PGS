"""What limits on frequency take from a score's rare variants that break a gene, for the rows on limits of ``results/sv_losses``.

    python -m benchmarks.gene_limits --out limits.tsv

Genes, variants and posterior means are those of ``gene_ceiling`` at a strength of 1 with .7 of the effect shared, for 100,000 people; no fit is made and genotypes have no errors. A variant that fewer of the people in training
carry than its limit says is in neither the data nor the score. ``kept`` is the r2 of the whole score that these genes give, by ``sv_losses.IN_GENES``, ``lost`` how much less that is than without limits, for the same
genes: with an effect of its own for each variant, as today, or with one that the gene's variants share."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.prior_study.gene_prediction import GENES, SHARES, TRAINING, draw, effect_variance, estimates, new_effects, posterior_means
from benchmarks.prior_study.genes import DOUBLING_SHARE, SV_SHARE
from benchmarks.summarize import table_text
from benchmarks.sv_losses import IN_GENES, KINDS, PEOPLE, information

SHARED = 0.7
LIMITS = (0.0, 0.0), (1e-4, 0.0), (3e-5, 0.0), (0.0, 0.01), (1e-4, 0.01), (3e-5, 0.01), (1e-4, 1e-4), (1e-4, 1e-3)
"""The lowest frequency of an SV and of a small variant. The biobank run's template has .0001 and .01."""
LAWS, OF = {"own effects only": "each by itself", "both": "shared in the gene"}, ("all variants", "SVs")
AT_ONCE, DRAWS, PARTS = 10, 20, 10
"""Hundreds of genes that are drawn together, how often, and in how many tasks."""


def case(task: tuple[float | None, int]) -> list[list[float]]:
    """For each draw the genes' variance, then for each limit, law and kind of variant how much of it a score holds."""
    cases, part = task
    rng, variance, found = np.random.default_rng([20261218, int(1000 * (cases or 0)), part]), effect_variance(1.0) * TRAINING / PEOPLE, []
    for _ in range(DRAWS):
        column, _trait, copies, carried = draw(rng, AT_ONCE, PEOPLE * SHARES)
        columns = 2 * AT_ONCE * GENES
        structural = (column >= AT_ONCE * GENES) | (rng.random(column.size) < SV_SHARE * (1.0 - DOUBLING_SHARE) / (1.0 - SV_SHARE * DOUBLING_SHARE))
        effect = new_effects(rng, column, columns, SHARED, variance)
        precision = carried * information(cases)
        estimate, seen, weight = estimates(rng, effect, precision), carried / (2.0 * PEOPLE), copies @ SHARES
        row = [float((weight * effect**2).sum())]
        for sv, small in LIMITS:
            keep = np.where(structural, seen >= sv, seen >= small)
            means = posterior_means(column[keep], columns, precision[keep], estimate[keep], SHARED, variance)
            for law in LAWS:
                score = np.zeros(column.size)
                score[keep] = means[law]
                gained = weight * (effect**2 - (effect - score) ** 2)
                row += [float(gained.sum()), float(gained[structural].sum())]
        found.append(row)
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    given, rows = parser.parse_args(), []
    kinds = [(kind, cases, part) for kind, (cases, _heritability) in KINDS.items() for part in range(PARTS)]
    with ProcessPoolExecutor(given.workers) as pool:
        done = list(pool.map(case, [(cases, part) for _kind, cases, part in kinds]))
    for kind in KINDS:
        table = np.array([row for (own, _cases, _part), found in zip(kinds, done, strict=True) if own == kind for row in found])
        whole, held = table[:, 0], table[:, 1:].reshape(len(table), len(LIMITS), len(LAWS), len(OF))
        for place, (sv, small) in enumerate(LIMITS):
            for law, name in enumerate(LAWS.values()):
                for of, what in enumerate(OF):
                    lost = held[:, 0, law, of] - held[:, place, law, of]
                    ratio = lost.sum() / whole.sum()
                    error = np.sqrt(np.square(lost - ratio * whole).sum()) / whole.sum()
                    rows.append({"trait": kind, "SVs from": f"{sv:g}", "small variants from": f"{small:g}", "effect": name, "of": what,
                                 "kept": f"{IN_GENES * held[:, place, law, of].sum() / whole.sum():.5f}", "lost": f"{IN_GENES * ratio:.5f}", "lost se": f"{IN_GENES * error:.5f}"})
    given.out.write_text(table_text(tuple(rows[0]), rows), encoding="utf-8")


if __name__ == "__main__":
    main()
