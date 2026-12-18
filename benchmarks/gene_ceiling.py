"""What a score can gain at most when rare structural variants (SVs) and small variants that hit the same gene share an effect, for the row of ``results/sv_losses``.

    python -m benchmarks.gene_ceiling --out rare_genes.tsv [--genes 200000] [--workers 4]

Genes, variants, frequencies and the law of the effects are those of ``results/gene_sharing``, and so are the posterior means (``prior_study.gene_prediction``); no fit is made. New here are the numbers of
people, yes/no traits, and the SVs' own part of the score. A tenth of the genes act. ``strength`` is people x explained variance of such a gene among 100,000 people: 1 is what the published burden
heritability of 1.3% of a trait gives if 18,000 genes share it, 10 is a trait with few and strong genes. With 1% cases a person says .072 as much about a liability as a measured value would, by the
normal curve at the threshold; rare strong effects say more than that, so those rows are cautious.

    alone           every variant has an effect of its own
    SVs share       SVs that take a copy of the same gene away, or that add one, share a part of their effect; small variants stay alone
    all share       small variants that break the gene share it too

``kept`` is the share of the variance that the score holds, 1 - squared errors / squares, each variant counted by its copies in the population. ``of``: all SVs, those without a carrier in training, those
whose gene and kind has 3 to 30 carriers of SVs in training, on two SVs or more, or all variants."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import norm

from benchmarks.prior_study.gene_prediction import GENES, SHARES, TRAINING, draw, effect_variance, estimates, new_effects, posterior_means
from benchmarks.prior_study.genes import DOUBLING_SHARE, SV_SHARE
from benchmarks.summarize import table_text

REAL = 100_000
"""The people for whom a strength is given here."""
PEOPLE, CASES, SHARED, STRENGTHS = (12_000, 100_000), (None, 0.01), (0.0, 0.7, 0.87, 1.0), (1.0, 10.0)
"""0.87 is what SVs that break the same gene share of their effect on its expression (``results/gene_sharing_expression``)."""
AT_ONCE = 10
"""Hundreds of genes that are drawn together."""
COLUMNS = "strength", "people", "cases", "shared", "of", "law", "kept", "variance_share", "genes"


def information(cases: float | None) -> float:
    """What one person says about an effect on the liability, as a share of what a measured value of variance 1 would."""
    return 1.0 if cases is None else float(norm.pdf(norm.isf(cases)) ** 2 / (cases * (1.0 - cases)))


def case(task: tuple[float, int, float | None, float, int]) -> list[dict[str, object]]:
    strength, people, cases, rho, genes = task
    variance = effect_variance(strength) * TRAINING / REAL
    rng = np.random.default_rng([20261217, int(strength), people, int(1000 * (cases or 0.0)), int(100 * rho)])
    errors: dict[tuple[str, str], float] = {}
    squares: dict[str, float] = {}
    for _ in range(0, genes, AT_ONCE * GENES):
        column, _trait, copies, carried = draw(rng, AT_ONCE, people * SHARES)
        columns, own = 2 * AT_ONCE * GENES, np.arange(column.size)
        adds = column >= AT_ONCE * GENES
        structural = adds | (rng.random(column.size) < SV_SHARE * (1.0 - DOUBLING_SHARE) / (1.0 - SV_SHARE * DOUBLING_SHARE))
        effect = new_effects(rng, column, columns, rho, variance)
        precision = carried * information(cases)
        estimate = estimates(rng, effect, precision)
        names, apart = np.unique(np.where(structural, column, columns + own), return_inverse=True)
        everything = posterior_means(column, columns, precision, estimate, rho, variance)
        scores = {"alone": everything["own effects only"], "SVs share": posterior_means(apart, names.size, precision, estimate, rho, variance)["both"], "all share": everything["both"]}
        carriers, carrying = (np.bincount(column, structural * values, columns)[column] for values in (carried, carried > 0.0))
        weight = copies @ SHARES
        for of, who in {
            "all variants": np.ones(column.size, dtype=bool), "SVs": structural, "SVs nobody in training has": structural & (carried == 0.0),
            "SVs with 3 to 30 carriers a gene": structural & (carriers >= 3) & (carriers <= 30) & (carrying >= 2),
        }.items():
            squares[of] = squares.get(of, 0.0) + float((weight * effect**2)[who].sum())
            for law, score in scores.items():
                errors[of, law] = errors.get((of, law), 0.0) + float((weight * (effect - score) ** 2)[who].sum())
    return [{
        "strength": f"{strength:g}", "people": people, "cases": "" if cases is None else cases, "shared": rho, "of": of, "law": law, "kept": round(1.0 - error / squares[of], 4),
        "variance_share": round(squares[of] / squares["all variants"], 3), "genes": genes,
    } for (of, law), error in errors.items()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--genes", type=int, default=200_000)
    parser.add_argument("--workers", type=int, default=4)
    given = parser.parse_args()
    with ProcessPoolExecutor(given.workers) as pool:
        rows = [row for part in pool.map(case, [(*setting, given.genes) for setting in product(STRENGTHS, PEOPLE, CASES, SHARED)]) for row in part]
    given.out.write_text(table_text(COLUMNS, rows), encoding="utf-8")


if __name__ == "__main__":
    main()
