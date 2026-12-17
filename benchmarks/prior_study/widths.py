"""One log-normal over the effects' variances, in several widths at one total variance, as laws for ``law_test.py``.

    uv run python -m benchmarks.prior_study.widths COHORT OUT TRAIT ... [--widths 2 2.5 3 3.5 4.2]

COHORT is one of ``law_test.py``. Every law of a trait expects the variance that its true law expects, so the laws differ in the width alone: a narrow one gives all records small effects, a wide one gives nearly all of
it to a few. An effect's variance per allele also goes with (2p(1 - p) + TURN)^POWER, as in the package. The question is which width predicts best, and whether a criterion that looks only at the training data picks it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import norm

from benchmarks.law_test import commit, write_law
from benchmarks.prior_study.published_prior import POWER, TURN

WIDTHS = (2.0, 2.5, 3.0, 3.5, 4.2)
STEP = 0.25
"""Between the parts of a log-normal, in its standard deviations."""


def log_normal(width: float) -> tuple[np.ndarray, np.ndarray]:
    """Chances and variances of the parts, with the mean variance 1. Most of the mean lies ``width`` standard deviations above the middle, so the parts reach well beyond that."""
    at = np.arange(-5.0, width + 5.0, STEP)
    chance, variance = norm.pdf(at) / norm.pdf(at).sum(), np.exp(width * at)
    return chance, variance / (chance @ variance)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("traits", nargs="+")
    parser.add_argument("--widths", type=float, nargs="+", default=WIDTHS)
    given = parser.parse_args()
    spreads = np.load(given.cohort / "spreads.npz")
    scale, left = (spreads["spread"] + TURN) ** POWER, spreads["left"]
    for name in given.traits:
        true = np.load(given.cohort / "laws" / f"{name}.true.npz")
        total = float((true["share"] @ true["variance"])[true["kind"]] * true["scale"] @ left)
        for width in given.widths:
            chance, variance = log_normal(width)
            place = float(np.log(total / (scale @ left)) - width**2 / 2)
            write_law(given.out / f"{name}.{width:g}.npz", chance[None], np.zeros(scale.size, dtype=np.int64), variance * total / (scale @ left), scale, str(true["unit"]), label=f"width {width:g}", commit=commit())
            print("WIDTH", name, f"{width:g}", f"total {total:.5g}, middle of the log variance {place:.3f} at scale 1", flush=True)


if __name__ == "__main__":
    main()
