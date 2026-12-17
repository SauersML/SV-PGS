"""How far below the maximum the site updates end when each solve stops up to half a tolerance early. A measurement: it always fails, with its numbers."""
import numpy as np
import pytest

from sv_pgs.binary_likelihood import BernoulliSites, SiteAscent, bernoulli_ascent
from tests.test_binary_likelihood import _dense_step

TOLERANCE = 1e-2


def test_where_early_solves_end() -> None:
    generator = np.random.default_rng(3)
    genotype = generator.normal(size=(60, 1))
    labels = (genotype[:, 0] >= np.sort(genotype[:, 0])[-3]).astype(float)
    solve = _dense_step(genotype, 1e4, [])
    top = bernoulli_ascent(solve, BernoulliSites.start(labels), 1e-8)[2].bound
    lines, gaps = [], []
    for seed in range(20):
        short, ascent, sites, following, solves = np.random.default_rng(seed), SiteAscent(TOLERANCE), BernoulliSites.start(labels), None, 0
        try:
            for solves in range(1, 201):
                state, remaining = solve(sites), 0.5 * TOLERANCE * short.random()
                following = ascent.advance(
                    sites, state.value + sites.constant() - remaining, 1e-9, (state.mean, state.variance), remaining, lambda: None, lambda _state: None,
                )
                if following is None:
                    break
                sites = following
        except FloatingPointError as error:
            lines.append(f"seed {seed}: broke off after {solves} solves, bound {top - ascent.bound:.4f} below: {str(error)[:70]}")
            continue
        if following is not None:
            lines.append(f"seed {seed}: no end in 200 solves, bound {top - ascent.bound:.4f} below")
            continue
        gaps.append(top - ascent.bound)
        lines.append(f"seed {seed}: bound {top - ascent.bound:.4f} below, says {ascent.pending:.4f}, {solves} solves")
    lines.append(f"SUM ended {len(gaps)} of 20" + (f", median {np.median(gaps):.4f}, most {max(gaps):.4f} below" if gaps else ""))
    pytest.fail(chr(10).join(lines), pytrace=False)
