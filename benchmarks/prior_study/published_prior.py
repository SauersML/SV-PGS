"""Weights for a set of priors before a trait is seen, from numbers printed in papers about people's traits.

    uv run python -m benchmarks.prior_study.published_prior

**What is printed.**

- ``DISEASES``: Zhang et al. 2020 (Nature Communications 11:3353, 14 cancers) and Zhang et al. 2018 (Nature Genetics 50:1318, twelve other diseases). Common variants of HapMap3 without the MHC region. In
  the smaller studies the number of variants has a standard error nearly as large as itself.
- ``FEW_CASES``: the thirteen diseases with fewer than 10,000 cases, eight of them from there. The other five are from Frontiers in Immunology 14:1303675 (2023, figure 3; 4,533 to 9,772 cases), which gives the number
  of variants that carry 90 % of the heritability: .03 to .26 thousand, times ``WHOLE`` here.
- Zeng et al., preprint of Nature Communications 12:1164 (bioRxiv 752527v1), on 1,124,198 common variants (1 % and more) and up to 348,501 people: the share of them that acts has the median .007 over 18 diseases,
  and the mean .018 over 44 traits; about .05 in the most polygenic, .001 to .003 in the least. It grows with the number of people. The power S of 2p(1 - p) in an effect's variance has the median -.578 and the
  standard deviation .096.
- Prive et al. 2023 (American Journal of Human Genetics 110:2042), 306,409 people, 248 traits, half of them diseases: the share is between .001 and .04 in most, the power between -1 and -.3 in most, mode -.65.
- Schoech et al. 2019 (Nature Communications 10:790), 25 traits, about 110,000 people: the power has the mean -.38 (standard error .02) and, without the estimation error, the standard deviation .08 (.03) over traits.
  All 25 estimates are negative; in Zeng's 44 traits all are below 0 at P < .001. So no trait is known in which effects don't depend on frequency.
- O'Connor et al., preprint of American Journal of Human Genetics 105:456 (bioRxiv 420497), 33 traits, 361,000 people on average: over 15 of them, variants with a frequency from .5 to 5 % act 3.9 times (2.9 to
  5.2) less often than those from 5 % on, and explain 3.9 times (3.5 to 4.4) less variance each.
- Wainschtein et al. 2025 (Nature 649:1219, abstract), whole genomes of 347,630 people, 34 traits: rare variants, down to a frequency of .01 %, explain 20 of the 88 % of the pedigree's heritability that were found.

**Records below 1 %, an assumption.** They act as often as the others. No paper read here gives their number. The power of -.5 is printed for common variants and must NOT be carried down to them:
- Schoech et al. derive a variance per allele that goes with (p + T)^(-2 tau), so it is nearly constant below T. Their forward simulation has T = .006. With variants above 5 % only, the power stays at -.35 (.02).
- Zeng et al. find a weaker power in rare variants in simulations; their data end at 1 %.
Neither has a number for rare variants of real traits. ``known_law.py`` bends the power at ``TURN``: a variant at .1 % then has about 5 times the variance per allele of one above 10 %, and about 13 times with the straight power
that ``many_regions.py`` and ``shared_prior.py`` draw their traits with.
O'Connor's 3.9 is another description of the same decline with frequency: whoever lets fewer rare records act has to take a power near -1 with it.

**What is ours.** The two methods differ by a factor of 2 for diseases, so ``ACTING`` lies in their middle. For measured traits it is the middle of 9,500 (the median of the 19 traits of Zhang et al. 2018) and 14,600
(what gives Zeng's mean of .018 together with the diseases). Its spread of .45 covers the printed ends. The law for few cases is the mean and the
standard deviation of the thirteen logarithms. ``WHOLE``: of normal effects that explain the same at every frequency, the largest 45 % carry 90 % of the variance; it is more than 1 / .45 where they don't. All of them count what a study of its size can see; the true numbers are larger.

**Where the papers disagree.** Two diseases are in both kinds of paper: ulcerative colitis has 2,700 variants in one and .29 thousand times ``WHOLE`` in the other, rheumatoid arthritis 3,900 and .05 thousand times
``WHOLE``. The second method has one size of effects and finds the few large ones, of which the first counts 190 and 170. So part of the wide law for few cases is the method's and not the diseases'.

**From a genome to other records.** A share means nothing without the records it counts. What carries over is the number of acting variants per independent piece of the genome, of which Europeans have 102,000 with
the records from 1 % on (``benchmarks/results/independent_pieces``). A test region with ``pieces`` of them is then a cut-out of a genome, seen by as many people as its signal needs.

**The floor.** In Zeng's 44 traits about .05 of the common variants act at the most. That leaves room for up to 3 / 44 = .07 of all traits outside (95 %). ``FLOOR`` of the weight goes to the two
ends of a set, half to the most and half to the fewest acting records. A trait inside the range loses at most -log(1 - FLOOR) = .05 nats by it.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

COMMON_VARIANTS, INDEPENDENT_PIECES = 1_124_198, 102_000
DISEASES = {
    "chronic lymphocytic leukemia": (2_025, 1.62), "oesophageal cancer": (3_641, 1.24), "testicular cancer": (2_598, 2.81), "oropharyngeal cancer": (3_623, 0.68), "pancreatic cancer": (1_757, 0.60),
    "renal cancer": (2_220, 0.57), "glioma": (2_364, 0.87), "melanoma": (1_098, 0.65), "colorectal cancer": (1_484, 0.43), "endometrial cancer": (1_052, 0.27), "ovarian cancer": (1_015, 0.24),
    "lung cancer": (6_096, 0.39), "prostate cancer": (4_530, 0.77), "breast cancer": (7_599, 0.60),
    "Alzheimer": (2_600, 0.351), "asthma": (1_600, 0.471), "coronary artery disease": (2_500, 0.389), "type 2 diabetes": (4_800, 0.694), "Crohn": (6_200, 2.55), "inflammatory bowel disease": (5_600, 1.49),
    "ulcerative colitis": (2_700, 1.46), "rheumatoid arthritis": (3_900, 0.911), "autism": (10_400, 0.896), "bipolar disorder": (10_900, 2.03), "major depression": (30_400, 0.367), "schizophrenia": (19_300, 2.10),
}
"""Independent common variants that act, and the variance of the log odds that they explain."""
WHOLE = 2.5
FEW_CASES = {name: DISEASES[name][0] for name in (*tuple(DISEASES)[:5], "Crohn", "ulcerative colitis", "bipolar disorder")} | {
    "type 1 diabetes": 30 * WHOLE, "multiple sclerosis": 80 * WHOLE, "lupus": 90 * WHOLE, "celiac disease": 250 * WHOLE, "biliary cholangitis": 260 * WHOLE}
"""Acting variants in the studies with fewer than 10,000 cases."""
LOGS = np.log10(list(FEW_CASES.values()))
ACTING = {"disease": 5_300.0, "measured": 11_800.0, "few cases": 10 ** float(LOGS.mean())}
SPREAD = {"disease": 0.45, "measured": 0.45, "few cases": float(LOGS.std(ddof=1))}
"""The middle of the number of acting variants over traits, and the standard deviation of its log10."""
FLOOR = 0.05
"""The weight outside the printed range."""
POWER, POWER_SPREAD = -0.5, 0.15
"""For common variants: the middle of the four methods; the spread holds the one between traits (.08) and the one between methods (.13)."""

TURN = 0.012
"""The 2p(1 - p) below which effects hardly depend on frequency: Schoech et al.'s simulation, not an estimate from people."""


def acting_per_piece(kind: str) -> float:
    return ACTING[kind] / INDEPENDENT_PIECES


def _bins(places: np.ndarray, centre: float, spread: float) -> np.ndarray:
    """A normal law's mass nearest to each of ``places``."""
    order = np.argsort(places)
    edges = np.concatenate([[-np.inf], 0.5 * (places[order][1:] + places[order][:-1]), [np.inf]])
    weights = np.empty(places.size)
    weights[order] = np.diff(norm.cdf((edges - centre) / spread))
    return weights


def shape_weights(shares: np.ndarray, records: int, pieces: float, kind: str, floor: float = FLOOR) -> np.ndarray:
    """Weights of priors under which ``shares`` of the ``records`` carry the variance: 1 for one variance, exp(-w^2) for a log-normal over the variances with w^2, s where a share s acts.
    ``pieces`` is the number of independent ones among the records, records^2 / sum of r^2 over all pairs."""
    acting = np.log10(np.asarray(shares, dtype=float) * records)
    weights = (1 - floor) * _bins(acting, float(np.log10(acting_per_piece(kind) * pieces)), SPREAD[kind])
    weights[[np.argmax(acting), np.argmin(acting)]] += 0.5 * floor
    return weights


def power_weights(powers: np.ndarray) -> np.ndarray:
    """Weights of the powers of 2p(1 - p) in the variance of an effect per allele: 0 is one variance per allele, -1 one variance for standardized genotypes."""
    return _bins(np.asarray(powers, dtype=float), POWER, POWER_SPREAD)


def pieces_of(correlation: np.ndarray, people: int) -> float:
    """Independent pieces among records with this sample correlation, less what chance adds to r^2 with so many people."""
    squares = np.square(correlation)
    return correlation.shape[0] ** 2 / float(np.sum(squares - (1 - squares) / (people - 2)))


def main() -> None:
    shown = lambda values: " ".join(f"{value:.3f}" for value in values)
    counts, variances = np.log10(np.array(list(DISEASES.values()))).T
    for name, values in (("acting variants, 26 diseases", counts), ("acting variants, 13 diseases with fewer than 10,000 cases", LOGS), ("variance of the log odds, 26 diseases", variances)):
        print(f"PRINTED {name}: median {10 ** np.median(values):.3g}, mean of the log10 at {10 ** values.mean():.3g}, its spread {values.std(ddof=1):.2f}, from {10 ** values.min():.3g} to {10 ** values.max():.3g}")
    print(f"PRINTED correlation of the two logs {np.corrcoef(counts, variances)[0, 1]:.2f}")
    print("POWERS 0 -.5 -1:", shown(power_weights([0.0, -0.5, -1.0])), "| 0 -.25 -.5 -.75 -1:", shown(power_weights([0.0, -0.25, -0.5, -0.75, -1.0])))
    squares, shares = np.array([0.0, 1.0, 2.0, 3.0, 4.5, 6.0, 7.5, 9.0]), np.array([1, 0.1, 0.03, 0.01, 0.003, 0.001])
    for name, records, pieces in (("strong LD, 600 records in 60 blocks", 600, 60), ("no LD, 600 records", 600, 600), ("two megabases, 11,200 records", 11_200, 2 / 2_880 * INDEPENDENT_PIECES)):
        for kind in ACTING:
            acting = acting_per_piece(kind) * pieces
            print(f"SHAPES {name}, {kind}: {acting:.1f} records act, {acting / records:.2%} | w^2 {' '.join(f'{one:g}' for one in squares)} | {shown(shape_weights(np.exp(-squares), records, pieces, kind))}")
            print(f"SHARES {name}, {kind} | {' '.join(f'{one:g}' for one in shares)} | {shown(shape_weights(shares, records, pieces, kind))}")
    middle = 10 ** np.median(variances)
    for share in (0.1, 0.01, 0.001):
        information = 100_000 * share * (1 - share) * middle
        print(f"SIGNAL disease, {share:.1%} cases of 100,000: people x variance {information:,.0f}, {information / INDEPENDENT_PIECES:.4f} a piece, {information / ACTING['disease']:.3f} an acting variant, {information / ACTING['few cases']:.3f} under the law for few cases")
    print(f"FLOOR {FLOOR}: a trait inside the range loses at most {-np.log1p(-FLOOR):.3f} nats, one at an end has to make up at most {-np.log(0.5 * FLOOR):.1f}")
    print(f"SIGNAL measured, 100,000 people, .18 explained: {18_000 / INDEPENDENT_PIECES:.4f} a piece, {18_000 / ACTING['measured']:.3f} an acting variant")
    print("SIGNAL small test traits, 1,000 people, strong LD, h2 .2 .05 .02 .008, a piece:", shown(1_000 * np.array([0.2, 0.05, 0.02, 0.008]) / 60))


if __name__ == "__main__":
    main()
