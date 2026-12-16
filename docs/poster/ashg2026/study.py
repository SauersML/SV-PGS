"""The design of the poster's simulation study, and the statistics its figures use.

The study fitted three methods on a cohort made of 1000 Genomes chr22 haplotypes with imputed SVs: SV-PGS with SVs and
without them, and LDpred2-auto. Its code was ``benchmarks/power/grid.py``, in the history up to 58517c3. ``POINTS`` are
the simulated architectures: a liability threshold disease with CAUSAL_VARIANTS causal records, a fraction of them SVs. Each point's seeds depended on its place in ``POINTS``.

A grid replicate is one simulated truth: one draw of causal variants, effects and phenotypes, shared by every training
size and by both genotype sources, and scored on the same held-out people. A task's gain from adding SVs is the with_sv
arm's test AUC less the separately fitted snv_indel arm's, on the same people, with its paired DeLong z. The gain varies
far more between truths than the DeLong standard error within one. In most truths it is near 0, and in the few whose
causal SVs have large effects it is 0.01 to 0.06. So inference runs over truths:

- a truth's gain is its mean over the training sizes both genotype sources completed;
- a mean gain over truths has a Student-t 95% interval on k - 1 degrees of freedom and a one-sided sign-flip p, which
  is exact when, under the null, each truth's gain is symmetric about 0;
- the gain with imputed SV genotypes as a share of the gain with true ones is the ratio of their means over the same
  truths, with Fieller's 95% interval from the paired covariance.

Counting each training size of a truth as its own replicate makes intervals too narrow, since the sizes share the
truth's causal SVs and test phenotypes. Weighting truths by their DeLong variance pulls the mean toward 0, since the
DeLong standard error is near 0 wherever the with_sv fit barely uses its SVs.
"""
from __future__ import annotations

import itertools
import math
from collections import defaultdict
from collections.abc import Iterable
from statistics import NormalDist

import numpy as np
from scipy import stats

HERITABILITY = 0.1
PREVALENCE = 0.1
CAUSAL_VARIANTS = 200
FREQUENCY_ALPHA = -0.38
"""The frequency dependence of effect sizes, per-allele variance proportional to [2p(1 - p)]^alpha: the mean over 25 UK
Biobank traits (Schoech et al. 2019, Nat Commun 10:790). With causal records drawn uniformly over chr22's records, most
of them rare, it puts about 17% of h2 on variants of minor allele frequency below 1% and about 70% on those of at least
5%, close to whole-genome estimates; alpha = -1 (equal per-SD variance at every frequency) put about 64% below 1%."""
LENGTH_SLOPE = 0.5
DELETION_FOLD = 3.0
TRAIN_COUNTS = (5_000, 10_000, 20_000, 40_000)
POINTS = {
    "null": {"sv_causal_fraction": 0.0, "sv_effect_fold": 1.0},
    "sv_5pct": {"sv_causal_fraction": 0.05, "sv_effect_fold": 1.0},
    "sv_5pct_fold3": {"sv_causal_fraction": 0.05, "sv_effect_fold": 3.0},
    "sv_20pct": {"sv_causal_fraction": 0.2, "sv_effect_fold": 1.0},
    "sv_20pct_fold3": {"sv_causal_fraction": 0.2, "sv_effect_fold": 3.0},
    "length_positive": {"sv_causal_fraction": 0.2, "sv_effect_fold": 1.0, "sv_log_length_slope": LENGTH_SLOPE},
    "deletion_positive": {"sv_causal_fraction": 0.2, "sv_effect_fold": 1.0, "sv_deletion_scale_fold": DELETION_FOLD},
    "multi_feature_positive": {"sv_causal_fraction": 0.2, "sv_effect_fold": 1.0, "sv_log_length_slope": LENGTH_SLOPE,
                               "sv_deletion_scale_fold": DELETION_FOLD, "truth": {"annotation_mode": "scale"}},
    "sv_heavy_tail": {"sv_causal_fraction": 0.2, "sv_effect_fold": 1.0,
                      "truth": {"sv_own_shape": True, "sv_shape": "student_t", "sv_shape_params": {"nu": 3.0}}},
    "sv_two_point": {"sv_causal_fraction": 0.2, "sv_effect_fold": 1.0,
                     "truth": {"sv_own_shape": True, "sv_shape": "two_point"}},
    "sparse_sv": {"sv_causal_fraction": 0.2, "sv_effect_fold": 1.0, "causal_variants": 50},
    "polygenic_sv": {"sv_causal_fraction": 0.2, "sv_effect_fold": 1.0, "causal_variants": 2000},
    "rare_disease": {"sv_causal_fraction": 0.2, "sv_effect_fold": 1.0, "truth": {"prevalence": 0.01}},
    "low_heritability": {"sv_causal_fraction": 0.2, "sv_effect_fold": 1.0, "truth": {"h2": 0.01}},
    # Where SVs should help: causal SVs drawn only from those that small-variant haplotypes tag (Beagle realized
    # r^2 >= 0.8), so imputed SVs are accurate, or only from common SVs. The SV class's prior still differs from the
    # small variants' (SVs are causal far more often per record), so a model that fits the SV directly can gain even
    # where SNVs tag it. Appended last: the seeds of the points above depend on their positions.
    "tagged_sv": {"sv_causal_fraction": 0.2, "sv_effect_fold": 1.0, "truth": {"sv_min_realized_r2": 0.8}},
    "tagged_sv_fold3": {"sv_causal_fraction": 0.2, "sv_effect_fold": 3.0, "truth": {"sv_min_realized_r2": 0.8}},
    "common_sv": {"sv_causal_fraction": 0.2, "sv_effect_fold": 1.0, "truth": {"sv_min_frequency": 0.05}},
}
EXACT_LIMIT = 16
"""Up to this many truths the sign-flip p enumerates every sign pattern; above it, it draws FLIP_DRAWS of them."""
FLIP_DRAWS = 1 << 17


def observed_scale_factor(prevalence: float) -> float:
    """h2_observed / h2_liability for a 0/1 outcome with sample prevalence = K (Lee et al. 2011): z^2 / (K (1 - K))."""
    threshold = stats.norm.isf(prevalence)
    return stats.norm.pdf(threshold) ** 2 / (prevalence * (1.0 - prevalence))


def auc_of(liability_variance: float, prevalence: float) -> float:
    """AUC of a predictor explaining ``liability_variance`` of the liability (Wray, Yang, Goddard and Visscher 2010)."""
    if liability_variance <= 0.0:
        return 0.5
    threshold = stats.norm.isf(prevalence)
    case_mean = stats.norm.pdf(threshold) / prevalence
    control_mean = -case_mean * prevalence / (1.0 - prevalence)
    spread = liability_variance * ((1.0 - liability_variance * case_mean * (case_mean - threshold)) + (1.0 - liability_variance * control_mean * (control_mean - threshold)))
    return float(stats.norm.cdf((case_mean - control_mean) * liability_variance / math.sqrt(spread)))


def rejection_summary(successes: int, replicates: int) -> dict[str, float | int]:
    """Wilson 95% interval remains informative when no/all simulations reject."""
    if not 0 <= successes <= replicates:
        raise ValueError("successes must lie between zero and replicates")
    if replicates == 0:
        return dict(replicates=0, rate=math.nan, mcse=math.nan, lower=math.nan, upper=math.nan)
    rate = successes / replicates
    z = NormalDist().inv_cdf(0.975)
    denominator = 1.0 + z * z / replicates
    center = (rate + z * z / (2 * replicates)) / denominator
    half = z * math.sqrt(rate * (1 - rate) / replicates + z * z / (4 * replicates**2)) / denominator
    return dict(replicates=replicates, rate=rate, mcse=math.sqrt(rate * (1 - rate) / replicates),
                lower=max(0.0, center - half), upper=min(1.0, center + half))


def truth_gains(true_rows: Iterable[dict], imputed_rows: Iterable[dict]) -> dict[str, list[tuple[int, float, float]]]:
    """Each point's truths as (replicate, gain with true SV genotypes, gain with imputed ones): the mean ``delta_auc``
    over the training sizes where both sources have a finite gain. A truth with no such size is left out."""
    gains: dict[str, dict] = {"true": defaultdict(dict), "imputed": defaultdict(dict)}
    for source, rows in (("true", true_rows), ("imputed", imputed_rows)):
        for row in rows:
            value = row.get("delta_auc")
            if value is not None and math.isfinite(value):
                gains[source][(row["point"], row["replicate"])][row["train_count"]] = value
    truths: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
    for (point, replicate), true in sorted(gains["true"].items()):
        imputed = gains["imputed"].get((point, replicate), {})
        sizes = sorted(set(true) & set(imputed))
        if sizes:
            truths[point].append((replicate, float(np.mean([true[size] for size in sizes])),
                                  float(np.mean([imputed[size] for size in sizes]))))
    return dict(truths)


def sign_flip_p(values, seed: int = 0) -> float:
    """One-sided p for a positive mean: the share of sign patterns whose mean is at least the observed mean, over every
    pattern for up to EXACT_LIMIT values and otherwise over FLIP_DRAWS random ones, as (hits + 1) / (draws + 1)."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return math.nan
    observed = values.mean() - 1e-12 * np.abs(values).max()
    if values.size <= EXACT_LIMIT:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=values.size)))
        return float(np.mean((signs * values).mean(axis=1) >= observed))
    generator, hits = np.random.default_rng(seed), 0
    for _ in range(FLIP_DRAWS // 4096):
        signs = generator.choice((1.0, -1.0), size=(4096, values.size))
        hits += int(np.sum((signs * values).mean(axis=1) >= observed))
    return float((hits + 1) / (FLIP_DRAWS + 1))


def mean_test(values) -> dict[str, float | int]:
    """The mean of independent truths' gains, its Student-t 95% interval and its one-sided sign-flip p (no interval
    below two truths)."""
    values = np.asarray([value for value in values if math.isfinite(value)], dtype=np.float64)
    k = values.size
    mean = float(values.mean()) if k else math.nan
    if k < 2:
        return {"mean": mean, "lower": math.nan, "upper": math.nan, "truths": k, "p": math.nan}
    half = float(stats.t.ppf(0.975, k - 1) * values.std(ddof=1) / math.sqrt(k))
    return {"mean": mean, "lower": mean - half, "upper": mean + half, "truths": k, "p": sign_flip_p(values)}


def fieller(numerator, denominator, level: float = 0.95) -> tuple[float, float, float]:
    """The ratio of two means over the same truths and Fieller's interval for it, from the paired covariance of the
    truths' values on k - 1 degrees of freedom. The interval is (-inf, inf) unless the denominator's mean is clear of
    0 at ``level``."""
    numerator, denominator = np.asarray(numerator, dtype=np.float64), np.asarray(denominator, dtype=np.float64)
    k = numerator.size
    top, bottom = float(numerator.mean()), float(denominator.mean())
    ratio = top / bottom if bottom else math.nan
    if k < 3:
        return ratio, -math.inf, math.inf
    covariance = np.cov(np.vstack([numerator, denominator])) / k
    t = float(stats.t.ppf(0.5 + level / 2, k - 1))
    a = bottom ** 2 - t ** 2 * covariance[1, 1]
    b = top * bottom - t ** 2 * covariance[0, 1]
    c = top ** 2 - t ** 2 * covariance[0, 0]
    discriminant = b ** 2 - a * c
    if a <= 0 or discriminant < 0:
        return ratio, -math.inf, math.inf
    root = math.sqrt(discriminant)
    return ratio, (b - root) / a, (b + root) / a


def expected_auc(heritability: float, prevalence: float, causal: float, segments: float, training_people: int) -> float:
    """AUC of a PGS that captures the whole liability heritability: its accuracy is Daetwyler et al. 2008's for the fit
    of the 0/1 outcome, with the smaller of the causal variants and the independent segments as the effects to estimate
    (Daetwyler et al. 2010)."""
    observed = training_people * heritability * observed_scale_factor(prevalence)
    return auc_of(heritability * observed / (observed + min(segments, causal)), prevalence)
