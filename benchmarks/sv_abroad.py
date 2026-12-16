"""What does an SV's own genotype add when the score is used in another ancestry than it was trained in?

In the training ancestry the SNPs around an SV predict it with squared correlation R2, so its own genotype adds at most
1 - R2 of what it explains. Tags lose their hold after two populations split, the more the farther they lie from the SV:
the covariance of a tag with its cause falls by the factor ``kept``, exp(-2 c t) for t generations at recombination
fraction c (SauersML/Descent, TwoLocusPortabilityDecay). The SV itself carries over whole. So abroad its genotype is worth
more than at home, and most of all for well tagged SVs.

That holds with ever more people. With finitely many the fit can't tell a well tagged SV from its tag, gives each a part
of the effect, and only the SV's part carries over whole. ``worth`` calculates this for an SV and one tag that stands for
all SNPs around it: both effects are zero or normal, the SV is the causal one, the noise is known, and the posterior
means are exact. Not in it: other causal variants nearby, several tags that share the effect, and a change of the SV's
own frequency, which multiplies everything by the ratio of its variances.

    python -m benchmarks.sv_abroad
"""
from __future__ import annotations

import numpy as np

DRAWS = 40_000
CASES = np.array([[False, False], [True, False], [False, True], [True, True]])
"""Which of the two effects, the SV's and the tag's, are not zero."""


def posterior(estimate: np.ndarray, gram: np.ndarray, causal: np.ndarray, scale: np.ndarray | None = None) -> np.ndarray:
    """[draws, records]: the exact posterior means of the effects. The data are ``estimate``, x'y over the noise's
    standard deviation, with x'x = ``gram``. An effect is normal with variance ``scale``, 1 if not given, with
    probability ``causal``, or zero."""
    scale = np.ones(len(gram)) if scale is None else np.asarray(scale, dtype=float)
    logs, means = [], []
    for case in CASES if len(gram) == 2 else CASES[:2, :1]:
        on = np.flatnonzero(case)
        weight = np.full(len(estimate), np.log(np.where(case, causal, 1.0 - causal)).sum())
        mean = np.zeros_like(estimate)
        if on.size:
            covariance = np.linalg.inv(gram[np.ix_(on, on)] + np.diag(1.0 / scale[on]))
            mean[:, on] = estimate[:, on] @ covariance
            weight += 0.5 * (np.linalg.slogdet(covariance)[1] - np.log(scale[on]).sum() + np.einsum("ij,ij->i", estimate[:, on], mean[:, on]))
        logs.append(weight)
        means.append(mean)
    weights = np.exp(np.array(logs) - np.max(logs, axis=0))
    return np.einsum("cd,cdr->dr", weights / weights.sum(axis=0), np.array(means))


def mixture_mean(estimate: np.ndarray, precision: float, chances: tuple[float, ...], scales: tuple[float, ...]) -> np.ndarray:
    """[draws]: the posterior mean of one record's effect, which is normal with variance ``scales[k]`` with probability
    ``chances[k]`` and otherwise zero. ``precision`` is the record's x'x and ``estimate`` its x'y, as in ``posterior``."""
    spreads = np.array([1.0 / (precision + 1.0 / scale) for scale in scales])
    means = estimate[:, None] * spreads
    logs = np.log(chances) + 0.5 * (np.log(spreads) - np.log(scales) + estimate[:, None] * means)
    top = np.maximum(logs.max(axis=1, keepdims=True), 0.0)
    weights = np.exp(logs - top)
    return (weights * means).sum(axis=1) / (weights.sum(axis=1) + (1.0 - sum(chances)) * np.exp(-top[:, 0]))


def effects(signal: float, tagging: float, causal: float, typed: bool, ratio: float = 1.0, draws: int = DRAWS,
            others: float | None = None, hidden: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """[draws] true effects of the SV and [draws, 2] the score's weights on the SV and on its tag, all per standard
    deviation in the training ancestry. ``signal`` is people x variance the SV explains / unexplained variance, on
    average over SVs. A causal SV's variance is ``ratio`` times a causal tag's, and the score knows that. ``others`` is
    the chance that the tag is causal itself, ``causal`` if not given. Without the SV's genotype the score knows which
    record stands for an SV, as one that uses the SV's best guess from SNPs does; with ``hidden`` it only knows that one
    in so many records carries an SV's effect."""
    others = causal if others is None else others
    rng = np.random.default_rng(0)
    link = np.sqrt(tagging)
    gram = signal * np.array([[1.0, link], [link, 1.0]])
    half, noise = rng.standard_normal(draws // 2), rng.standard_normal((draws // 2, 2)) @ np.linalg.cholesky(gram + 1e-12 * np.eye(2)).T
    effect, noise = np.concatenate([half, -half]), np.concatenate([noise, noise])
    data = effect[:, None] * gram[0] + noise
    if typed:
        return effect, posterior(data, gram, np.array([causal, others]), np.array([1.0, 1.0 / ratio]))
    if hidden is not None:
        return effect, np.column_stack([np.zeros(draws), mixture_mean(data[:, 1], signal, (others, hidden), (1.0 / ratio, tagging))])
    # The tag stands for the SV: its effect is the SV's times the link, and it is as likely.
    alone = posterior(data[:, 1:] * link, gram[1:, 1:] * link**2, np.full(1, causal))
    return effect, np.column_stack([np.zeros(draws), alone[:, 0] * link])


def shared_and_spread(effect: np.ndarray, weights: np.ndarray, tagging: float, kept: float = 1.0, loose: float = 1.0) -> tuple[float, float]:
    """The score's covariance with the SV's part of the trait, and the score's variance, both per variance of that part,
    where the score is used. There the SV's covariance with its tag is ``kept`` times what it was, per variance of the
    SV, and the tag's variance ``loose`` times."""
    link = np.sqrt(tagging) * kept
    size = np.square(effect).mean()
    shared = (effect * (weights[:, 0] + link * weights[:, 1])).mean() / size
    spread = (np.square(weights[:, 0]) + loose * np.square(weights[:, 1]) + 2.0 * link * weights[:, 0] * weights[:, 1]).mean() / size
    return float(shared), float(spread)


def explained(signal: float, tagging: float, kept: float, causal: float, typed: bool, ratio: float = 1.0) -> float:
    """The share of the SV's own variance that the score explains where it is used: 1 - Var(error) / Var(SV's part)."""
    shared, spread = shared_and_spread(*effects(signal, tagging, causal, typed, ratio), tagging, kept)
    return 2.0 * shared - spread


def worth(signal: float, tagging: float, kept: float = 1.0, causal: float = 0.01, ratio: float = 1.0) -> float:
    """What the SV's own genotype adds, as a share of the variance that the SV explains where the score is used."""
    return explained(signal, tagging, kept, causal, True, ratio) - explained(signal, tagging, kept, causal, False, ratio)


def main() -> None:
    signals = (3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
    print("What a causal SV's own genotype adds, in % of the variance the SV explains there (1% of records causal).")
    print("Columns: people x variance explained by the SV / unexplained variance.\n")
    print("| SNPs predict the SV at home | tags keep | " + " | ".join(f"{signal:g}" for signal in signals) + " | ever more people |\n" + "|---|---|" + "---|" * (len(signals) + 1))
    for tagging in (0.1, 0.35, 0.65, 0.9):
        for kept in (1.0, 0.8, 0.6):
            row = " | ".join(f"{100 * worth(signal, tagging, kept):.0f}" for signal in signals)
            print(f"| {tagging} | {'at home' if kept == 1.0 else kept} | {row} | {100 * (1.0 - tagging * (2.0 * kept - 1.0)):.0f} |")


if __name__ == "__main__":
    main()
