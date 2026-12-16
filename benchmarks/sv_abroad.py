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


def posterior(estimate: np.ndarray, gram: np.ndarray, causal: np.ndarray) -> np.ndarray:
    """[draws, records]: the exact posterior means of the effects. The data are ``estimate``, x'y over the noise's
    standard deviation, with x'x = ``gram``. An effect is normal with variance 1 with probability ``causal``, or zero."""
    logs, means = [], []
    for case in CASES[:, : len(gram)] if len(gram) == 2 else CASES[:2, :1]:
        on = np.flatnonzero(case)
        prior = np.log(np.where(case, causal, 1.0 - causal)).sum()
        mean = np.zeros_like(estimate)
        if on.size:
            covariance = np.linalg.inv(gram[np.ix_(on, on)] + np.eye(on.size))
            mean[:, on] = estimate[:, on] @ covariance
            prior = prior + 0.5 * np.linalg.slogdet(covariance)[1] + 0.5 * np.einsum("ij,ij->i", estimate[:, on], mean[:, on])
        logs.append(np.broadcast_to(prior, len(estimate)))
        means.append(mean)
    logs = np.array(logs)
    weights = np.exp(logs - logs.max(axis=0))
    return np.einsum("cd,cdr->dr", weights / weights.sum(axis=0), np.array(means))


def explained(signal: float, tagging: float, kept: float, causal: float, typed: bool, ratio: float = 1.0) -> float:
    """The share of the SV's own variance that the score explains: 1 - Var(error) / Var(SV's part), where the score is used.

    ``signal`` is people x variance the SV explains / unexplained variance, on average over SVs. The SV is ``ratio`` times
    as likely as its tag to be causal. ``kept`` = 1 is the training ancestry."""
    rng = np.random.default_rng(0)
    link = np.sqrt(tagging)
    gram = signal * np.array([[1.0, link], [link, 1.0]])
    effect = np.concatenate([half := rng.standard_normal(DRAWS // 2), -half])
    noise = rng.standard_normal((DRAWS // 2, 2)) @ np.linalg.cholesky(gram + 1e-12 * np.eye(2)).T
    noise = np.concatenate([noise, noise])
    data = effect[:, None] * gram[0] + noise
    odds = np.array([min(ratio * causal, 0.5), causal])
    abroad = link * kept
    if typed:
        mean = posterior(data, gram, odds)
    else:  # the tag stands for the SV: its effect is the SV's times the link, and it is as likely
        scaled = posterior(data[:, 1:] * link, gram[1:, 1:] * link**2, odds[:1])
        mean = np.column_stack([np.zeros(DRAWS), scaled[:, 0] * link])
    shared = effect * (mean[:, 0] + abroad * mean[:, 1])
    spread = np.square(mean).sum(axis=1) + 2.0 * abroad * mean[:, 0] * mean[:, 1]
    return float((2.0 * shared - spread).mean() / np.square(effect).mean())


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
