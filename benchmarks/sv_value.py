"""When do structural variants help a score? A formula, to be compared with exact posteriors and with fits.

An SV explains the share h of the trait's variance. A score knows its genotype only as well as its data predict it: with
squared correlation Q. Nearby SNPs alone give Q = R2. A measured genotype of squared correlation q with the true one,
whose errors have nothing to do with the SNPs, and the SNPs together give

    Q = R2 + (1 - R2)^2 q / (1 - q R2),                                                                     (1)

which is 1 for true genotypes. From N people the score then learns the part

    V(Q) = h Q L(Q N h / s2)                                                                                (2)

of the trait's variance, where s2 is the variance that the score leaves unexplained and L the share of a normal-or-zero
effect that its posterior mean recovers. The SV's measured genotype is worth

    V(Q with it) - V(R2).                                                                                   (3)

- With ever more people L goes to 1 and (3) to h (1 - R2) for true genotypes. That is exact for every prior on the
  effects, as an average over independent signs, because no weighting of SNPs reaches the rest.
- With finitely many people (2) is exact for an SV without causal neighbours, given the prior and s2, when its
  neighbourhood has far fewer records than there are people.
- Causal neighbours compete with the SV for the same signal. ``crowded`` gives the other end, neighbours whose effects
  are entirely free: only the part of the SV that they do not predict tells its effect, h Q' L(Q' N h / s2) with
  Q' = Q - R2. The truth lies between the two; (3) is near it as long as few neighbours are causal.
- s2 = noise + everything unexplained solves one equation for the whole trait (``unexplained``). It is exact for many
  small independent neighbourhoods, and approximate for the SNVs here, which count as unlinked.

In another ancestry the tags' weights are those of the training ancestry. R2 is then 1 - Var(z - x't) / Var(z), measured
there with the training ancestry's weights t; it can be negative.

    python -m benchmarks.sv_value
"""
from __future__ import annotations

import numpy as np

POINTS, WEIGHTS = np.polynomial.legendre.leggauss(400)


def known(tagging, quality):
    """(1): how well SNPs that predict the SV with ``tagging`` and a measurement of ``quality`` together know the SV."""
    tagging, quality = np.asarray(tagging, dtype=float), np.asarray(quality, dtype=float)
    free = 1.0 - tagging
    return tagging + np.divide(free**2 * quality, 1.0 - quality * tagging, out=np.zeros(np.broadcast(free, quality).shape), where=free > 0)


def learned(signal, causal: float) -> np.ndarray:
    """L: the recovered share of an effect that is zero but for the probability ``causal`` and normal otherwise, where
    ``signal`` is the variance a causal effect explains, times the people, over the unexplained variance."""
    signal = np.atleast_1d(np.asarray(signal, dtype=float))[:, None]
    spread = np.sqrt(1.0 + signal)
    x = 6.0 * spread * (POINTS + 1.0)  # half the line, twelve standard deviations
    present = causal * np.exp(-0.5 * (x / spread) ** 2) / spread
    either = present + (1.0 - causal) * np.exp(-0.5 * x**2)
    kept = np.divide(present**2, either, out=np.zeros_like(either), where=either > 0) * x**2
    return 2.0 * (kept * 6.0 * spread) @ WEIGHTS / np.sqrt(2.0 * np.pi) * (signal[:, 0] / (1.0 + signal[:, 0]) ** 2) / causal


def value(variance, share_known, people: float, unexplained: float, causal: float) -> np.ndarray:
    """(2) for a causal SV that explains ``variance``."""
    return variance * share_known * learned(np.asarray(share_known) * people * variance / unexplained, causal)


def gain(variance, tagging, quality, people: float, unexplained: float, causal: float) -> np.ndarray:
    """(3): what the measured genotype of a causal SV adds to the variance that the score explains."""
    return value(variance, known(tagging, quality), people, unexplained, causal) - value(variance, tagging, people, unexplained, causal)


def crowded(variance, tagging, quality, people: float, unexplained: float, causal: float) -> np.ndarray:
    """(3) if the neighbours' effects are entirely free."""
    return value(variance, known(tagging, quality) - np.asarray(tagging), people, unexplained, causal)


def unexplained(people: float, noise: float, groups) -> float:
    """The s2 at which noise and the unlearned parts of all causal records add up to s2. ``groups`` holds, for each kind
    of record, (causal records, variance of each, how well it is known, causal probability)."""
    level = noise + sum(count * variance for count, variance, _known, _causal in groups)
    for _step in range(200):
        level = noise + sum(count * (variance - float(value(variance, share, people, level, causal)[0])) for count, variance, share, causal in groups)
    return level


def main() -> None:
    causal = 0.01
    signals = np.array([1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0])
    print("What a causal SV's true genotype adds, in % of the variance the SV explains (1% of records causal).")
    print("Columns: people x variance explained by the SV / unexplained variance. In brackets: with crowded neighbours.\n")
    print("| SNPs predict the SV | " + " | ".join(f"{signal:g}" for signal in signals) + " | ever more people |\n" + "|---|" + "---|" * (signals.size + 1))
    for tagging in (0.1, 0.35, 0.65, 0.9):
        free, tight = (100 * np.array([float(form(signal, tagging, 1.0, 1.0, 1.0, causal)[0]) for signal in signals]) / signals for form in (gain, crowded))
        print(f"| {tagging} | " + " | ".join(f"{a:.0f} ({b:.0f})" for a, b in zip(free, tight)) + f" | {100 * (1 - tagging):.0f} |")
    print("\nThe same with ever more people, by the quality of the SV's genotypes:\n\n| SNPs predict the SV | q = 1 | 0.9 | 0.8 | 0.6 | 0.3 |\n|---|---|---|---|---|---|")
    for tagging in (0.1, 0.35, 0.65, 0.9):
        print(f"| {tagging} | " + " | ".join(f"{100 * float(known(tagging, quality) - tagging):.0f}" for quality in (1.0, 0.9, 0.8, 0.6, 0.3)) + " |")
    print("\nA trait of heritability 0.5 with 5,000 causal SNVs that are unlinked; each causal SV explains `ratio` times an SNV's variance.")
    print("The gain in r2 with the true genetic value, in points of 0.01, for each 1% of the heritability that lies in SVs:\n")
    crowd = (3_000, 10_000, 30_000, 100_000, 300_000)
    print("| ratio | SNPs predict the SV | " + " | ".join(f"{people:,}" for people in crowd) + " |\n" + "|---|---|" + "---|" * len(crowd))
    heritability, count = 0.5, 5_000
    for ratio in (1, 3, 10, 30):
        for tagging in (0.1, 0.35, 0.65, 0.9):
            row = []
            for people in crowd:
                snv = heritability / count
                level = unexplained(people, 1.0 - heritability, [(count, snv, 1.0, causal)])
                row.append(float(gain(ratio * snv, tagging, 1.0, people, level, causal)[0]) / (ratio * snv))
            print(f"| {ratio} | {tagging} | " + " | ".join(f"{share:.2f}" for share in row) + " |")


if __name__ == "__main__":
    main()
