"""How often a yes/no trait's draw from a parabola in place of its likelihood would be turned down, and how rarely a trade has an effect of a size to move.

A record with ``carriers`` people, a trait with a share of cases: the log likelihood of an effect is cases x effect - carriers x log(1 + share (e^effect - 1)). An effect is told in its standard errors. A proposal is
drawn under the law with a parabola in place of that likelihood and taken by the ratio of the two (Metropolis and Hastings), so the chain's distribution stays exact. The parabola touches the likelihood at no effect or at
its peak, which depends on the others alone. Made-up people; the effects follow the law itself."""
import numpy as np

from sv_pgs import effect_law

PEOPLE, RECORDS, DRAWS = 100_000, 1_500, 400


def likelihood(z, pull, bend, share):
    along = bend * z
    lost = np.where(along < 500.0, np.log1p(share * np.expm1(np.minimum(along, 500.0))), along + np.log(share)) - share * along
    return pull * z - lost / (bend * bend * share * (1.0 - share))


def under_a_parabola(rng, log_weight, variance, at, slope, curve):
    """``DRAWS`` effects of each record under the law and the likelihood slope z - curve (z - at)^2 / 2, up to a constant."""
    pull = slope + curve * at
    height = log_weight - 0.5 * np.log1p(variance * curve[:, None]) + 0.5 * np.square(pull)[:, None] * variance / (1.0 + variance * curve[:, None])
    chance = np.cumsum(np.exp(height - height.max(axis=1, keepdims=True)), axis=1)
    node = (rng.random((len(pull), DRAWS, 1)) * chance[:, None, -1:] > chance[:, None, :]).sum(axis=2)
    width = variance[node] / (1.0 + variance[node] * curve[:, None])
    return width * pull[:, None] + np.sqrt(width) * rng.standard_normal(node.shape)


def turned_down(z, ratio):
    """The share of proposals that a chain with the right distribution turns down, and how uneven the weights are, by record."""
    weight = np.exp(ratio - ratio.max(axis=1, keepdims=True))
    held = weight / weight.sum(axis=1, keepdims=True)
    ordered = np.sort(weight, axis=1)
    taken = np.zeros(len(z))
    for one in range(len(z)):
        below = np.cumsum(ordered[one])
        place = np.searchsorted(ordered[one], weight[one], side="right")
        # min(1, new / old) over all new ones: those below count by their ratio, the others whole.
        taken[one] = held[one] @ (np.where(place > 0, below[np.maximum(place - 1, 0)], 0.0) / weight[one] + (len(ordered[one]) - place)) / len(ordered[one])
    return 1.0 - taken, len(z[0]) * np.square(held).sum(axis=1)


def main():
    rng, nobody = np.random.default_rng(3), np.zeros((1, 0))
    print("law | cases | allele frequency | bend | turned down: parabola at no effect, at the peak, the better one by the pull | records where the better one turns down over a tenth | a tenth of the weight on less than a tenth of the draws | "
          "an effect over .3, 1, 2 standard errors | pairs with either over 1", flush=True)
    for name in ("few", "wide"):
        for each in (0.5 / 1e6, 0.5 / 1e5):
            nodes = effect_law.nodes_of(effect_law.start(name, each, 0), nobody, np.zeros(1))
            acting = np.where(nodes.acts, nodes.acting[0], 1.0 - nodes.acting[0])
            with np.errstate(divide="ignore"):
                log_weight = nodes.log_weight + np.log(acting)
            for cases in (0.005, 0.02, 0.1, 0.5):
                variance = np.exp(nodes.log_variance + nodes.log_scale[0]) * PEOPLE * cases * (1.0 - cases)
                weight = np.exp(log_weight - log_weight.max())
                for frequency in (0.0001, 0.001, 0.01, 0.1):
                    carriers = max(int(2 * frequency * (1.0 - frequency) * PEOPLE), 1)
                    bend = 1.0 / np.sqrt(carriers * cases * (1.0 - cases))
                    true = np.sqrt(variance[rng.choice(len(weight), RECORDS, p=weight / weight.sum())]) * rng.standard_normal(RECORDS)
                    grown = cases * np.exp(np.clip(bend * true, -50.0, 50.0))
                    pull = (rng.binomial(carriers, grown / (1.0 - cases + grown)) - carriers * cases) * bend
                    zero = np.zeros(RECORDS)
                    # At the peak the cases among the carriers are as many as expected; half a case more or less keeps the peak finite.
                    met = np.clip(cases + pull * bend * cases * (1.0 - cases), 0.5 / carriers, 1.0 - 0.5 / carriers) if carriers > 1 else np.full(RECORDS, 0.5)
                    peak, curve = np.log(met * (1.0 - cases) / (cases * (1.0 - met))) / bend, met * (1.0 - met) / (cases * (1.0 - cases))
                    slope = pull - (met - cases) / (bend * cases * (1.0 - cases))
                    found, uneven, effects = [], [], None
                    for at, start, sharp in ((zero, pull, np.ones(RECORDS)), (peak, slope, curve)):
                        z = under_a_parabola(rng, log_weight, variance, at, start, sharp)
                        parabola = start[:, None] * z - 0.5 * sharp[:, None] * np.square(z - at[:, None])
                        down, spread = turned_down(z, likelihood(z, pull[:, None], bend, cases) - parabola)
                        found.append(down)
                        uneven.append(spread)
                        effects = z if effects is None else effects
                    far = np.abs(pull) > 3.0
                    better, spread = np.where(far, found[1], found[0]), np.where(far, uneven[1], uneven[0])
                    over = [float((np.abs(effects) > size).mean()) for size in (0.3, 1.0, 2.0)]
                    print(f"{name} {each:.0e} | {cases} | {frequency} | {bend:.2f} | {found[0].mean():.4f} {found[1].mean():.4f} {better.mean():.4f} | {(better > 0.1).mean():.4f} | {(spread > 10.0).mean():.4f} | "
                          f"{over[0]:.4f} {over[1]:.4f} {over[2]:.4f} | {1.0 - (1.0 - over[1]) ** 2:.4f}", flush=True)


if __name__ == "__main__":
    main()
