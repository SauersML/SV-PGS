"""How often a yes/no trait's draw is turned down where the parabolas in place of a record's likelihood stay the same for all chains and visits between two likelihoods, also when linked records hold part of its effect.

With the others' part u0 along the record's genotype, an effect b has the log likelihood s b - K(b + u0), so its peak lies at the same b + u0 whatever the others hold, and with the same curvature. Three ways to
propose: one parabola at the reference for all records; at the peak where the pull s is beyond 3; and there the narrow nodes by the parabola at no effect and the wide ones by that at the peak, each with its true height."""
import numpy as np

from sv_pgs import effect_law
from trial.parabola import DRAWS, PEOPLE, RECORDS, turned_down

NARROW = 0.2**2


def lost(u, bend, share):
    along = bend * u
    far = np.where(along < 500.0, np.log1p(share * np.expm1(np.minimum(along, 500.0))), along + np.log(share)) - share * along
    return far / (bend * bend * share * (1.0 - share))


def slope(u, bend, share):
    grown = np.expm1(np.minimum(bend * u, 500.0))
    return grown / (bend * (1.0 + share * grown)), (1.0 + grown) / np.square(1.0 + share * grown)


def proposed(rng, log_weight, variance, height, pull, curve):
    """Effects of each record under the law and each node's own likelihood ``height`` + ``pull`` b - ``curve`` b^2 / 2 [records, nodes], and the log of that likelihood at them."""
    width = variance / (1.0 + variance * curve)
    level = log_weight + height - 0.5 * np.log1p(variance * curve) + 0.5 * pull * pull * width
    chance = np.cumsum(np.exp(level - level.max(axis=1, keepdims=True)), axis=1)
    node = (rng.random((len(pull), DRAWS, 1)) * chance[:, None, -1:] > chance[:, None, :]).sum(axis=2)
    of = lambda values: np.take_along_axis(np.broadcast_to(values, level.shape), node, axis=1)
    b = of(width) * of(pull) + np.sqrt(of(width)) * rng.standard_normal(node.shape)
    return b, of(height) + of(pull) * b - 0.5 * of(curve) * b * b


def main():
    rng, nobody = np.random.default_rng(5), np.zeros((1, 0))
    print("law | cases | allele frequency | bend | held by others | share of strong records | turned down, mean and share of records over a tenth: at the reference; at the peak where strong; both, by node", flush=True)
    for name in ("few", "wide"):
        nodes = effect_law.nodes_of(effect_law.start(name, 0.5 / 1e5, 0), nobody, np.zeros(1))
        acting = np.where(nodes.acts, nodes.acting[0], 1.0 - nodes.acting[0])
        with np.errstate(divide="ignore"):
            log_weight = nodes.log_weight + np.log(acting)
        for cases in (0.005, 0.02, 0.1, 0.5):
            variance = np.exp(nodes.log_variance + nodes.log_scale[0]) * PEOPLE * cases * (1.0 - cases)
            weight = np.exp(log_weight - log_weight.max())
            acts = weight * (variance > 1.0)
            for frequency in (0.0001, 0.001, 0.01, 0.1):
                carriers = max(int(2 * frequency * (1.0 - frequency) * PEOPLE), 1)
                bend = 1.0 / np.sqrt(carriers * cases * (1.0 - cases))
                for kind in ("the law's records", "records that act"):
                    chances = weight if kind == "the law's records" or acts.sum() == 0.0 else acts
                    true = np.sqrt(variance[rng.choice(len(weight), RECORDS, p=chances / chances.sum())]) * rng.standard_normal(RECORDS)
                    grown = cases * np.exp(np.clip(bend * true, -50.0, 50.0))
                    s = (rng.binomial(carriers, grown / (1.0 - cases + grown)) - carriers * cases) * bend
                    met = np.clip(cases + s * bend * cases * (1.0 - cases), 0.5 / carriers, 1.0 - 0.5 / carriers) if carriers > 1 else np.full(RECORDS, 0.5)
                    peak = np.log(met * (1.0 - cases) / (cases * (1.0 - met))) / bend
                    strong = np.abs(s) > 3.0
                    for part in (0.0, 0.5, 1.0):
                        held = part * true
                        said = []
                        for way in range(3):
                            at = np.where(strong & (way > 0), peak, 0.0)
                            lean, curve = slope(at, bend, cases)
                            # The parabola about b = at - held, written about b = 0.
                            from_there = at - held
                            pull, whole = s - lean + curve * from_there, s * from_there - lost(at, bend, cases) - (s - lean) * from_there - 0.5 * curve * from_there**2
                            height, pulls, curves = (np.repeat(v[:, None], len(variance), axis=1) for v in (whole, pull, curve))
                            if way == 2:
                                lean0, curve0 = slope(held, bend, cases)
                                near = strong[:, None] & (variance <= NARROW)[None]
                                height, pulls, curves = np.where(near, -lost(held, bend, cases)[:, None], height), np.where(near, (s - lean0)[:, None], pulls), np.where(near, curve0[:, None], curves)
                            b, parabola = proposed(rng, log_weight, variance, height, pulls, curves)
                            down, _spread = turned_down(b, s[:, None] * b - lost(b + held[:, None], bend, cases) - parabola)
                            said.append(f"{down.mean():.4f} {(down > 0.1).mean():.4f}")
                        print(f"{name} | {cases} | {frequency} | {bend:.2f} | {kind}, {part:g} of it | {strong.mean():.3f} | " + " | ".join(said), flush=True)


if __name__ == "__main__":
    main()
