"""How much two orders of visits to a piece tell for the same number of visits: the error of what a chain's reads say, and how fast its state is forgotten.

    python -m trial.mixing [CHAINS [READS]]

ERROR: over chains, the variance of the mean effects' score in the piece (b'Rb) after 1, 4 and all reads, new order over old. KEPT: the correlation of a chain's score with that one read later."""
import sys
import time

import numpy as np

from sv_pgs import effect_law, visits
from sv_pgs.piece_sweeps import _UNIT
from trial import before_visits
from trial.draw_compare import new_of, run
from trial.draw_look import MEMBERS, given, load, table_of


def coalescent(seed):
    """Correlations of ``MEMBERS`` neighbours with a frequency above 1 % in 3,000 simulated people."""
    import msprime

    trees = msprime.sim_ancestry(3000, sequence_length=2e6, recombination_rate=1e-8, population_size=10_000, random_seed=seed)
    sites = msprime.sim_mutations(trees, rate=1.25e-8, random_seed=seed).genotype_matrix()
    dosage = (sites[:, ::2] > 0).astype(np.float32) + (sites[:, 1::2] > 0)
    share = dosage.mean(axis=1) / 2
    dosage = dosage[(share > 0.01) & (share < 0.99)][:MEMBERS]
    assert len(dosage) == MEMBERS, len(dosage)
    dosage -= dosage.mean(axis=1, keepdims=True)
    dosage /= np.linalg.norm(dosage, axis=1, keepdims=True)
    found = np.rint(np.clip(dosage @ dosage.T, -1.0, 1.0) / _UNIT).astype(np.int16)
    np.fill_diagonal(found, np.int16(np.rint(1.0 / _UNIT)))
    return found


def far(seed):
    """Correlations that fall by 0.5 % a record within stretches of 512."""
    rng, columns = np.random.default_rng(seed), np.empty((MEMBERS, 20_000), dtype=np.float32)
    for j in range(MEMBERS):
        new = rng.standard_normal(20_000, dtype=np.float32)
        columns[j] = new if j % 512 == 0 else 0.995 * columns[j - 1] + np.float32(np.sqrt(1.0 - 0.995**2)) * new
    columns -= columns.mean(axis=1, keepdims=True)
    columns /= np.linalg.norm(columns, axis=1, keepdims=True)
    return np.rint(np.clip(columns @ columns.T, -1.0, 1.0) / _UNIT).astype(np.int16)


def main():
    chains, reads = int(sys.argv[1]) if len(sys.argv) > 1 else 128, int(sys.argv[2]) if len(sys.argv) > 2 else 60
    names = len(visits.SUMS) + len(effect_law.TRAIT)
    for kind, table in (("near", table_of(np.random.default_rng(7))), ("far", far(7)), ("coalescent 1", coalescent(1)), ("coalescent 2", coalescent(2))):
        correlation = table * _UNIT
        for law in ("few", "wide"):
            own = new_of(given(np.random.default_rng(8), table, chains, law))
            own[1] = np.repeat(own[1][:, :1], chains, axis=1)
            said = {}
            for name, draw in (("old", before_visits.draw), ("new", visits.draw)):
                effect, found, states, means, spent = np.zeros((chains, MEMBERS), dtype=np.float32), np.empty((chains, names, MEMBERS)), [], [], []
                for read in range(-20, reads):
                    began = time.perf_counter()
                    run(draw, own, chains, read + 20, effect, found)
                    spent.append(time.perf_counter() - began)
                    if read >= 0:
                        states.append(effect.astype(np.float64)), means.append(found[:, 0] / 10)
                said[name] = np.array(states), np.array(means), np.median(spent)
            middle = 0.5 * sum(own_means.mean(axis=(0, 1)) for _states, own_means, _time in said.values())
            lines, kept = [], {}
            for many in (1, 4, reads):
                errors = {}
                for name, (_states, means, _time) in said.items():
                    groups = means[: reads // many * many].reshape(-1, many, chains, MEMBERS).mean(axis=1) - middle
                    errors[name] = np.einsum("gci,ij,gcj->gc", groups, correlation, groups, optimize=True).mean(axis=0)
                parts = np.array([[errors[name][some].mean() for name in ("old", "new")] for some in np.array_split(np.arange(chains), 16)])
                ratio = parts[:, 1].mean() / parts[:, 0].mean()
                off = np.std([np.delete(parts, one, axis=0)[:, 1].mean() / np.delete(parts, one, axis=0)[:, 0].mean() for one in range(16)]) * np.sqrt(15)
                lines.append(f"{many} reads {ratio:.3f} +- {off:.3f}")
            for name, (states, _means, _time) in said.items():
                away = states - states.mean(axis=(0, 1))
                along = np.einsum("rci,ij->rcj", away, correlation, optimize=True)
                kept[name] = np.sum(along[1:] * away[:-1]) / np.sum(along * away) * reads / (reads - 1)
            print(f"MIXING {kind} {law}: ERROR new over old {'; '.join(lines)}; KEPT old {kept['old']:.3f}, new {kept['new']:.3f}; seconds new over old {said['new'][2] / said['old'][2]:.3f}; load {load()}", flush=True)


if __name__ == "__main__":
    main()
