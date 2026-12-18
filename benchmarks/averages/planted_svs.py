"""Does a yes/no trait with few cases find one strong rare structural variant (SV)? SVs with a known effect are planted in traits that are there already.

    python -m benchmarks.averages.planted_svs plant COHORT STORE OUT [--draws 0 1]
    python -m benchmarks.averages.learn_on_genotypes OUT STORE LAWS percent_0 permille_0 ... --starts few wide
    python -m benchmarks.averages.planted_svs read OUT STORE LAWS percent_0 permille_0 ... [--starts few wide]

COHORT is a folder of ``law_test`` and STORE its genotypes. ``plant`` takes the liabilities of its traits ``cases1``: percent_N are the 1% of the people with the highest, as there, and permille_N the
0.1%. percent_N_planted and permille_N_planted are the same liabilities with the SVs of ``PLANTED`` on top, each at least ``APART`` records from the next, and as many cases. What an SV does is given in standard
deviations of the liability for each allele, always towards the disease: a protective one can't show in few cases.

The law is learned on the trait without the planted SVs, and is then held on the one with them. So each stands for the only strong SV of its trait, which the law could not have learned from, and one run
answers for all of them. ``read`` prints for each SV the carriers in training, the cases among them and how many there would be without it, its true effect on the log odds, and what part of that
the effect's mean ``holds`` under the law as learned, under the same with the true numbers for SVs, and under the law that the other effects were drawn from. At 1 nothing is lost."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logit
from scipy.stats import norm

from benchmarks import law_test
from benchmarks.averages import learn_law
from benchmarks.averages.learn_on_genotypes import Engine, columns_of, on_genotypes, opened, true_law
from benchmarks.averages.sv_in_law import BURN, FORM_SHARE, by_name, laws_of
from benchmarks.prior_regions import SEED, codes_of
from benchmarks.simulate import CODES_PER_ALLELE, with_cases
from sv_pgs import effect_law, law_learning
from sv_pgs.dosage_store import DosageStore

SHARES = {"percent": 0.01, "permille": 0.001}
SOURCE = "cases1"
PLANTED = ((10, 2.0, 4), (30, 1.0, 4), (30, 2.0, 3), (100, 1.0, 3), (100, 2.0, 1), (300, 1.0, 1))
"""Carriers in training, effect of an allele, and how many such SVs a trait has. Together they explain .016 of the liability, so none is in another's way."""
WITHIN, KNOWN, APART = 1.3, 0.8, 1_000
"""An SV may have so many times more or fewer carriers than asked for; so much of its genotype's variance is in its dosages, at least."""


def plant(cohort: Path, store: Path, out: Path, draws: list[int]) -> None:
    out.mkdir(parents=True)
    (out / "laws").mkdir()
    for name in ("people.npz", "records.npz", "spreads.npz"):
        (out / name).symlink_to((cohort / name).resolve())
    records, people, given, own = (dict(np.load(cohort / f"{name}.npz")) for name in ("records", "people", "spreads", "traits"))
    training, covariates = people["training"], people["covariates"]
    structural = np.flatnonzero(records["kind"] >= law_test.STRUCTURAL)
    everybody, made, planted = np.arange(training.size), {}, {}
    with DosageStore.open(store) as held:
        carriers, known = np.zeros(structural.size), np.zeros(structural.size)
        for part, codes in codes_of(held, structural, np.flatnonzero(training)):
            alleles = codes.astype(np.float32) / CODES_PER_ALLELE
            frequency = alleles.mean(axis=1) / 2.0
            carriers[part], known[part] = alleles.sum(axis=1), alleles.var(axis=1) / np.maximum(2.0 * frequency * (1.0 - frequency), 1e-12)
        for draw in draws:
            source = f"{SOURCE}_{draw}"
            _laws, _effects, rng = law_test.drawn(SOURCE, draw, records, given["spread"], given["left"])
            heritability = law_test.TRAITS[SOURCE][0]
            liability = own[f"genetic_{source}"] + 0.2 * covariates[:, 0] + 0.2 * (covariates[:, 1] - 0.5) + np.sqrt(1.0 - heritability) * rng.standard_normal(training.size)
            if not np.array_equal(with_cases(liability, SHARES["percent"]), own[source]):
                raise ValueError(f"{source}: the liability drawn again doesn't give the cases that are kept")
            rng, rows, effects = np.random.default_rng([SEED, 7, draw]), np.zeros(0, dtype=np.int64), []
            for wanted, effect, count in PLANTED:
                for _ in range(count):
                    fits = (carriers >= wanted / WITHIN) & (carriers <= wanted * WITHIN) & (known >= KNOWN)
                    free = [row for row in structural[fits] if not rows.size or np.abs(rows - row).min() >= APART]
                    if not free:
                        raise SystemExit(f"no SV left with about {wanted} carriers")
                    rows, effects = np.append(rows, rng.choice(free)), [*effects, effect]
            order = np.argsort(rows)
            rows, effect_of = rows[order], np.array(effects)[order]
            more = np.zeros(training.size)
            for part, codes in codes_of(held, rows, everybody):
                more += effect_of[part] @ (codes.astype(np.float64) / CODES_PER_ALLELE)
            for label, share in SHARES.items():
                name = f"{label}_{draw}"
                for ending, values, genetic in (("", liability, own[f"genetic_{source}"]), ("_planted", liability + more, own[f"genetic_{source}"] + more - more.mean())):
                    made |= {name + ending: with_cases(values, share), f"genetic_{name}{ending}": genetic, f"slope_{name}{ending}": norm.pdf(norm.isf(share)) / values.std()}
                    (out / "laws" / f"{name}{ending}.true.npz").symlink_to((cohort / "laws" / f"{source}.true.npz").resolve())
                threshold, spread = np.quantile(liability + more, 1.0 - share), liability.std()
                without, with_one = (norm.sf((threshold - shift) / spread) for shift in (liability.mean(), liability.mean() + effect_of))
                planted |= {f"rows_{name}": rows, f"effect_{name}": effect_of, f"log_odds_{name}": logit(with_one) - logit(without), f"expected_{name}": np.full(rows.size, without)}
            print("PLANTED", source, json.dumps({"rows": rows.tolist(), "effects": effect_of.tolist(), "variance": round(float(more.var()), 4)}), flush=True)
    np.savez(out / "traits.npz", **made)
    np.savez(out / "planted.npz", **planted)


def read(cohort: Path, store: Path, laws: Path, names: list[str], starts: list[str], kept: int, seed: int) -> None:
    planted, rows_of = np.load(cohort / "planted.npz"), []
    for name in names:
        with opened(cohort, store, f"{name}_planted") as problem:
            wanted, truth, without = (planted[f"{what}_{name}"] for what in ("rows", "log_odds", "expected"))
            with_disease = problem.values[problem.training] > 0.0
            carriers, cases = np.zeros(wanted.size), np.zeros(wanted.size)
            for part, codes in codes_of(problem.store, wanted, problem.training):
                alleles = codes.astype(np.float64) / CODES_PER_ALLELE
                carriers[part], cases[part] = alleles.sum(axis=1), alleles[:, with_disease].sum(axis=1)

            def work(engine: Engine, name: str = name) -> None:
                design, columns, base = columns_of(problem, engine, [])
                structural = problem.records["kind"][engine.rows] >= law_test.STRUCTURAL
                exact = true_law(cohort / "laws" / f"{name}_planted.true.npz", engine, float(np.load(cohort / "traits.npz")[f"slope_{name}_planted"]))
                assert exact is not None
                right = learn_law.in_form((exact.acting, exact.log_scale), columns[:], base, np.ones(base.size), -16.0 + float(np.median(exact.log_scale - base)))
                place = {int(row): number for number, row in enumerate(engine.rows)}
                at = np.array([place[int(row)] for row in wanted])
                for index, start in enumerate(starts):
                    held = laws_of(by_name(np.load(laws / f"{name}.{start}.npz"), design.names), right, columns, base, exact, design.names, structural, FORM_SHARE[SOURCE])
                    for label in ("learned", "SVs right", "true")[: 3 if index == 0 else 2]:
                        chains = law_learning.Starts(engine.trait, effect_law.OwnColumns(np.zeros(base.size), np.zeros((base.size, 0))), base, 1, law_learning.CHAINS, law_learning.PASSES, seed)
                        chains.hold([held[label]])
                        for _read in range(BURN):
                            chains.turn()
                            chains.read()
                        halves = law_learning.averaged(chains, 2, kept)[0][:, at] / engine.scales[at] * CODES_PER_ALLELE
                        for number in range(wanted.size):
                            row = {
                                "trait": name, "law": label, "start": "" if label == "true" else start, "effect": float(planted[f"effect_{name}"][number]), "carriers": round(float(carriers[number]), 1),
                                "cases": round(float(cases[number]), 1), "without it": round(float(carriers[number] * without[number]), 2), "log odds": round(float(truth[number]), 2),
                                "holds": round(float(halves[:, number].mean() / truth[number]), 3), "halves": np.round(halves[:, number] / truth[number], 3).tolist(),
                            }
                            rows_of.append(row)
                            print("SV", json.dumps(row), flush=True)

            on_genotypes(problem, SEED, work)
    for label in SHARES:
        for wanted, effect, _count in PLANTED:
            for law in ("learned", "SVs right", "true"):
                chosen = [row for row in rows_of if row["trait"].startswith(f"{label}_") and row["law"] == law and row["effect"] == effect and wanted / WITHIN <= row["carriers"] <= wanted * WITHIN]
                if chosen:
                    held = np.array([row["holds"] for row in chosen])
                    print("MEAN", label, f"{wanted} carriers", f"effect {effect:g}", law, len(chosen), f"holds {held.mean():.3f}", f"over half in {np.count_nonzero(held > 0.5)}", sep="\t", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    make, look = steps.add_parser("plant"), steps.add_parser("read")
    for name in ("cohort", "store", "out"):
        make.add_argument(name, type=Path)
    make.add_argument("--draws", type=int, nargs="+", default=[0, 1])
    for name in ("cohort", "store", "laws"):
        look.add_argument(name, type=Path)
    look.add_argument("traits", nargs="+")
    look.add_argument("--starts", nargs="+", default=["few", "wide"])
    look.add_argument("--kept", type=int, default=8)
    look.add_argument("--seed", type=int, default=11)
    given = parser.parse_args()
    if given.step == "plant":
        plant(given.cohort, given.store, given.out, given.draws)
    else:
        read(given.cohort, given.store, given.laws, given.traits, given.starts, given.kept, given.seed)


if __name__ == "__main__":
    main()
