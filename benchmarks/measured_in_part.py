"""How wide the ranges of a score are where only some of the training people have the trait.

    python measured_in_part.py OUT --seeds 0 12 --records ordinary imputed

One made-up trait is learned three times beside itself: from all training people, from a random third of them, and from one sex. The people
scored are of both sexes. An imputed record that hardly varies among a trait's own people is no rarer for that among the people it is scored
in. ``frequencies``: whose variance of a record's genotype the law of the effects takes as its frequency, the trait's own people's (``own``),
that of all training people of the fit (``all``), or the latter with the limit that the search for yes/no traits has among rare records
(``bent``).

``records``: ``ordinary`` ones are there at least ten times among the 4,000 people. ``imputed`` has 3,000 more, as imputed files are full of
them: nearly everybody has a dosage of about .001 to .02, more of it beside a common allele nearby, half of the records have no true carrier
and half have one, whose dosage says so (.5 to 1) for every second. Their reliability is what imputation programs report, the dosages'
variance over that of genotypes with the same mean. They have no effect on the trait."""
from __future__ import annotations

import argparse
import sys
import tempfile
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import judge, run_commit, simulate  # noqa: E402
from sv_pgs.annotation_design import FREQUENCY_SLOPE, RARE_VARIANCE, LawColumns, _frequency_and_scale  # noqa: E402
from sv_pgs.artifact import load_model, write_predictions  # noqa: E402
from sv_pgs.compute_budget import detect_compute_budget  # noqa: E402
from sv_pgs.effect_law import OwnColumns  # noqa: E402
from sv_pgs.fit_model import write_model  # noqa: E402

ADDED = 3_000
SIZE = simulate.Size(training=2_000, test=2_000, records=5_000, chromosomes=1, megabases=2.5, causal=60, heritability=0.5)
COLUMNS = ("records", "seed", "frequencies", "people", "learned_from", "settled", "r2", "slope", "squared_error", "variance", "largest_variance", "in_range", "width", "hardly_varying", "their_share", "below_one_carrier", "share_below", "added", "share_added", "carriers", "carriers_variance", "others_variance")

_made, _own = LawColumns.of.__func__, LawColumns.at


def _of(cls, variance, people, log_reliability, *rest, **named):
    law = _made(cls, variance, people, log_reliability, *rest, **named)
    straight, _ = _frequency_and_scale(variance, people, log_reliability)
    # Each way's frequencies, their mean and the log of its scale's mean, over all records, as ``LawColumns.of`` has them.
    ways = {"all": straight, "bent": np.logaddexp(straight, np.log(RARE_VARIANCE))}
    object.__setattr__(law, "ways", {
        way: (values, values.mean(), np.log(np.exp(np.log(variance) + FREQUENCY_SLOPE[0] * values).mean())) for way, values in ways.items()
    })
    return law


def _by(way):
    def at(law, rows, variance, people):
        (values, mean, level), found = law.ways[way], np.zeros((2, len(law.others)))
        found[0, rows], found[1, rows] = values[rows] - mean, np.log(variance) + FREQUENCY_SLOPE[0] * values[rows] - level
        return OwnColumns(found[0], law.others), found[1]
    return at


WAYS = {"own": _own, "all": _by("all"), "bent": _by("bent")}
LawColumns.of = classmethod(_of)


def add_imputed(cohort: Path, rng: np.random.Generator) -> np.ndarray:
    """Puts the records that hardly anybody carries among the cohort's, each behind an ordinary one: which are the added ones."""
    codes, records = np.load(cohort / "codes.npy"), dict(np.load(cohort / "records.npz"))
    count, people = codes.shape
    beside = np.sort(rng.choice(count, ADDED, replace=False))
    dosage = 0.3 * rng.exponential(size=(ADDED, people)) + codes[beside] / 127.0 * rng.exponential(size=(ADDED, people))
    dosage *= np.exp(rng.uniform(np.log(0.001), np.log(0.02), ADDED))[:, None] / dosage.mean(axis=1, keepdims=True)
    carried = np.arange(ADDED) % 2 == 1
    told = np.flatnonzero(np.arange(ADDED) % 4 == 3)
    dosage[told, rng.integers(people, size=told.size)] = rng.uniform(0.5, 1.0, told.size)
    dosage = np.minimum(dosage, 2.0)
    mean = dosage.mean(axis=1)
    order = np.argsort(np.concatenate([np.arange(count), beside + 0.5]), kind="stable")
    for name, values in records.items():
        if name not in ("class_names", "annotation_names"):
            new = values[beside].copy()
            if name == "quality":
                new = np.minimum(dosage.var(axis=1) / (mean * (1.0 - mean / 2.0)), 1.0)
            elif name == "frequency":
                new = carried / (2.0 * people)
            elif name == "effect":
                new[:] = 0.0
            records[name] = np.concatenate([values, new])[order]
    np.save(cohort / "codes.npy", np.concatenate([codes, np.rint(127.0 * dosage).astype(np.uint8)])[order])
    np.savez(cohort / "records.npz", **records)
    return order >= count


def rows(budget, kind: str, seed: int, work: Path) -> list[dict]:
    simulate.simulate(SIZE, seed, work / "cohort")
    added = add_imputed(work / "cohort", np.random.default_rng([seed, 2])) if kind == "imputed" else np.zeros(SIZE.records, dtype=bool)
    run_commit.store(work / "cohort", work)
    people, traits, codes = np.load(work / "cohort/people.npz"), np.load(work / "cohort/traits.npz"), np.load(work / "cohort/codes.npy")
    training, covariates, count = people["training"], people["covariates"], people["training"].size
    test, third = np.flatnonzero(~training), np.random.default_rng([seed, 1]).random(count) < 1 / 3
    who = {"all": training, "a third": training & third, "one sex": training & (covariates[:, 1] == 1.0)}
    learned = np.column_stack(list(who.values()))
    np.savez(
        work / "cohort.npz", research_ids=np.array([f"person{person}" for person in range(count)]), store_columns=np.arange(count), covariates=covariates,
        covariate_names=people["covariate_names"], covariate_columns=np.ones((len(who), covariates.shape[1]), dtype=bool),
        targets=np.where(learned, traits["quantitative"][:, None], np.nan), training=learned, model_names=np.array(list(who)), trait_types=np.full(len(who), "quantitative"),
    )
    np.savez(work / "people.npz", sample_indices=test, covariates=covariates[test], covariate_names=people["covariate_names"])
    quality = np.load(work / "cohort/records.npz")["quality"]
    found, true = [], judge.beyond(covariates[test], traits["genetic"][test])
    for frequencies, at in WAYS.items():
        LawColumns.at = at
        model, scores = work / f"model_{frequencies}", work / f"scores_{frequencies}.npz"
        without = write_model(work / "store", work / "cohort.npz", model, budget) | write_predictions(model, work / "store", work / "people.npz", scores, budget)
        if without:
            raise RuntimeError(f"no fit or no score: seed {seed}, {frequencies}: {without}")
        made, saved = np.load(scores), load_model(model)
        for column, name in enumerate(who):
            mean, low, high, variance = (made[one][:, column] for one in ("genetic_mean", "genetic_low", "genetic_high", "genetic_variance"))
            score, one = judge.beyond(covariates[test], mean), saved.scoring[column]
            r2, slope = judge.accuracy(true, score)
            standard = (codes[one.store_rows] - 127.0 - one.signed_means[:, None]) / one.signed_scales[:, None]
            share = standard[:, learned[:, column]].var(axis=1) / standard[:, training].var(axis=1)
            reach = np.square(standard[:, test]).mean(axis=1) * one.posterior_draws.tile(0, one.store_rows.size).var(axis=1)
            # Var(G) among all training people, against that of a single carrier among them.
            genotype = standard[:, training].var(axis=1) * np.square(one.signed_scales / 127.0) / quality[one.store_rows]
            unseen = genotype < 1.0 / training.sum()
            new = added[one.store_rows]
            carrier = np.any(codes[np.flatnonzero(added)][:, test] >= 64, axis=0)
            of_carriers, of_others = (float(variance[who_of].mean()) if who_of.any() else np.nan for who_of in (carrier, ~carrier))
            inside = (score + low - mean <= true) & (true <= score + high - mean)
            found.append(dict(zip(COLUMNS, (
                kind, seed, frequencies, name, int(learned[:, column].sum()), int(made["converged"][column]), r2, slope, np.mean(np.square(true - score)), variance.mean(), variance.max(),
                inside.mean(), np.mean(high - low), int(np.sum(share < 0.1)), reach[share < 0.1].sum() / reach.sum(), int(unseen.sum()), reach[unseen].sum() / reach.sum(),
                int(new.sum()), reach[new].sum() / reach.sum(), int(carrier.sum()), of_carriers, of_others,
            ))))
    return found


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", type=int, nargs=2, required=True, metavar=("FIRST", "END"))
    parser.add_argument("--records", choices=("ordinary", "imputed"), nargs="+", default=["ordinary", "imputed"])
    given = parser.parse_args()
    every, made_rows = [], partial(rows, detect_compute_budget())
    with open(given.out, "x") as out:
        print(*COLUMNS, sep="\t", file=out, flush=True)
        for kind, seed in [(kind, seed) for seed in range(*given.seeds) for kind in given.records]:
            with tempfile.TemporaryDirectory(prefix="measured_in_part_") as place:
                for row in made_rows(kind, seed, Path(place)):
                    every.append(row)
                    print(*(f"{value:.5g}" if isinstance(value, float) else value for value in row.values()), sep="\t", file=out, flush=True)
    names = COLUMNS[COLUMNS.index("learned_from"):]
    for kind in given.records:
        for people in ("all", "a third", "one sex"):
            found = {way: np.array([[row[name] for name in names] for row in every if (row["records"], row["frequencies"], row["people"]) == (kind, way, people)], dtype=float) for way in WAYS}
            for before, after in (("own", "all"), ("all", "bent")):
                apart = found[after] - found[before]
                for name, one, other, by, error in zip(names, found[before].mean(axis=0), found[after].mean(axis=0), apart.mean(axis=0), apart.std(axis=0, ddof=1) / len(apart) ** 0.5):
                    print(f"RESULT {kind}, {people}: {name}, {before} {one:.4g}, {after} {other:.4g}, apart {by:+.4g} ({error:.2g})", flush=True)
