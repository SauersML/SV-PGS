"""Is a score as unsure as it says, under the law that drew the effects and under the one that the fit learns?

    python true_law.py OUT --seeds 12 16 --records ordinary imputed

Each trait is one draw of a known law, on the dosages that the fit reads: a record acts with a chance of its own, and its effect is then normal. A
fit that is given this law has the right posterior, so over many cohorts the variance of its draws has to be the squared error of its score.
Both are taken beyond the covariates, each draw by itself, and only records that are in the fit count for the truth.

``law``: ``true``, the law that drew the effects; ``own``, the law as the package learns it; ``all``, that one with the frequencies of all
training people of the fit in place of the trait's own people's; ``weighted``, the package's with every column's middle and the scale's level as means weighted by the
variance that each record's effect is expected to have before anything is learned; ``long``, the package's in three times as many rounds; ``damped``, the package's with a damped step, so that records that can hardly have an effect don't move them. The trait is learned from all training people, from a random third of them and
from one sex.

``records``: ``ordinary`` ones are there at least ten times among the 4,000 people. ``imputed`` has 3,000 more, as imputed files are full of
them: nearly everybody has a dosage of about .001 to .02, more of it beside a common allele nearby, half of the records have no true carrier
and half have one, whose dosage says so (.5 to 1) for every second. They have no effect, and the true law knows it."""
from __future__ import annotations

import argparse
import inspect
import sys
import tempfile
import textwrap
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import judge, run_commit, simulate  # noqa: E402
from sv_pgs import artifact, effect_law, fit_model, law_learning, stage2_wiring  # noqa: E402
from sv_pgs.annotation_design import FREQUENCY_SLOPE, LawColumns, _frequency_and_scale  # noqa: E402
from sv_pgs.compute_budget import detect_compute_budget  # noqa: E402
from sv_pgs.effect_law import OwnColumns, nodes_of, second_moment  # noqa: E402

ADDED = 3_000
SIZE = simulate.Size(training=2_000, test=2_000, records=5_000, chromosomes=1, megabases=2.5, causal=60, heritability=0.5)
TINY = np.finfo(np.float64).tiny
COLUMNS = (
    "records", "seed", "law", "people", "learned_from", "settled", "r2", "slope", "squared_error", "variance", "variance_with_covariates", "in_range", "width", "lost",
    "expected_ordinary", "expected_added", "added_share", "true_variance", "acting_first", "acting_last",
)

# ---- The law's frequencies

_made, _own = LawColumns.of.__func__, LawColumns.at


def _of(cls, variance, people, log_reliability, *rest, **named):
    law = _made(cls, variance, people, log_reliability, *rest, **named)
    straight, _ = _frequency_and_scale(variance, people, log_reliability)
    # The frequencies among all training people, their mean and the log of their scale's mean, over all records, as ``LawColumns.of`` has them.
    object.__setattr__(law, "everybody", (straight, straight.mean(), np.log(np.exp(np.log(variance) + FREQUENCY_SLOPE[0] * straight).mean())))
    return law


def _all(law, rows, variance, people):
    (values, mean, level), found = law.everybody, np.zeros((2, len(law.others)))
    found[0, rows], found[1, rows] = values[rows] - mean, np.log(variance) + FREQUENCY_SLOPE[0] * values[rows] - level
    return OwnColumns(found[0], law.others), found[1]


def _weighted(cls, variance, people, log_reliability, *rest, **named):
    law = _made(cls, variance, people, log_reliability, *rest, **named)
    frequency, scale = _frequency_and_scale(variance, people, log_reliability)
    weight = np.exp(scale - scale.max())
    weight /= weight.sum()
    moved = weight @ law.others  # in units of each column's spread
    means = law.means + law.spreads * np.append(0.0, moved)
    means[0] = weight @ frequency
    return replace(law, means=means, level=float(np.log(weight @ np.exp(scale))), others=law.others - moved)


LawColumns.of = classmethod(_of)

# ---- A round's step: today's is cut as a whole, so that no number moves by more than 1. ``damped`` shortens it most where the information is small, by as little as keeps to the same limit. Where the learning comes to rest is the same.

LINE = "        self.numbers = self.numbers + step * min(1.0, 1.0 / np.abs(step).max())\n"
DAMPED = [False]


def _shortened(step, whole, turn, level):
    most = int(np.abs(step).argmax())
    size, cut = float(np.abs(step[most])), step * min(1.0, 1.0 / np.abs(step).max())
    values, vectors = np.linalg.eigh(whole + np.diag(np.append(np.square(effect_law.PRIOR_SPREAD), np.full(step.size - 4, effect_law.WIDTHS[-1] ** 2)) ** -1.0))
    along = vectors.T @ step

    def after(damping):
        return vectors @ (values / (values + damping) * along)

    low, high = -20.0, 20.0
    if size > 1.0:
        for _halving in range(50):
            middle = 0.5 * (low + high)
            low, high = (low, middle) if np.abs(after(np.exp(middle))).max() <= 1.0 else (middle, high)
        damped = after(np.exp(high))
    else:
        damped = step
    print(f"STEP {turn} {level:.4f} {most} {size:.3f} {cut[0]:.3f} {cut[1]:.3f} {damped[0]:.3f} {damped[1]:.3f} {np.linalg.norm(whole @ cut):.2f} {np.linalg.norm(whole @ damped):.2f} {np.linalg.norm(whole @ step):.2f}", file=sys.stderr, flush=True)
    return damped if DAMPED[0] else cut


_source = textwrap.dedent(inspect.getsource(effect_law.Update.take))
if _source.count(textwrap.dedent(LINE)) != 1:
    raise RuntimeError("the step isn't where it was")
_made_take: dict = {}
exec(_source.replace(LINE[4:], "    self.numbers = self.numbers + _shortened(step, whole, self.turn, self.centre[1])\n"), vars(effect_law) | {"_shortened": _shortened}, _made_take)
effect_law.Update.take = _made_take["take"]

# ---- What a law expects of each record, and the draws of each person's score

EXPECTED: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
"""By the number of people that a trait was learned from: its records, as rows of the store, and what its law expects of each one's effect, as variance of the trait beyond the covariates, and
each start's chance that it acts [starts, records]."""
DEVIATIONS: list[np.ndarray] = []
_fitted, _models, _range = stage2_wiring.fit_from_samples, fit_model.fit_models, artifact.range_of


def _watched(gaussian, statistics, own, places, law, columns, scale, **named):
    held, given = [], named.pop("given", None)

    def told(*arguments):
        held.append(given(*arguments))
        return held[-1]

    fitted = _fitted(gaussian, statistics, own, places, law, columns, scale, given=None if given is None else told, **named)
    people = int(np.ravel(np.asarray(gaussian.training_counts))[0])
    # The posterior's own line has the noise, too, but not whose fit it is.
    print(f"=== fit of {people} people: noise {float(np.ravel(fitted.noise_variance)[0]):.6g}", file=sys.stderr, flush=True)
    laws = held or [nodes_of(numbers, columns, scale) for numbers in fitted.hyperparameters[0].numbers]
    expected = np.mean([second_moment(one)[places] for one in laws], axis=0)
    EXPECTED[people] = np.asarray(statistics.active_rows)[places], expected, np.stack([one.acting[places] for one in laws])
    return fitted


def _seen(draws):
    DEVIATIONS.append(np.array(draws))  # [people, draws], each less the mean score; the caller changes them afterwards
    return _range(draws)


stage2_wiring.fit_from_samples, artifact.range_of = _watched, _seen


def law_from(chance: np.ndarray, variance: np.ndarray):
    """The law that drew the effects, as ``fit_models`` takes one: each record's ``chance`` to act and the ``variance`` of its effect per allele if it does."""
    numbers, held = np.array([0.0, 0.0, -20.0, -30.0, 1.0, 0.0]), np.clip(chance, 1e-12, 1.0 - 1e-12)
    odds = (np.log(held) - np.log1p(-held))[:, None]

    def law(rows, scales, left):
        return nodes_of(numbers, odds[rows], np.log(variance[rows]) + 2.0 * np.log(scales / simulate.CODES_PER_ALLELE) + np.log(np.maximum(left, TINY)))

    return law


# ---- The cohort


def drawn(cohort: Path, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """A trait from a law like the cohort's own, but drawn record by record: its law, its effects per allele of the dosage, and the people's values."""
    codes, records = np.load(cohort / "codes.npy"), np.load(cohort / "records.npz")
    covariates, frequency = np.load(cohort / "people.npz")["covariates"], records["frequency"]
    weight = simulate.causal_weight(records["kind"], records["in_exon"])
    low, high = 0.0, SIZE.records / weight.min()
    for _halving in range(200):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if -np.expm1(-middle * weight).sum() < SIZE.causal else (low, middle)
    chance = -np.expm1(-low * weight)
    variance = np.square(simulate.EFFECT_SCALE[records["kind"]]) * (2.0 * frequency * (1.0 - frequency)) ** simulate.FREQUENCY_POWER
    dosage = codes / float(simulate.CODES_PER_ALLELE)
    variance *= SIZE.heritability / np.sum(chance * variance * dosage.var(axis=1))
    effect = np.where(rng.random(chance.size) < chance, rng.normal(size=chance.size) * np.sqrt(variance), 0.0)
    genetic = effect @ (dosage - dosage.mean(axis=1, keepdims=True))
    trait = simulate.liability(genetic, covariates[:, 0], covariates[:, 1], SIZE.heritability, rng)
    return {"chance": chance, "variance": variance, "effect": effect, "trait": trait}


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


def rows(budget, laws: list[str], kind: str, seed: int, work: Path) -> list[dict]:
    simulate.simulate(SIZE, seed, work / "cohort")
    made_up = drawn(work / "cohort", np.random.default_rng([seed, 3]))
    added = add_imputed(work / "cohort", np.random.default_rng([seed, 2])) if kind == "imputed" else np.zeros(SIZE.records, dtype=bool)
    chance, variance, effect = np.zeros(added.size), np.ones(added.size), np.zeros(added.size)
    chance[~added], variance[~added], effect[~added] = made_up["chance"], made_up["variance"], made_up["effect"]
    run_commit.store(work / "cohort", work)
    people, codes = np.load(work / "cohort/people.npz"), np.load(work / "cohort/codes.npy")
    training, covariates, count = people["training"], people["covariates"], people["training"].size
    test, third = np.flatnonzero(~training), np.random.default_rng([seed, 1]).random(count) < 1 / 3
    who = {"all": training, "a third": training & third, "one sex": training & (covariates[:, 1] == 1.0)}
    learned = np.column_stack(list(who.values()))
    if len(set(learned.sum(axis=0))) < len(who):
        raise RuntimeError("two groups have as many people, and EXPECTED couldn't tell them apart")
    np.savez(
        work / "cohort.npz", research_ids=np.array([f"person{person}" for person in range(count)]), store_columns=np.arange(count), covariates=covariates,
        covariate_names=people["covariate_names"], covariate_columns=np.ones((len(who), covariates.shape[1]), dtype=bool),
        targets=np.where(learned, made_up["trait"][:, None], np.nan), training=learned, model_names=np.array(list(who)), trait_types=np.full(len(who), "quantitative"),
    )
    np.savez(work / "people.npz", sample_indices=test, covariates=covariates[test], covariate_names=people["covariate_names"])
    acting, beside, found = np.flatnonzero(effect), covariates[test], []
    parts = effect[acting, None] * codes[acting][:, test] / float(simulate.CODES_PER_ALLELE)  # each acting record's part of the people's genetic values
    for law in laws:
        LawColumns.at = _all if law == "all" else _own
        LawColumns.of = classmethod(_weighted if law == "weighted" else _of)
        fit_model.fit_models = partial(_models, laws=[law_from(chance, variance)] * len(who)) if law == "true" else _models
        law_learning.learn.__kwdefaults__["rounds"] = (3 if law == "long" else 1) * law_learning.ROUNDS
        DAMPED[0] = law == "damped"
        EXPECTED.clear()
        print(f"=== {kind}, seed {seed}, law {law}: {', '.join(f'{name} {own.sum()}' for name, own in who.items())}", file=sys.stderr, flush=True)
        DEVIATIONS.clear()
        model, scores = work / f"model_{law}", work / f"scores_{law}.npz"
        without = fit_model.write_model(work / "store", work / "cohort.npz", model, budget) | artifact.write_predictions(model, work / "store", work / "people.npz", scores, budget)
        if without:
            raise RuntimeError(f"no fit or no score: seed {seed}, {law}: {without}")
        made, saved = np.load(scores), artifact.load_model(model)
        said = [np.square(draws).mean(axis=1) for draws in DEVIATIONS]
        for column, name in enumerate(who):
            one, whole = saved.scoring[column], made["genetic_variance"][:, column]
            if one.missing_variance:
                raise RuntimeError("the people's records lack some of the model's")
            mine, = (place for place, own in enumerate(said) if np.allclose(own, whole, rtol=1e-3))
            draws = judge.beyond(beside, DEVIATIONS[mine])
            low, high = _range(draws)
            in_fit, expected, acts = EXPECTED[int(learned[:, column].sum())]
            inside = np.isin(acting, in_fit)
            truth, score = judge.beyond(beside, parts[inside].sum(axis=0)), judge.beyond(beside, made["genetic_mean"][:, column])
            r2, slope = judge.accuracy(truth, score)
            standard = (codes[one.store_rows][:, test] - 127.0 - one.signed_means[:, None]) / one.signed_scales[:, None]
            reach = np.square(standard).mean(axis=1) * one.posterior_draws.tile(0, one.store_rows.size).var(axis=1)
            error = truth - score
            found.append(dict(zip(COLUMNS, (
                kind, seed, law, name, int(learned[:, column].sum()), int(made["converged"][column]), r2, slope, np.square(error).mean(), np.square(draws).mean(), whole.mean(),
                np.mean((low <= error) & (error <= high)), np.mean(high - low), np.square(judge.beyond(beside, parts[~inside].sum(axis=0))).mean(),
                expected[~added[in_fit]].sum(), expected[added[in_fit]].sum(), reach[added[one.store_rows]].sum() / reach.sum(), truth.var(),
                acts[0, ~added[in_fit]].sum(), acts[-1, ~added[in_fit]].sum(),
            ))))
    return found


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", type=int, nargs=2, required=True, metavar=("FIRST", "END"))
    parser.add_argument("--records", choices=("ordinary", "imputed"), nargs="+", default=["ordinary", "imputed"])
    parser.add_argument("--laws", choices=("true", "own", "all", "weighted", "long", "damped"), nargs="+", default=["true", "own", "all"])
    given = parser.parse_args()
    made_rows = partial(rows, detect_compute_budget(), given.laws)
    with open(given.out, "x") as out:
        print(*COLUMNS, sep="\t", file=out, flush=True)
        for kind, seed in [(kind, seed) for seed in range(*given.seeds) for kind in given.records]:
            with tempfile.TemporaryDirectory(prefix="true_law_") as place:
                for row in made_rows(kind, seed, Path(place)):
                    print(*(f"{value:.6g}" if isinstance(value, float) else value for value in row.values()), sep="\t", file=out, flush=True)
