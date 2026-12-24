"""What the package promises, on made-up people whose effects are known: the whole way, from the files of a cohort to the scores of people who weren't in it.

One fit of seven traits of the same 1,000 people, a quarter of them held out:
- three measured traits in which every variant acts a little. Under normal effects the best possible score is a formula (``_exact``), and the package, which has to
  learn the law of the effects, is compared with it
- ``missing``, one more of these that a third of the people have no value of, with a covariate that no other trait has. Nobody who has a value carries the variant ``RARE``
- ``strong``, a measured trait that five unlinked deletions make
- ``luck``, a measured trait that no variant makes
- ``disease``, a yes/no trait that the five deletions make too, which three people in ten have

In the first four every variant's effect has the same variance per standard deviation, far from what is published for real traits: the hard case for a law that begins at the published slope. A second fit has the same four with
effects that go with frequency as those of real traits do (``PUBLISHED``), under the same limits.
"""
from __future__ import annotations

import signal
import subprocess
import sys
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pytest

from benchmarks.run_commit import made_up_alleles
from sv_pgs.artifact import FittedModel, Prediction, load_model, predict
from sv_pgs.code_arrays import code_sums
from sv_pgs.config import TraitType, VariantClass
from sv_pgs.copy_number import allele_count_decode
from sv_pgs.dosage_store import VARIANT_CLASSES, DosageStore, VariantTable, encode_dosage_milli, write_dosage_store
from sv_pgs.fast_scoring import SIGNED_CODE_OFFSET
from sv_pgs.fit_model import write_model
from tests.budgets import cpu_budget
from tests.stage0_support import mosaic_codes

PEOPLE, LEARN = 1000, 750
LINKED, DELETIONS = 240, 20
ACTING = LINKED + np.array([2, 6, 9, 13, 17])
RARE = LINKED + DELETIONS
SMALL = ("height", "weight", "glucose", "missing")
PUBLISHED = {f"{trait}, by frequency": float(power) for trait, power in zip(SMALL, np.random.default_rng([20, 1]).normal(-0.5, 0.15, 4))}
"""The power of Var(genotype) that the variance of an effect per allele goes with: -.35 (Schoech et al. 2019) and -.58 (Zeng et al. 2021) are the means over real traits. In ``SMALL`` it is -1."""
MEASURED = (*SMALL, "strong", "luck")
TRAITS = (*MEASURED, "disease")
NINE_IN_TEN = 1.6449  # standard deviations of a normal law to each side

# ``sv-pgs fit`` in a process that is killed as soon as its fits have been saved so many times; it saves whenever it may.
_KILLED = """
import os, signal, sys
from sv_pgs import fit_journal
from sv_pgs.fit_model import write_model
from tests.budgets import cpu_budget

store, cohort, model, left = *sys.argv[1:4], [int(sys.argv[4])]
save = fit_journal.Journal._write

def saving(*arguments):
    save(*arguments)
    left[0] -= 1
    if not left[0]:
        os.kill(os.getpid(), signal.SIGKILL)

fit_journal.Journal._write = saving
fit_journal.Journal._is_time = lambda journal: True
write_model(store, cohort, model, cpu_budget())
"""


@dataclass(frozen=True)
class People:
    """The files, what made the traits, and the fit of all of them."""

    folder: Path
    columns: np.ndarray  # everybody's variants, in standard deviations of those who are learned from
    effects: dict[str, np.ndarray]  # of a standard deviation
    values: dict[str, np.ndarray]
    learned: dict[str, np.ndarray]  # whom each trait is learned from
    covariates: np.ndarray  # everybody's age, and the clinic at which ``missing`` was measured
    sizes: dict[str, np.ndarray]  # how large each variant's effect of a standard deviation is expected to be beside the others', for the traits of small effects

    def cohort(self, name: str, traits: tuple[str, ...]) -> Path:
        """The file that asks for these traits."""
        training = np.column_stack([self.learned[trait] for trait in traits])
        np.savez(
            self.folder / name, research_ids=np.array([f"person{person}" for person in range(PEOPLE)]), store_columns=np.arange(PEOPLE), covariates=self.covariates,
            covariate_names=np.array(["age", "clinic"]), covariate_columns=np.array([[True, trait.startswith("missing")] for trait in traits]), training=training, model_names=np.array(traits),
            targets=np.where(training, np.column_stack([self.values[trait] for trait in traits]), np.nan),
            trait_types=np.array([(TraitType.BINARY if trait == "disease" else TraitType.QUANTITATIVE).value for trait in traits]),
        )
        return self.folder / name

    def fitted(self, name: str, traits: tuple[str, ...]) -> FittedModel:
        assert write_model(self.folder / "store", self.cohort(f"{name}.npz", traits), self.folder / name, cpu_budget()) == {}
        return load_model(self.folder / name)

    @cached_property
    def together(self) -> FittedModel:
        return self.fitted("together", TRAITS)

    @cached_property
    def by_frequency(self) -> FittedModel:
        return self.fitted("by_frequency", tuple(PUBLISHED))

    def seen_by(self, model: FittedModel) -> Prediction:
        """The people held out, as the model sees them."""
        return predict(model, DosageStore.open(self.folder / "store"), np.arange(LEARN, PEOPLE), self.covariates[LEARN:], cpu_budget())

    @cached_property
    def predicted(self) -> Prediction:
        return self.seen_by(self.together)

    def genetic(self, trait: str) -> np.ndarray:
        """The true genetic values of the people held out."""
        return self.columns[LEARN:] @ self.effects[trait]

    def effects_found(self, trait: str) -> tuple[np.ndarray, np.ndarray]:
        """Each variant's effect in the model and its variance there; a variant that the model leaves out has none."""
        model = self.by_frequency if trait in PUBLISHED else self.together
        scoring, means, variances = model.scoring[model.model_names.index(trait)], np.zeros(self.columns.shape[1]), np.zeros(self.columns.shape[1])
        means[scoring.store_rows], variances[scoring.store_rows] = scoring.coefficients, scoring.posterior_draws.variance
        return means, variances


@pytest.fixture(scope="module")
def people(tmp_path_factory: pytest.TempPathFactory) -> People:
    folder, generator = tmp_path_factory.mktemp("people"), np.random.default_rng(20)
    unlinked = encode_dosage_milli(1000 * generator.binomial(2, generator.uniform(0.1, 0.5, DELETIONS)[:, None], (DELETIONS, PEOPLE)))
    rare = encode_dosage_milli(1000 * (np.arange(PEOPLE) % 100 == 50)[None])  # ten people, one copy each
    codes = np.concatenate([mosaic_codes(generator, PEOPLE, LINKED, founders=40), unlinked, rare])
    records, deletion = codes.shape[0], np.arange(codes.shape[0]) >= LINKED
    length = np.where(deletion, generator.integers(50, 5000, records), 1)
    names, (codes_per_unit, value_origin), (sum_code, sum_code2) = [f"variant{record}".encode() for record in range(records)], allele_count_decode(records), code_sums(codes)
    table = VariantTable(
        chromosome=np.full(records, 22, dtype=np.int8), position=20_000_000 + 10_000 * np.arange(records), genetic_position_cm=0.01 * np.arange(records),
        ref_length=np.where(deletion, length + 1, 1).astype(np.int32), alt_length=np.ones(records, dtype=np.int32),
        variant_class=np.where(deletion, VARIANT_CLASSES.index(VariantClass.DELETION), VARIANT_CLASSES.index(VariantClass.SNV)).astype(np.uint8),
        codes_per_unit=codes_per_unit, value_origin=value_origin, group_first=np.arange(records), sum_code=sum_code, sum_code2=sum_code2,
        annotations={"sv_length": length.astype(float), "quality": np.ones(records)}, annotation_legends={},
        id_bytes=np.frombuffer(b"".join(names), dtype=np.uint8), id_offsets=np.cumsum([0, *map(len, names)]),
    )
    write_dosage_store(folder / "store", PEOPLE, table, made_up_alleles(table), [codes], genome_build="made-up", codec="zstd")
    dosages = codes.T.astype(np.float64)
    spread = dosages[:LEARN].std(axis=0)
    columns = (dosages - dosages[:LEARN].mean(axis=0)) / np.where(spread > 0.0, spread, np.inf)
    age, clinic, learned = generator.standard_normal(PEOPLE), generator.random(PEOPLE) < 0.4, np.arange(PEOPLE) < LEARN
    effects = {trait: generator.standard_normal(records) for trait in SMALL}
    effects["strong"], effects["luck"] = np.zeros((2, records))
    effects["strong"][ACTING] = [0.4, -0.35, 0.3, -0.3, 0.25]
    # Half of a trait of many small effects is genetic.
    effects = {trait: own * np.sqrt(0.5) / (columns @ own).std() if trait in SMALL else own for trait, own in effects.items()}
    values = {trait: columns @ own + 0.3 * age + np.sqrt(0.5) * generator.standard_normal(PEOPLE) for trait, own in effects.items()}
    values["missing"] += 0.5 * clinic
    # The same people, draws and noise, but a rare variant has more of an effect per allele and less of one per standard deviation. One that nobody carries has none.
    sizes = dict.fromkeys(SMALL, np.ones(records)) | {trait: spread ** (1.0 + power) for trait, power in PUBLISHED.items()}
    for trait, like in zip(PUBLISHED, SMALL):
        own = effects[like] * sizes[trait]
        effects[trait] = own * np.sqrt(0.5) / (columns @ own).std()
        values[trait] = values[like] + columns @ (effects[trait] - effects[like])
    effects["disease"], liability = effects["strong"], columns @ effects["strong"] + 0.3 * age + np.sqrt(0.5) * generator.standard_normal(PEOPLE)
    values["disease"] = (liability > np.quantile(liability, 0.7)).astype(np.float64)
    missing = learned & (generator.random(PEOPLE) > 1.0 / 3.0) & (columns[:, RARE] <= 0.0)
    learned_from = {trait: missing if trait.startswith("missing") else learned for trait in effects}
    return People(folder, columns, effects, values, learned_from, np.column_stack([age, clinic]), sizes)


def _exact(people: People, trait: str) -> np.ndarray:
    """Each variant's exact posterior mean effect for one who knows that all effects are normal, how large they are, how that goes with frequency and how much is noise."""
    learned, sizes = people.learned[trait], people.sizes[trait]
    variance = np.mean(np.square(people.effects[trait][sizes > 0.0] / sizes[sizes > 0.0]))
    covariates = np.linalg.qr(np.column_stack([np.ones(PEOPLE), people.covariates[:, : 1 + trait.startswith("missing")]])[learned])[0]
    columns = people.columns[learned] * sizes
    columns = columns - covariates @ (covariates.T @ columns)
    return sizes * (columns.T @ np.linalg.solve(columns @ columns.T + 0.5 / variance * np.eye(columns.shape[0]), people.values[trait][learned]))


def _r2(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.corrcoef(first, second)[0, 1] ** 2)


def _same_to_the_last_bit(found: FittedModel, expected: FittedModel, trait: str) -> None:
    own, other = (model.scoring[model.model_names.index(trait)] for model in (found, expected))
    for name in ("store_rows", "signed_means", "signed_scales", "coefficients", "alpha", "covariate_draws", "covariate_spread", "predictive_intercept_shift", "genetic_variance"):
        np.testing.assert_array_equal(getattr(own, name), getattr(other, name), err_msg=f"{trait}: {name}")
    drawn = other.posterior_draws.arrays()
    for name, values in own.posterior_draws.arrays().items():
        np.testing.assert_array_equal(values, drawn[name], err_msg=f"{trait}: its draws' {name}")
    assert found.noise_variance[found.model_names.index(trait)] == expected.noise_variance[expected.model_names.index(trait)]


@pytest.mark.parametrize("trait", [*SMALL, *PUBLISHED])
def test_new_people_get_nearly_the_best_possible_score(people: People, trait: str) -> None:
    of_all = people.seen_by(people.by_frequency) if trait in PUBLISHED else people.predicted
    score, best = of_all.genetic.means[:, (tuple(PUBLISHED) if trait in PUBLISHED else TRAITS).index(trait)], people.columns[LEARN:] @ _exact(people, trait)
    assert _r2(score, best) > 0.95
    # ``missing`` is learned from two thirds of the others' people, and chance made these a hard draw for it: .044 to .046 are lost under each of three ways to learn the law, and at most .03 in 17 other draws of everybody.
    assert _r2(score, people.genetic(trait)) > _r2(best, people.genetic(trait)) - (0.05 if trait == "missing" else 0.03)


@pytest.mark.parametrize("trait", [*SMALL, *PUBLISHED])
def test_many_small_effects_are_those_of_the_exact_formula(people: People, trait: str) -> None:
    found, exact = people.effects_found(trait)[0], _exact(people, trait)
    assert _r2(found, exact) > 0.9 and found @ exact / (exact @ exact) == pytest.approx(1.0, abs=0.15)


def test_the_deletions_that_make_a_trait_are_found_with_their_effects(people: People) -> None:
    means, variances = people.effects_found("strong")
    true, silent = people.effects["strong"], np.ones(means.size, dtype=bool)
    silent[ACTING] = False
    assert np.all(np.abs(means[ACTING] - true[ACTING]) < 4.0 * np.sqrt(variances[ACTING])) and np.all(np.sqrt(variances[ACTING]) < 0.05)
    assert np.sum(np.square(means[silent])) < 0.02 * np.sum(np.square(true))


def test_a_trait_that_no_variant_makes_gets_next_to_no_score(people: People) -> None:
    score = people.predicted.genetic.means[:, TRAITS.index("luck")]
    assert np.mean(np.square(score)) < 0.02 * np.var(people.values["luck"][LEARN:])


@pytest.mark.parametrize("trait", ["height", "missing"])
def test_the_covariates_of_every_draw_are_what_its_effects_leave_to_them(people: People, trait: str) -> None:
    """The model's mean and each of its draws: least squares of the trait less the genetic values on a constant and the trait's own covariates."""
    scoring, learned = people.together.scoring[TRAITS.index(trait)], people.learned[trait]
    codes = DosageStore.open(people.folder / "store").read_codes(0, people.columns.shape[1])[scoring.store_rows][:, learned].astype(np.float64) - SIGNED_CODE_OFFSET
    columns = (codes - scoring.signed_means[:, None]) / scoring.signed_scales[:, None]
    effects = np.column_stack([scoring.coefficients, scoring.posterior_draws.tile(0, scoring.store_rows.size)])
    own = 1 + (trait == "missing")
    covariates = np.column_stack([np.ones(PEOPLE), people.covariates[:, :own]])[learned]
    expected = np.linalg.lstsq(covariates, people.values[trait][learned, None] - columns.T @ effects, rcond=None)[0]
    found = np.column_stack([scoring.alpha, scoring.covariate_draws])
    np.testing.assert_allclose(found[: 1 + own], expected, rtol=1e-6, atol=1e-8)
    assert not found[1 + own :].any()


def test_a_diseases_chances_are_as_high_as_its_cases_are_many_and_tell_people_apart(people: People) -> None:
    chance, cases = people.predicted.predictive_mean[:, TRAITS.index("disease")], people.values["disease"][LEARN:]
    assert abs(chance.mean() - cases.mean()) < 3.0 * np.sqrt(np.mean(chance * (1.0 - chance)) / cases.size)
    of_all = people.values["disease"][:LEARN].mean()
    loss, without = (-np.mean(np.where(cases == 1.0, np.log(told), np.log1p(-told))) for told in (chance, np.full(cases.size, of_all)))
    assert loss < without - 0.1
    assert _r2(people.predicted.genetic.means[:, TRAITS.index("disease")], people.genetic("disease")) > 0.8


def test_nine_people_in_ten_lie_inside_the_ranges_they_are_given(people: People) -> None:
    measured = [TRAITS.index(trait) for trait in MEASURED]
    genetic = np.column_stack([people.genetic(TRAITS[trait]) for trait in measured])
    values = np.column_stack([people.values[TRAITS[trait]][LEARN:] for trait in measured])
    predicted = people.predicted
    low, high = predicted.genetic_range[:, :, measured]
    of_scores = (low < genetic) & (genetic < high)
    of_values = np.abs(values - predicted.predictive_mean[:, measured]) < NINE_IN_TEN * np.sqrt(predicted.predictive_variance[:, measured])
    # The people of a trait share its effects, so a trait's share inside swings more than their number says.
    assert 0.8 < of_scores.mean() < 0.97, of_scores.mean(axis=0)
    assert 0.86 < of_values.mean() < 0.94, of_values.mean(axis=0)


def test_a_trait_beside_others_is_to_the_last_bit_the_one_whose_own_fit_is_killed_twice_and_goes_on(people: People) -> None:
    """``missing`` and the disease by themselves, in processes that end in the middle, against the undisturbed fit of all traits. Were they apart, the pair's undisturbed fit would tell whether the
    traits beside them or the stops did it."""
    pair, folder, again = ("disease", "missing"), people.folder, people.folder / "killed"
    cohort = people.cohort("pair.npz", pair)
    for saves in (10, 40):
        ended = subprocess.run([sys.executable, "-c", _KILLED, folder / "store", cohort, again, str(saves)], cwd=Path(__file__).parents[1], capture_output=True, text=True)
        assert ended.returncode == -signal.SIGKILL and not again.exists(), ended.stderr[-2000:]
    assert write_model(folder / "store", cohort, again, cpu_budget()) == {}
    alone = load_model(again)
    assert [RARE in alone.scoring[place].store_rows for place in range(2)] == [True, False]
    for trait in pair:
        _same_to_the_last_bit(people.together, alone, trait)
