"""What ``sv-pgs fit --published-score`` gains for a measured trait, and how much better it looks if people were in the study behind the score, on made-up traits whose genetic values are known.

    python -m benchmarks.published_gain cohort FOLDER             the people and their genotypes, a store
    python -m benchmarks.published_gain fit FOLDER FIRST STOP     the fits of these traits; prints a line for each measure

How well a score does depends on how many people there are for each independent piece of the genome. So this is a tenth of a genome, ``MEGABASES``, with a tenth of the people: ``STUDY`` in the published study
and ``OWN`` in the fit stand for 100,000 and 10,000 on a whole one, and 1,180 acting records for the 11,800 that a measured trait has there. The heritability is that of the whole, .5. What doesn't scale is
the error of the score's weight, which is larger here than with ten times the people.

The study is one of the same trait in other people of the same ancestries, so its score fits as well as one can. It is this package's own fit of the common small variants, the others left out, as published
scores leave them out. Its effects then go into the fit as ``score_files.read_score`` would hand them over. In a second study a tenth of ``OWN`` took the places of as many others.

``r2`` is with the true genetic value and ``r2_trait`` with the trait, both beyond the covariates, among ``NEW`` people whom no fit and no study has seen. ``r2_in_study`` is with the trait among the study's own
people, whom the fit hasn't seen: the accuracy that is measured if everybody held out was in the study. ``r2_tenth``: the same if a tenth of those held out was. ``covered``: how many of the new people have
their true value within the fit's 90 % range."""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from benchmarks import run_commit
from benchmarks.judge import accuracy, beyond, score_beyond
from benchmarks.simulate import Size, other_traits, simulate
from sv_pgs.artifact import FittedModel, predict
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.config import TraitType
from sv_pgs.dosage_store import CODES_PER_DOSAGE, DosageStore
from sv_pgs.fit_model import FitRequest, fit
from sv_pgs.published_parts import parts_of
from sv_pgs.score_files import PublishedScore
from sv_pgs.stage2_wiring import store_log_reliability

SEED = 20261218
STUDY, OWN, NEW, OVERLAP = 10_000, 1_000, 2_000, 100
MEGABASES, TRAITS = 300, 10
SIZE = Size(training=STUDY + OWN, test=NEW, records=400_000, chromosomes=20, megabases=MEGABASES / 20, causal=1_180, heritability=0.5)
COMMON, SMALL = 0.01, 3
"""The least frequency of a published variant, and the first class of ``simulate.CLASSES`` that is no single letter or short indel."""


def cohort(folder: Path) -> None:
    simulate(SIZE, SEED, folder / "people")
    other_traits(folder / "people", folder / "traits", TRAITS, None, SEED)
    run_commit.store(folder / "people", folder)


def fitted(store: DosageStore, covariates: np.ndarray, values: np.ndarray, people: np.ndarray, seed: int, offset: np.ndarray | None = None, published: tuple[PublishedScore, ...] = ()) -> FittedModel:
    """The package's fit of the trait on these ``people``."""
    people = np.sort(people)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        model = fit(FitRequest(
            store=store, store_columns=people, covariates=covariates[people], covariate_names=tuple(f"covariate{number}" for number in range(covariates.shape[1])),
            covariate_columns=np.ones((1, covariates.shape[1]), dtype=bool), targets=values[people, None], training=np.ones((people.size, 1), dtype=bool), model_names=("trait",),
            trait_types=(TraitType.QUANTITATIVE,), research_ids=tuple(map(str, people.tolist())), log_variance_offset=offset, budget=detect_compute_budget(), work_dir=Path(folder), seed=seed,
            published=published,
        ))
    assert model is not None and not model.failed, model
    return model


def study(folder: Path, store: DosageStore, covariates: np.ndarray, values: np.ndarray, people: np.ndarray, name: str, seed: int) -> PublishedScore:
    """The score that a study of these ``people`` publishes. It is kept, for a run that goes on."""
    kept = folder / f"{name}.npz"
    if not kept.exists():
        records = np.load(folder / "people" / "records.npz")
        published = (np.minimum(records["frequency"], 1.0 - records["frequency"]) >= COMMON) & (records["kind"] < SMALL)
        own, = fitted(store, covariates, values, people, seed, np.where(published, store_log_reliability(store), -np.inf)).scoring
        with open(folder / f".{name}.npz", "wb") as file:
            np.savez(file, rows=own.store_rows, effects=own.coefficients / own.signed_scales * CODES_PER_DOSAGE)
        (folder / f".{name}.npz").rename(kept)
    found = np.load(kept)
    return PublishedScore(name=name, digest=name, rows=found["rows"], effects=found["effects"], listed=found["rows"].size, not_per_copy=0, without_other=0, carried=1.0)


def pooled(groups: list[tuple[float, np.ndarray, np.ndarray]]) -> float:
    """The squared correlation of trait and score where each group [its share, the trait, the score] has that share of the people."""
    shares = np.concatenate([np.full(trait.size, share / trait.size) for share, trait, _score in groups])
    both = np.stack([np.concatenate([group[which] for group in groups]) for which in (1, 2)])
    both = both - (both @ shares)[:, None]
    (one, along), (_along, other) = (both * shares) @ both.T
    return float(along**2 / (one * other))


def traits(folder: Path, first: int, stop: int) -> None:
    covariates, given = np.load(folder / "people" / "people.npz")["covariates"], np.load(folder / "traits" / "traits.npz")
    everybody = np.arange(covariates.shape[0])
    of_study, own, new = np.split(everybody, [STUDY, STUDY + OWN])
    # Those of the second study: a tenth of the fit's people is in it, in place of others.
    with_own, unseen = np.concatenate([own[:OVERLAP], of_study[OVERLAP:]]), of_study[OVERLAP:]
    with DosageStore.open(folder / "store") as store:
        for draw in range(first, stop):
            values, genetic = given[f"trait{draw}"], given[f"genetic_trait{draw}"]
            truth, trait, trait_unseen = (beyond(covariates[people], one[people]) for one, people in ((genetic, new), (values, new), (values, unseen)))

            def told(method: str, score: np.ndarray, **more: object) -> None:
                here, there = score_beyond(covariates[new], score[new]), score_beyond(covariates[unseen], score[unseen])
                r2, slope = accuracy(truth, here)
                row = {"trait": draw, "method": method, "r2": r2, "slope": slope, "r2_trait": accuracy(trait, here)[0], "r2_in_study": accuracy(trait_unseen, there)[0],
                       "r2_tenth": pooled([(1.0 - OVERLAP / OWN, trait, here), (OVERLAP / OWN, trait_unseen, there)])}
                print("ROW", json.dumps({name: round(value, 5) if isinstance(value, float) else value for name, value in (row | more).items()}), flush=True)

            asked: list[tuple[str, PublishedScore | None]] = [("own people alone", None)]
            for name, people in (("the score", of_study), ("the score, a tenth of the people in its study", with_own)):
                began = time.perf_counter()
                score = study(folder, store, covariates, values, people, f"study{draw}_{'other' if people is of_study else 'overlapping'}", draw)
                part, = parts_of([score], store, everybody, detect_compute_budget())
                told(f"{name}, without a fit", part.values, seconds=time.perf_counter() - began)
                asked.append((f"own people and {name}", score))
            for method, score in asked:
                began = time.perf_counter()
                model = fitted(store, covariates, values, own, draw, published=() if score is None else (score,))
                seconds = time.perf_counter() - began
                found = predict(model, store, everybody, covariates, detect_compute_budget())
                means = found.genetic.means[:, 0]
                low, high = found.genetic_range[:, new, 0] - means[new]
                missed = truth - score_beyond(covariates[new], means[new])
                weights = {} if score is None else {name: float(model.certificate[f"published_{name}"][0, 0]) for name in ("weight", "error")}
                told(method, means, covered=float(np.mean((low <= missed) & (missed <= high))) if np.isfinite(low).all() else None, settled=bool(model.converged[0]), seconds=seconds, **weights)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    asked = parser.add_subparsers(dest="asked", required=True)
    makes, fits = asked.add_parser("cohort"), asked.add_parser("fit")
    for one in (makes, fits):
        one.add_argument("folder", type=Path)
    fits.add_argument("first", type=int)
    fits.add_argument("stop", type=int)
    given = parser.parse_args()
    if given.asked == "cohort":
        cohort(given.folder)
    else:
        traits(given.folder, given.first, given.stop)


if __name__ == "__main__":
    main()
