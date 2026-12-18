"""A fit that is stopped goes on where it was (``sv_pgs.fit_journal``) and ends as one that never was, to the bit."""
from __future__ import annotations

import contextlib
import dataclasses
import functools
import gc
import hashlib
import itertools
import json
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numba
import numpy as np
import pytest

from sv_pgs import fit_journal, law_learning, posterior_chains, stage2_wiring
from sv_pgs.config import TraitType
from sv_pgs.finished import Unit, discard
from sv_pgs.fit_journal import Journal, carried, keeping, kept, named, once, pause, recorded, tell
from sv_pgs.fit_model import fit
from sv_pgs.full_data_fit import _Component, fit_empirical_bayes
from sv_pgs.own_process import OwnProcess
from sv_pgs.saved_values import Laid, encode
from sv_pgs.side_by_side import side_by_side
from sv_pgs.trait_data import DualGaussian
from tests.stores import DRAWS, TRAINING, trait_problem, trait_request, trait_store
from tests.test_binary_streamed import _problem

FACTS = {"inputs": "these"}
EVERY = 7
"""A stop at each place in turn takes minutes. With this one the stops fall into every part of a fit."""


class _Stop(BaseException):
    """The machine is taken away."""


def _bits(value: Any) -> str:
    """Every number of it to the bit, an array's as a digest: where two differ, pytest compares the texts letter by letter, and with the arrays in full that took an hour."""
    return json.dumps(encode(value, lambda array: [array.dtype.str, array.shape, hashlib.sha256(array.tobytes()).hexdigest()]), indent=1)


def stopped_at_every_save(folder: Path, run: Callable[[], Any], monkeypatch: pytest.MonkeyPatch, every: int = 1) -> tuple[Any, int]:
    """What ``run`` returns that writes its journal wherever it may, is stopped after ``every`` so many of these and begun again; and how often it was stopped."""
    save, saves, stops = Journal.save, 0, 0

    def stopping(journal: Journal, waits: bool = False) -> None:
        nonlocal saves
        save(journal, waits=True)
        saves += 1
        if saves % every == 0:
            raise _Stop

    with monkeypatch.context() as patched:
        patched.setattr(Journal, "_is_time", lambda _journal: True)
        patched.setattr(Journal, "save", stopping)
        while True:
            try:
                with keeping(folder, FACTS):
                    return run(), stops
            except _Stop:
                stops += 1
                gc.collect()


def _large(values: np.ndarray) -> _Component:
    return _Component(shift=values, omega=values, image=values, elbo=0.0, mean_move=0.0, noise_gain=0.0, noise=0.0, effective=0.0)


class _Counter:
    """What a calculation changes besides its answer."""

    def __init__(self) -> None:
        self.count, self.noted = 0, []
        named(self)

    def note(self, number: int) -> None:
        self.noted.append(number)

    def journal_state(self) -> tuple[int, list[int]]:
        return self.count, self.noted

    def journal_take(self, state: tuple[int, list[int]]) -> None:
        self.count, self.noted = state

    def journal_running(self) -> None:
        return None


def test_a_stopped_calculation_goes_on_with_the_answers_it_had(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Answers within answers, one that is an error, what they do besides, and large values made, held and let go: each is calculated once however often the course is stopped."""
    made: list[str] = []

    def course() -> tuple[Any, ...]:
        counter = _Counter()

        @recorded
        def noting(number: int) -> int:
            made.append(f"noting{number}")
            tell(counter, "note", number)
            return number**2

        def step(number: int) -> float:
            def sweep() -> float:
                made.append(f"sweep{number}")
                return 1.0 / (number + 3)

            total = 0.0
            for _again in range(2):
                total += once("sweep", sweep)
                counter.count += 1  # out here: a course that goes on is given the sweep's answer alone
            pause()
            if number == 2:
                raise FloatingPointError("no such step")
            squared = noting(number)
            pause()
            return total + squared

        totals, large = [], None
        for number in range(4):
            try:
                totals.append(once("step", lambda: step(number), owner=counter))
            except FloatingPointError as error:
                totals.append(str(error))
            large = kept(lambda: _large(np.full(3, float(counter.count))))
            pause()
        last = once("last", lambda: (large, np.float32(0.1), {"found": (True, None)}), keeps=True)
        return totals, last[0].image, last[1:], counter.count, counter.noted

    expected, calculated = course(), sorted(made)
    made.clear()
    found, stops = stopped_at_every_save(tmp_path, course, monkeypatch)
    assert _bits(found) == _bits(expected) and stops == 12
    assert sorted(made) == calculated


def _asking(ask: Callable[[int], int]) -> tuple[list[Any], list[int]]:
    counter, found = _Counter(), []

    def step(number: int) -> np.ndarray:
        tell(counter, "note", number)
        if number == 2:
            raise FloatingPointError("no such step")
        return np.full(2, 1.0 / (ask(number + 10) + 3))

    for number in range(4):
        try:
            found.append(once("step", lambda: step(number), whole=True))
        except FloatingPointError as error:
            found.append(str(error))
        found.append(ask(number))
        pause()
    return found, counter.noted


def test_a_calculation_in_another_process_goes_on_as_well(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Its answers and what it asks for here are in one order, and each side has back what was done to its own values."""
    made: list[int] = []

    def course() -> tuple[Any, ...]:
        counter, process = _Counter(), OwnProcess(lambda: 1)

        @recorded
        def asked(number: int) -> int:
            made.append(number)
            tell(counter, "note", number)
            return number**2

        function, arguments = carried(_asking, (asked,))
        try:
            return process.call(function, *arguments), counter.noted
        finally:
            process.close()

    expected, calculated = course(), sorted(made)
    made.clear()
    found, stops = stopped_at_every_save(tmp_path, course, monkeypatch)
    assert _bits(found) == _bits(expected) and stops == 4
    assert sorted(made) == calculated == [0, 1, 2, 3, 10, 11, 13]


def test_a_newer_save_that_did_not_come_back_whole_is_passed_over_and_goes(tmp_path: Path) -> None:
    made: list[int] = []

    def answer(number: int) -> _Component:
        made.append(number)
        return _large(np.full(2, float(number)))

    def course(length: int) -> None:
        with keeping(tmp_path, FACTS):
            for number in range(length):
                once("answer", functools.partial(answer, number), keeps=True)

    course(2)
    for name, held in (("course5", [9]), ("held7", [])):
        with Unit(tmp_path / name, FACTS).make(held=held):
            pass
    course(3)
    course(4)
    assert made == [0, 1, 2, 3]
    assert sorted(place.name for place in tmp_path.iterdir()) == ["course4", "held0", "held1", "held2", "held3"]


class _Written:
    """The writing of saves, which waits at each file until it ``may`` go on, and raises ``error`` in place of the one with the number ``fails``."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, fails: int | None = None, error: BaseException | None = None) -> None:
        self.may, self.begun, self.count, self._fails, self._error, self._write = threading.Event(), threading.Event(), 0, fails, error, Laid.write
        monkeypatch.setattr(Laid, "write", lambda laid, folder: self.write(laid, folder))

    def write(self, laid: Laid, folder: Path) -> None:
        self.begun.set()
        assert self.may.wait(60)
        self.count += 1
        if self._error is not None and self.count - 1 == self._fails:
            (folder / "half").write_bytes(b"half")
            raise self._error
        self._write(laid, folder)


def test_a_fit_goes_on_while_its_save_is_written_and_the_save_is_what_it_was_then(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Also where a kept value changes afterwards, as what a learner leaves does."""
    written = _Written(monkeypatch)
    with keeping(tmp_path, FACTS):
        large = once("answer", lambda: _large(np.arange(5.0)), keeps=True)
        assert written.begun.wait(60)
        large.image[:] = -1.0
        assert once("next", lambda: 3) == 3 and not list(tmp_path.glob("course*"))
        written.may.set()
    with keeping(tmp_path, FACTS):
        np.testing.assert_array_equal(once("answer", lambda: None).image, np.arange(5.0))
        assert once("next", lambda: 4) == 4  # which came after the save


def test_a_save_that_has_to_be_does_not_wait_for_that_of_another_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """It is on the disk before its fit goes on, so what changes afterwards isn't in it."""
    may, begun, write = threading.Event(), threading.Event(), Laid.write

    def held_back(laid: Laid, folder: Path) -> None:
        if tmp_path / "first" in folder.parents:
            begun.set()
            assert may.wait(60)
        write(laid, folder)

    monkeypatch.setattr(Laid, "write", held_back)
    with keeping(tmp_path / "first", FACTS):
        once("answer", lambda: _large(np.arange(5.0)), keeps=True)
        assert begun.wait(60)
        with keeping(tmp_path / "second", FACTS):
            large = once("answer", lambda: _large(np.arange(3.0)), keeps=True)
            assert list((tmp_path / "second").glob("course*")) and not list((tmp_path / "first").glob("course*"))
            large.image[:] = -1.0
        may.set()
    for name, count in (("first", 5), ("second", 3)):
        with keeping(tmp_path / name, FACTS):
            np.testing.assert_array_equal(once("answer", lambda: None).image, np.arange(float(count)))


def test_a_save_that_is_asked_for_comes_at_the_next_pause_and_once(tmp_path: Path) -> None:
    folder = tmp_path / "journal"
    with keeping(folder, FACTS):
        once("first", lambda: 1)
        pause()
        assert not list(folder.glob("course*"))
        fit_journal.save_soon()
        pause()
        once("second", lambda: 2)
        pause()
    assert [place.name for place in folder.glob("course*")] == ["course1"]


class _Reader(_Counter):
    """A calculation that can be saved while it reads."""

    journal_midway = True

    def journal_running(self) -> dict[str, np.ndarray]:
        return {"blocks": np.arange(self.count)}


def test_a_fit_stopped_within_its_first_calculation_says_that_it_goes_on(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Its save has no answer yet, only how far the read had come."""
    folder = tmp_path / "journal"

    def stopped() -> None:
        reader.count = 3
        fit_journal.save_soon()
        fit_journal.midway()()
        raise _Stop

    with contextlib.suppress(_Stop), keeping(folder, FACTS):
        reader = _Reader()
        once("read", stopped, owner=reader)
    assert fit_journal.AHEAD not in capsys.readouterr().err

    with keeping(folder, FACTS):
        blocks = once("read", lambda: fit_journal.arrived()["blocks"].tolist(), owner=_Reader())
    assert blocks == [0, 1, 2]
    said = capsys.readouterr().err
    assert "goes on after 0 answers" in said and said.count(fit_journal.AHEAD) == 1


@pytest.mark.parametrize("fails", range(6))
def test_a_stop_while_a_save_is_written_leaves_the_one_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fails: int) -> None:
    """In each of its files, and once all are there but those of the save before aren't gone."""
    made: list[int] = []

    def answer(number: int) -> _Component:
        made.append(number)
        return _large(np.full(2, float(number)))

    def course() -> list[float]:
        with keeping(tmp_path, FACTS):
            found = [once("answer", functools.partial(answer, number), keeps=True).image[0] for number in range(3)]
            fit_journal._CURRENT.get().save(waits=True)
            return found

    with monkeypatch.context() as patched:
        _Written(patched, fails, _Stop()).may.set()
        with pytest.raises(_Stop):
            course()
    before = len(made)
    assert course() == [0.0, 1.0, 2.0] and made[before:] == list(range(fails // 2, 3))
    with monkeypatch.context() as patched:

        def stopping(_place: Path) -> None:
            raise _Stop

        patched.setattr(fit_journal, "discard", stopping)
        with pytest.raises(_Stop), keeping(tmp_path, FACTS):
            for number in range(4):
                once("answer", functools.partial(answer, number), keeps=True)
            fit_journal._CURRENT.get().save(waits=True)
    assert len(list(tmp_path.glob("course*"))) == 2
    assert course() == [0.0, 1.0, 2.0] and made[-1] == 3


def test_a_save_that_cannot_be_written_ends_the_fit_at_its_next_pause(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _Written(monkeypatch, 0, OSError("no space left")).may.set()
    with pytest.raises(OSError, match="no space left"), keeping(tmp_path, FACTS):
        once("answer", lambda: 1, keeps=True)
        fit_journal._CURRENT.get()._writer.shutdown()
        pause()


def _measured(tmp_path: Path) -> Callable[[], Any]:
    problem = trait_problem(tmp_path, 7)
    return lambda: problem.fit(engine=_fit)


def _yes_or_no(tmp_path: Path) -> Callable[[], Any]:
    _store, _covariate, _labels, sites, statistics, prior, gaussian, _standardized, covariates = _problem(tmp_path, 8)
    training, targets, weights = (values[:, None] for values in (sites.training.astype(np.float64), sites.response, sites.weights))
    return lambda: _fit(
        gaussian=DualGaussian(source=gaussian.source, training=training, targets=targets, covariates=covariates, sample_weights=weights),
        statistics=statistics, prior=prior, draw_count=DRAWS, working_bytes=1 << 25, seed=13, sites=[sites],
    )


def _fit(**problem: Any) -> Any:
    fit = fit_empirical_bayes(**problem, mode_orders=3, orders_beside=2)
    found = fit.search([0])
    return dataclasses.replace(fit, search=None), dataclasses.replace(found, gaussian=None)


@pytest.mark.parametrize("problem", [_measured, _yes_or_no])
def test_a_fit_stopped_wherever_it_can_go_on_is_the_fit_that_never_was(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: Callable) -> None:
    (tmp_path / "problem").mkdir()
    run = problem(tmp_path / "problem")
    expected = run()
    found, stops = stopped_at_every_save(tmp_path / "journal", run, monkeypatch, every=EVERY)
    assert stops > 5 and _bits(found) == _bits(expected)


def test_a_trait_whose_law_is_learned_goes_on_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The whole program, with the journal in its own folder: stopped among the rounds that learn the law and among the sampler's reads after them,
    of which a first stretch doesn't count here."""
    monkeypatch.setattr(posterior_chains, "SURE", 0.0)
    monkeypatch.setattr(posterior_chains, "PART", 0.0)
    monkeypatch.setattr(posterior_chains, "LONGEST", 2 * posterior_chains.READS_ON)
    store, covariate, trait, _genetic = trait_store(tmp_path / "store", 7)
    training = np.arange(store.n_samples) < TRAINING

    def run(folder: str) -> tuple[Any, ...]:
        fitted = fit(trait_request(store, covariate, trait, training, tmp_path / folder))
        return fitted.scoring, fitted.hyperparameters, fitted.certificate

    expected = run("undisturbed")
    found, stops = stopped_at_every_save(tmp_path / "around", lambda: run("stopped"), monkeypatch, every=EVERY)
    assert stops * EVERY > law_learning.ROUNDS and _bits(found) == _bits(expected)


@contextlib.contextmanager
def _another_processor(monkeypatch: pytest.MonkeyPatch, threads: int) -> Iterator[None]:
    """So many ``threads``, and singular vectors that all have the other sign."""
    svd, before = np.linalg.svd, numba.get_num_threads()

    def turned(*arguments: Any, **options: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        left, singular, right = svd(*arguments, **options)
        return -left, singular, -right

    numba.set_num_threads(threads)
    try:
        with monkeypatch.context() as patched:
            patched.setattr(np.linalg, "svd", turned)
            yield
    finally:
        numba.set_num_threads(before)


def _told(fitted: tuple[Any, ...]) -> str:
    """The bits of a fit's models and laws, a model's ``covariate_spread`` S as S S': its columns can have either sign."""
    scoring, laws, _certificate = fitted
    return _bits(([dataclasses.replace(own, covariate_spread=own.covariate_spread @ own.covariate_spread.T) for own in scoring], laws))


def _measured_with_two_covariates(tmp_path: Path) -> Callable[[str], tuple[Any, ...]]:
    store, covariate, trait, _genetic = trait_store(tmp_path / "store", 7)
    training, covariates = np.arange(store.n_samples) < TRAINING, np.column_stack([covariate, np.random.default_rng(2).standard_normal(store.n_samples)])

    def run(folder: str) -> tuple[Any, ...]:
        fitted = fit(trait_request(
            store, covariate, trait, training, tmp_path / folder, covariates=covariates, covariate_names=("one", "two"), covariate_columns=np.ones((1, 2), dtype=bool),
        ))
        return fitted.scoring, fitted.hyperparameters, fitted.certificate

    return run


def test_a_fit_goes_on_on_another_type_of_processor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every other machine is of another type. The covariates' columns and the products with them stay those that the fit began with."""
    run, machines, made, products = _measured_with_two_covariates(tmp_path), itertools.count(1), [], stage2_wiring.compute_product_statistics

    def noted(*arguments: Any, **options: Any) -> Any:
        made.extend(arguments[2])
        return products(*arguments, **options)

    def on_the_next() -> Any:
        with _another_processor(monkeypatch, 1) if next(machines) % 2 == 0 else contextlib.nullcontext():
            return run("stopped")

    expected = run("undisturbed")
    monkeypatch.setattr(stage2_wiring, "compute_product_statistics", noted)
    found, stops = stopped_at_every_save(tmp_path / "around", on_the_next, monkeypatch, every=5 * EVERY)
    assert stops > 1 and len(made) == 2 and _told(found) == _told(expected)


def test_a_fit_does_not_go_on_with_other_columns_of_its_covariates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """The mirror has a save but not the columns it is for, and the next machine makes them with other signs."""
    run = _measured_with_two_covariates(tmp_path)

    def stopping(journal: Journal, waits: bool = False, save: Callable[..., None] = Journal.save) -> None:
        save(journal, waits=True)
        raise _Stop

    with monkeypatch.context() as patched:
        patched.setattr(Journal, "_is_time", lambda _journal: True)
        patched.setattr(Journal, "save", stopping)
        with pytest.raises(_Stop):
            run("stopped")
    discard(tmp_path / "stopped" / "restart" / "model0" / "covariates")
    with _another_processor(monkeypatch, numba.get_num_threads()):
        found = run("stopped")
    told = "".join(capsys.readouterr())
    assert "changed: basis" in told and "goes on after" not in told
    assert _told(found) == _told(run("undisturbed"))


def test_a_yes_or_no_fit_that_another_type_of_processor_began_stops_with_a_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, covariate, trait, _genetic = trait_store(tmp_path / "store", 7)
    training, journal = np.arange(store.n_samples) < TRAINING, tmp_path / "work" / "restart" / "model0" / "underway" / "0"

    def run() -> None:
        fit(trait_request(store, covariate, (trait > np.median(trait)).astype(np.float64), training, tmp_path / "work", trait_types=(TraitType.BINARY,)))

    def stopping(journal: Journal, waits: bool = False, save: Callable[..., None] = Journal.save) -> None:
        save(journal, waits=True)
        raise _Stop

    monkeypatch.setattr(Journal, "_is_time", lambda _journal: True)
    monkeypatch.setattr(Journal, "save", stopping)
    with pytest.raises(_Stop):
        run()
    saved = sorted(place.name for place in journal.iterdir())
    with monkeypatch.context() as patched:
        patched.setattr(stage2_wiring, "_arithmetic", lambda: "another")
        with pytest.raises(RuntimeError, match="Keep the same type of machine"):
            run()
    assert sorted(place.name for place in journal.iterdir()) == saved
    # On the first type it goes on, to the next save.
    with pytest.raises(_Stop):
        run()
    assert stage2_wiring._arithmetic() == stage2_wiring._arithmetic()


def test_a_machine_that_is_taken_away_costs_no_finished_trait_and_the_next_one_may_be_smaller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str],
) -> None:
    """Three traits, of which two have room at once. The machine goes as soon as the first has ended, and the next one has room for one at a time.
    Every line about a trait's law names the trait."""
    store, covariate, trait, _genetic = trait_store(tmp_path / "store", 7)
    training = np.repeat(np.arange(store.n_samples)[:, None] < TRAINING, 3, axis=1)
    targets = trait[:, None] + np.random.default_rng(5).standard_normal(training.shape) * [0.0, 0.5, 1.0]
    begun, keep, learn = [], stage2_wiring._keep, stage2_wiring.fit_from_samples

    def run(folder: str, at_once: int) -> tuple[Any, ...]:
        begun.clear()
        monkeypatch.setattr(stage2_wiring, "learned_within", lambda _size, _limit, learning: learning.of(min(at_once, learning.traits)))
        fitted = fit(trait_request(
            store, covariate, trait, training[:, 0], tmp_path / folder, targets=np.where(training, targets, 0.0), training=training, covariate_columns=np.ones((3, 1), dtype=bool),
            model_names=("one/fold0", "two/fold0", "three/fold0"), trait_types=(TraitType.QUANTITATIVE,) * 3,
        ))
        return fitted.scoring, fitted.hyperparameters, fitted.certificate

    def learning(*arguments: Any, **named_arguments: Any) -> Any:
        begun.append(threading.get_ident())
        return learn(*arguments, **named_arguments)

    def keeping_one(*arguments: Any) -> None:
        keep(*arguments)
        raise _Stop

    monkeypatch.setattr(stage2_wiring, "fit_from_samples", learning)
    expected = run("undisturbed", 3)
    assert len(begun) == 3
    heads = [line.split("] ", 1)[0].split(" | ") for line in capfd.readouterr().err.splitlines() if "] learning how large effects are: " in line or "] the effects' law" in line]
    assert {head[2] for head in heads} == {"one/fold0", "two/fold0", "three/fold0"}
    with monkeypatch.context() as patched:
        patched.setattr(Journal, "_is_time", lambda _journal: True)
        patched.setattr(stage2_wiring, "_keep", keeping_one)
        with pytest.raises(_Stop):
            run("stopped", 2)
    # The other one of the two may have come to its end in the same read.
    finished = len(list((tmp_path / "stopped" / "restart" / "models").iterdir()))
    assert len(begun) == 2 and finished in (1, 2)
    assert _bits(run("stopped", 1)) == _bits(expected) and len(begun) == 3 - finished


def test_fits_side_by_side_go_on_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The search of each is in a process of its own, and a stop ends them all."""
    problem = trait_problem(tmp_path / "problem", 7)

    def run(folder: str) -> dict[int, Any]:
        found = {}

        def fit(seed: int, source: Any) -> None:
            gaussian = DualGaussian(source=source, training=problem.training, targets=problem.targets[:, None], covariates=problem.covariates)
            with keeping(tmp_path / folder / str(seed), FACTS):
                found[seed] = problem.fit(gaussian, engine=lambda **given: _fit(**{**given, "seed": seed}))

        side_by_side(problem.source, (13, 14), 2, fit)
        return {seed: found[seed] for seed in sorted(found)}

    expected = run("undisturbed")
    found, stops = stopped_at_every_save(tmp_path / "around", lambda: run("stopped"), monkeypatch, every=5 * EVERY)
    assert stops > 1 and _bits(found) == _bits(expected)
