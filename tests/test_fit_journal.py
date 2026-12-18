"""A fit that is stopped goes on where it was (``sv_pgs.fit_journal``) and ends as one that never was, to the bit."""
from __future__ import annotations

import dataclasses
import functools
import gc
import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sv_pgs import fit_journal, law_learning, stage2_wiring
from sv_pgs.config import TraitType
from sv_pgs.finished import Unit
from sv_pgs.fit_journal import Apart, Journal, keeping, once, pause
from sv_pgs.fit_model import fit
from sv_pgs.saved_values import Laid, encode
from tests.stores import TRAINING, trait_request, trait_store

FACTS = {"inputs": "these"}
EVERY = 7
"""A stop at each place in turn takes minutes. With this one the stops fall into every part of a fit."""


class _Stop(BaseException):
    """The machine is taken away."""


def _bits(value: Any) -> str:
    """Every number of it, in full."""
    return json.dumps(encode(value, lambda array: [array.dtype.str, array.shape, array.tobytes().hex()]))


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


@dataclasses.dataclass
class _Large(Apart):
    """What is written by itself."""

    image: np.ndarray


class _Counter:
    """What a calculation changes besides its answer."""

    count = 0

    def journal_state(self) -> int:
        return self.count

    def journal_take(self, state: int) -> None:
        self.count = state

    def journal_running(self) -> None:
        return None


def test_a_stopped_calculation_goes_on_with_the_answers_it_had(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Answers within answers, one that is an error, what they change besides, and a large value: each is calculated once however often the course is stopped."""
    made: list[str] = []

    def course() -> tuple[Any, ...]:
        counter = _Counter()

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
            return total

        totals = []
        for number in range(4):
            try:
                totals.append(once("step", lambda: step(number), owner=counter))
            except FloatingPointError as error:
                totals.append(str(error))
            pause()
        last = once("last", lambda: (_Large(np.full(3, float(counter.count))), np.float32(0.1), {"found": (True, None)}), owner=counter)
        return totals, last[0].image, last[1:], counter.count

    expected, calculated = course(), sorted(made)
    made.clear()
    found, stops = stopped_at_every_save(tmp_path, course, monkeypatch)
    assert _bits(found) == _bits(expected) and stops == 9  # after the sweeps and at the end of each of four steps, and after the last
    assert sorted(made) == calculated


def test_a_newer_save_that_did_not_come_back_whole_is_passed_over_and_goes(tmp_path: Path) -> None:
    made: list[int] = []

    def answer(number: int) -> _Large:
        made.append(number)
        return _Large(np.full(2, float(number)))

    def course(length: int) -> None:
        with keeping(tmp_path, FACTS):
            for number in range(length):
                once("answer", functools.partial(answer, number), owner=_Counter())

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
        large = once("answer", lambda: _Large(np.arange(5.0)), owner=_Counter())
        assert written.begun.wait(60)
        large.image[:] = -1.0
        assert once("next", lambda: 3) == 3 and not list(tmp_path.glob("course*"))
        written.may.set()
    with keeping(tmp_path, FACTS):
        np.testing.assert_array_equal(once("answer", lambda: None).image, np.arange(5.0))
        assert once("next", lambda: 4) == 4  # which came after the save


@pytest.mark.parametrize("fails", range(6))
def test_a_stop_while_a_save_is_written_leaves_the_one_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fails: int) -> None:
    """In each of its files, and once all are there but those of the save before aren't gone."""
    made: list[int] = []

    def answer(number: int) -> _Large:
        made.append(number)
        return _Large(np.full(2, float(number)))

    def course() -> list[float]:
        with keeping(tmp_path, FACTS):
            found = [once("answer", functools.partial(answer, number), owner=_Counter()).image[0] for number in range(3)]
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
                once("answer", functools.partial(answer, number), owner=_Counter())
            fit_journal._CURRENT.get().save(waits=True)
    assert len(list(tmp_path.glob("course*"))) == 2
    assert course() == [0.0, 1.0, 2.0] and made[-1] == 3


def test_a_save_that_cannot_be_written_ends_the_fit_at_its_next_pause(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _Written(monkeypatch, 0, OSError("no space left")).may.set()
    with pytest.raises(OSError, match="no space left"), keeping(tmp_path, FACTS):
        once("answer", lambda: 1, owner=_Counter())
        fit_journal._CURRENT.get()._writer.shutdown()
        pause()


def test_a_trait_whose_law_is_learned_goes_on_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The whole program, with the journal in its own folder: stopped among the rounds that learn the law, among as many that follow again, and among the sampler's reads after them."""
    monkeypatch.setattr(law_learning._Rounds, "_settled", lambda rounds: rounds._rounds > law_learning.ROUNDS)
    store, covariate, trait, _genetic = trait_store(tmp_path / "store", 7)
    training = np.arange(store.n_samples) < TRAINING

    def run(folder: str) -> tuple[Any, ...]:
        fitted = fit(trait_request(store, covariate, trait, training, tmp_path / folder))
        return fitted.scoring, fitted.hyperparameters, fitted.certificate

    expected = run("undisturbed")
    found, stops = stopped_at_every_save(tmp_path / "around", lambda: run("stopped"), monkeypatch, every=EVERY)
    assert stops * EVERY > 2 * law_learning.ROUNDS and _bits(found) == _bits(expected)


def test_a_machine_that_is_taken_away_costs_no_finished_trait_and_the_next_one_may_be_smaller(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Three traits, of which two have room at once. The machine goes as soon as the first has ended, and the next one has room for one at a time."""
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
    with monkeypatch.context() as patched:
        patched.setattr(Journal, "_is_time", lambda _journal: True)
        patched.setattr(stage2_wiring, "_keep", keeping_one)
        with pytest.raises(_Stop):
            run("stopped", 2)
    # The other one of the two may have come to its end in the same read.
    finished = len(list((tmp_path / "stopped" / "restart" / "models").iterdir()))
    assert len(begun) == 2 and finished in (1, 2)
    assert _bits(run("stopped", 1)) == _bits(expected) and len(begun) == 3 - finished
