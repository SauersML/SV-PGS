"""The two jobs of a run, one an arm, each on a disk of its own and with one mirror between them (``pipeline._arms_now``), on the
synthetic workspace: whichever way they end, the run is finished once, no model is fitted twice, and an arm that is missing is named
and never waited for. launcher/workspace/run_step.sh's side of it is in tests/test_study_budget.py."""
from __future__ import annotations

from collections import Counter
import dataclasses
from pathlib import Path
import shutil

import pytest

from all_of_us import pipeline
from all_of_us.config import ARMS, WorkspaceConfig
from all_of_us.mirror import PushIncomplete, push
from all_of_us.pipeline import run_pipeline
from all_of_us.run import ARM_DONE, COMPLETE_FILE, FINISHERS, OFFSETS, STEP_NAMES
from sv_pgs.dosage_store import DosageStore
from sv_pgs.finished import Unit
from sv_pgs.fit_model import request_problem
from tests.directory_remote import DirectoryRemote
from tests.workspace import (  # noqa: F401 - before_the_fit and fitting are fixtures
    BUDGET,
    _Recorder,
    _artifact_bindings,
    _assert_finished_outputs,
    _fail,
    _finished_outputs,
    before_the_fit,
    fitting,
)

SNV, SV = ARMS


class _Killed(Exception):
    """A job's machine went away."""


class _Study:
    """A run whose steps before the fit a base holds, its mirror, and the jobs that work on it."""

    def __init__(self, root: Path, config: WorkspaceConfig, client) -> None:
        self.root, self.config, self.client = root, config, client
        self.mirror, self.base = DirectoryRemote(root / "mirror"), DirectoryRemote(root / "base")
        self.fits, self.jobs = Counter(), 0

    def job(self, *arms: str, mirror: DirectoryRemote | None = None) -> _Job:
        """A new job of ``arms``, or of the whole run, on a new disk."""
        self.jobs += 1
        return _Job(self, self.root / f"disk{self.jobs}", arms, mirror or self.mirror)

    def finished(self) -> set[str]:
        return {step for step in STEP_NAMES if self.mirror.read(f"{step}/{COMPLETE_FILE}") is not None}

    def events(self, arm: str) -> list[str]:
        """The events that ``arm``'s jobs marked, without their times, which are whole seconds."""
        return [path.name.split("_", 1)[1] for path in sorted((self.config.marker_directory / arm).iterdir())]


class _Job:
    def __init__(self, study: _Study, disk: Path, arms: tuple[str, ...], mirror: DirectoryRemote) -> None:
        recorder = _Recorder()
        self.study, self.arms, self.mirror, self.first = study, arms, mirror, ()
        self.config = dataclasses.replace(study.config, run_directory=disk)
        self.bindings = _artifact_bindings(recorder, study.client)
        fit = self.bindings.fit

        def counted(request):
            study.fits["+".join(arms)] += 1
            return fit(request)

        self.bindings = dataclasses.replace(self.bindings, fit=counted)

    def drive(self) -> bool:
        """The driver, and whether it finished the run."""
        return "export" in run_pipeline(self.config, self.bindings, BUDGET, mirror=self.mirror, bases=[self.study.base], fit_arms=self.arms or None,
                                        fit_first=self.first)

    def push(self) -> None:
        push(self.config.run_directory, self.mirror, [self.study.base], self.arms or None)

    def run(self) -> bool:
        """The job as its script runs it: where the run is not finished it sends its part, and only then looks whether it is now."""
        finished = self.drive()
        if not finished:
            self.push()
            finished = self.drive()
        self.push()
        return finished


@pytest.fixture
def study(fitting, tmp_path: Path) -> _Study:  # noqa: F811
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    made = _Study(tmp_path, config, client)
    push(config.run_directory, made.base)
    return made


def _breaking(monkeypatch: pytest.MonkeyPatch, name: str, error: type[Exception] = _Killed) -> None:
    """The next run that makes the step ``name`` stops there."""
    whole = pipeline._STEPS

    def body(_run, _directory):
        monkeypatch.setattr(pipeline, "_STEPS", whole)
        raise error(name)

    monkeypatch.setattr(pipeline, "_STEPS", tuple(dataclasses.replace(step, body=body) if step.name == name else step for step in whole))


@pytest.mark.parametrize("likelihood,cross_fit", [("bernoulli", False), ("gaussian_working", True)])
def test_the_later_job_finishes_the_run_with_one_job_s_tables(fitting, tmp_path: Path, monkeypatch, likelihood, cross_fit) -> None:  # noqa: F811
    """One arm's job ends long before the other's. The later one makes every table from both arms' parts, with no store, fit, prediction
    or measurement model, and each file is bitwise that of a run that made both arms at once."""
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "disease_likelihood": likelihood, "cross_fit": cross_fit,
                                           "calibration_fraction": 0.25 if likelihood == "bernoulli" else 0.0})
    study = _Study(tmp_path, config, client)
    run_pipeline(config, _artifact_bindings(_Recorder(), client), BUDGET, through="direct_sv")
    push(config.run_directory, study.base)
    assert study.job(mirror=DirectoryRemote(tmp_path / "other-mirror")).run() and study.fits == {"": 2}
    expected = _finished_outputs(tmp_path / "disk1")

    later = study.job(SV)
    assert not later.drive()
    assert not study.job(SNV).run()
    assert study.finished() == set() and f"fit_left-to-{SV}" in study.events(SNV)
    later.push()
    later.bindings = dataclasses.replace(later.bindings, fit=_fail, predict=_fail, load_measurement_model=_fail)
    with monkeypatch.context() as patched:
        patched.setattr(DosageStore, "open", _fail)
        assert later.drive()
    _assert_finished_outputs(later.config.run_directory, expected)
    later.push()
    assert study.finished() == set(STEP_NAMES) - set(pipeline.CARRIED) and study.fits == {"": 2, SNV: 1, SV: 1}
    # The finished steps hold what the arms' parts were for.
    assert not [name for name in study.mirror.objects("") if "/batches/" in name or name.startswith("restart/")]

    # Whatever job looks again finds the run finished, and leaves nothing to anyone.
    for arms in ((SNV,), (SV,), ()):
        assert study.job(*arms).drive()
    assert study.events(SNV).count(f"fit_left-to-{SV}") == 1 and f"fit_left-to-{SNV}" not in study.events(SV)
    assert study.fits == {"": 2, SNV: 1, SV: 1}


def _keeping(made: Counter, killed_after: int | None = None):
    """What makes a job's stand-in for the engine keep each model where ``stage2_wiring.fit_models`` does and count it in ``made``; the job is killed once it has
    made ``killed_after``."""
    def keeping(job: _Job) -> _Job:
        whole = job.bindings.fit

        def fit(request):
            units = {name: Unit(request.restart_dir / "models" / str(model), {"problem": request_problem(request)}) for model, name in enumerate(request.model_names)}
            for name, unit in units.items():
                if unit.record() is None and name in (request.first_models or request.model_names):
                    if sum(made.values()) == killed_after:
                        raise _Killed(name)
                    made[request.restart_dir.name.partition(".")[0], name] += 1
                    with unit.make() as folder:
                        (folder / "model").write_text(name)
            return whole(request) if all(unit.record() is not None for unit in units.values()) else None

        job.bindings = dataclasses.replace(job.bindings, fit=fit)
        return job

    return keeping


def test_the_first_disease_is_fitted_alone_and_a_later_job_keeps_it_and_fits_the_rest(study: _Study) -> None:
    assert study.job(mirror=DirectoryRemote(study.root / "other-mirror")).run()
    expected, made = _finished_outputs(study.root / "disk1"), Counter()
    keeping = _keeping(made)
    unknown = study.job(SV)
    unknown.first = ("gallstones",)
    with pytest.raises(ValueError, match="gallstones.* are none of them"):
        unknown.drive()
    for arm in (*ARMS, SV):
        job = keeping(study.job(arm))
        job.first = ("atrial_fibrillation",)
        assert not job.drive()
        job.push()
    first = {(arm, f"atrial_fibrillation/{fold}") for arm in ARMS for fold in ("fold0", "fold1", "all")}
    assert set(made) == first and not study.finished() and not study.mirror.objects("score/") and not study.mirror.objects("fit/models/")

    rest = keeping(study.job())
    assert rest.run()
    assert set(made.values()) == {1} and len(made) == 2 * len(first)
    _assert_finished_outputs(rest.config.run_directory, expected)
    assert not study.mirror.objects("restart/")


def test_jobs_of_other_traits_go_side_by_side_and_one_that_is_killed_goes_on_alone(study: _Study) -> None:
    """Each on a disk of its own, with one mirror between them: every model is made once, the later job makes none, and its tables are those of one job."""
    assert study.job(mirror=DirectoryRemote(study.root / "other-mirror")).run()
    expected, names = _finished_outputs(study.root / "disk1"), (*study.config.diseases, *study.config.traits)
    made = {name: Counter() for name in names}
    jobs = {name: _keeping(made[name], killed_after=1 if name == names[0] else None)(study.job()) for name in names}
    for name, job in jobs.items():
        job.first = (name,)
    with pytest.raises(_Killed):
        jobs[names[0]].drive()
    jobs[names[0]].push()
    kept = {name for name in study.mirror.objects("restart/") if "/models/" in name}
    assert len(names) > 1 and kept
    for name in names[1:]:
        assert not jobs[name].drive()
        jobs[name].push()
        jobs[name].push()  # nothing of the others' is this one's to remove
    assert kept <= set(study.mirror.objects("restart/"))

    again = _keeping(made[names[0]])(study.job())
    again.first = (names[0],)
    assert not again.drive()
    again.push()
    assert len({name.split("/")[1] for name in study.mirror.objects("restart/")}) == len(names) * len(ARMS)
    last = _keeping(rest := Counter())(study.job())
    assert last.run() and not rest
    assert all(set(own.values()) == {1} and {model.split("/")[0] for _arm, model in own} == {name} for name, own in made.items())
    _assert_finished_outputs(last.config.run_directory, expected)
    assert not study.mirror.objects("restart/")


@pytest.mark.parametrize("first", ARMS)
def test_two_jobs_that_end_at_the_same_moment_finish_the_run_once(study: _Study, first: str) -> None:
    """Both have sent their parts, and each sees the other's. While one claims the finish, the other gets there first."""
    second = SV if first == SNV else SNV
    jobs = {first: study.job(first), second: study.job(second)}
    assert not any([job.drive() for job in jobs.values()])
    for job in jobs.values():
        job.push()
    ended = {}

    class Overtaken(DirectoryRemote):
        def claim(self, name: str, content: bytes) -> bytes:
            ended[second] = jobs[second].drive()
            return super().claim(name, content)

    jobs[first].mirror = Overtaken(study.root / "mirror")
    ended[first] = jobs[first].drive()
    assert ended == {second: True, first: False}
    assert f"fit_left-to-{second}" in study.events(first)
    for job in jobs.values():
        job.push()
    assert study.finished() >= {"fit", "score", "report", "effects", "export"} and len(study.mirror.objects(f"{FINISHERS}/")) == 1
    marked = Counter(study.events(first) + study.events(second))
    assert marked["report_completed"] == marked["effects_completed"] == marked["export_completed"] == 1


def test_two_jobs_that_each_make_the_measurement_step_fit_with_the_same_or_the_second_not_at_all(study: _Study) -> None:
    for step in ("measurement", "direct_sv"):
        shutil.rmtree(study.root / "base" / step)
    jobs = [study.job(arm) for arm in ARMS]
    assert not any([job.drive() for job in jobs])
    for job in jobs:
        job.push()
    assert jobs[1].drive() and study.fits == {SNV: 1, SV: 1}
    # Another machine's rounding, seen before the second fit and not after it.
    (offsets,) = study.mirror.objects(f"{OFFSETS}/")
    study.mirror.delete(study.mirror.objects("fit/"))
    study.mirror.delete([offsets])
    study.mirror.write(offsets, b"of another machine")
    with pytest.raises(ValueError, match="other job fits with other record offsets.*Nothing was fitted here"):
        study.job(SV).drive()
    assert study.fits == {SNV: 1, SV: 1}


def test_a_job_killed_before_its_part_is_whole_is_named_and_finishes_when_it_is_started_again(study: _Study, monkeypatch) -> None:
    killed = study.job(SNV)
    _breaking(monkeypatch, "score")
    with pytest.raises(_Killed):
        killed.drive()
    killed.push()
    assert not study.job(SV).run()
    assert f"fit_left-to-{SNV}" in study.events(SV) and not study.finished()
    # Its models are in the mirror, so none is fitted again.
    assert study.job(SNV).run() and study.fits == {SNV: 1, SV: 1}
    assert study.finished() >= {"report", "export"}


def test_a_job_killed_after_its_part_was_sent_leaves_the_finish_to_the_other(study: _Study) -> None:
    killed = study.job(SNV)
    assert not killed.drive()
    killed.push()
    assert study.job(SV).run() and study.finished() >= {"report", "export"} and study.fits == {SNV: 1, SV: 1}


def test_a_job_killed_while_it_finishes_the_run_goes_on_when_it_is_started_again(study: _Study, monkeypatch) -> None:
    assert not study.job(SNV).run()
    killed = study.job(SV)
    _breaking(monkeypatch, "report")
    with pytest.raises(_Killed):
        killed.drive()
    killed.push()
    # The other arm's job does not take over what may still be under way: it says whose it is.
    assert not study.job(SNV).run()
    assert f"fit_left-to-{SV}" in study.events(SNV) and "report" not in study.finished()
    assert study.job(SV).run() and study.finished() >= {"report", "export"} and study.fits == {SNV: 1, SV: 1}


def test_an_arm_that_fails_leaves_its_run_unfinished_and_a_job_of_the_whole_run_makes_what_it_lacks(study: _Study) -> None:
    failing = study.job(SV)

    def fit(_request):
        raise ValueError("the fit failed")

    failing.bindings = dataclasses.replace(failing.bindings, fit=fit)
    with pytest.raises(ValueError, match="the fit failed"):
        failing.drive()
    failing.push()
    assert not study.job(SNV).run()
    assert "fit_failed-ValueError" in study.events(SV) and f"fit_left-to-{SV}" in study.events(SNV)
    assert not study.finished() and not study.mirror.objects(f"{FINISHERS}/")
    assert study.job().run() and study.finished() >= {"report", "export"} and study.fits == {SNV: 1, "": 1}


def test_an_arm_s_part_counts_only_once_all_of_it_was_sent(study: _Study) -> None:
    class Refusing(DirectoryRemote):
        def upload(self, path: Path, name: str) -> None:
            if name.startswith(f"score/batches/{SNV}/"):
                raise PermissionError("403 Forbidden")
            super().upload(path, name)

    job = study.job(SNV, mirror=Refusing(study.root / "mirror"))
    assert not job.drive()
    with pytest.raises(PushIncomplete, match="403 Forbidden"):
        job.push()
    assert not study.mirror.objects(f"effects/batches/{SNV}/{ARM_DONE}/") and study.mirror.objects(f"fit/models/{SNV}/")
    assert not study.job(SV).run() and f"fit_left-to-{SNV}" in study.events(SV)
    job.mirror = study.mirror
    job.push()
    assert job.drive()


def test_a_fit_with_more_memory_than_the_machine_has_ends_before_any_store_is_brought_there(study: _Study) -> None:
    job = study.job(SNV)
    job.config = dataclasses.replace(job.config, fit_memory_gb=(1e6, 1.0))
    with pytest.raises(MemoryError, match="more than is free here"):
        job.drive()
    assert not {"store", "measurement", "direct_sv"} & {path.name for path in job.config.run_directory.iterdir()}


def test_what_an_arm_released_leaves_the_mirror_and_the_other_arm_s_stays(study: _Study) -> None:
    """The two jobs' disks each hold only their own arm's models, and neither push takes the other's away."""
    for arm in ARMS:
        job = study.job(arm)
        job.drive()
        shutil.rmtree(job.config.run_directory / "restart", ignore_errors=True)
        job.push()
    held = {name.split("/")[2] for name in study.mirror.objects("fit/models/")}
    assert held == set(ARMS)
