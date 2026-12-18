"""The number for all traits over several finished runs (``all_of_us.across_runs``): the same as one run of all the traits has, and only of runs that belong
together."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from all_of_us import cli, mirror
from all_of_us.across_runs import CONFIG, MIRROR, RunsApart, main_number
from all_of_us.config import ALL_ROWS_MODEL, ARMS, WorkspaceConfig, workspace_bindings
from all_of_us.output_tables import read_table
from all_of_us.people import Cohort
from all_of_us.report import report_step
from all_of_us.run import COMPLETE_FILE, Run, STEP_VERSIONS
from all_of_us.score import Scores
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.config import TraitType
from tests.directory_remote import DirectoryRemote
from tests.step_summaries import step_summary

PEOPLE, FOLDS = 3000, 3
TRAITS = {"atrial_fibrillation": TraitType.BINARY, "total_bilirubin": TraitType.QUANTITATIVE, "ldl_cholesterol": TraitType.QUANTITATIVE}
TOGETHER = ("across_traits.tsv", "trait_covariance.tsv", "heterogeneity.tsv")


@dataclasses.dataclass(frozen=True)
class _Bucket:
    """The ops bucket as a folder, and the made-up people whom every run in it is about."""

    root: Path
    people: Cohort
    scores: Scores

    def url(self, name: str) -> str:
        return f"gs://ops/svpgs/{name}"

    def run(self, name: str, *traits: str, cross_fit: bool = False, left_out: Path | None = None, through: str = "report", uncertified: tuple[str, ...] = (), **changed) -> str:
        """The folder of a finished run of ``traits``, with the report that the report step makes; ``changed`` are fields of its cohort."""
        folder = self.root / "ops/svpgs" / name
        place = folder / MIRROR
        chosen = [list(TRAITS).index(trait) for trait in traits]
        folds = (*range(FOLDS), FOLDS) if cross_fit else (0,)
        whole = dataclasses.replace(self.people, **changed)
        observed = np.repeat(np.isfinite(whole.targets[:, chosen]), len(folds), axis=1)
        held_out = observed & (whole.folds[:, None] == np.tile(folds, len(chosen)))
        cohort = dataclasses.replace(
            whole, targets=whole.targets[:, chosen], covariate_columns=whole.covariate_columns[chosen], trait_names=traits, trait_types=tuple(TRAITS[trait] for trait in traits),
            held_out=held_out, training=observed & ~held_out, calibration=np.zeros_like(observed), model_traits=np.repeat(np.arange(len(chosen)), len(folds)),
            model_folds=np.tile(folds, len(chosen)), model_names=tuple(f"{trait}/{ALL_ROWS_MODEL if fold == FOLDS else f'fold{fold}'}" for trait in traits for fold in folds),
        )
        scored = np.isin(whole.folds, folds)
        scores = {field.name: getattr(self.scores, field.name)[..., chosen] for field in dataclasses.fields(Scores)}
        scores |= {key: np.where(scored[:, None], values, np.nan) for key, values in scores.items() if key.startswith("held_out")}
        raw = {
            "run_directory": "/nowhere/run", "marker_directory": None, "chromosomes": ["chr21"], "imputed_halves": [{"label": "a", "batches": ["b"], "batch_path": "/nowhere/{chromosome}"}],
            "truth_calls": None, "strata_directory": None, "bubble_split": None, "genetic_map": None, "tandem_repeats": "/nowhere/repeats", "gene_annotation": "/nowhere/genes",
            "crosswalk": "/nowhere/crosswalk", "crosswalk_columns": ["research_id", "sequencing_id"], "ancestry": "/nowhere/ancestry", "relatedness": "/nowhere/relatedness",
            "relatedness_columns": ["i.s", "j.s", "kin"], "diseases": [trait for trait in traits if TRAITS[trait] == TraitType.BINARY],
            "traits": [trait for trait in traits if TRAITS[trait] != TraitType.BINARY], "fold_count": FOLDS, "seed": 7, "codec": "zstd", "export": [], "direct_sv": None,
            "disease_likelihood": "bernoulli", "fit_memory_gb": {"host": 3.0, "card": 0.5}, "cross_fit": cross_fit, "calibration_fraction": 0.0,
            "left_out_people": None if left_out is None else str(left_out),
        }
        for step in ("cohort", "fit", "score", "report"):
            (place / step).mkdir(parents=True)
        (folder / CONFIG).write_text(json.dumps(raw))
        arrays, names = {}, {}
        for field in dataclasses.fields(Cohort):
            value = getattr(cohort, field.name)
            (names if isinstance(value, tuple) and field.name != "research_ids" else arrays)[field.name] = value
        np.savez(place / "cohort/cohort.npz", **arrays)
        (place / "cohort/cohort.json").write_text(json.dumps(names))
        np.savez(place / "score/predictions.npz", arms=np.array(ARMS), model_names=np.array(cohort.model_names), **scores)
        self.finish(name, "cohort", {})
        for step in ("fit", "score"):
            self.finish(name, step, step_summary(step, {trait: ["with_sv: not converged"] for trait in uncertified if trait in traits}))
        if through == "report":
            config = dataclasses.replace(WorkspaceConfig.from_mapping(raw), run_directory=place)
            report_step(Run(config, workspace_bindings(), detect_compute_budget(), {}), place / "report")
            self.finish(name, "report", {})
        return self.url(name)

    def finish(self, name: str, step: str, summary: dict, version: int | None = None) -> None:
        record = {"key": f"{name}'s {step}", "versions": {step: version or STEP_VERSIONS[step]}, "summary": summary}
        (self.root / "ops/svpgs" / name / MIRROR / step / COMPLETE_FILE).write_text(json.dumps(record))

    def files(self) -> dict[str, bytes]:
        return {str(path): path.read_bytes() for path in self.root.rglob("*") if path.is_file()}


@pytest.fixture(scope="module")
def made_up() -> tuple[Cohort, Scores]:
    """A disease and two measured traits of the same people, some of them relatives, whose with_sv scores know more than the others."""
    generator = np.random.default_rng(41)
    families = np.unique(np.r_[np.arange(600) // 2, 300 + np.arange(PEOPLE - 600)], return_inverse=True)[1].astype(np.int64)
    small, structural, noise = generator.normal(size=(3, PEOPLE, len(TRAITS)))
    age = generator.uniform(30.0, 80.0, PEOPLE)
    targets = small + 0.6 * structural + 1.5 * generator.normal(size=small.shape) + 0.02 * age[:, None]
    targets[:, 0] = targets[:, 0] > np.quantile(targets[:, 0], 0.8)
    targets[generator.choice(PEOPLE, 500, replace=False), 2] = np.nan
    genetic = np.stack([small + noise, small + noise + 0.6 * structural])
    empty = np.zeros((PEOPLE, 0), dtype=bool)
    cohort = Cohort(
        research_ids=tuple(str(7_000_000 + row) for row in range(PEOPLE)), store_columns=np.arange(PEOPLE), covariates=np.column_stack([np.ones(PEOPLE), age]),
        covariate_names=("intercept", "age"), covariate_columns=np.ones((len(TRAITS), 2), dtype=bool), targets=targets, folds=families % FOLDS, families=families,
        training=empty, held_out=empty, model_traits=np.zeros(0, dtype=np.int64), model_folds=np.zeros(0, dtype=np.int64), model_names=(), trait_names=tuple(TRAITS),
        trait_types=tuple(TRAITS.values()), ancestry=tuple(np.where(np.arange(PEOPLE) % 3 == 0, "afr", "eur").tolist()), half=("a",) * PEOPLE, calibration=empty,
    )
    scores = Scores(
        genetic_mean=genetic, held_out_linear_predictor=genetic, held_out_genetic=genetic, structural_genetic=0.6 * structural, held_out_calibrated_logits=genetic,
        held_out_structural=0.6 * structural,
    )
    return cohort, scores


@pytest.fixture
def bucket(made_up: tuple[Cohort, Scores], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Bucket:
    monkeypatch.setattr(mirror, "GcsRemote", lambda url: DirectoryRemote(tmp_path / "bucket" / url.removeprefix("gs://")))
    return _Bucket(tmp_path / "bucket", *made_up)


def _list_of(tmp_path: Path, rows: range) -> Path:
    path = tmp_path / f"list{rows.start}.txt"
    path.write_text("".join(f"{7_000_000 + row}\n" for row in rows))
    return path


def _together(directory: Path) -> list[dict[str, str]]:
    return [row for row in read_table(directory / "across_traits.tsv") if row["trait"] == "all traits"]


@pytest.mark.parametrize("cross_fit", [False, True])
def test_a_run_for_each_trait_gives_what_one_run_of_all_gives_to_the_last_digit(bucket: _Bucket, tmp_path: Path, cross_fit: bool) -> None:
    """Also with a list of people left out and a trait that didn't converge, whatever order the runs are named in."""
    shared = {"cross_fit": cross_fit, "left_out": _list_of(tmp_path, range(700, 1000)), "uncertified": ("total_bilirubin",)}
    whole = bucket.run("whole", *TRAITS, **shared)
    single = [bucket.run(f"r7-{trait[0]}", trait, **shared) for trait in TRAITS]
    before = bucket.files()
    main_number([whole], tmp_path / "one")
    made = main_number(single, tmp_path / "each")
    main_number(single[::-1], tmp_path / "turned")
    for name in TOGETHER:
        texts = {(place / name).read_text() for place in (bucket.root / "ops/svpgs/whole/run/report", tmp_path / "one", tmp_path / "each")}
        assert len(texts) == 1 and len(read_table(tmp_path / "each" / name)) > 1
    assert _together(tmp_path / "turned") == _together(tmp_path / "each")
    main = made["main_number"]
    assert (main["people"], main["trait"], str(main["fold"])) == ("main", "all traits", "0") and main["counted"] == "2 of 3 traits; not converged: 1"
    assert float(main["relative_ci_low"]) > 0.0 and sorted(made["files"]) == sorted(TOGETHER)
    assert bucket.files() == before


def test_a_trait_whose_run_is_not_finished_is_named_and_counted(bucket: _Bucket, tmp_path: Path) -> None:
    runs = [bucket.run("r7-a", "atrial_fibrillation"), bucket.run("r7-t", "total_bilirubin", through="score"), bucket.url("r7-gone")]
    made = main_number(runs, tmp_path / "out")
    everybody = _together(tmp_path / "out")[1]
    assert everybody["counted"] == "1 of 3 traits; not finished: 2" and made["not_finished"] == ["total_bilirubin", "r7-gone"]
    rows = {row["trait"]: row for row in read_table(tmp_path / "out/across_traits.tsv") if row["cell"] == "all"}
    assert all((rows[trait]["counted"], rows[trait]["relative_gain"]) == ("no: not finished", "") for trait in made["not_finished"])
    alone = _together(bucket.root / "ops/svpgs/r7-a/run/report")[1]
    assert {**everybody, "counted": "", "led_by": ""} == {**alone, "counted": "", "led_by": ""}
    # Nothing finished is no error either: the table says so.
    main_number(runs[1:], tmp_path / "none")
    assert [row["counted"] for row in _together(tmp_path / "none")] == ["no main number: none of the runs is finished", "0 of 2 traits; not finished: 2"]


def test_runs_that_do_not_belong_together_are_refused_with_the_reason(bucket: _Bucket, tmp_path: Path) -> None:
    left_out, cohort = _list_of(tmp_path, range(700, 1000)), bucket.people
    first = bucket.run("first", "atrial_fibrillation", left_out=left_out)
    others = {
        "has other people": bucket.run("people", "total_bilirubin", left_out=left_out, research_ids=(*cohort.research_ids[:-1], "8999999")),
        "or families": bucket.run("families", "total_bilirubin", left_out=left_out, families=np.arange(PEOPLE)),
        "has its people in other folds": bucket.run("folds", "total_bilirubin", left_out=left_out, folds=np.where(cohort.folds == 0, 0, 3 - cohort.folds)),
        "leaves other people out": bucket.run("list", "total_bilirubin", left_out=_list_of(tmp_path, range(1000, 1300))),
        "a trait counts once": bucket.run("twice", "atrial_fibrillation", left_out=left_out),
        "has version 11 of the main number": bucket.run("version", "total_bilirubin", left_out=left_out),
    }
    bucket.finish("version", "report", {}, version=11)
    config = bucket.root / "ops/svpgs/fold" / CONFIG
    others["tests fold 1 and not fold 0"] = bucket.run("fold", "total_bilirubin", left_out=left_out, cross_fit=True)
    config.write_text(json.dumps({**json.loads(config.read_text()), "panel": {"primary_fold": 1, "weights": {"total_bilirubin": 1.0}}}))
    for why, other in others.items():
        with pytest.raises(RunsApart, match=why) as refused:
            main_number([first, other], tmp_path / "out")
        assert "8999999" not in str(refused.value) and not (tmp_path / "out").exists()
    with pytest.raises(SystemExit, match="main-number: atrial_fibrillation is in first and in twice"):
        cli.main(["main-number", first, others["a trait counts once"], "--out", str(tmp_path / "out")])


def test_the_list_may_lie_elsewhere_and_must_be_the_one_the_reports_left_out(bucket: _Bucket, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    left_out = _list_of(tmp_path, range(700, 1000))
    runs = [bucket.run(name, trait, left_out=left_out) for name, trait in (("r7-a", "atrial_fibrillation"), ("r7-t", "total_bilirubin"))]
    moved = left_out.rename(tmp_path / "moved.txt")
    for arguments in ([], ["--left-out-people", str(_list_of(tmp_path, range(1000, 1300)))]):
        with pytest.raises(SystemExit, match="r7-a's own report has other numbers for atrial_fibrillation"):
            cli.main(["main-number", *runs, "--out", str(tmp_path / "out"), *arguments])
    assert cli.main(["main-number", *runs, "--out", str(tmp_path / "out"), "--left-out-people", str(moved)]) == 0
    said = capsys.readouterr().out
    assert said.startswith("relative gain ") and "2 of 2 traits" in said and "The people of the run config's left_out_people are left out." in said


def test_runs_with_too_few_people_left_out_of_one_trait_show_the_main_number_alone(bucket: _Bucket, tmp_path: Path) -> None:
    """Of the 40 listed people of the test fold, 12 have the second trait. Its own run hides everybody's number, and with it hidden the runs together may
    not show it either: less the first trait's part, it would be the second's."""
    test_fold = np.flatnonzero(bucket.people.folds == 0)
    unmeasured = bucket.people.targets.copy()
    unmeasured[test_fold[12:40], 1] = np.nan
    left_out = tmp_path / "list.txt"
    left_out.write_text("".join(f"{7_000_000 + row}\n" for row in test_fold[:40]))
    runs = [bucket.run(name, trait, left_out=left_out, targets=unmeasured) for name, trait in (("r7-l", "ldl_cholesterol"), ("r7-t", "total_bilirubin"))]
    main_number(runs[1:], tmp_path / "second")
    main_number(runs, tmp_path / "both")
    for place in ("second", "both"):
        main, everybody = (row for row in _together(tmp_path / place) if row["cell"] == "all")
        assert main["relative_gain"] and everybody["counted"] == "not shown: too few people make the difference" and everybody["relative_gain"] == ""
    # The shares give the weights, and these are everybody's: the counts that the runs' own tables show.
    rows = {row["trait"]: row for row in read_table(tmp_path / "both/across_traits.tsv") if row["cell"] == "all"}
    weights = {trait: float(rows[trait]["share_of_sum"]) / float(rows[trait]["baseline_r2"]) for trait in ("ldl_cholesterol", "total_bilirubin")}
    counts = {}
    for name in ("r7-l", "r7-t"):
        shown = read_table(bucket.root / "ops/svpgs" / name / "run/report/accuracy.tsv")
        counts |= {row["trait"]: int(row["n"]) for row in shown if row["cell"] == "all"}
    assert weights["ldl_cholesterol"] / weights["total_bilirubin"] == pytest.approx(counts["ldl_cholesterol"] / counts["total_bilirubin"], rel=1e-4)
