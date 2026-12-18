"""``benchmarks/compare.py``: when it says worse, no worse or open, what it stores, and what it doesn't fit again."""
import json

import numpy as np

from benchmarks import compare


def fit(r2, **more):
    return {"r2": r2, "seconds": 5.0, "converged": "yes"} | more


def held(**versions):
    return {commit: {study: {"fits": fits, "run": "a run"} for study, fits in lines.items()} for commit, lines in versions.items()}


def studies(count, setting="middle"):
    return [(setting, seed) for seed in range(count)]


def test_a_small_change_is_no_worse_and_a_surely_lower_r2_is_worse():
    noise = np.random.default_rng(1).standard_normal(20)
    for moved, spread, said in ((0.0, 0.003, "no worse"), (-0.01, 0.003, "no worse"), (-0.03, 0.003, "worse"), (0.0, 0.1, "open")):  # .01 is surely lower, and surely within the margin
        version = held(base={study: [fit(0.4)] for study in studies(20)}, new={study: [fit(0.4 + moved + spread * (noise[study[1]] - noise.mean()))] for study in studies(20)})
        assert compare.answer(compare.pairs(version, "base", "new", studies(20)), 0.02, False)[0] == said


def test_the_error_over_all_looks_holds():
    """Without any difference the answer is hardly ever ``worse``, however often one looks."""
    rng, wrong = np.random.default_rng(2), 0
    for _ in range(2_000):
        gains = rng.standard_normal(12)
        wrong += any(compare.judged(list(enumerate(gains[:end])), 0.0) == "worse" for end in (3, 6, 9, 12))
    assert wrong / 2_000 < compare.ALPHA


def test_chance_among_the_other_studies_hides_no_lost_signals():
    """Two versions of 17 December: the second lost 11 of the 48 strong signals and the first 2 others; among the other studies each lost some by chance."""
    strong, others = studies(48, compare.STRONG), studies(20)
    lost = {"base": [*strong[:2], *others[:5]], "new": [*strong[2:13], *others[5:8]]}
    version = held(**{commit: {study: [fit(0.0 if study in own else 0.9)] for study in strong + others} for commit, own in lost.items()})
    said, each = compare.answer(compare.pairs(version, "base", "new", strong + others), 0.02, False)
    assert said == each["lost"] == "worse" and each["lost elsewhere"] == "no worse"
    assert compare.answer(compare.pairs(version, "new", "base", strong + others), 0.02, False)[1]["lost"] == "no worse"


def test_a_fit_without_a_score_is_lost_and_changes_no_mean():
    study = ("middle", 1)
    version = held(base={study: [fit(0.4), fit(0.2)]}, new={study: [fit(0.3), {"r2": 0.0, "why": "at the limit of 900 s"}]})
    pair, = compare.pairs(version, "base", "new", [study])
    assert pair.r2 == (0.4, 0.3) and pair.lost == (0, 1) and pair.ended == (2, 1)


def test_what_is_stored_is_not_fitted_again(tmp_path, monkeypatch):
    out, tasks = tmp_path / "mine.jsonl", []
    (tmp_path / "theirs.jsonl").write_text(json.dumps({"setting": "middle", "seed": 1, "engines": {"base": [fit(0.4)]}, "run": "theirs"}) + "\n")

    def ended(command, **_):
        (setting, seed), trees, _limit = json.loads(command[-1])
        tasks.append((seed, sorted(trees)))
        return type("Ended", (), {"returncode": 0, "stdout": json.dumps({"setting": setting, "seed": seed, "engines": {commit: [fit(0.3)] for commit in trees}})})

    monkeypatch.setattr(compare.subprocess, "run", ended)
    monkeypatch.setattr(compare.os, "sched_getaffinity", lambda _: {0, 1}, raising=False)
    monkeypatch.setattr(compare.drivers, "provenance", lambda: {"processor": "one"})
    level = compare.Level((), 0.02, 1, 60)
    known = compare.stored([tmp_path / "theirs.jsonl"])
    compare.fit([("middle", 1), ("middle", 2)], known, {"base": "", "new": ""}, level, 2, out, False)
    assert sorted(tasks) == [(1, ["new"]), (2, ["base", "new"])]
    assert known["base"]["middle", 1]["run"] == "theirs" and known["new"]["middle", 1]["run"] == "mine"
    compare.fit([("middle", 1)], known, {"base": "", "new": ""}, level, 2, out, True)  # to compare seconds
    assert tasks[-1] == (1, ["base"]) and known["base"]["middle", 1]["run"] == "mine"
