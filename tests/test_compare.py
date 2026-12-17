"""``benchmarks/compare.py``: when it says worse, no worse or open, what it stores, and what it doesn't fit again."""
import json

import numpy as np
import pytest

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


def test_studies_of_one_seed_count_once():
    """Forty studies of two seeds are two, whatever they agree on."""
    assert compare.judged([(seed % 2, -0.1) for seed in range(40)], 0.02) == "open"
    assert compare.judged([(seed, -0.1 - 0.001 * seed) for seed in range(40)], 0.02) == "worse"


def test_the_error_over_all_looks_holds():
    """Without any difference the answer is hardly ever ``worse``, however often one looks."""
    rng, wrong = np.random.default_rng(2), 0
    for _ in range(2_000):
        gains = rng.standard_normal(12)
        wrong += any(compare.judged(list(enumerate(gains[:end])), 0.0) == "worse" for end in (3, 6, 9, 12))
    assert wrong / 2_000 < compare.ALPHA


def test_lost_signals_decide_by_themselves():
    of = studies(48, compare.STRONG)
    version = held(base={study: [fit(0.9)] for study in of}, new={study: [fit(0.9 if study[1] >= 8 else 0.0)] for study in of})
    found = compare.pairs(version, "base", "new", of)
    assert sum(pair.lost[1] for pair in found) == 8 and compare.answer(found, 0.02, False)[1]["lost"] == "worse"
    few = compare.pairs(version, "base", "new", of[7:])
    assert compare.answer(few, 0.02, False)[1]["lost"] == "open"  # one of 41 can be chance, and isn't as good as none
    assert compare.answer(compare.pairs(version, "new", "base", of), 0.02, True)[1]["lost"] == "open"  # more of these studies are to come
    assert compare.answer(compare.pairs(version, "new", "base", of), 0.02, False)[1]["lost"] == "no worse"


def test_chance_among_the_other_studies_hides_no_lost_signals():
    """Two versions of 17 December: the second lost 11 of the 48 strong signals and the first 2 others; among the other studies each lost some by chance."""
    strong, others = studies(48, compare.STRONG), studies(20)
    lost = {"base": [*strong[:2], *others[:5]], "new": [*strong[2:13], *others[5:8]]}
    version = held(**{commit: {study: [fit(0.0 if study in own else 0.9)] for study in strong + others} for commit, own in lost.items()})
    said, each = compare.answer(compare.pairs(version, "base", "new", strong + others), 0.02, False)
    assert said == each["lost"] == "worse" and each["lost elsewhere"] == "no worse"
    assert compare.answer(compare.pairs(version, "new", "base", strong + others), 0.02, False)[1]["lost"] == "no worse"


def test_a_signal_is_lost_against_the_best_of_all_stored_versions():
    study = ("middle", 1)
    version = held(base={study: [fit(0.1)]}, new={study: [fit(0.1)]}, third={study: [fit(0.5)]})
    pair, = compare.pairs(version, "base", "new", [study])
    assert pair.lost == (1, 1)


def test_a_fit_without_a_score_is_lost_and_changes_no_mean():
    study = ("middle", 1)
    version = held(base={study: [fit(0.4), fit(0.2)]}, new={study: [fit(0.3), {"r2": 0.0, "why": "at the limit of 900 s"}]})
    pair, = compare.pairs(version, "base", "new", [study])
    assert pair.r2 == (0.4, 0.3) and pair.lost == (0, 1) and pair.ended == (2, 1)


def test_seconds_are_compared_within_a_run_only():
    study = ("middle", 1)
    version = held(base={study: [fit(0.4)]}, new={study: [fit(0.4, seconds=10.0)]})
    assert compare.pairs(version, "base", "new", [study])[0].seconds == (5.0, 10.0)
    version["base"][study]["run"] = "another run"
    assert compare.pairs(version, "base", "new", [study])[0].seconds is None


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


def test_both_are_fitted_again_only_until_the_seconds_have_their_answer(tmp_path, monkeypatch):
    asked = []

    def fits(of, held, trees, _level, _workers, _out, again):
        asked.append(again)
        for commit in trees:
            held[commit].update({study: {"fits": [fit(0.5 + (0.2 * (-1) ** (study[1] // 4) if commit == "new" else 0.0))], "run": "mine"} for study in of})

    monkeypatch.setattr(compare, "fit", fits)
    monkeypatch.setattr(compare, "warm", lambda *_: None)
    monkeypatch.setattr(compare.shutil, "copy", lambda *_: None)
    monkeypatch.setattr(compare.yardstick, "unpacked", lambda commit, _tree: commit)
    monkeypatch.setitem(compare.LEVELS, "seconds", compare.Level(tuple(compare.parts({"middle": range(16)})), 0.02, 1, 60))
    assert not compare.compare(tmp_path, "base", "new", "seconds", 1, "mine", True)
    assert asked == [True, False, False, False]  # as fast as each other at the first look, while their r2 stays open


def test_another_study_under_the_same_name_stops_the_run(tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_text("".join(json.dumps({"setting": "middle", "seed": 1, "genetic_variance": [value], "engines": {}, "run": "a"}) + "\n" for value in (0.1, 0.11)))
    with pytest.raises(SystemExit, match="isn't the one"):
        compare.stored([path])


def test_every_look_has_new_studies_and_the_strong_ones_come_first():
    for level in compare.LEVELS.values():
        every = [study for studies in level.studies for study in studies]
        assert len(level.studies) == compare.LOOKS and len(every) == len(set(every))
    first, second, third, fourth = compare.LEVELS["seconds"].studies
    assert sum(setting == compare.STRONG for setting, _ in first + second) == 48 and not any(setting == compare.STRONG for setting, _ in third + fourth)


def test_slower_is_said_and_makes_nothing_worse():
    of = studies(12)
    version = held(base={study: [fit(0.4)] for study in of}, new={study: [fit(0.4, seconds=6.5 + 0.1 * study[1])] for study in of})
    found = compare.pairs(version, "base", "new", of)
    assert compare.answer(found, 0.02, False) == ("no worse", {"r2": "no worse", "lost": "no worse", "lost elsewhere": "no worse", "seconds": "slower"})
    assert compare.answer(compare.pairs(version, "new", "base", of), 0.02, False)[1]["seconds"] == "no slower"


def test_the_step_is_where_the_level_changes():
    assert compare.step([0.5, 0.49, 0.51, 0.3, 0.31, 0.29]) == 3
    assert compare.step([5.0, 9.0]) == 1
    of = studies(3)
    version = held(**{commit: {study: [fit(r2, seconds=seconds)] for study in of} for commit, r2, seconds in (("a", 0.5, 5.0), ("b", 0.5, 9.0), ("c", 0.2, 9.0))})
    (worse, words), (slower, others) = (compare.blamed(version, "abc", of, reason) for reason in (False, True))
    assert (worse, slower) == (2, 1) and "from b to c" in words and "from a to b" in others


def test_the_versions_in_between_are_spread_evenly_and_all_taken_where_they_are_few():
    assert compare.spaced(3, 4) == [3, 4]
    assert all(compare.spaced(0, end) == list(range(end + 1)) for end in range(1, compare.STEPS + 2))
    many = compare.spaced(10, 60)
    assert len(many) == compare.STEPS + 2 and many[:2] == [10, 11] and many[-2:] == [59, 60]


def test_a_signal_that_no_version_finds_is_counted_by_itself():
    of = [(compare.STRONG, 1), (compare.STRONG, 2)]
    version = held(base={of[0]: [fit(0.01)], of[1]: [fit(0.6)]}, new={of[0]: [fit(0.02)], of[1]: [fit(0.01)]})
    assert [(pair.lost, pair.unseen) for pair in compare.pairs(version, "base", "new", of)] == [((0, 0), 1), ((0, 1), 0)]
