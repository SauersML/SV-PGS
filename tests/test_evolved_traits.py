"""What ``benchmarks/evolve.py`` and ``benchmarks/evolved_traits.py`` compute from the regions that evolved."""
import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import evolved_traits
from benchmarks.evolve import GROUPS, SAMPLE
from benchmarks.evolved_traits import HOME, SVS, TINY, Design, People, Relation, add_tiny, bar_rows, beside_tiny, measured, reported, works_of
from benchmarks.simulate import CODES_PER_ALLELE
from benchmarks.variant_effects import Drawn


@pytest.mark.parametrize("tiny", [None, np.array([0.002, 0.01, 0.0005])])
def test_the_sampler_agrees_with_every_configuration_summed(tiny: np.ndarray | None) -> None:
    rng = np.random.default_rng(2)
    people, first = 400, rng.integers(0, 3, 400)
    genotypes = np.stack([first, np.where(rng.random(people) < 0.8, first, rng.integers(0, 3, people)), rng.integers(0, 3, people)]).astype(np.uint8)
    group = People(genotypes, {}, {}, {}, {}, np.zeros(people), people, rng.standard_normal((people, 2)), {})
    design = Design.of(group)
    outcome = 0.15 * genotypes[0] + rng.standard_normal(people)
    weights, variances = np.array([[0.6, 0.3, 0.1], [0.8, 0.1, 0.1], [0.5, 0.25, 0.25]]), np.array([0.01, 0.09])
    pull, whole, mean = design.dosages.astype(float) @ outcome, 0.0, np.zeros(3)
    for picked in product(range(3), repeat=3):
        spread = np.append(0.0, variances)[list(picked)] + (0.0 if tiny is None else tiny)
        acting = np.flatnonzero(spread)
        chance = np.prod(weights[np.arange(3), picked])
        effects = np.zeros(3)
        if acting.size:
            prior = np.diag(spread[acting])
            gram = design.gram[np.ix_(acting, acting)]
            effects[acting] = np.linalg.solve(gram + np.linalg.inv(prior), pull[acting])
            chance *= np.exp(0.5 * pull[acting] @ effects[acting]) / np.sqrt(np.linalg.det(np.eye(acting.size) + gram @ prior))
        whole, mean = whole + chance, mean + chance * effects
    means = [design.posterior(outcome, 1.0, weights, variances, seed)[0] for seed in range(4)] if tiny is None else beside_tiny(design, outcome, 1.0, weights, variances, tiny, range(4))
    found = np.mean(means, axis=0)
    np.testing.assert_allclose(found, mean / whole, atol=0.004)


def test_tiny_effects_have_their_share_and_leave_everything_else_as_it_was() -> None:
    rng, records, people, heritability = np.random.default_rng(3), 300, 2_000, 0.02
    frequency, kind = rng.uniform(0.01, 0.5, records), np.where(np.arange(records) < 40, SVS, 0)
    genotypes = rng.binomial(2, frequency[:, None], (records, people)).astype(np.uint8)
    large = np.where(rng.random(records) < 0.05, rng.standard_normal(records), 0.0)
    parts = np.column_stack([large[side] @ genotypes[side] for side in (kind >= SVS, kind < SVS)])
    scale = np.sqrt(heritability / parts.sum(axis=1).var())
    about = {"frequency": frequency, "kind": kind, "in_exon": (np.arange(records) % 10 == 0).astype(float)}
    region = People(genotypes, about, {"many_evolved": scale * large}, {"many_evolved": scale * (parts - parts.mean(axis=0))}, {"many_evolved": scale}, np.full(people, GROUPS.index(HOME)), people, rng.standard_normal((people, 2)), {"many_evolved": 0.0})
    before, rest = region.effects["many_evolved"].copy(), measured(region, 7, "many_evolved", heritability) - region.genetic["many_evolved"].sum(axis=1)
    alone = {}
    for form, (part, _by) in TINY.items():
        name = f"many_{form}"
        add_tiny(region, 7, name, heritability)
        alone[form] = region.effects[name] - region.scale[name] * large
        spreads = [np.var(effects @ genotypes) for effects in (alone[form], region.scale[name] * large)]
        assert spreads[0] / sum(spreads) == pytest.approx(part)
        assert region.genetic[name].sum(axis=1).var() == pytest.approx(heritability)
        np.testing.assert_allclose(region.effects[name] @ genotypes - (region.effects[name] @ genotypes).mean(), region.genetic[name].sum(axis=1), atol=1e-6)
        np.testing.assert_allclose(measured(region, 7, name, heritability) - region.genetic[name].sum(axis=1), rest, atol=1e-12)
        assert np.mean(np.square(alone[form]) / region.tiny[name]) == pytest.approx(1, abs=0.3)
    assert np.corrcoef(alone["tiny10"], alone["tiny60"])[0, 1] == pytest.approx(1)
    np.testing.assert_array_equal(region.effects["many_evolved"], before)


def test_the_bar_counts_losses_against_the_better_run_and_a_failed_fit_as_zero():
    def line(seed, method, r2, failed=None):
        return {"plan": "main", "strength": "weak", "seed": seed, "trait": "some_evolved", "method": method} | ({"failed": failed} if failed else {"scored": {"European": {"r2": r2}}})

    scores = {0: (0.50, 0.52, 0.10), 1: (0.40, 0.10, 0.44), 2: (0.30, 0.20, 0.10)}
    lines = [line(seed, method, r2) for seed, values in scores.items() for method, r2 in zip(("svpgs", "megaprs", "megaprs_rare"), values)]
    lines += [line(3, "svpgs", None, failed="ValueError"), line(3, "megaprs", 0.2), line(3, "megaprs_rare", 0.1), line(3, "ridge", 0.1), line(3, "ridge", 0.3)]
    rows = {row["against"]: row for row in bar_rows(lines)}
    better = rows["megaprs_better"]
    assert (better["traits"], better["regions"], better["losses"]) == (4, 4, 2)  # .02 behind isn't a loss, .04 is, and so is the fit that failed
    assert abs(better["difference"] - (-0.02 - 0.04 + 0.10 - 0.20) / 4) < 1e-12
    assert better["worst"] == "some 3: -0.200"
    assert rows["ridge"]["traits"] == 1 and rows["ridge"]["se"] is None
    assert abs(rows["ridge"]["difference"] + 0.2) < 1e-12  # two fits of one trait count as their mean


def test_the_report_is_judged_on_the_records_and_people_of_the_fit():
    rng = np.random.default_rng(6)
    training, kind = 400, np.array([0, 0, 0, 0, 2, 4])
    genotypes = rng.binomial(2, 0.3, (kind.size, 500)).astype(np.uint8)
    records = {
        "kind": kind, "frequency": genotypes[:, :training].mean(axis=1) / 2, "sv_length": np.array([1, 1, 1, 1, 3, 900]), "chromosome": np.ones(kind.size, dtype=np.int64),
        "position": np.arange(1, kind.size + 1),
    }
    people = People(genotypes, records, {}, {}, {}, np.zeros(500), training, np.zeros((500, 2)), {})
    effects, fitted = np.array([0.5, 0.0, 9.0, 0.2, 0.3, -0.4]), np.array([0, 1, 3, 4, 5])  # the third record wasn't fitted, so its effect isn't in the truth
    scales = CODES_PER_ALLELE * genotypes[fitted, :training].std(axis=1)
    law = Drawn((effects[fitted] * scales / CODES_PER_ALLELE)[:, None] * np.array([0.9, 1.0, 1.1]))
    found = reported(people, effects, SimpleNamespace(store_rows=fitted, signed_scales=scales, posterior_draws=law))
    whole = effects[fitted] @ genotypes[fitted, :training]
    part = effects[5] * genotypes[5, :training]
    assert found["all variance"][-1] == pytest.approx(whole.var(), rel=1e-4) and found["all variance"][1] == pytest.approx(whole.var(), rel=1e-3)
    assert found["deletion share"][1] == pytest.approx(np.cov(part, whole, bias=True)[0, 1] / whole.var(), rel=1e-3) == found["deletion share"][-1]
    assert found["short_indel apart"][-1] == pytest.approx(0.09 * 2 * records["frequency"][4] * (1 - records["frequency"][4]), rel=1e-4)
    assert found["all variance"][0] == pytest.approx(0.81 * whole.var(), rel=1e-3) and found["all variance"][2] == pytest.approx(1.21 * whole.var(), rel=1e-3)


def test_knowing_where_a_record_lies_moves_its_prior_and_leaves_the_average_as_it_was(tmp_path: Path) -> None:
    (tmp_path / "elements.csv").write_text("start,end,unit\n100,249,0\n500,749,1\n1000,1149,0\n")
    (tmp_path / "units.csv").write_text("gene,harm\n1,0.1\n0,0.1\n")
    # A deletion reaches as far as it is long, an insertion has only its place, and an exon goes before other elements.
    position, kind, size = np.array([80.0, 80.0, 249.5, 700.0, 600.0, 300.0]), np.array([4, 6, 0, 4, 0, 0]), np.array([30, 30, 0, 400, 0, 0])
    assert works_of(tmp_path, position, kind, size).tolist() == [1, 0, 1, 1, 2, 0]
    rng, count = np.random.default_rng(3), 20_000
    position, kind, size = rng.uniform(1, 2_000, count), np.zeros(count, dtype=int), np.zeros(count, dtype=int)
    works = works_of(tmp_path, position, kind, size)
    effects = np.where(rng.random(count) < np.array([0.0, 0.5, 0.2])[works], np.array([0.0, 3.0, 1.0])[works] * rng.standard_normal(count), 0.0)
    copies = rng.integers(20, SAMPLE[HOME], (count, len(GROUPS)))
    np.savez(tmp_path / "sites.npz", copies=copies, kind=kind, position=position, size=size, many=effects)
    relation = Relation.of([tmp_path], "many", True)
    records = {"kind": kind, "frequency": copies[:, GROUPS.index(HOME)] / (2 * SAMPLE[HOME]), "works": works}
    before = relation.weights[relation.at(records)]
    exons, elements = relation.knowing(records, (1,)), relation.knowing(records, (1, 2))
    for after in (exons, elements):
        np.testing.assert_allclose(after.sum(axis=1), 1.0)
        np.testing.assert_allclose(after.mean(axis=0), before.mean(axis=0), atol=0.01)
    assert abs(exons[works == 1, 0].mean() - 0.5) < 0.03 and abs(exons[works != 1, 0].mean() - np.mean(effects[works != 1] == 0)) < 0.02
    assert abs(elements[works == 2, 0].mean() - 0.8) < 0.03 and elements[works == 0, 0].min() > 0.98


def test_a_region_whose_program_crashes_is_named_once_the_others_are_through(tmp_path, monkeypatch):
    for region in ("weak_0", "weak_1"):
        (tmp_path / region).mkdir()
        (tmp_path / region / "sites.npz").touch()

    def told(_workers, *command):
        region = command[command.index("--region") + 1]
        yield {"status": -9, "last": ["out of memory"]} if region == "weak_0" else {"region": region, "trait": "some_evolved", "method": "ridge", "scored": {}}

    monkeypatch.setattr(evolved_traits.side_by_side.Workers, "told", told)
    monkeypatch.setattr("sys.argv", ["evolved_traits", "fit", "--genomes", str(tmp_path), "--plan", "main", "--strengths", "weak", "--seeds", "0", "2", "--traits", "some_evolved",
                                     "--methods", "ridge", "--threads", "1", "--out", str(tmp_path / "fits.jsonl")])
    with pytest.raises(SystemExit, match="weak_0"):
        evolved_traits.main()
    line, = map(json.loads, (tmp_path / "fits.jsonl").read_text().splitlines())
    assert (line["region"], line["plan"], line["strength"]) == ("weak_1", "main", "weak")
