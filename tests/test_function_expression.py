from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from benchmarks import function_expression
from benchmarks.function_expression import ANY, OF_THE_GENE, OF_THE_SV, again, fitted, judge, mean_square, pair_columns, shuffled, single_effects
from sv_pgs.gene_changes import Transcript, Variant, gene_table


def test_single_effects_are_those_of_least_squares() -> None:
    rng = np.random.default_rng(1)
    basis = np.linalg.qr(np.column_stack([np.ones(200), rng.standard_normal((200, 3))]))[0]
    rows, outcome = rng.standard_normal((4, 200)), rng.standard_normal(200)
    rows[3] = basis[:, 1]  # nothing is left of it beyond the covariates
    effects, errors = single_effects(rows - (rows @ basis) @ basis.T, outcome - basis @ (basis.T @ outcome), 4)
    for row in range(3):
        design = np.column_stack([rows[row], basis])
        found, left, *_ = np.linalg.lstsq(design, outcome, rcond=None)
        assert effects[row] == pytest.approx(found[0])
        assert errors[row] == pytest.approx(np.sqrt(left[0] / 195 * np.linalg.inv(design.T @ design)[0, 0]))
    assert np.isnan(effects[3])


def test_an_sv_is_described_by_what_it_does_to_this_gene() -> None:
    exons = np.array([[1_100, 1_210], [1_300, 1_420], [1_500, 1_640]])
    gene = Transcript("this", True, exons, exons)
    other = Transcript("other", True, exons + 5_000, exons + 5_000)
    variants = [Variant(1_000, 1_700, "DEL"), Variant(6_000, 6_700, "DEL"), Variant(1_000, 1_250, "DUP"), Variant(1_050, 1_700, "DUP"), Variant(1_305, 1_305, "INS"), Variant(700, 899, "DEL"), Variant(700, 900, "DEL")]
    changes = {(line.variant, line.gene): line for line in gene_table([gene, other], variants, "A" * 7_000)}
    found = pd.DataFrame(pair_columns(gene, variants, np.arange(7), changes))
    assert found["copy lost"].tolist() == [1, 0, 0, 0, 1, 0, 0]
    assert found["copy added"].tolist() == [0, 0, 0, 1, 0, 0, 0]
    assert found["part doubled"].tolist() == [0, 0, 1, 0, 0, 0, 0]
    assert found["coding_share"].tolist() == pytest.approx([1, 0, 110 / 370, 1, 1, 0, 0])
    assert found["promoter_of_gene"].tolist() == [1, 0, 1, 1, 0, 0, 1]


def made(count: int, seed: int, strength: float) -> pd.DataFrame:
    """Pairs on 22 chromosomes whose effects are larger where a copy is lost and where the conservation is high."""
    rng = np.random.default_rng(seed)
    table = pd.DataFrame({
        "chrom": [f"chr{1 + index % 22}" for index in range(count)], "gene": [f"g{index // 4}" for index in range(count)], "sv": np.arange(count),
        "kind": rng.choice(["DEL", "DUP", "INS"], count), "length": np.exp(rng.uniform(4, 10, count)), "frequency": rng.uniform(0.01, 0.99, count),
        "distance": np.where(rng.random(count) < 0.1, 0, np.exp(rng.uniform(5, 13.8, count))),
        **{name: (rng.random(count) < 0.03).astype(float) for name in OF_THE_GENE}, **{name: rng.standard_normal(count) for name in OF_THE_SV},
    })
    level = np.log(0.01) - 0.2 * np.log1p(table["distance"]) + strength * (3 * table["copy lost"] + 0.5 * table["conservation"])
    for beside in ("", "_beside"):
        table[f"error{beside}"] = rng.uniform(0.03, 0.1, count)
        table[f"effect{beside}"] = rng.standard_normal(count) * np.sqrt(np.exp(level) + table[f"error{beside}"] ** 2)
    return table


def test_the_weights_of_the_annotations_are_found_again() -> None:
    table = made(40_000, 1, 1.0)
    columns = np.column_stack([np.log1p(table["distance"]), table["copy lost"], table["conservation"]])
    np.testing.assert_allclose(fitted(columns, table["effect"].to_numpy(), table["error"].to_numpy())[:4], [np.log(0.01), -0.2, 3.0, 0.5], atol=0.15)


@pytest.mark.parametrize("strength", [0.0, 1.0])
def test_annotations_gain_on_chromosomes_left_out_only_where_they_say_something(strength: float, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    table = made(11_000, 2, strength)
    for chrom, part in table.groupby("chrom"):
        part.to_csv(tmp_path / f"{chrom}.tsv.gz", sep="\t", index=False)
    monkeypatch.setattr(function_expression, "RESULTS", Path(function_expression.__file__).with_name("results") / "function_expression")
    judge(SimpleNamespace(found=tmp_path, out=tmp_path / "out", shuffles=1))
    summary = pd.read_csv(tmp_path / "out" / "summary.tsv", sep="\t").set_index("quantity")
    gain = summary.loc["gain in log likelihood on genes left out, annotations over baseline, all pairs together"]
    control = summary.loc["gain in log likelihood on genes left out, shuffled annotations over baseline, all pairs together"]
    assert control["value"] < 3
    assert gain["low"] > 20 if strength else gain["value"] < 3
    again(SimpleNamespace(found=tmp_path, out=tmp_path / "out", shuffles=1))
    second = pd.read_csv(tmp_path / "out" / "afterwards.tsv", sep="\t").set_index(["effects", "gain in log likelihood on genes left out"])["value"]
    assert abs(second["normal effects", "annotations over baseline"] - gain["value"]) < 0.01 * max(1.0, abs(gain["value"]))
    assert second["effects of any spread", "annotations over baseline"] > 20 if strength else second["effects of any spread", "annotations over baseline"] < 3


def test_a_few_huge_effects_do_not_hide_the_weights_where_any_spread_is_allowed() -> None:
    table = made(40_000, 3, 1.0)
    columns = np.column_stack([np.log1p(table["distance"]), table["copy lost"], table["conservation"]])
    effect = table["effect"].to_numpy().copy()
    effect[np.random.default_rng(3).choice(np.flatnonzero(table["copy lost"] == 0), 40, replace=False)] *= 60.0
    np.testing.assert_allclose(fitted(columns, effect, table["error"].to_numpy(), ANY)[1:4], [-0.2, 3.0, 0.5], atol=0.3)


def test_mean_squares_are_compared_at_the_same_distances() -> None:
    table = pd.DataFrame({"distance": [0, 0, 0, 50_000, 50_000, 50_000]})
    effect, error = np.array([3.0, 1.0, 1.0, 0.2, 0.1, 0.1]), np.zeros(6)
    chosen = np.array([True, False, False, True, False, False])
    assert mean_square(table, effect, error, chosen, ~chosen) == pytest.approx((9 + 0.04) / (1 + 0.01))


def test_shuffling_keeps_the_annotations_together_and_within_the_kind_and_length() -> None:
    table = made(3_000, 3, 0.0)
    names = [*OF_THE_GENE, *OF_THE_SV]
    other = shuffled(table, names, 1)
    assert not other[names].equals(table[names]) and other.drop(columns=names).equals(table.drop(columns=names))
    rows = {tuple(row): kind for row, kind in zip(table[names].to_numpy(), table["kind"])}
    assert all(rows[tuple(row)] == kind for row, kind in zip(other[names].to_numpy(), other["kind"]))
