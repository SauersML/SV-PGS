from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from benchmarks import function_expression
from benchmarks.function_expression import OF_THE_GENE, OF_THE_SV, again, judge, shuffled, single_effects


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
