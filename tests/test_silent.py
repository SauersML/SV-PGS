"""The fixed test for fits that find nothing, on made-up fits whose verdict is known."""
import pytest

from benchmarks import silent


def _row(seed: int, method: str, r2: str, group: str, scenario: str = "sparse", **other: str) -> dict[str, str]:
    return {"group": group, "scenario": scenario, "heritability": "0.008", "seed": str(seed), "method": method, "r2": r2, "slope": "1", "expected_slope": "1", "log_loss_saved": "0.001",
            "score_size": "0.5" if r2 else ""} | other


def _stored() -> list[dict[str, str]]:
    return [_row(seed, method, r2, group) for seed, group, before in ((330, silent.SILENT, ""), (331, silent.BESIDE, "0.2")) for method, r2 in (("svpgs", before), ("ridge", "0.1"))]


def test_a_repair_that_finds_what_ridge_finds_and_keeps_the_rest_passes():
    text, passed = silent.table(_stored(), [_row(330, "svpgs", "0.11", ""), _row(331, "svpgs", "0.2", "")])
    assert passed and text.endswith("\npassed") and "silent: 0 of 1 without a score, before 1" in text


@pytest.mark.parametrize("now", [
    [_row(330, "svpgs", "", ""), _row(331, "svpgs", "0.2", "")],  # still no fit
    [_row(330, "svpgs", "0.11", "", score_size="0.001"), _row(331, "svpgs", "0.2", "")],  # an empty score
    [_row(330, "svpgs", "0.05", ""), _row(331, "svpgs", "0.2", "")],  # a score, but far behind ridge regression's
    [_row(330, "svpgs", "0.11", "", slope="0.3"), _row(331, "svpgs", "0.2", "")],  # so large that people are predicted worse than without it
    [_row(330, "svpgs", "0.11", ""), _row(331, "svpgs", "0.19", "")],  # paid for by the trait beside it
    [_row(330, "svpgs", "0.11", ""), _row(331, "svpgs", "", "")],
])
def test_a_repair_that_only_makes_noise_or_costs_the_others_does_not(now):
    assert not silent.table(_stored(), now)[1]


def test_a_trait_without_a_fit_is_an_error():
    with pytest.raises(ValueError, match="sparse_0.008_331"):
        silent.table(_stored(), [_row(330, "svpgs", "0.11", "")])
