"""benchmarks/prior_study/altered.py: only what is named changes, and by as much as is named."""
import numpy as np
import pytest

from benchmarks.prior_study.altered import alter, described, parsed, tag_rows
from sv_pgs.dosage_store import CODES_PER_DOSAGE

PEOPLE = 40_000
GROUP = np.repeat([0, 1], PEOPLE // 2)
IS_SV = np.array([False, True, False, False, True, False])
POSITION = np.array([100, 210, 200, 900, 220, 1000])


def genotypes() -> np.ndarray:
    rng = np.random.default_rng(5)
    frequency = np.where(GROUP == 0, 0.3, 0.05)
    return (CODES_PER_DOSAGE * (rng.random((IS_SV.size, 2, PEOPLE)) < frequency).sum(axis=1)).astype(np.uint8)


def r2(first: np.ndarray, second: np.ndarray, members: np.ndarray) -> float:
    return float(np.corrcoef(first[members], second[members])[0, 1] ** 2)


@pytest.mark.parametrize("kind", ["misread", "missed"])
@pytest.mark.parametrize("wanted", [0.95, 0.5])
def test_an_error_has_the_squared_correlation_it_names_in_every_group(kind, wanted):
    truth, codes = genotypes(), genotypes()
    alter(codes, f"{kind}_{wanted}", IS_SV, POSITION, GROUP, GROUP == 0)
    np.testing.assert_array_equal(codes[~IS_SV], truth[~IS_SV])
    for row in np.flatnonzero(IS_SV):
        for group in (0, 1):
            assert r2(codes[row], truth[row], GROUP == group) == pytest.approx(wanted, abs=0.03)
        assert (kind == "missed") == bool(np.all(codes[row] <= truth[row]))


def test_a_person_misread_at_a_high_quality_is_misread_at_a_low_one():
    truth, better, worse = genotypes(), genotypes(), genotypes()
    alter(better, "missed_0.9", IS_SV, POSITION, GROUP, GROUP == 0)
    alter(worse, "missed_0.5", IS_SV, POSITION, GROUP, GROUP == 0)
    assert np.all(worse[(better != truth) & IS_SV[:, None]] < truth[(better != truth) & IS_SV[:, None]])


def test_a_tag_is_correlated_at_home_only_and_the_sv_stays():
    truth, codes = genotypes(), genotypes()
    alter(codes, "tagged_0.9", IS_SV, POSITION, GROUP, GROUP == 0)
    assert tag_rows(IS_SV, POSITION) == {1: 2, 4: 0}
    np.testing.assert_array_equal(codes[[1, 3, 4, 5]], truth[[1, 3, 4, 5]])
    for row, tag in {1: 2, 4: 0}.items():
        assert r2(codes[tag], truth[row], GROUP == 0) == pytest.approx(0.9, abs=0.02)
        assert r2(codes[tag], truth[row], GROUP == 1) < 0.01


def test_a_perfect_read_changes_nothing_and_a_wrong_name_is_refused():
    truth, codes = genotypes(), genotypes()
    alter(codes, "misread_1", IS_SV, POSITION, GROUP, GROUP == 0)
    np.testing.assert_array_equal(codes, truth)
    assert parsed("tagged_0.99") == ("tagged", 0.99) and described("misread_0.8") == "SVs misread to r2 0.8"
    for wrong in ("misread", "misread_1.2", "sharper_0.5"):
        with pytest.raises(ValueError):
            parsed(wrong)
