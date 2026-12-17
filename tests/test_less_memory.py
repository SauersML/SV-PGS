"""The memory a fit is given decides how the work is cut, not what the fit finds."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sv_pgs.config import TraitType
from tests.budgets import cpu_budget, pin_route
from tests.stores import trait_store
from tests.test_stage2_wiring import _fit

CUT_BY_MEMORY = pytest.mark.xfail(strict=True, raises=AssertionError, reason="LD blocks are cut by the free memory")


@pytest.mark.parametrize("kind", [pytest.param(TraitType.QUANTITATIVE, marks=CUT_BY_MEMORY), TraitType.BINARY])
def test_a_fit_is_the_same_with_less_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: TraitType) -> None:
    """To the bit, with a gigabyte and with a sixteenth of it, which holds an LD block of 768 records but not the longer chromosome as one."""
    pin_route(monkeypatch, "samples")
    store, covariate, trait, _genetic = trait_store(tmp_path / "store", 7, counts=(1_100, 300))
    target = trait if kind == TraitType.QUANTITATIVE else (trait > np.quantile(trait, 0.7)).astype(float)
    training = np.arange(store.n_samples) < store.n_samples * 4 // 5
    roomy, tight = (
        _fit(store, covariate, target[:, None], training[:, None], tmp_path / f"{megabytes}", 3, trait_types=(kind,), budget=cpu_budget(megabytes << 20))
        for megabytes in (1024, 64)
    )
    np.testing.assert_array_equal(tight.scoring[0].coefficients, roomy.scoring[0].coefficients)
    np.testing.assert_array_equal(tight.scoring[0].posterior_draws.shift, roomy.scoring[0].posterior_draws.shift)
    np.testing.assert_array_equal(tight.scoring[0].alpha, roomy.scoring[0].alpha)
    np.testing.assert_array_equal(tight.noise_variance, roomy.noise_variance)
