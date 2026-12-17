"""The memory a fit is given decides how the work is cut, not what the fit finds."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sv_pgs.config import TraitType
from tests.budgets import cpu_budget
from tests.stores import trait_store
from tests.test_stage2_wiring import _fit


@pytest.mark.parametrize("kind", [TraitType.QUANTITATIVE, TraitType.BINARY])
def test_a_fit_is_the_same_with_less_memory(tmp_path: Path, kind: TraitType) -> None:
    """To the bit, with a gigabyte, with half of it and with a sixteenth."""
    store, covariate, trait, _genetic = trait_store(tmp_path / "store", 7, counts=(1_100, 300))
    target = trait if kind == TraitType.QUANTITATIVE else (trait > np.quantile(trait, 0.7)).astype(float)
    training = np.arange(store.n_samples) < store.n_samples * 4 // 5
    roomy, *tighter = (
        _fit(store, covariate, target[:, None], training[:, None], tmp_path / f"{megabytes}", 3, trait_types=(kind,), budget=cpu_budget(megabytes << 20))
        for megabytes in (1024, 512, 64)
    )
    for fit in tighter:
        np.testing.assert_array_equal(fit.scoring[0].coefficients, roomy.scoring[0].coefficients)
        np.testing.assert_array_equal(fit.scoring[0].posterior_draws.shift, roomy.scoring[0].posterior_draws.shift)
        np.testing.assert_array_equal(fit.scoring[0].alpha, roomy.scoring[0].alpha)
        np.testing.assert_array_equal(fit.noise_variance, roomy.noise_variance)
