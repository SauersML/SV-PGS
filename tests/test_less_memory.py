"""The memory a fit is given decides how the work is cut, not what the fit finds."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sv_pgs.config import TraitType
from tests.budgets import cpu_budget
from tests.stores import trait_store
from tests.test_stage2_wiring import _fit


@pytest.mark.parametrize(
    ("kind", "traits", "amounts"),
    [
        pytest.param(TraitType.QUANTITATIVE, 1, (1024, 512, 64), id="quantitative"),
        pytest.param(TraitType.BINARY, 1, (1024, 512, 64), id="yes/no"),
        pytest.param(TraitType.BINARY, 5, (1024, 64), id="five yes/no, side by side where they fit"),
    ],
)
def test_a_fit_is_the_same_with_less_memory(tmp_path: Path, kind: TraitType, traits: int, amounts: tuple[int, ...]) -> None:
    """To the bit, whatever number of ``amounts`` megabytes it is given."""
    store, covariate, trait, _genetic = trait_store(tmp_path / "store", 7, counts=(1_100, 300))
    targets = np.column_stack([trait if kind == TraitType.QUANTITATIVE else trait > np.quantile(trait, 0.7 - 0.1 * number) for number in range(traits)]).astype(float)
    training = np.repeat((np.arange(store.n_samples) < store.n_samples * 4 // 5)[:, None], traits, axis=1)
    roomy, *tighter = (
        _fit(store, covariate, targets, training, tmp_path / f"{megabytes}", 3, trait_types=(kind,) * traits, budget=cpu_budget(megabytes << 20))
        for megabytes in amounts
    )
    for fit in tighter:
        np.testing.assert_array_equal(fit.noise_variance, roomy.noise_variance)
        for own, other in zip(fit.scoring, roomy.scoring, strict=True):
            np.testing.assert_array_equal(own.coefficients, other.coefficients)
            np.testing.assert_array_equal(own.posterior_draws.shift, other.posterior_draws.shift)
            np.testing.assert_array_equal(own.alpha, other.alpha)
