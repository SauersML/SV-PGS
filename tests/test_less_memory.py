"""The memory a fit is given decides how the work is cut, not what the fit finds."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sv_pgs import stage2_wiring
from sv_pgs.config import TraitType
from sv_pgs.fit_memory import FitSize
from sv_pgs.full_data_fit import MODE_ORDERS
from tests.budgets import cpu_budget
from tests.stores import trait_store
from tests.test_stage2_wiring import _fit


@pytest.mark.parametrize(
    ("kind", "traits", "amounts"),
    [
        pytest.param(TraitType.QUANTITATIVE, 1, (1024, 512, 0), id="quantitative"),
        pytest.param(TraitType.BINARY, 1, (1024, 512, 0), id="yes/no"),
        pytest.param(TraitType.QUANTITATIVE, 3, (1024, 0), id="three quantitative, side by side where they fit"),
        pytest.param(TraitType.QUANTITATIVE, 9, (4096, 0), id="more quantitative than sweep straight from the codes"),
        pytest.param(TraitType.BINARY, 5, (1024, 0), id="five yes/no, side by side where they fit"),
    ],
)
def test_a_fit_is_the_same_with_less_memory(tmp_path: Path, kind: TraitType, traits: int, amounts: tuple[int, ...], capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """To the bit, whatever number of ``amounts`` megabytes it is given beside the least that it asks for."""
    sizes: list[FitSize] = []
    monkeypatch.setattr(stage2_wiring, "request_size", lambda *request, sized=stage2_wiring.request_size, **more: sizes.append(sized(*request, **more)) or sizes[-1])
    store, covariate, trait, _genetic = trait_store(tmp_path / "store", 7, counts=(1_100, 300))
    noise = np.random.default_rng(8).normal(0.0, 0.3 * np.std(trait), (store.n_samples, traits)) * np.arange(traits)
    targets = trait[:, None] + noise
    if kind == TraitType.BINARY:
        targets = (targets > np.quantile(targets, 0.7 - 0.1 * np.arange(traits), axis=0).diagonal()).astype(float)
    training = np.repeat((np.arange(store.n_samples) < store.n_samples * 4 // 5)[:, None], traits, axis=1)
    fits, seats, least = [], [], 1 << 31
    for megabytes in amounts:
        fits.append(_fit(store, covariate, targets, training, tmp_path / f"{megabytes}", 3, trait_types=(kind,) * traits, budget=cpu_budget(least + (megabytes << 20))))
        learning = stage2_wiring._learning(store) if kind == TraitType.QUANTITATIVE else None
        least = stage2_wiring.least_bytes(sizes[0], stage2_wiring.kept_orders(MODE_ORDERS), cpu_budget(), learning)
        said = "".join(capfd.readouterr()).splitlines()
        seats += [int(line.split(" models to fit, ")[1].split()[0]) for line in said if " models to fit, " in line]
        assert np.all(fits[-1].noise_variance > 0.0), "\n".join(line for line in said if ": its fit " in line or "GB" in line)
    assert seats[0] == traits and (traits == 1 or seats[-1] < traits)
    roomy, *tighter = fits
    for fit in tighter:
        np.testing.assert_array_equal(fit.noise_variance, roomy.noise_variance)
        for own, other in zip(fit.scoring, roomy.scoring, strict=True):
            np.testing.assert_array_equal(own.coefficients, other.coefficients)
            np.testing.assert_array_equal(*(one.posterior_draws.tile(0, one.coefficients.size) for one in (own, other)))
            np.testing.assert_array_equal(own.alpha, other.alpha)
