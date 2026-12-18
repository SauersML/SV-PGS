"""The effects step reads the law each fit learned."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from all_of_us.effects import variant_effects
from tests.oracles import normal_law
from tests.workspace import BUDGET, _bindings, _Recorder, before_the_fit, fitting  # noqa: F401  (fixtures)


def test_a_record_s_effect_is_what_the_trait_s_own_data_say():
    """What related traits add moves the score's coefficients, not the effects that are told."""
    model = SimpleNamespace(store_rows=np.array([0]), signed_scales=np.array([127.]), coefficients=np.array([1.]), posterior_draws=normal_law(np.array([1.02]), np.array([.01]), 64))
    effects = variant_effects(model, np.array([127]))
    np.testing.assert_allclose([effects.mean[0], effects.standard_deviation[0]], [1.02, .01])
    np.testing.assert_allclose(effects.probability_positive + effects.probability_negative, 1.0)
