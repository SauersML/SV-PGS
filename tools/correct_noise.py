"""Correct the noise of a model saved with its first mode's: uv run python tools/correct_noise.py MODEL CORRECTED

A quantitative trait's residual variance is the average of its modes' own, sum_c w_c sigma_c^2 (docs/model.md). A model
whose model.json has no ``noise_variance_of`` holds the first mode's sigma_0^2 instead, so its predictive variances are
wrong, and so is the covariates' covariance, which is the noise times a fixed matrix. The saved law has the modes'
weights and the ratios of their noises, so no new fit is needed: both are multiplied by
f = sum_c w_c sigma_c^2 / sigma_0^2. The corrected model goes to the new directory CORRECTED; MODEL is only read.
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from sv_pgs.artifact import load_model, save_model
from sv_pgs.config import TraitType
from sv_pgs.draw_laws import ProductMixtureDraws
from sv_pgs.warm_seeds import component_noises


def correct(source: Path, target: Path) -> None:
    """Write the model ``source`` with its mixture's noise to ``target``, and print each trait's factor f."""
    logging.getLogger("sv_pgs.artifact").setLevel(logging.ERROR)  # its warning asks for this script
    model = load_model(source)
    if "noise_variance_of" in json.loads((source / "model.json").read_text(encoding="utf-8")):
        raise SystemExit(f"{source} already holds its mixture's noise; nothing was written.")
    factors, scorings = np.ones(len(model.scoring)), list(model.scoring)
    for index, (name, scoring) in enumerate(zip(model.model_names, model.scoring)):
        law = scoring.posterior_draws
        if scoring.trait_type is TraitType.BINARY:
            print(f"{name}: nothing to correct, a binary trait")
        elif not isinstance(law, ProductMixtureDraws) or np.count_nonzero(law.weights) < 2:
            print(f"{name}: nothing to correct, one mode")
        else:
            # The first mode's noise where the mixture's is 1.
            factors[index] = 1.0 / component_noises(law, 1.0)[0]
            scorings[index] = replace(scoring, covariate_covariance=scoring.covariate_covariance * factors[index])
            print(f"{name}: f = {factors[index]:.6g}, noise variance {model.noise_variance[index]:.6g} -> {model.noise_variance[index] * factors[index]:.6g}")
    save_model(target, replace(model, noise_variance=model.noise_variance * factors, scoring=tuple(scorings)))
    print(f"wrote {target}" + ("" if np.any(factors != 1.0) else ", the same model marked as right"))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    correct(Path(sys.argv[1]), Path(sys.argv[2]))
