"""How many passes over the records a plan of the search takes, about solved fixed points of correlated columns, with the curvature the climb learns and without it."""
import warnings
from collections import Counter

import numpy as np
import pytest

import sv_pgs.scale_mixture_ep as engine
from sv_pgs.scale_mixture_ep import AnnotationGroup, MixtureHyperparameters, scale_mixture_prior
from tests.oracles import dense_mean_field, dense_mean_field_coupling, dense_mean_field_curvature

BYTES, TOLERANCE, LIMIT = 1 << 26, 1.0 / 128.0, 8_000


def _correlated(seed, variant_count=60, people=300):
    generator = np.random.default_rng(seed)
    nodes = np.linspace(np.log(1e-7), np.log(0.5), 24)
    position = generator.uniform(-1.0, 1.0, variant_count)
    prior = scale_mixture_prior(
        class_index=(generator.random(variant_count) < 0.35).astype(np.int64), log_variance_offset=np.log(generator.uniform(0.3, 1.0, variant_count)),
        annotation_design=np.column_stack([(generator.random(variant_count) < 0.4).astype(float), position, position**2, position**3]),
        annotation_groups=(AnnotationGroup(columns=np.array([0]), penalty=np.eye(1)), AnnotationGroup(columns=np.array([1, 2, 3]), penalty=np.eye(3))),
        nodes=nodes, floor=nodes[0] - 1.0, top=nodes[-1],
    )
    columns = generator.standard_normal((people, variant_count)) + 1.5 * np.repeat(generator.standard_normal((people, variant_count // 10)), 10, axis=1)
    columns = (columns - columns.mean(axis=0)) / columns.std(axis=0)
    effects = np.where(generator.random(variant_count) < 0.1, generator.normal(0.0, 0.2, variant_count), 0.0)
    outcome = columns @ effects + generator.standard_normal(people)
    return prior, nodes, columns.T @ columns, columns.T @ (outcome - outcome.mean())


def _counted(monkeypatch, learned):
    climbs, inner = [], engine._maximize_coefficients

    def climb(*given, **named):
        before = engine._PASSES_LEFT.get()[0]
        try:
            return inner(*given, **named)
        finally:
            climbs.append(before - engine._PASSES_LEFT.get()[0])

    monkeypatch.setattr(engine, "_maximize_coefficients", climb)
    if not learned:
        monkeypatch.setattr(engine, "_left_out", lambda left_out, *_rest: left_out)
    return climbs


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("width", (0.3, 1.5))
def test_a_plan_s_passes(monkeypatch, seed, width):
    prior, nodes, likelihood, linear = _correlated(seed)
    place = engine.log_normal_hyperparameters(prior, nodes[8], width * (nodes[1] - nodes[0]))
    cavity, moments = dense_mean_field(prior, place.coefficients, likelihood, linear, np.zeros(prior.variant_count), BYTES)
    start = MixtureHyperparameters(place.coefficients, np.full(len(prior.smoothing_blocks), np.inf))
    told = []
    for learned in (True, False):
        with monkeypatch.context() as patched:
            climbs, left = _counted(patched, learned), [LIMIT]
            allowance = engine._PASSES_LEFT.set(left)
            try:
                correction = engine.curvature_correction(
                    prior, place.coefficients, cavity, dense_mean_field_curvature(likelihood, moments), BYTES, TOLERANCE, dense_mean_field_coupling(likelihood, moments),
                )
                step = engine.hyper_step(prior, start, cavity, correction, BYTES, TOLERANCE)
                end = f"V {step.evidence:.4f}"
            except (engine.PlanTooLong, FloatingPointError) as error:
                end = f"{type(error).__name__} {str(error)[:80]}"
            finally:
                engine._PASSES_LEFT.reset(allowance)
            sizes = Counter(int(np.ceil(np.log2(max(climb, 1)))) for climb in climbs)
            told.append(f"{'learned' if learned else 'closed form'}: {LIMIT - left[0]} passes, {len(climbs)} climbs, longest {max(climbs, default=0)}, by powers of two {sorted(sizes.items())}, {end}")
    warnings.warn(f"PASSES seed {seed} width {width}: " + " | ".join(told))
