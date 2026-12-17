"""The prior's density as it changes with a record's length (``scale_mixture_prior``'s ``log_length``)."""
from __future__ import annotations

import numpy as np
import pytest

import sv_pgs.scale_mixture_ep as engine
from sv_pgs.scale_mixture_ep import (
    LENGTH_CELL,
    AnnotationGroup,
    Cavity,
    MixtureHyperparameters,
    class_log_density,
    embed_hyperparameters,
    hyper_step,
    initial_hyperparameters,
    scale_mixture_prior,
    tilted_moments,
    without_annotations,
)
from tests.oracles import INDEPENDENT_EFFECTS

NODES = np.linspace(-9.0, 3.0, 25)


def _prior(classes, log_length, annotation=None, nodes=NODES):
    count = len(classes)
    design = np.zeros((count, 0)) if annotation is None else np.asarray(annotation, dtype=np.float64)[:, None]
    groups = () if annotation is None else (AnnotationGroup(columns=np.zeros(1, dtype=np.int64), penalty=np.eye(1)),)
    return scale_mixture_prior(
        class_index=np.asarray(classes, dtype=np.int64), log_variance_offset=np.zeros(count), annotation_design=design, annotation_groups=groups,
        nodes=nodes, floor=nodes[0] + 1.0, top=nodes[-1] - 1.0, log_length=log_length,
    )


def _shared(prior, functions):
    """The coefficients whose functions (the shared density, each class's deviation, the change with length) are ``functions``."""
    basis = prior.coefficient_map[: prior.grid_size, : prior.pooled_size]
    return (np.asarray(functions) @ basis).ravel()


def test_a_records_density_is_its_classs_plus_its_log_length_times_one_function():
    lengths = np.array([1.0, 1.0, 1.0, 40.0, 50.0, 3000.0, 1.0, 45.0, np.nan, 1e5])
    classes = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2])
    prior = _prior(classes, np.log(lengths))
    functions = np.random.default_rng(3).normal(size=(5, NODES.size))
    functions -= functions.mean(axis=1, keepdims=True)
    held = np.log(lengths)
    held[8] = held[[6, 7, 9]].mean()  # the unknown length stands at its class's mean
    held[3:5] = held[3:5].mean()  # 40 and 50 bases are in one cell
    assert np.floor(np.log(40.0) / LENGTH_CELL) == np.floor(np.log(50.0) / LENGTH_CELL)
    expected = functions[0] + functions[1 + classes] + held[:, None] * functions[4]
    actual = engine._density_and_scale(prior, _shared(prior, functions))[0][prior.class_index]
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    np.testing.assert_array_equal(np.sort(np.concatenate(prior.class_rows)), np.arange(10))
    for position, rows in enumerate(prior.class_rows):
        np.testing.assert_array_equal(prior.class_index[rows], position)
    assert [block.name for block in prior.smoothing_blocks][-2:] == ["length roughness", "length location and width"]


@pytest.mark.parametrize("log_length", [None, np.zeros(8), np.full(8, np.log(7.0)), np.full(8, np.nan)])
def test_without_a_difference_in_length_the_prior_is_the_classes_alone(log_length):
    prior, plain = _prior(np.arange(8) % 3, log_length), _prior(np.arange(8) % 3, None)
    np.testing.assert_array_equal(prior.coefficient_map, plain.coefficient_map)
    np.testing.assert_array_equal(prior.class_index, plain.class_index)
    assert [block.name for block in prior.smoothing_blocks] == [block.name for block in plain.smoothing_blocks]


def test_annotations_join_a_fit_that_already_knows_lengths():
    generator = np.random.default_rng(4)
    prior = _prior(np.arange(40) % 2, generator.uniform(0.0, 9.0, 40), annotation=generator.normal(size=40))
    base = without_annotations(prior)
    assert base.scale_size == 0 and base.class_rows is not prior.class_rows
    coefficients = generator.normal(size=base.coefficient_size)
    joined = embed_hyperparameters(base, prior, MixtureHyperparameters(coefficients, np.arange(float(len(base.smoothing_blocks)))))
    # The same density, up to the rounding of a product with more columns.
    np.testing.assert_allclose(class_log_density(prior, joined.coefficients), class_log_density(base, coefficients), rtol=0.0, atol=1e-12)
    # The annotation is centred in its class, whatever the lengths there.
    for start in (0, 1):
        assert abs(prior.scale_design[start::2].mean()) < 1e-12
    np.testing.assert_array_equal(joined.log_smoothing[: len(base.smoothing_blocks)], np.arange(float(len(base.smoothing_blocks))))


def test_past_the_top_no_length_makes_a_density_rise():
    """Two classes that fall to the top, and a change with length that rises there without end."""
    prior = _prior(np.repeat([0, 1], 20), np.tile(np.linspace(0.0, 11.0, 20), 2))
    shapes = np.stack([-0.3 * np.square(NODES + 4.0), 0.0 * NODES, 0.2 * NODES, 0.04 * np.square(NODES + 5.0)])
    moved, held = engine.extended_lattice(prior, MixtureHyperparameters(_shared(prior, shapes - shapes.mean(axis=1, keepdims=True)), np.zeros(len(prior.smoothing_blocks))))
    before, after = class_log_density(prior, _shared(prior, shapes)), class_log_density(moved, held.coefficients)
    inside = NODES.size
    np.testing.assert_allclose(np.diff(after[:, :inside], axis=1), np.diff(before, axis=1), atol=1e-7)
    assert np.all(np.diff(after[:, inside - 1 :], axis=1) <= 1e-9)


def test_the_study_s_start_gives_every_length_one_density():
    from benchmarks.prior_study.arms import sparse_start

    prior = _prior(np.repeat([0, 1], 20), np.tile(np.linspace(0.0, 11.0, 20), 2))
    density = class_log_density(prior, sparse_start(prior, 0.5).coefficients)
    np.testing.assert_allclose(density, np.broadcast_to(density[0], density.shape), atol=1e-10)


def _normal_means(share_of_long: float, seed: int):
    """9,600 records of one base, of which one in a hundred has an effect, and 400 of 50 to 10,000 bases: each seen with its own noise."""
    generator = np.random.default_rng(seed)
    length = np.concatenate([np.ones(9600), np.exp(generator.uniform(np.log(50.0), np.log(1e4), 400))])
    share = np.where(length > 1.0, share_of_long, 0.01)
    effect = np.where(generator.random(length.size) < share, generator.normal(0.0, 3.0, length.size), 0.0)
    return length, effect, Cavity(precision=np.ones(length.size), shift=effect + generator.standard_normal(length.size))


def _fitted(length, cavity):
    prior = _prior(np.zeros(cavity.precision.size), None if length is None else np.log(length))
    fitted = hyper_step(prior, initial_hyperparameters(prior, 0.1), cavity, INDEPENDENT_EFFECTS, 1 << 26, 1.0 / 128.0)
    return prior, fitted, tilted_moments(prior, fitted.hyperparameters, cavity, 1 << 26, np).mean


@pytest.mark.parametrize(("share_of_long", "better"), [(0.3, True), (0.01, False)])
def test_long_records_get_a_share_of_effects_of_their_own_where_the_data_show_one(share_of_long, better):
    """Where long records often have an effect the fit says so and errs less on them; where they are like the others it costs nothing."""
    gains = []
    for seed in range(4):
        length, effect, cavity = _normal_means(share_of_long, seed)
        prior, fitted, means = _fitted(length, cavity)
        _plain, before, plain_means = _fitted(None, cavity)
        assert fitted.evidence >= before.evidence - 1.0 / 64.0
        long = length > 1.0
        gains.append(1.0 - np.mean(np.square(means - effect)[long]) / np.mean(np.square(plain_means - effect)[long]))
        if better:
            density = np.exp(class_log_density(prior, fitted.hyperparameters.coefficients))
            shares = density[:, NODES > 0.0].sum(axis=1)
            assert shares[prior.class_index[long]].mean() > 5.0 * shares[prior.class_index[~long]].mean()
    assert np.mean(gains) > 0.1 if better else np.mean(gains) > -0.02
