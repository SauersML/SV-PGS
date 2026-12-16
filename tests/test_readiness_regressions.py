"""Executable regressions for the October readiness review; all inputs are synthetic."""
from types import SimpleNamespace
import os

import numpy as np

from all_of_us.effects import variant_effects
from all_of_us.run import genotype_file_fingerprint
from sv_pgs.content_identity import file_digest
from sv_pgs.draw_laws import DenseDraws

ENDED = dict.fromkeys(("open_stages", "penalty_weights", "never_tried", "refused_releases", "fell"), np.zeros(1))


def test_middle_edit_invalidates_fingerprint_even_when_size_and_mtime_are_restored(tmp_path):
    path = tmp_path / 'genotypes.bcf'
    path.write_bytes(b'a' * 200_000)
    stamp = path.stat()
    before = genotype_file_fingerprint(path)
    with path.open('r+b') as handle:
        handle.seek(100_000)
        handle.write(b'b')
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert genotype_file_fingerprint(path) != before
    assert file_digest(path) == genotype_file_fingerprint(path)[1]


def test_effect_uncertainty_is_centered_on_the_known_mean():
    draws = np.random.default_rng(1).normal(1, .01, (1, 64))
    model = SimpleNamespace(store_rows=np.array([0]), signed_scales=np.array([127.]),
                            coefficients=np.array([1.]), posterior_draws=DenseDraws(draws))
    effects = variant_effects(model, np.array([127]), 1 << 20)
    expected = np.sqrt(np.mean((draws - 1) ** 2))
    assert expected > 0
    np.testing.assert_allclose(effects.standard_deviation, [expected])


def test_exact_feature_identity_disambiguates_equal_length_and_symbolic_alleles():
    from sv_pgs.feature_identity import chromosome_identity
    args = dict(genome_build='GRCh38', chromosome='chr1', positions=[101], refs=['A'], alts=['C'],
                identifiers=['v1'], ends=[None], sv_types=[None], sv_lengths=[np.nan], codes_per_unit=[127], value_origin=[0])
    reference = chromosome_identity(**args)
    for change in (dict(alts=['G']), dict(refs=['C'], alts=['A']), dict(genome_build='GRCh37'),
                   dict(codes_per_unit=[100]), dict(value_origin=[1]), dict(identifiers=['v2'])):
        assert chromosome_identity(**(args | change)) != reference
    sv = args | dict(alts=['<DEL>'], ends=[501], sv_types=['DEL'], sv_lengths=[400])
    assert chromosome_identity(**sv) != chromosome_identity(**(sv | dict(ends=[601])))


def test_acceptance_fails_unresolved_fits_but_allows_null_notes():
    from sv_pgs.model_acceptance import acceptance
    model = SimpleNamespace(model_names=('null',), scoring=(), refusals=('no variable genetic columns',),
                            certificate=dict(outer_criterion_met=np.array([True]), unresolved=np.array([0]),
                                             budget_unresolved=np.array([0]), restored_best=np.array([False]), far_field_scale=np.array([0.]), **ENDED))
    assert acceptance(model)['accepted']
    assert not acceptance(model)['deployment_validated']
    for term, value in (('outer_criterion_met', False), ('budget_unresolved', 1), ('restored_best', True)):
        bad = SimpleNamespace(**(vars(model) | {'certificate': model.certificate | {term: np.array([value])}}))
        assert not acceptance(bad)['accepted']
    model.certificate['unresolved'] = np.array([3])
    assert acceptance(model)['accepted']  # Failed trials do not invalidate a converged final state.
    model.refusals = ('lattice check unresolved: refit failed',)
    assert not acceptance(model)['accepted']


def test_an_uncertified_model_is_scorable_but_a_failed_fit_is_not():
    from sv_pgs.model_acceptance import require_scorable
    import pytest
    model = SimpleNamespace(model_names=('trait',), scoring=(), refusals=('lattice check unresolved: refit failed',),
                            certificate=dict(outer_criterion_met=np.array([False]), unresolved=np.array([0]),
                                             budget_unresolved=np.array([1]), restored_best=np.array([True]), far_field_scale=np.array([0.]), **ENDED))
    require_scorable(model)
    model.refusals = ('model 0: models 0: the fit failed: a starting point has no certified fixed point',)
    with pytest.raises(ValueError, match='fit_failed'):
        require_scorable(model)


def test_portable_layout_accepts_new_people_but_refuses_wrong_equal_length_allele(tmp_path):
    import json
    import pytest
    from sv_pgs.feature_identity import IDENTITY_FILE, chromosome_identity
    from sv_pgs.artifact import predict
    from sv_pgs.dosage_store import DosageStore
    from tests.test_dosage_store import _write_store
    from tests.test_artifact import _model, _budget
    first, second = tmp_path / 'train', tmp_path / 'new_people'
    rng = np.random.default_rng(44)
    for root in (first, second):
        _write_store(root, [{'chr22': rng.integers(0, 2001, size=(30, 40))}])
    with DosageStore.open(first) as store:
        positions = store.variant_table.position.tolist()
    args = dict(genome_build='GRCh38', chromosome='chr22', positions=positions, refs=['A'] * 30,
                alts=['C'] * 30, identifiers=[str(i) for i in range(30)], ends=[None] * 30,
                sv_types=[None] * 30, sv_lengths=[np.nan] * 30, codes_per_unit=[127] * 30, value_origin=[0] * 30)
    for root in (first, second):
        (root / IDENTITY_FILE).write_text(json.dumps({'chr22': chromosome_identity(**args)}))
    model = _model(rng, first)
    with DosageStore.open(second) as store:
        assert np.isfinite(predict(model, store, np.arange(4), np.zeros((4, 2)), _budget()).linear_predictor).all()
    args['alts'][0] = 'G'
    (second / IDENTITY_FILE).write_text(json.dumps({'chr22': chromosome_identity(**args)}))
    with DosageStore.open(second) as store, pytest.raises(ValueError, match='variant layout'):
        predict(model, store, np.arange(4), np.zeros((4, 2)), _budget())


def test_mixture_effect_summaries_include_rare_components_without_draw_noise():
    from scipy.special import ndtr
    from sv_pgs.draw_laws import ProductMixtureDraws
    # One node, two tilted normal components with known mean/variance.
    law = ProductMixtureDraws(class_index=np.array([0]), log_scale=np.array([0.]), log_density=np.array([[0.]]),
                             log_variance_grid=np.array([0.]), shift=np.array([[0.], [2.]]), omega=np.array([[1.], [1.]]),
                             weights=np.array([.999, .001]), key=(1, 2), draw_count=1)
    center = np.array([.001])
    variance, positive = law.marginal_summary(0, 1, center)
    np.testing.assert_allclose(variance, [.5 + .999 * .001**2 + .001 * .999**2])
    np.testing.assert_allclose(positive, [.999 * .5 + .001 * ndtr(np.sqrt(2))])


def test_a_band_accelerated_full_data_fit_is_accepted_and_only_the_pure_summary_route_is_truncated():
    from sv_pgs.model_acceptance import acceptance
    certificate = dict(outer_criterion_met=np.array([True]), unresolved=np.array([0]), budget_unresolved=np.array([0]),
                       restored_best=np.array([False]), **ENDED)
    # The band-accelerated full-data route records the band's far-field diagnostic and a far-field scale of 0.
    accelerated = SimpleNamespace(model_names=('model',), scoring=(), refusals=(),
                                  certificate=certificate | {'far_field': np.array([0.03]), 'far_field_scale': np.array([0.0])})
    assert acceptance(accelerated)['accepted']
    # The pure summary route left its far field out of the likelihood and records the measured scale.
    summary = SimpleNamespace(**(vars(accelerated) | {'certificate': accelerated.certificate | {'far_field_scale': np.array([1.2])}}))
    assert not acceptance(summary)['accepted'] and 'far_field_scale' in {issue['code'] for issue in acceptance(summary)['issues']}


def test_exact_zero_draws_are_neither_positive_nor_negative_effects():
    model = SimpleNamespace(store_rows=np.array([0]), signed_scales=np.array([127.]), coefficients=np.array([0.]),
                            posterior_draws=DenseDraws(np.array([[0., 0., -1., 1.]])))
    effects = variant_effects(model, np.array([127]), 1 << 20)
    assert effects.probability_positive[0] == .25
    assert effects.probability_negative[0] == .25
