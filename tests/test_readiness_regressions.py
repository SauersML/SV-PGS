"""Executable regressions for the October readiness review; all inputs are synthetic."""
import dataclasses
from types import SimpleNamespace
import os

import numpy as np
import pytest

from all_of_us.effects import variant_effects
from all_of_us.run import genotype_file_fingerprint
from sv_pgs.content_identity import file_digest
from tests.oracles import normal_law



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
    model = SimpleNamespace(store_rows=np.array([0]), signed_scales=np.array([127.]),
                            coefficients=np.array([1.]), posterior_draws=dataclasses.replace(normal_law(np.zeros(1), np.ones(1), 2), values=np.array([[1.25, 1.75]], dtype=np.float32)))
    effects = variant_effects(model, np.array([127]), 1 << 20)
    np.testing.assert_allclose(effects.standard_deviation, [np.sqrt((.25**2 + .75**2) / 2)])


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


def _certificate():
    from sv_pgs.model_acceptance import ENDING_TERMS, FINITE_TERMS
    return {name: np.array([0.]) for name in ('unresolved', 'budget_unresolved', 'restored_best', *FINITE_TERMS, *ENDING_TERMS)} | {'outer_criterion_met': np.array([True])}


def test_acceptance_fails_unresolved_fits_but_allows_null_notes():
    from sv_pgs.model_acceptance import ENDING_TERMS, FINITE_TERMS, acceptance
    good, notes = _certificate(), ('no variable genetic columns',)
    assert acceptance(good, notes)['accepted']
    bad = {'outer_criterion_met': False, 'budget_unresolved': 1, 'restored_best': True} | {name: np.nan for name in FINITE_TERMS}
    for term, value in bad.items():
        verdict = acceptance(good | {term: np.array([value])}, notes)
        assert not verdict['accepted'] and [issue['code'] for issue in verdict['issues'] if issue['severity'] == 'fatal'] == [term]
        with pytest.raises(KeyError, match=term):
            acceptance({name: values for name, values in good.items() if name != term}, notes)
    for term in ENDING_TERMS:
        with pytest.raises(KeyError, match=term):
            acceptance({name: values for name, values in good.items() if name != term}, notes)
    assert acceptance(good | {'unresolved': np.array([3])}, notes)['accepted']  # Failed trials do not invalidate a converged final state.
    assert not acceptance(good, ('lattice check unresolved: refit failed',))['accepted']


def test_an_uncertified_model_is_scorable_but_a_failed_fit_is_not():
    from sv_pgs.model_acceptance import require_scorable
    model = SimpleNamespace(refusals=('lattice check unresolved: refit failed',),
                            certificate=_certificate() | {name: np.array([value]) for name, value in
                                                          (('outer_criterion_met', False), ('budget_unresolved', 1), ('restored_best', True))})
    require_scorable(model)
    model.refusals = ('model 0: models 0: the fit failed: a starting point has no certified fixed point',)
    with pytest.raises(ValueError, match='fit_failed'):
        require_scorable(model)


def test_portable_layout_accepts_new_people_but_refuses_wrong_equal_length_allele(tmp_path):
    import json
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


def test_exact_zero_draws_are_neither_positive_nor_negative_effects():
    from sv_pgs.draw_laws import SweepDraws

    law = SweepDraws(class_index=np.zeros(1, dtype=np.int64), log_scale=np.zeros(1), log_density=np.zeros((1, 1)), log_variance_grid=np.zeros(1),
                     values=np.array([[0., 0., -1., 1.]], dtype=np.float32))
    model = SimpleNamespace(store_rows=np.array([0]), signed_scales=np.array([127.]), coefficients=np.array([0.]), posterior_draws=law)
    effects = variant_effects(model, np.array([127]), 1 << 20)
    assert effects.probability_positive[0] == .25
    assert effects.probability_negative[0] == .25
