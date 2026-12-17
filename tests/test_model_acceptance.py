"""Which saved fits count as converged and which can be scored (``model_acceptance``)."""
from types import SimpleNamespace

import numpy as np
import pytest

from sv_pgs.model_acceptance import ENDING_TERMS, FINITE_TERMS, acceptance, failures, require_scorable


def _certificate():
    return {name: np.array([0.]) for name in ('unresolved', 'budget_unresolved', 'restored_best', *FINITE_TERMS, *ENDING_TERMS)} | {'outer_criterion_met': np.array([True])}


def test_acceptance_fails_unresolved_fits_but_allows_null_notes():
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
    # A fit that found nothing is a result, and the verdict says so.
    verdict = acceptance(good | {'effective_effects': np.array([1e-3]), 'draw_tolerance': np.array([1 / 64])}, notes)
    assert verdict['accepted'] and [issue['detail'] for issue in verdict['issues'] if issue['code'] == 'fit_ending'] == [
        'model 0: it found no genetic variance it can measure, so its genetic scores have no variance']
    # So does one whose chains disagree by more than its draws' own error. A trait that no chains sampled has no such number.
    said = {error: [issue['detail'] for issue in acceptance(good | {'effective_effects': np.array([1.0]), 'draw_tolerance': np.array([1 / 64]), 'chains_error': np.array([error])}, notes)['issues']
                    if issue['code'] == 'fit_ending'] for error in (0.03, 0.01, np.nan)}
    assert [len(details) for details in said.values()] == [1, 0, 0] and 'its chains leave an error of 0.03' in said[0.03][0]


def test_an_uncertified_model_is_scorable_but_a_failed_fit_is_not():
    model = SimpleNamespace(refusals=('lattice check unresolved: refit failed',),
                            certificate=_certificate() | {name: np.array([value]) for name, value in
                                                          (('outer_criterion_met', False), ('budget_unresolved', 1), ('restored_best', True))})
    require_scorable(model)
    model.refusals = ('model 0: models 0: the fit failed: a starting point has no certified fixed point',)
    with pytest.raises(ValueError, match='a starting point has no certified fixed point'):
        require_scorable(model)
    assert failures(model.refusals, 2) == ['a starting point has no certified fixed point', '']
