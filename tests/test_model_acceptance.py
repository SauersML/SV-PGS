"""Which saved fits count as settled and which can be scored (``model_acceptance``)."""
from types import SimpleNamespace

import numpy as np
import pytest

from sv_pgs.model_acceptance import FIT_FAILED, LAW_TERMS, FitCertificate, acceptance, certificate_terms, failures, refusals_of, require_scorable, subset_refusals
from sv_pgs.settled import Verdict


def test_only_a_fit_that_settled_is_accepted_whatever_its_notes_say():
    assert acceptance(np.array([True]), ("model 0: no variable genetic columns",)) == {
        "accepted": True, "issues": [{"code": "fit_note", "severity": "info", "detail": "model 0: no variable genetic columns"}],
    }
    verdict = acceptance(np.array([True, False]), ())
    assert not verdict["accepted"] and [(issue["code"], issue["severity"], issue["detail"]) for issue in verdict["issues"]] == [("not_settled", "fatal", "model 1: its fit did not settle")]


def test_a_model_that_did_not_settle_is_scorable_but_a_failed_fit_is_not():
    model = SimpleNamespace(refusals=("model 0: its starts lie apart",), converged=np.array([False]))
    require_scorable(model)
    model.refusals = (f"model 0: {FIT_FAILED}it ran out of memory",)
    with pytest.raises(ValueError, match="it ran out of memory"):
        require_scorable(model)
    assert failures(model.refusals, 2) == ["it ran out of memory", ""]


def test_the_terms_have_an_entry_a_model_and_the_notes_their_model_s_index():
    verdict = Verdict(False, ("its starts lie apart",), "", *(0.01 * number for number in range(1, 12)))
    fits = [FitCertificate(True, ("no records",), found_nothing=True), FitCertificate.of(verdict, settled=False, notes=verdict.reasons, chains_error=0.02), FitCertificate(True, ())]
    terms = certificate_terms(fits)
    assert terms["settled"].tolist() == [True, False, True] and terms["found_nothing"].tolist() == [True, False, False]
    np.testing.assert_array_equal(terms["chains_error"], [np.nan, 0.02, np.nan])
    for term, name in LAW_TERMS.items():
        np.testing.assert_array_equal(terms[term], [np.nan, getattr(verdict, name), np.nan])
    assert refusals_of(fits) == ("model 0: no records", "model 1: its starts lie apart")
    assert subset_refusals(refusals_of(fits), [1]) == ("model 0: its starts lie apart",)
