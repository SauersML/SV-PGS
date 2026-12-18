"""Whether a fit is certified, and whether its model can be scored.

A fit is certified where the state it returns meets the outer criterion with every solve and search finished and every
diagnostic finite. A model that misses this is still scored and reported, since held-out accuracy measures it whatever
its convergence, and the report lists it with its codes. ``require_scorable`` refuses only a model whose fit failed;
no ``ScoringModel`` holds a value that cannot be scored.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from sv_pgs._typing import BoolArray, NDArray
from sv_pgs.config import InputError

FINITE_TERMS = ("remaining_gain", "mean_move", "noise_gain", "prediction_move")
"""The certificate's measured terms, one number a model: one that is not finite was not measured."""

PUBLISHED_WEIGHT, PUBLISHED_ERROR = "published_weight", "published_error"
"""The terms [models, scores] that a model with published scores has (``published_parts``)."""


FIT_FAILED = "the fit failed: "
"""How the refusal begins of a model whose fit has no solution on any route: the model has no effects, not even its covariates'."""
SIZE_OPEN = "the data leave its scores open: "
"""How the note begins of a model whose average is over scores that differ from it by more than its own size."""


def subset_refusals(refusals: Sequence[str], indices: Sequence[int]) -> tuple[str, ...]:
    """Select and renumber the model-indexed refusal notes written by ``stage2_wiring.fit_models``."""
    renumbered = {index: position for position, index in enumerate(indices)}
    selected = []
    for refusal in refusals:
        label, separator, reason = refusal.partition(": ")
        if not separator or not label.startswith("model "):
            raise ValueError(f"Fit refusal has no model index: {refusal}")
        index = int(label.removeprefix("model "))
        if index in renumbered:
            selected.append(f"model {renumbered[index]}: {reason}")
    return tuple(selected)


ENDING_TERMS = ("open_stages", "penalty_weights", "never_tried", "untried_weights", "refused_releases", "fell", "effective_effects", "draw_tolerance", "prior_settled", "chains_error")


def found_nothing(terms: Mapping[str, NDArray]) -> BoolArray:
    """Per model, whether the number of effects its data determine (``effective_effects``) is below half of ``draw_tolerance``,
    1 / (2K). All effects together are then worth less than the tolerance the fit is solved to: it cannot tell its prior
    from none, so how far its genetic scores spread says nothing about how well they are known. A published score doesn't count here: beside it the error of its weight is known, but not that of
    what the trait's own effects would add."""
    return np.asarray(terms["effective_effects"]) < 0.5 * np.asarray(terms["draw_tolerance"])


def ending_notes(terms: Mapping[str, np.ndarray], index: int) -> list[str]:
    """What stands with the word "converged" for model ``index``: it speaks for the last stage of the fit, whose criterion
    looks only at the penalty weights its plans were free to move, from the place it reached
    (``full_data_fit.FitCertificate``'s last terms), and it may have found nothing there (``found_nothing``)."""
    open_stages, weights, untried, names, refused, fell, *_, tolerance, _settled, chains = (np.asarray(terms[name])[index] for name in ENDING_TERMS)
    return [note for said, note in (
        (open_stages, f"stages of its fit that ended without meeting their criterion: {open_stages}"),
        (untried, f"{untried} of {weights} penalty weights were never tried: {names}"),
        (refused, f"{refused} of {weights} penalty weights were released and put back"),
        (fell, f"a stage of its fit ended at least {fell:.3g} nats below an earlier place of its own"),
        (found_nothing(terms)[index], ("beyond the published scores " if PUBLISHED_WEIGHT in terms else "") + "it found no genetic variance it can measure, so its genetic scores have no variance"),
        (chains > tolerance, f"its chains leave an error of {chains:.2g} of its score's variance, more than the {tolerance:.2g} that its draws have"),
    ) if said]


def what_was_left(terms: Mapping[str, np.ndarray], index: int) -> str:
    """How far model ``index``, whose fit did not converge, was from its criterion, as far as the search measured it: the gain its
    last look at the prior still promised. No measure of the scores: a fit can be close here and predict badly, or the reverse."""
    gain, enough = float(np.asarray(terms["remaining_gain"])[index]), 0.5 * float(np.asarray(terms["draw_tolerance"])[index])
    if gain <= enough and np.asarray(terms["never_tried"])[index]:
        return "its prior promised no more where it was searched, and nobody knows what the weights it never tried would gain"
    if np.isfinite(gain):
        return f"its prior still promised a gain of {gain:.3g} nats, and {enough:.2g} is where a fit has converged"
    looks = np.asarray(terms["outer_history"])[index][: int(np.asarray(terms["outer_history_count"])[index])]
    looks = looks[np.isfinite(looks)]
    return "how much its prior could still gain is not known at the state it returned" + (f"; the search's last look that could tell promised {looks[-1]:.3g} nats" if looks.size else "")


def acceptance(certificate: Mapping[str, NDArray], refusals: Sequence[str]) -> dict:
    """The verdict on the models a certificate's per-model terms and ``refusals`` are of (``fit_model.certificate_parts``):
    ``accepted``, and ``issues``, each a code, a severity and a detail. A fatal issue is what costs acceptance."""
    issues = []

    def issue(code: str, severity: str, detail: str) -> None:
        issues.append({"code": code, "severity": severity, "detail": detail})

    for code, failed in (("outer_criterion_met", ~np.asarray(certificate["outer_criterion_met"], dtype=bool)),
                         ("budget_unresolved", certificate["budget_unresolved"]), ("restored_best", certificate["restored_best"])):
        if np.any(failed):
            issue(code, "fatal", "At least one returned model failed this check")
    # Refused trials of the line search without a fixed point, not the state of the returned model.
    if np.any(certificate["unresolved"]):
        issue("unresolved_trials", "info", "Some refused trial states had no fixed point")
    for code in FINITE_TERMS:
        if not np.all(np.isfinite(certificate[code])):
            issue(code, "fatal", "Non-finite returned-state diagnostic")
    for index in range(len(certificate["outer_criterion_met"])):
        for note in ending_notes(certificate, index):
            issue("fit_ending", "info", f"model {index}: {note}")
    for reason in refusals:
        if f": {FIT_FAILED}" in reason:
            issue("fit_failed", "fatal", reason)
        elif "lattice check unresolved" in reason:
            issue("quadrature_unresolved", "fatal", reason)
        else:
            issue("fit_note", "info", reason)
    return {"accepted": not any(entry["severity"] == "fatal" for entry in issues), "issues": issues}


def unscorable_codes(decision: dict) -> list[str]:
    """The codes of an ``acceptance`` verdict that stop the model being scored: every other fatal code leaves it
    uncertified but scored."""
    return sorted({i["code"] for i in decision["issues"]} & {"fit_failed"})


def failures(refusals: Sequence[str], model_count: int) -> list[str]:
    """Per model, why its fit failed, empty where it didn't."""
    reasons = [""] * model_count
    for refusal in refusals:
        label, found, reason = refusal.partition(f": {FIT_FAILED}")
        if found:
            reasons[int(label.split(":")[0].removeprefix("model "))] = reason
    return reasons


def require_scorable(model) -> None:
    decision = acceptance(model.certificate, model.refusals)
    codes = unscorable_codes(decision)
    if codes:
        raise InputError(f"Model cannot be scored: {'; '.join(i['detail'] for i in decision['issues'] if i['code'] in codes)}")
