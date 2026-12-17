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
from sv_pgs.data import InputError

FINITE_TERMS = ("remaining_gain", "mean_move", "noise_gain", "prediction_move")
"""The certificate's measured terms, one number a model: one that is not finite was not measured."""


FAILED = "the fit failed: "
"""What the refusal of a model without a fit begins with."""


def failed_models(refusals: Sequence[str]) -> list[int]:
    """The indices of the models whose fit failed (``FAILED``): they have no effects and no scores."""
    return sorted({int(refusal.partition(": ")[0].removeprefix("model ")) for refusal in refusals if f": {FAILED}" in refusal})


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


ENDING_TERMS = ("open_stages", "penalty_weights", "never_tried", "refused_releases", "fell", "effective_effects", "draw_tolerance")


def found_nothing(terms: Mapping[str, NDArray]) -> BoolArray:
    """Per model, whether the number of effects its data determine (``effective_effects``) is below half of ``draw_tolerance``,
    1 / (2K). All effects together are then worth less than the tolerance the fit is solved to: it cannot tell its prior
    from none, so how far its genetic scores spread says nothing about how well they are known."""
    return np.asarray(terms["effective_effects"]) < 0.5 * np.asarray(terms["draw_tolerance"])


def ending_notes(terms: Mapping[str, np.ndarray], index: int) -> list[str]:
    """What stands with the word "converged" for model ``index``: it speaks for the last stage of the fit, whose criterion
    looks only at the penalty weights its plans were free to move, from the place it reached
    (``full_data_fit.FitCertificate``'s last terms), and it may have found nothing there (``found_nothing``)."""
    open_stages, weights, untried, refused, fell, *_ = (np.asarray(terms[name])[index] for name in ENDING_TERMS)
    return [note for said, note in (
        (open_stages, f"stages of its fit that ended without meeting their criterion: {open_stages}"),
        (untried, f"{untried} of {weights} penalty weights were never tried"),
        (refused, f"{refused} of {weights} penalty weights were released and put back"),
        (fell, f"a stage of its fit ended at least {fell:.3g} nats below an earlier place of its own"),
        (found_nothing(terms)[index], "it found no genetic variance it can measure, so its genetic scores have no variance"),
    ) if said]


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
        if f": {FAILED}" in reason:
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


def require_scorable(model) -> None:
    codes = unscorable_codes(acceptance(model.certificate, model.refusals))
    if codes:
        raise InputError(f"Model cannot be scored: {', '.join(codes)}")
