"""A fitted model's certification verdict, and what scoring it needs.

``acceptance`` certifies a returned state: its outer criterion met, no unresolved returned state, no open quadrature
check. A model that misses certification is still scored and reported, since held-out accuracy measures it whatever its
convergence, and the report lists it with its codes. ``require_scorable`` refuses only a model whose fit failed and
returned its covariates alone; no ``ScoringModel`` holds a value that cannot be scored.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from sv_pgs.data import InputError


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


ENDING_TERMS = ("open_stages", "penalty_weights", "never_tried", "refused_releases", "fell")


def ending_notes(terms: Mapping[str, np.ndarray], index: int) -> list[str]:
    """What stands with the word "converged" for model ``index``: it speaks for the last stage of the fit, whose criterion
    looks only at the penalty weights its plans were free to move, from the place it reached
    (``full_data_fit.FitCertificate``'s last terms)."""
    open_stages, weights, untried, refused, fell = (np.asarray(terms[name])[index] for name in ENDING_TERMS)
    if np.isnan(weights):
        return ["its fit did not record which penalty weights it never tried"]
    return [note for said, note in (
        (open_stages, f"stages of its fit that ended without meeting their criterion: {open_stages}"),
        (untried, f"{untried} of {weights} penalty weights were never tried"),
        (refused, f"{refused} of {weights} penalty weights were released and put back"),
        (fell, f"a stage of its fit ended at least {fell:.3g} nats below an earlier place of its own"),
    ) if said]


def acceptance(model) -> dict:
    issues = []
    terms = model.certificate
    count = len(model.model_names)

    def issue(code, severity, detail):
        issues.append({"code": code, "severity": severity, "detail": detail})

    for key, required in (("outer_criterion_met", True),
                          ("budget_unresolved", False), ("restored_best", False), ("far_field_scale", False)):
        if key not in terms:
            issue("missing_" + key, "fatal", "Returned-state diagnostic is absent")
            continue
        values = np.asarray(terms[key])
        if values.shape != (count,) or not np.all(np.isfinite(values)) or np.any(values != int(required)):
            issue(key, "fatal", "At least one returned model failed this check")
    # This is a historical count of refused trials without a fixed point, not the
    # convergence status of the returned state (OuterFit.unresolved). Legitimate
    # failed line-search trials must not quarantine a later accepted model.
    if "unresolved" in terms:
        values = np.asarray(terms["unresolved"])
        if values.shape != (count,) or not np.all(np.isfinite(values)) or np.any(values < 0):
            issue("invalid_trial_count", "fatal", "Invalid unresolved-trial history")
        elif np.any(values):
            issue("unresolved_trials", "info", "Some refused trial states had no fixed point")
    for key in ("remaining_gain", "mean_error", "mean_move", "noise_gain", "prediction_move", "far_field"):
        if key in terms and not np.all(np.isfinite(terms[key])):
            issue(key, "fatal", "Non-finite returned-state diagnostic")
    for index in range(count):
        for note in ending_notes(terms, index):
            issue("fit_ending", "info", f"model {index}: {note}")
    for reason in model.refusals:
        if ": the fit failed: " in reason:
            issue("fit_failed", "fatal", reason)
        elif "lattice check unresolved" in reason:
            issue("quadrature_unresolved", "fatal", reason)
        else:
            issue("fit_note", "info", reason)
    issue("approximate_inference", "info", "Local numerical acceptance does not establish posterior coverage or an exact evidence bound")
    return {"schema": "svpgs-acceptance-v1", "accepted": not any(i["severity"] == "fatal" for i in issues),
            "deployment_validated": False, "issues": issues}


def unscorable_codes(decision: dict) -> list[str]:
    """The codes of an ``acceptance`` verdict that stop the model being scored: every other fatal code leaves it
    uncertified but scored."""
    return sorted({i["code"] for i in decision["issues"]} & {"fit_failed"})


def require_scorable(model) -> None:
    codes = unscorable_codes(acceptance(model))
    if codes:
        raise InputError(f"Model cannot be scored: {', '.join(codes)}")
