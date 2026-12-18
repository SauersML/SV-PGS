"""What a fit says of itself, and whether its model can be scored.

A trait's fit has settled where the starts of its chains agree on what its data say (``settled``). A model whose fit hasn't is still scored and reported, since held-out accuracy
measures it all the same, and the report lists it. ``require_scorable`` refuses only a model whose fit failed; no ``ScoringModel`` holds a value that cannot be scored."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from sv_pgs._typing import BoolArray, NDArray
from sv_pgs.config import InputError
from sv_pgs.settled import Verdict

PUBLISHED_WEIGHT, PUBLISHED_ERROR = "published_weight", "published_error"
"""The terms [models, scores] that a model with published scores has (``published_parts``)."""


FIT_FAILED = "the fit failed: "
"""How the refusal begins of a model whose fit has no solution on any route: the model has no effects, not even its covariates'."""

LAW_TERMS = {
    "law_apart": "apart", "law_apart_error": "error", "law_evidence": "evidence", "law_chance": "chance", "law_change": "change", "law_change_error": "change_error", "law_alike": "alike",
    "law_drift": "drift",
}
"""What is saved of the ``Verdict`` on a law, under which names."""


@dataclass(frozen=True)
class FitCertificate:
    """What one model's fit says of itself, saved beside the model.

    ``settled``: whether it has settled, as every fit has that learned no law. ``notes``: what there is to say of it, in words. ``found_nothing``: whether it has the covariates alone,
    since no record can tell anything about the trait. ``chains_error``: how far its chains' halves lie apart, as a share of the score's variance, NaN for a model that no chains sampled.
    ``law``: the numbers of the verdict on the law that it learned (``LAW_TERMS``), none where it learned none."""

    settled: bool
    notes: tuple[str, ...]
    found_nothing: bool = False
    chains_error: float = np.nan
    law: dict[str, float] = field(default_factory=dict)

    @classmethod
    def of(cls, verdict: Verdict | None, *, settled: bool, notes: tuple[str, ...], chains_error: float) -> FitCertificate:
        """That of a sampled model, with the ``verdict`` on its law where it learned one."""
        return cls(settled, notes, chains_error=chains_error, law={} if verdict is None else {term: float(getattr(verdict, name)) for term, name in LAW_TERMS.items()})


def certificate_terms(certificates: Sequence[FitCertificate]) -> dict[str, NDArray]:
    """The certificates' terms as a model's file holds them, one entry a model."""
    return {name: np.array([getattr(own, name) for own in certificates]) for name in ("settled", "found_nothing", "chains_error")} | {
        term: np.array([own.law.get(term, np.nan) for own in certificates]) for term in LAW_TERMS
    }


def refusals_of(certificates: Sequence[FitCertificate]) -> tuple[str, ...]:
    """The certificates' notes, each with its model's index."""
    return tuple(f"model {index}: {note}" for index, own in enumerate(certificates) for note in own.notes)


def subset_refusals(refusals: Sequence[str], indices: Sequence[int]) -> tuple[str, ...]:
    """Select and renumber the notes that ``refusals_of`` wrote."""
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


def acceptance(settled: BoolArray, refusals: Sequence[str]) -> dict:
    """The verdict on the models of which ``settled`` and ``refusals`` speak: ``accepted``, and ``issues``, each a code, a severity and a detail. A fatal issue is what costs acceptance."""
    issues = [{"code": "not_settled", "severity": "fatal", "detail": f"model {index}: its fit did not settle"} for index in np.flatnonzero(~np.asarray(settled, dtype=bool)).tolist()]
    for reason in refusals:
        code, severity = ("fit_failed", "fatal") if f": {FIT_FAILED}" in reason else ("fit_note", "info")
        issues.append({"code": code, "severity": severity, "detail": reason})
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
    decision = acceptance(model.converged, model.refusals)
    codes = unscorable_codes(decision)
    if codes:
        raise InputError(f"Model cannot be scored: {'; '.join(i['detail'] for i in decision['issues'] if i['code'] in codes)}")
