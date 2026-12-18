"""What a stand-in run tells the report step of the steps before it."""

from __future__ import annotations

from typing import Any

VARIANTS = {"small": {"in_the_fit": 20, "in_the_store": 30}, "gene_breaking": {"in_the_fit": 4, "in_the_store": 5}, "structural": {"in_the_fit": 2, "in_the_store": 3}}
"""The fit step's counts of variants, in the order in which a run reads them: a saved summary has its keys sorted."""
FLOORS = ((0.01, 0.3), (0.0001, 0.1))
"""The run config's ``fit_floors``."""


def step_summary(step: str, uncertified: Any = None) -> dict[str, Any]:
    """The summary of ``step``: no trait quarantined, and every fit certified but the ``uncertified``."""
    return {"fit": {"variants": VARIANTS}, "score": {"quarantined": {}, "uncertified": uncertified or {}}}[step]
