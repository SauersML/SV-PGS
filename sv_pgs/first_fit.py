"""What a fit on some of the people leaves to one on more of them, as the first fit of ``sv-pgs fit`` to the second: the law of a trait's effects, and where its chains ended.

A law learned from most of the people is hardly another one with the rest of them. So it isn't learned again: the chains go on under it from where they stood, and only the new people's word on the
effects is new. That is for a measured trait whose first fit had settled. Any other is fitted as if there had been no first fit."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from sv_pgs._typing import F32Array, F64Array, I64Array
from sv_pgs.annotation_design import LawColumns
from sv_pgs.config import TraitType
from sv_pgs.effect_law import TRAIT, SavedLaw, own_count
from sv_pgs.posterior_chains import CHAINS, Stood

if TYPE_CHECKING:
    from sv_pgs.artifact import FittedModel


@dataclass(frozen=True)
class Ended:
    """The trait ``index`` of the saved model of an earlier fit. Its arrays are read from their file when a fit asks for them."""

    model: FittedModel
    index: int
    row_of: I64Array | None = None
    """The number that each row of the saved model's store has in this fit, None where it is the same (``gene_records``)."""

    @classmethod
    def of(cls, model: FittedModel, name: str, row_of: I64Array | None = None) -> Ended | None:
        """The trait of this ``name``, None where there is nothing to go on from."""
        if name not in model.model_names:
            return None
        index = model.model_names.index(name)
        law, scoring = model.hyperparameters[index], model.scoring[index]
        learned = scoring.trait_type == TraitType.QUANTITATIVE and isinstance(law, SavedLaw) and law.starts.size > 0
        return cls(model, index, row_of) if learned and model.certificate["prior_settled"][index] and scoring.draw_count >= CHAINS else None

    def law_over(self, columns: LawColumns) -> SavedLaw | None:
        """The same law in numbers for these ``columns``, whose means, spreads and level are those of other people; None where they are other columns."""
        law = self.model.hyperparameters[self.index]
        return moved_law(law, columns) if law.columns.tolist() == list(columns.names) else None

    def stood(self, rows: I64Array, scales: F64Array) -> Stood:
        """Where the chains ended, for the records in these store ``rows`` with these standard deviations in codes. One that didn't vary among the first fit's people begins without an effect."""
        scoring = self.model.scoring[self.index]
        own = scoring.store_rows if self.row_of is None else self.row_of[scoring.store_rows]
        at = np.minimum(np.searchsorted(rows, own), rows.size - 1)
        there = np.flatnonzero(rows[at] == own)
        effects: F32Array = np.zeros((CHAINS, rows.size), dtype=np.float32)
        # The last draws are the chains' last states, one of each (``posterior_chains``). An effect is per standard deviation, which other people change.
        effects[:, at[there]] = np.asarray(scoring.posterior_draws.effects[:, -CHAINS:])[there].T * (scales[at[there]] / scoring.signed_scales[there])
        return Stood(effects, float(self.model.noise_variance[self.index]))


def moved_law(law: SavedLaw, columns: LawColumns) -> SavedLaw:
    """``law`` in numbers for columns less the means of ``columns`` over their spreads, and scales less their level: every record keeps its chance to act and its variances. One whose annotation is
    missing counts as an average one, and so moves with the average."""
    count, names = len(columns.names), list(columns.names)
    first = own_count(law.numbers, count)
    # The length is that of structural variants alone, so what its middle moves is theirs and not every record's.
    step, length = names.index("SV"), names.index("SV length")
    everybody_s = np.arange(count) != length

    def told(numbers: F64Array) -> F64Array:
        found = np.array(numbers)
        for place, moving in ((first, ("log odds of acting",)), (first + count, ("log variance", "log small variance"))):
            slopes = numbers[..., place : place + count] / law.spreads
            middle = slopes[..., everybody_s] @ law.means[everybody_s]
            slopes[..., step] += slopes[..., length] * (columns.means[length] - law.means[length])
            for name in moving:
                found[..., TRAIT.index(name)] += slopes[..., everybody_s] @ columns.means[everybody_s] - middle
            found[..., place : place + count] = slopes * columns.spreads
        for name in ("log variance", "log small variance"):
            found[..., TRAIT.index(name)] += columns.level - law.level[0]
        return found

    return replace(
        law, means=columns.means, spreads=columns.spreads, level=np.array([columns.level]), numbers=told(law.numbers), by_round=told(law.by_round),
        factors=law.factors * (columns.spreads / law.spreads)[:, None],
    )
