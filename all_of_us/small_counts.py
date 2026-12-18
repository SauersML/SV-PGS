"""The rule for counts of people in anything that is written out: none from 1 to 20 is shown, and none can be calculated from those that are."""
from __future__ import annotations

from typing import Mapping, Sequence

# The All of Us Data and Statistics Dissemination Policy releases no count of
# 1 to 20 participants: a reported cell needs at least 21.
MINIMUM_REPORTED_PARTICIPANTS = 21


def is_small(count: int) -> bool:
    """Whether the All of Us dissemination rule hides a count of participants: 1 to 20 are never written out."""
    return 0 < count < MINIMUM_REPORTED_PARTICIPANTS


def reportable_count(count: int) -> str:
    return "1-20 (suppressed)" if is_small(count) else str(count)


def suppressed_levels(parts: Mapping[str, Sequence[int]]) -> set[str]:
    """The levels of a partition that are not shown beside its total, each level given by its counts (its people; a disease's cases and
    controls beside them): every level with a small count, then the smallest of the others until no count's hidden levels hold a small
    number together. So the total less the shown levels gives no small count either."""
    suppressed = {level for level, counts in parts.items() if any(map(is_small, counts))}
    others = sorted((counts[0], level) for level, counts in parts.items() if level not in suppressed and counts[0])
    while others and any(is_small(sum(counts)) for counts in zip(*(parts[level] for level in suppressed))):
        suppressed.add(others.pop(0)[1])
    return suppressed


def reportable_partition(total: str, parts: Mapping[str, int]) -> dict[str, str]:
    """Counts of participants that partition a total, as written beside it (``total`` as written, ``reportable_count``). Under a hidden
    total every part but a 0 is hidden, so the parts never give the total back."""
    hidden = suppressed_levels({name: (count,) for name, count in parts.items()}) if total.isdigit() else {name for name, count in parts.items() if count}
    return {name: "suppressed" if name in hidden else str(count) for name, count in parts.items()}
