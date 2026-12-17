"""SV-PGS: polygenic scores with structural variants from one empirical-Bayes model."""

from __future__ import annotations

import os

from sv_pgs.config import TraitType, VariantClass

# A compiled kernel's threads that wait for each other sleep. Left to itself, OpenMP's library lets them compute while they wait, and one
# that has lost its processor to another program doesn't get it back from them: beside two busy programs on 16 processors, a sweep of
# 2,000 people took 20 s that one thread does in 0.1 s. The library reads this once, when Numba starts its threads. A value that the
# user has set stays.
os.environ.setdefault("OMP_WAIT_POLICY", "passive")

__all__ = [
    "TraitType",
    "VariantClass",
]
