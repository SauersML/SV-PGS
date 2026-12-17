"""The numerical column space of a matrix, by the package's one rank rule."""
from __future__ import annotations

from typing import Any

import numpy as np


def column_space(columns: Any, rows: int | None = None, array_module: Any = np) -> tuple[Any, Any, Any]:
    """(Q, s, V), the thin SVD Q diag(s) V' of ``columns`` (n x k) without singular values at or below max(n, k) eps s_max (Golub
    and Van Loan 5.4.1): a model's rows can take its covariates' rank away, as men alone do to a sex indicator. V diag(s^-2) V' is
    (C'C)^+, without the Gram's squared condition number. ``rows`` is n where ``columns`` is the R factor of a QR."""
    left, singular, right = array_module.linalg.svd(array_module.asarray(columns, dtype=array_module.float64), full_matrices=False)
    kept = singular > max(rows or 0, *columns.shape) * np.finfo(np.float64).eps * singular[:1]
    return left[:, kept], singular[kept], right[kept].T
