"""The numerical column space of a matrix, by the package's one rank rule."""
from __future__ import annotations

from typing import Any

import numpy as np


def column_space(columns: Any, rows: int | None = None, array_module: Any = np) -> tuple[Any, Any, Any]:
    """(Q, s, V), the thin SVD Q diag(s) V' of ``columns`` (n x k) without the directions its rounding could have made: singular
    values at or below max(n, k) eps s_max (Golub and Van Loan 5.4.1).

    A model's rows can take its covariates' rank away: a sex-restricted disease (prostate cancer: men only) makes the sex
    indicator equal the intercept and age x female zero, and a fold can hold no member of a rare level. Q spans the columns,
    V diag(s^-2) V' is (C'C)^+ and V diag(1/s) its root, all from the matrix's own SVD, so the Gram's squared condition number
    never enters. ``rows`` is n where ``columns`` is the R factor of a QR (backward stable), which has the matrix's s and V."""
    left, singular, right = array_module.linalg.svd(array_module.asarray(columns, dtype=array_module.float64), full_matrices=False)
    kept = singular > max(rows or 0, *columns.shape) * np.finfo(np.float64).eps * singular[:1]
    return left[:, kept], singular[kept], right[kept].T
