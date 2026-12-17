"""Copy-number store columns: modal copy number, code scale, and the per-record affine decode.

``encode_copy_numbers`` and ``decode_values`` write the store's encoding out in full: the reference a copy-number
column's codes and decoded values are checked against."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs._typing import F64Array, NDArray, U8Array
from sv_pgs.copy_number import allele_count_decode, copy_number_codes_per_unit, modal_copy_numbers
from sv_pgs.dosage_store import CODES_PER_DOSAGE, MAXIMUM_CODE


def encode_copy_numbers(copy_numbers: NDArray, codes_per_unit: NDArray) -> U8Array:
    """Codes CN * codes_per_unit per record, [records, samples]; exact for every integer copy number."""
    values = np.asarray(copy_numbers)
    scale = np.asarray(codes_per_unit, dtype=np.int64)
    if values.dtype.kind not in "iu" or values.ndim != 2 or scale.shape != (values.shape[0],):
        raise ValueError("encode_copy_numbers needs integer copy numbers [records, samples] and one scale per record.")
    codes = values.astype(np.int64) * scale[:, None]
    if codes.size and (int(codes.min()) < 0 or int(codes.max()) > MAXIMUM_CODE):
        raise ValueError(f"a copy number times its record's codes per unit must lie in [0, {MAXIMUM_CODE}].")
    return codes.astype(np.uint8)


def decode_values(codes: NDArray, codes_per_unit: NDArray, value_origin: NDArray) -> F64Array:
    """value = code / codes_per_unit + value_origin, [records, samples]: an ALT dosage, or CN - modal CN."""
    stored = np.asarray(codes)
    scale = np.asarray(codes_per_unit, dtype=np.float64)
    origin = np.asarray(value_origin, dtype=np.float64)
    if stored.ndim != 2 or scale.shape != (stored.shape[0],) or origin.shape != scale.shape:
        raise ValueError("decode_values needs codes [records, samples] and one scale and origin per record.")
    if not np.all(scale > 0):
        raise ValueError("every record needs a positive codes_per_unit.")
    if stored.size and int(stored.max()) > MAXIMUM_CODE:
        raise ValueError(f"codes above {MAXIMUM_CODE} are the missing fill value, never a stored value.")
    return stored.astype(np.float64) / scale[:, None] + origin[:, None]


def test_the_modal_copy_number_is_the_most_frequent_call_and_the_smallest_among_ties() -> None:
    copy_numbers = np.array([[2, 2, 3, 1, 2], [1, 3, 3, 1, 4], [0, 5, 5, 7, 7]])
    called = np.array([[True] * 5, [True] * 5, [True, True, True, False, False]])
    np.testing.assert_array_equal(modal_copy_numbers(copy_numbers, called), [2, 1, 5])
    with pytest.raises(ValueError):
        modal_copy_numbers(copy_numbers, np.zeros_like(called))


def test_every_integer_copy_number_up_to_the_maximum_is_stored_exactly() -> None:
    rng = np.random.default_rng(3)
    maximum = np.array([2, 5, 12, 127, MAXIMUM_CODE])
    copy_numbers = np.stack([rng.integers(0, top + 1, size=400) for top in maximum])
    copy_numbers[np.arange(maximum.size), 0] = maximum
    scale = copy_number_codes_per_unit(copy_numbers.max(axis=1))
    np.testing.assert_array_equal(scale, MAXIMUM_CODE // maximum)
    modal = modal_copy_numbers(copy_numbers, np.ones_like(copy_numbers, dtype=bool))
    values = decode_values(encode_copy_numbers(copy_numbers, scale), scale, -modal)
    # CN * k / k is exact in fp64 for these small integers, and so is the shift.
    np.testing.assert_array_equal(values, copy_numbers - modal[:, None])


def test_a_copy_number_past_the_code_range_is_refused() -> None:
    with pytest.raises(ValueError):
        copy_number_codes_per_unit(np.array([MAXIMUM_CODE + 1]))
    with pytest.raises(ValueError):
        encode_copy_numbers(np.array([[3, 6]]), np.array([50], dtype=np.uint8))


def test_allele_count_records_decode_as_today() -> None:
    codes = np.array([[0, 127, 254, 63]], dtype=np.uint8)
    scale, origin = allele_count_decode(1)
    assert scale[0] == CODES_PER_DOSAGE and origin[0] == 0
    np.testing.assert_array_equal(decode_values(codes, scale, origin), codes / CODES_PER_DOSAGE)


def test_a_copy_number_column_passes_stage_0_as_its_decoded_copy_numbers(tmp_path) -> None:
    from sv_pgs.dosage_store import DosageStore
    from sv_pgs.product_statistics import compute_product_statistics
    from sv_pgs.training_codes import TrainingCodes
    from tests.budgets import cpu_budget
    from tests.phenotype_bounds import rounding_gamma
    from tests.stage0_support import mosaic_codes
    from tests.stores import write_store

    rng = np.random.default_rng(29)
    samples, records, row = 400, 60, 7
    codes = mosaic_codes(rng, samples, records, hotspot_spacing=60, regular_hotspots=False)
    copy_numbers = rng.choice([1, 2, 3, 4], size=(1, samples), p=[0.15, 0.6, 0.2, 0.05])
    scale = copy_number_codes_per_unit(copy_numbers.max(axis=1))
    codes[row] = encode_copy_numbers(copy_numbers, scale)[0]
    write_store(tmp_path / "store", [{"chr2": np.rint(codes / 127.0 * 1000.0).astype(np.int64)}])
    store = DosageStore.open(tmp_path / "store")
    np.testing.assert_array_equal(store.read_codes(row, row + 1)[0], codes[row])
    covariates = np.column_stack([np.ones(samples), rng.normal(size=samples)])
    targets = rng.normal(size=(samples, 1))
    statistics = compute_product_statistics(store, TrainingCodes(store, np.arange(records), np.arange(samples)), covariates, targets, tmp_path / "ld", 1, cpu_budget(), 1 << 28)
    active = {int(record): index for index, record in enumerate(statistics.active_rows.tolist())}
    reduced = statistics.tie_map.original_to_reduced[active[row]]
    block_index = int(statistics.block_of_reduced[reduced])
    block = statistics.ld.block(block_index)
    position = int(np.flatnonzero(block.reduced_columns == reduced)[0])

    # The reference works on the decoded values CN - modal CN, never on the codes.
    modal = modal_copy_numbers(copy_numbers, np.ones_like(copy_numbers, dtype=bool))
    values = decode_values(codes[[row]], scale, -modal)[0]
    standardized = (values - values.mean()) / values.std()
    hat = covariates @ np.linalg.solve(covariates.T @ covariates, covariates.T)
    projected_x = standardized - hat @ standardized
    projected_y = targets[:, 0] - hat @ targets[:, 0]
    expected = projected_x @ projected_y
    magnitude = np.abs(standardized) @ (np.abs(targets[:, 0]) + np.abs(hat) @ np.abs(targets[:, 0]))
    assert abs(block.projected_score[position, 0] - expected) <= rounding_gamma(16 * (samples + covariates.shape[1])) * magnitude
