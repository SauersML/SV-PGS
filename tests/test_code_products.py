"""Stage 2 code products on the CPU, against exact references."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs.code_products import (
    DIGIT_BITS,
    OPERAND_DIGITS,
    CodeBlockTile,
    operand_digits,
    operand_digits_for,
    recombine_digit_products,
)


FLOAT64_ROUNDING = float(np.finfo(np.float64).eps) / 2


def image_of(tile, right, samples, xp=np):
    """X_b right, as exactly as float64 has it."""
    image = xp.zeros((samples, right.shape[1]))
    tile.accumulate_matmat(right, image, FLOAT64_ROUNDING)
    return image


def _reference_digits(dense, count):
    """Independent unfused array implementation of the original digit contract."""
    magnitude = np.abs(dense).max(axis=0) if dense.shape[0] else np.zeros(dense.shape[1])
    scale = np.exp2((DIGIT_BITS * count - 2) - np.ceil(np.log2(np.where(magnitude > 0, magnitude, 1.))))
    integers = np.rint(dense * scale).astype(np.int64)
    digits = np.empty((dense.shape[0], count * dense.shape[1]), dtype=np.int8, order="F")
    half = 1 << (DIGIT_BITS - 1)
    for digit in range(count):
        low = ((integers + half) & ((1 << DIGIT_BITS) - 1)) - half
        digits[:, digit * dense.shape[1]:(digit + 1) * dense.shape[1]] = low
        integers = (integers - low) >> DIGIT_BITS
    return digits, scale


@pytest.mark.parametrize("count", range(1, OPERAND_DIGITS + 1))
@pytest.mark.parametrize("layout", ["c", "f", "strided", "empty"])
def test_digits_split_in_one_pass_have_the_bits_of_the_plain_way(count, layout):
    rng = np.random.default_rng(71)
    values = rng.normal(size=(103, 7)) * np.exp2(np.arange(-200, 201, 200 / 3))
    values[:, 2] = 0.
    values[:5, 0] = np.array([-.5, .5, 1.5, -1.5, 0.])
    if layout == "f":
        values = np.asfortranarray(values)
    elif layout == "strided":
        values = values[::-2, ::2]
    elif layout == "empty":
        values = values[:0]
    actual, scales = operand_digits(values, np, count)
    expected, expected_scales = _reference_digits(values, count)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(scales, expected_scales)
    assert actual.flags.f_contiguous


def _gamma(term_count: int) -> float:
    """Higham's gamma_n = n u / (1 - n u), the relative error bound of an fp64 sum of n terms."""
    unit_roundoff = np.finfo(np.float64).eps / 2.0
    return term_count * unit_roundoff / (1.0 - term_count * unit_roundoff)


def _signed_codes(rng: np.random.Generator, variants: int, samples: int) -> np.ndarray:
    frequency = rng.uniform(0.02, 0.5, size=(variants, 1))
    dosage = rng.binomial(2, frequency, size=(variants, samples)) + rng.uniform(-0.05, 0.05, size=(variants, samples))
    codes = np.clip(np.rint(127.0 * np.clip(dosage, 0.0, 2.0)), 0, 254)
    return (codes - 127).astype(np.int8)


def _standardized(codes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = codes.astype(np.float64)
    means = values.mean(axis=1)
    scales = values.std(axis=1)
    return (values - means[:, None]) / scales[:, None], means, scales


def test_recombined_exact_integer_digit_products_equal_the_quantized_operand_product() -> None:
    rng = np.random.default_rng(4)
    codes = _signed_codes(rng, 40, 300)
    dense = rng.standard_normal((300, 5)) * np.exp(rng.uniform(-4, 4, 5))[None, :]
    digits, scale = operand_digits(dense, np)
    exact_products = codes.astype(np.int64) @ digits.astype(np.int64)

    recombined = recombine_digit_products(exact_products, scale, np)

    quantized = np.rint(dense * scale[None, :]) / scale[None, :]
    reference = codes.astype(np.float64) @ quantized
    # the recombination rounds once per digit, the reference GEMM once per sample
    bound = (_gamma(OPERAND_DIGITS) + _gamma(codes.shape[1])) * (np.abs(codes.astype(np.float64)) @ np.abs(quantized))
    assert np.all(np.abs(recombined - reference) <= bound)


def test_cpu_tile_products_match_the_dense_standardized_reference() -> None:
    rng = np.random.default_rng(5)
    variants, samples = 37, 1001
    codes = _signed_codes(rng, variants, samples)
    standardized, means, scales = _standardized(codes)
    tile = CodeBlockTile(codes, means, scales, np, 1 << 34)
    right = rng.standard_normal((variants, 4))
    left = rng.standard_normal((samples, 3))

    np.testing.assert_allclose(image_of(tile, right, samples), standardized.T @ right, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(tile.rmatmat(left), standardized @ left, rtol=1e-12, atol=1e-10)


def test_a_workspace_too_small_for_one_chunk_is_refused() -> None:
    rng = np.random.default_rng(9)
    codes = _signed_codes(rng, 37, 1001)
    _standardized_codes, means, scales = _standardized(codes)
    tile = CodeBlockTile(codes, means, scales, np, 1000)
    # the chunk plan of the CUDA products; the host's kernels take no workspace
    with pytest.raises(MemoryError, match="workspace"):
        tile._sample_chunk(998, 1, 1001)


def _standard_tile_inputs(rng: np.random.Generator, variants: int, samples: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    codes = _signed_codes(rng, variants, samples)
    standardized, means, scales = _standardized(codes)
    return codes, standardized, means, scales


def test_cpu_weighted_column_squares_match_the_dense_reference() -> None:
    rng = np.random.default_rng(13)
    variants, samples = 37, 1001
    codes, standardized, means, scales = _standard_tile_inputs(rng, variants, samples)
    tile = CodeBlockTile(codes, means, scales, np, 1 << 34)
    weights = rng.uniform(0.05, 0.25, (samples, 3))
    produced = tile.weighted_column_squares(weights)
    reference = np.square(standardized) @ weights
    values = codes.astype(np.float64)
    # both sides round each of their n-term sums (gamma_n) and the few terms around them (gamma_4)
    magnitude = (
        np.square(values) @ weights + 2.0 * np.abs(means)[:, None] * (np.abs(values) @ weights) + np.square(means)[:, None] * weights.sum(axis=0)[None, :]
    ) / np.square(scales)[:, None]
    bound = (_gamma(samples) + _gamma(4)) * magnitude + _gamma(samples + 2) * reference
    assert np.all(np.abs(produced - reference) <= bound)


def test_operand_digits_for_is_the_least_count_meeting_the_budget() -> None:
    rng = np.random.default_rng(15)
    values = rng.standard_normal((2000, 5)) * np.exp(rng.uniform(-8, 8, 5))[None, :]
    values[rng.random((2000, 5)) < 0.3] = 0.0
    values[:, 4] = 0.0
    for relative_error in (1e-1, 1e-4, 1e-9, FLOAT64_ROUNDING):
        count = operand_digits_for(values, relative_error, np)
        digits, scale = operand_digits(values, np, count)
        represented = recombine_digit_products(digits.astype(np.int64), scale, np)
        moved = np.linalg.norm(represented - values, axis=0)
        assert np.all(moved <= relative_error * np.linalg.norm(values, axis=0))
        live = np.linalg.norm(values, axis=0) > 0
        ratio = np.sqrt((values[:, live] != 0).sum(axis=0)) * np.abs(values[:, live]).max(axis=0) / np.linalg.norm(values[:, live], axis=0)
        # the guarantee one digit fewer would give is not enough for the worst column
        assert count == OPERAND_DIGITS or count == 1 or ratio.max() * 2.0 ** -(DIGIT_BITS * (count - 1) - 2) > relative_error
    assert operand_digits_for(values, FLOAT64_ROUNDING, np) == OPERAND_DIGITS
