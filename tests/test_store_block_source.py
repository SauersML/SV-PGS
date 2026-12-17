"""Stage 2 tiles streamed from a dosage store equal tiles built from the gathered codes."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sv_pgs.code_products import INT8_GEMM_ALIGNMENT, CodeBlockTile
from sv_pgs.compute_budget import _try_import_cupy
from sv_pgs.dosage_store import DosageStore, encode_dosage_milli
from sv_pgs.genotype_buffers import SIGNED_CODE_OFFSET
from sv_pgs import packed_genotypes
from sv_pgs.store_block_source import StoreGenotypeBlockSource
from sv_pgs.training_codes import TrainingCodes
from sv_pgs.units import discard
from tests.budgets import cpu_budget, cuda_budget
from tests.test_dosage_store import _two_half_dosage
from tests.stores import all_codes, write_store

cupy = _try_import_cupy()
FLOAT64_ROUNDING = float(np.finfo(np.float64).eps) / 2
WORKSPACE_BYTES = 1 << 30
# ascending, gapped rows (inactive and tied rows skipped), one block ending a chromosome
BLOCK_ROWS = [np.array([3, 5, 6, 10, 40]), np.array([41, 44, 47, 99, 298, 299]), np.array([300, 301, 449])]


def _budget(device_kind: str):
    return cuda_budget(1 << 33, host_bytes=1 << 30) if device_kind == "cuda" else cpu_budget(1 << 30)


def _signed_store_codes(milli_by_half: list[dict[str, np.ndarray]]) -> np.ndarray:
    codes = np.hstack([np.vstack([encode_dosage_milli(milli) for milli in half.values()]) for half in milli_by_half])
    return (codes.astype(np.int16) - SIGNED_CODE_OFFSET).astype(np.int8)


def _source(root: Path, device_kind: str, sample_indices=None) -> tuple[StoreGenotypeBlockSource, np.ndarray, np.ndarray, np.ndarray]:
    store = DosageStore.open(root)
    signed = _signed_store_codes(_two_half_dosage())
    rows = np.concatenate(BLOCK_ROWS)
    values = signed[rows].astype(np.float64)
    if sample_indices is not None:
        values = values[:, sample_indices]
    means, scales = values.mean(axis=1), values.std(axis=1)
    indices = np.split(np.arange(rows.shape[0]), np.cumsum([block.shape[0] for block in BLOCK_ROWS])[:-1])
    codes = TrainingCodes(store, rows, np.arange(store.n_samples) if sample_indices is None else sample_indices)
    source = StoreGenotypeBlockSource(codes, BLOCK_ROWS, indices, means, scales, _budget(device_kind), WORKSPACE_BYTES)
    return source, signed, means, scales


def _bits(array) -> np.ndarray:
    host = cupy.asnumpy(array) if cupy is not None and not isinstance(array, np.ndarray) else array
    return np.ascontiguousarray(host).view(np.uint64)


@pytest.mark.parametrize("codec", ["raw", "zstd"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("every", [1, 2])
def test_streamed_tiles_have_the_codes_and_products_of_the_gathered_ones(tmp_path, codec, device, every):
    """For the whole store (no selection) and for every second sample."""
    write_store(tmp_path / "store", _two_half_dosage(), codec)
    all_signed = _signed_store_codes(_two_half_dosage())
    selected = np.arange(all_signed.shape[1], dtype=np.int64)[::every]
    source, signed, means, scales = _source(tmp_path / "store", device, None if every == 1 else selected)
    xp = source.array_module
    rng = np.random.default_rng(56)
    left = xp.asarray(rng.normal(size=(selected.size, 3)))
    offsets = np.cumsum([0] + [block.size for block in BLOCK_ROWS])
    assert source.sample_count == selected.size
    padded_samples = -(-selected.size // INT8_GEMM_ALIGNMENT) * INT8_GEMM_ALIGNMENT
    assert device == "cpu" or source._signed.shape[1] == padded_samples
    for _ in range(2):  # also exercise a resident CUDA read after the initial upload
        seen = []
        for block, tile in source.iter_tiles():
            seen.append(block)
            span = slice(offsets[block], offsets[block + 1])
            assert np.array_equal(_bits(source.means[span]), _bits(means[span])) and np.array_equal(_bits(source.scales[span]), _bits(scales[span]))
            # With the source's own means: a card's library may order a float64 sum by where its terms lie in memory, and an H100's gave another last digit.
            expected = CodeBlockTile(xp.asarray(signed[BLOCK_ROWS[block]][:, selected]), source.means[span], source.scales[span], xp, WORKSPACE_BYTES)
            right = xp.asarray(rng.normal(size=(tile.variant_count, 2)))
            # Which records share a run, and so the order of the sums, follows from the records beside them.
            for own, other in ((tile.rmatmat(left), expected.rmatmat(left)), (tile.matmat(right), expected.matmat(right))):
                xp.testing.assert_allclose(own, other, rtol=1e-12, atol=1e-12 * float(xp.abs(other).max()))
        assert seen == [0, 1, 2]


def test_blocks_must_hold_ascending_distinct_rows(tmp_path: Path) -> None:
    write_store(tmp_path / "store", _two_half_dosage(), "raw")
    store = DosageStore.open(tmp_path / "store")
    with pytest.raises(ValueError, match="ascending"):
        StoreGenotypeBlockSource(all_codes(store), [np.array([4, 4])], [np.arange(2)], np.zeros(2), np.ones(2), _budget("cpu"), WORKSPACE_BYTES)


@pytest.mark.cuda
@pytest.mark.parametrize("codec", ["raw", "zstd"])
def test_cuda_streamed_tiles_equal_tiles_of_the_gathered_codes(tmp_path: Path, codec: str) -> None:
    write_store(tmp_path / "store", _two_half_dosage(), codec)
    source, signed, means, scales = _source(tmp_path / "store", "cuda")
    rng = np.random.default_rng(2)
    left = cupy.asarray(rng.standard_normal((source.sample_count, 3)))
    offsets = np.cumsum([0] + [block.shape[0] for block in BLOCK_ROWS])
    image = cupy.zeros((source.sample_count, 2))
    expected_image = cupy.zeros((source.sample_count, 2))
    magnitude = np.zeros((source.sample_count, 2))
    operand = None
    for block_index, tile in source.iter_tiles():
        columns = slice(int(offsets[block_index]), int(offsets[block_index + 1]))
        expected = CodeBlockTile(
            cupy.asarray(signed[BLOCK_ROWS[block_index]]), cupy.asarray(means[columns]), cupy.asarray(scales[columns]), cupy, WORKSPACE_BYTES
        )
        operand = tile.sample_operand(left, FLOAT64_ROUNDING) if operand is None else operand
        right = cupy.asarray(rng.standard_normal((tile.variant_count, 2)))
        assert np.array_equal(_bits(tile.rmatmat(operand)), _bits(expected.rmatmat(left)))
        tile.accumulate_matmat(right, image, FLOAT64_ROUNDING)
        expected_image += expected.matmat(right)
        # The block's terms' sizes: |s_ij| |r_jk / scale_j| and the centring's |mean_j| |r_jk / scale_j|.
        weights = np.abs(cupy.asnumpy(right)) / scales[columns, None]
        magnitude += np.abs(signed[BLOCK_ROWS[block_index]].astype(np.float64)).T @ weights + (np.abs(means[columns]) @ weights)[None, :]
    # Two float64 sums of the same terms in different orders (the digit kernel's and the device GEMM's: an H100's FP64
    # tensor cores order a dot product differently from an A40's): each is within gamma_m of the exact sum, m the
    # longest chain of roundings (every block's rows, its centring and scaling, and the image's sum over blocks), so
    # they are within twice that of each other (Higham 2002, section 3.1). Summation order is not a contract.
    chain = max(block.shape[0] for block in BLOCK_ROWS) + len(("centring", "scaling")) + len(BLOCK_ROWS)
    gamma = chain * FLOAT64_ROUNDING / (1.0 - chain * FLOAT64_ROUNDING)
    assert np.all(np.abs(cupy.asnumpy(image) - cupy.asnumpy(expected_image)) <= 2.0 * gamma * magnitude)


@pytest.mark.cuda
@pytest.mark.parametrize("fault", ["two variants exchanged", "one code off by one"])
def test_cuda_codes_that_arrive_wrong_end_the_read_that_brings_them(tmp_path: Path, monkeypatch, fault: str) -> None:
    """Not the first read only: here the ledger has no room for any piece at first and all of them come, healthy, before a wrong one
    comes to stay for every later read."""
    write_store(tmp_path / "store", _two_half_dosage(), "zstd")
    source, signed, _means, _scales = _source(tmp_path / "store", "cuda")
    packed, row = source.packed, 1 if fault == "one code off by one" else 0
    unpack = packed.unpack

    def faulty(start: int, stop: int, codes) -> bool:
        unseen = unpack(start, stop, codes)
        if start == BLOCK_ROWS[0].shape[0] and row:
            codes[1, 7] += 1 if signed[44, 7] < 127 else -1
        elif start == BLOCK_ROWS[0].shape[0]:
            codes[:2] = codes[1::-1].copy()
        return unseen

    with monkeypatch.context() as patched:
        patched.setattr(packed._broker, "admit", lambda *_args, **_kwargs: None)
        assert not source.fill() and packed.held == 0
    monkeypatch.setattr(packed, "unpack", faulty)
    with pytest.raises(RuntimeError, match=f"block 1: .* {1 if row else 2} of its 6 variants .* store row {BLOCK_ROWS[1][row]}[.]"):
        source.fill()


@pytest.mark.cuda
@pytest.mark.parametrize("piece", [4, 1_024])
def test_cuda_a_read_takes_what_stays_and_sends_what_was_taken_back(tmp_path: Path, monkeypatch, piece: int) -> None:
    """The first read leaves every piece on the device, and the next one sends none. The ledger can take them all back in the middle of a
    read: the image is the same, and they stay again."""
    monkeypatch.setattr(packed_genotypes, "PIECE", piece)
    write_store(tmp_path / "store", _two_half_dosage(), "zstd")
    source, _signed, _means, _scales = _source(tmp_path / "store", "cuda")
    rng = np.random.default_rng(5)
    rights = [cupy.asarray(rng.standard_normal((block.shape[0], 2))) for block in BLOCK_ROWS]

    def image(evict_after: int | None = None) -> np.ndarray:
        total = cupy.zeros((source.sample_count, 2))
        for block_index, tile in source.iter_tiles():
            tile.accumulate_matmat(rights[block_index], total, FLOAT64_ROUNDING)
            if block_index == evict_after:
                assert source.packed._broker.evict_idle(source._pool) >= len(BLOCK_ROWS)
        return cupy.asnumpy(total)

    def none_sent(*_args, **_kwargs):
        raise AssertionError("a piece that stayed was written again")

    first = image()
    assert source.packed.held == source.packed.nbytes
    with monkeypatch.context() as patched:
        patched.setattr(source._codes, "places", none_sent)
        assert np.array_equal(_bits(image()), _bits(first))
    assert np.array_equal(_bits(image(evict_after=0)), _bits(first))
    assert np.array_equal(_bits(image()), _bits(first)) and source.packed.held == source.packed.nbytes


@pytest.mark.cuda
def test_inside_a_cuda_scope_every_allocation_is_charged_before_it_is_made() -> None:
    from sv_pgs.memory_broker import device_pool, memory_scope

    pool = cupy.get_default_memory_pool()
    pool.free_all_blocks()
    capacity = int(pool.total_bytes()) + (64 << 20)
    budget = cuda_budget(capacity, host_bytes=1 << 30)
    dropped = []
    cache = {}
    with memory_scope(budget) as broker:
        held = cupy.zeros(4 << 20, dtype=cupy.uint8)
        cache["array"] = cupy.zeros(32 << 20, dtype=cupy.uint8)
        lease = broker.admit(device_pool(0), 32 << 20, "a test cache", lambda: (dropped.append(1), cache.clear()), allocated=True)
        assert lease is not None
        # 40 MB more fits only once the cache is dropped: the allocator evicts it before allocating.
        more = cupy.zeros(40 << 20, dtype=cupy.uint8)
        assert dropped == [1] and broker.held(device_pool(0)) <= capacity
        with pytest.raises(MemoryError):
            cupy.zeros(64 << 20, dtype=cupy.uint8)
        del held, more
    # Outside the scope the default allocator is back.
    cupy.zeros(1 << 20, dtype=cupy.uint8)

