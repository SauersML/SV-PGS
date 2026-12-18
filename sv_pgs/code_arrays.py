"""How a dosage store's arrays lie on disk, as Zarr v3: uint8 codes [records, samples] in shards, and columns with one value a record.

An array of codes is a folder with ``zarr.json`` and, for each run of its records, a shard ``c/{shard}/0``; by default one shard holds
them all. A shard is its chunks of 64 records, one after the other in the records' order, and then its index: where each chunk starts and
how many bytes it has, two little-endian uint64 a chunk, and the CRC32C of these. The last chunk is filled up with MISSING_CODE.
A bucket's store has each chunk as one zstd frame with its own CRC32C, so that a chunk can be fetched and checked alone. A local copy
has the bare codes, so that records of one shard are read as a view of the page cache, without a copy.

A column is a folder with ``zarr.json`` and its values, little-endian, in ``c/0``.

An array is only read in the form this version writes. Code MISSING_CODE is never stored as a value; what the others mean is the
store's to say (``dosage_store``)."""

from __future__ import annotations

import json
import mmap
import os
import threading
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Mapping, Sequence

import google_crc32c
import numpy as np
import zstandard

from sv_pgs._typing import I64Array, NDArray, U8Array
from sv_pgs.compiled import compiled

STORE_FORMAT = "svpgs-store-v1"
# The codes are 0 to 254, and the one value of a byte beside them, 255, is the fill value.
MAXIMUM_CODE = 254
MISSING_CODE = 255
# Minimizes the worst relative read-time regret over request runs of at least one Stage 0 tile,
# given the measured per-byte, per-chunk and per-request costs.
DEFAULT_INNER_CHUNK_ROWS = 64
# libzstd's ZSTD_CLEVEL_DEFAULT; decoding does not depend on the level.
ZSTD_LEVEL = 3
Codec = Literal["raw", "zstd"]

_ZARR_METADATA_FILE = "zarr.json"
# uint64 maximum as the unwritten-chunk sentinel.
_UNWRITTEN_CHUNK = np.uint64(2**64 - 1)
# Two uint64 are 16 bytes, and a CRC32C is 4.
_SHARD_INDEX_ENTRY_BYTES = 16
_CRC32C_BYTES = 4
_ZARR_DATA_TYPES = {
    np.dtype(np.bool_): "bool",
    np.dtype(np.int8): "int8",
    np.dtype(np.int16): "int16",
    np.dtype(np.int32): "int32",
    np.dtype(np.int64): "int64",
    np.dtype(np.uint8): "uint8",
    np.dtype(np.uint16): "uint16",
    np.dtype(np.uint32): "uint32",
    np.dtype(np.uint64): "uint64",
    np.dtype(np.float16): "float16",
    np.dtype(np.float32): "float32",
    np.dtype(np.float64): "float64",
}
_NUMPY_DATA_TYPES = {name: dtype for dtype, name in _ZARR_DATA_TYPES.items()}
_BYTES_CODEC = {"name": "bytes"}
_LITTLE_ENDIAN_BYTES_CODEC = {"name": "bytes", "configuration": {"endian": "little"}}
_CRC32C_CODEC = {"name": "crc32c"}
_INNER_CODECS: dict[Codec, list[dict[str, Any]]] = {
    "raw": [_BYTES_CODEC],
    "zstd": [_BYTES_CODEC, {"name": "zstd", "configuration": {"level": ZSTD_LEVEL, "checksum": False}}, _CRC32C_CODEC],
}


def _reject_missing_codes(codes: U8Array) -> None:
    if codes.size and int(codes.max()) > MAXIMUM_CODE:
        raise ValueError(f"code {MISSING_CODE} is the missing-dosage fill value and is never stored.")


@dataclass(frozen=True, slots=True)
class CodeArrayLayout:
    """Geometry and inner-chunk codec of one sharded uint8 code array [row_count, sample_count]."""

    row_count: int
    sample_count: int
    shard_rows: int
    inner_rows: int
    codec: Codec

    def __post_init__(self) -> None:
        if self.row_count < 1 or self.sample_count < 1:
            raise ValueError("a code array needs at least one row and one sample.")
        if self.inner_rows < 1 or self.shard_rows % self.inner_rows != 0:
            raise ValueError("shard_rows must be a positive multiple of inner_rows.")
        if self.codec not in _INNER_CODECS:
            raise ValueError(f"codec must be one of {sorted(_INNER_CODECS)}.")

    @property
    def shard_count(self) -> int:
        return -(-self.row_count // self.shard_rows)

    @property
    def inner_chunks_per_shard(self) -> int:
        return self.shard_rows // self.inner_rows

    @property
    def inner_chunk_bytes(self) -> int:
        return self.inner_rows * self.sample_count

    @property
    def shard_index_bytes(self) -> int:
        return self.inner_chunks_per_shard * _SHARD_INDEX_ENTRY_BYTES + _CRC32C_BYTES

    def shard_row_count(self, shard_index: int) -> int:
        return min(self.shard_rows, self.row_count - shard_index * self.shard_rows)

    def shard_written_chunks(self, shard_index: int) -> int:
        return -(-self.shard_row_count(shard_index) // self.inner_rows)


def _code_array_metadata(layout: CodeArrayLayout) -> dict[str, Any]:
    # 3: Zarr format version 3.
    return {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [layout.row_count, layout.sample_count],
        "data_type": "uint8",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [layout.shard_rows, layout.sample_count]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": MISSING_CODE,
        "codecs": [
            {
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [layout.inner_rows, layout.sample_count],
                    "codecs": _INNER_CODECS[layout.codec],
                    "index_codecs": [_LITTLE_ENDIAN_BYTES_CODEC, _CRC32C_CODEC],
                    "index_location": "end",
                },
            }
        ],
        "attributes": {"format": STORE_FORMAT, "encoding": "code = (ds_milli * 127 + 500) // 1000"},
        "dimension_names": ["variant", "sample"],
    }


def _read_metadata(directory: Path, written: Callable[[dict[str, Any]], dict[str, Any]]) -> dict[str, Any]:
    """The description of the array in ``directory``, refused unless this version writes the same one for such an array
    (``written``)."""
    metadata = json.loads((directory / _ZARR_METADATA_FILE).read_text())
    try:
        current = written(metadata) == metadata
    except (KeyError, IndexError, TypeError, ValueError):
        current = False
    if not current:
        raise ValueError(f"{directory} is not in the form that this version writes; convert the store again.")
    return metadata


def _layout_of(metadata: Mapping[str, Any]) -> CodeArrayLayout:
    sharding = metadata["codecs"][0]["configuration"]
    (codec,) = [codec for codec, chain in _INNER_CODECS.items() if chain == sharding["codecs"]]
    row_count, sample_count = metadata["shape"]
    return CodeArrayLayout(
        row_count=row_count, sample_count=sample_count, shard_rows=metadata["chunk_grid"]["configuration"]["chunk_shape"][0],
        inner_rows=sharding["chunk_shape"][0], codec=codec,
    )


def create_code_array(
    directory: Path,
    row_count: int,
    sample_count: int,
    *,
    codec: Codec,
    shard_rows: int | None = None,
    inner_rows: int = DEFAULT_INNER_CHUNK_ROWS,
) -> CodeArrayLayout:
    """Write the Zarr v3 metadata of an empty code array and return its layout.

    By default the whole array is one shard: a read costs the same at any shard size, and every shard costs the reader
    a descriptor and a mapping.
    """
    if shard_rows is None:
        shard_rows = -(-row_count // inner_rows) * inner_rows
    layout = CodeArrayLayout(
        row_count=row_count, sample_count=sample_count, shard_rows=shard_rows, inner_rows=inner_rows, codec=codec
    )
    directory.mkdir(parents=True, exist_ok=True)
    (directory / _ZARR_METADATA_FILE).write_text(json.dumps(_code_array_metadata(layout), indent=1))
    return layout


def _shard_path(directory: Path, shard_index: int) -> Path:
    return directory / "c" / str(shard_index) / "0"


_ENCODING_POOL: list[ThreadPoolExecutor] = []
_ENCODING_POOL_LOCK = threading.Lock()
# A forked child inherits the pool object but not its threads; it builds its own on first use.
os.register_at_fork(after_in_child=_ENCODING_POOL.clear)


def _encoding_pool() -> ThreadPoolExecutor:
    """The process's chunk-encoding threads (zstd releases the GIL), one per usable CPU."""
    with _ENCODING_POOL_LOCK:
        if not _ENCODING_POOL:
            _ENCODING_POOL.append(
                ThreadPoolExecutor(max_workers=len(os.sched_getaffinity(0)), thread_name_prefix="dosage-store-encode")
            )
        return _ENCODING_POOL[0]


def _encoded_chunk(pieces: Sequence[U8Array], layout: CodeArrayLayout) -> tuple[bytes | memoryview, I64Array, I64Array]:
    """The stored bytes of the inner chunk of these rows, padded with the fill value, and the rows' code sums."""
    rows = pieces[0] if len(pieces) == 1 else np.concatenate(pieces)
    _reject_missing_codes(rows)
    sums, squares = code_sums(rows)
    if rows.shape[0] < layout.inner_rows:
        rows = np.pad(rows, ((0, layout.inner_rows - rows.shape[0]), (0, 0)), constant_values=MISSING_CODE)
    payload = rows.reshape(-1).data
    if layout.codec == "zstd":
        frame = zstandard.ZstdCompressor(level=ZSTD_LEVEL).compress(payload)
        payload = frame + google_crc32c.value(frame).to_bytes(_CRC32C_BYTES, "little")
    return payload, sums, squares


class CodeShardWriter:
    """One shard of a code array, its rows given in order and encoded on worker threads, a bounded number in flight: an array
    given to ``write_rows`` must not change until ``close``. ``sums`` and ``squares`` are then the rows' sums of code and code**2.
    The file gets its name only once every chunk and the index are on disk. Processes may write separate shards at once."""

    def __init__(self, directory: Path, layout: CodeArrayLayout, shard_index: int) -> None:
        if not 0 <= shard_index < layout.shard_count:
            raise ValueError(f"shard {shard_index} is outside the array's {layout.shard_count} shards.")
        self._layout = layout
        self._shard_index = shard_index
        self._final_path = _shard_path(directory, shard_index)
        self._final_path.parent.mkdir(parents=True, exist_ok=True)
        self._partial_path = self._final_path.with_name(self._final_path.name + ".partial")
        self._handle = open(self._partial_path, "wb")
        self._rows_expected = layout.shard_row_count(shard_index)
        self._rows_given = 0
        self._pieces: list[U8Array] = []
        self.sums = np.empty(self._rows_expected, dtype=np.int64)
        self.squares = np.empty(self._rows_expected, dtype=np.int64)
        self._index = np.full((layout.inner_chunks_per_shard, 2), _UNWRITTEN_CHUNK, dtype="<u8")
        self._chunks_written = 0
        self._encoding: deque[Future[tuple[bytes | memoryview, I64Array, I64Array]]] = deque()
        # One queued chunk per worker keeps every worker busy while the oldest is written.
        self._encoding_limit = len(os.sched_getaffinity(0))

    def _start_chunk(self) -> None:
        self._encoding.append(_encoding_pool().submit(_encoded_chunk, self._pieces, self._layout))
        self._pieces = []
        while len(self._encoding) > self._encoding_limit:
            self._write_chunk()

    def _write_chunk(self) -> None:
        payload, sums, squares = self._encoding.popleft().result()
        self._index[self._chunks_written] = (self._handle.tell(), len(payload))
        self._handle.write(payload)
        first = self._chunks_written * self._layout.inner_rows
        self.sums[first : first + sums.shape[0]] = sums
        self.squares[first : first + sums.shape[0]] = squares
        self._chunks_written += 1

    def write_rows(self, codes: U8Array) -> None:
        if codes.dtype != np.uint8 or codes.ndim != 2 or codes.shape[1] != self._layout.sample_count:
            raise ValueError(f"rows must be uint8 [rows, {self._layout.sample_count}]; got {codes.dtype} {codes.shape}.")
        if self._rows_given + codes.shape[0] > self._rows_expected:
            raise ValueError(f"shard {self._shard_index} holds {self._rows_expected} rows; too many written.")
        cursor = 0
        while cursor < codes.shape[0]:
            wanted = self._layout.inner_rows - self._rows_given % self._layout.inner_rows
            piece = codes[cursor : cursor + wanted]
            self._pieces.append(piece)
            self._rows_given += piece.shape[0]
            cursor += piece.shape[0]
            if piece.shape[0] == wanted:
                self._start_chunk()

    def close(self) -> None:
        if self._rows_given != self._rows_expected:
            raise ValueError(
                f"shard {self._shard_index} received {self._rows_given} of its {self._rows_expected} rows."
            )
        if self._pieces:
            self._start_chunk()
        while self._encoding:
            self._write_chunk()
        index_bytes = self._index.tobytes()
        self._handle.write(index_bytes)
        self._handle.write(google_crc32c.value(index_bytes).to_bytes(_CRC32C_BYTES, "little"))
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._handle.close()
        os.replace(self._partial_path, self._final_path)

    def __enter__(self) -> CodeShardWriter:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        try:
            if exc_type is None:
                self.close()
        finally:
            self._handle.close()
            self._partial_path.unlink(missing_ok=True)


@dataclass(slots=True)
class _OpenShard:
    descriptor: int
    chunk_offsets: NDArray
    chunk_sizes: NDArray
    data_bytes: int
    mapping: mmap.mmap | None = None


def _pread_exact(descriptor: int, buffers: list[memoryview], offset: int) -> None:
    """Fill every buffer from ``descriptor`` starting at ``offset``; short reads are resumed."""
    vector_limit = int(os.sysconf("SC_IOV_MAX"))
    pending = deque(buffer for buffer in buffers if len(buffer))
    while pending:
        batch = [pending[position] for position in range(min(vector_limit, len(pending)))]
        read_bytes = os.preadv(descriptor, batch, offset)
        if read_bytes == 0:
            raise EOFError(f"shard file ended {sum(len(buffer) for buffer in pending)} bytes early.")
        offset += read_bytes
        while read_bytes:
            head = pending[0]
            if read_bytes >= len(head):
                read_bytes -= len(head)
                pending.popleft()
            else:
                pending[0] = head[read_bytes:]
                read_bytes = 0


def _row_buffers(target: U8Array) -> list[memoryview]:
    return [memoryview(target.reshape(-1))] if target.flags.c_contiguous else [memoryview(row) for row in target]


_THREAD_STATE = threading.local()


def _decompressor() -> zstandard.ZstdDecompressor:
    if not hasattr(_THREAD_STATE, "decompressor"):
        _THREAD_STATE.decompressor = zstandard.ZstdDecompressor()
    return _THREAD_STATE.decompressor


def scratch(name: str, byte_count: int) -> U8Array:
    """A per-thread reusable byte buffer, so reads do not fault in fresh pages on every call."""
    buffer = getattr(_THREAD_STATE, name, None)
    if buffer is None or buffer.size < byte_count:
        buffer = np.empty(byte_count, dtype=np.uint8)
        setattr(_THREAD_STATE, name, buffer)
    return buffer[:byte_count]


class CodeArray:
    """Read access to one sharded uint8 code array written by :class:`CodeShardWriter`. A shard that isn't there when it is first read is
    asked for once: after ``bring`` of its path it is, whole."""

    def __init__(self, directory: Path, bring: Callable[[Path], None] | None = None) -> None:
        self.directory, self._bring = Path(directory), bring
        self.layout = _layout_of(_read_metadata(self.directory, lambda found: _code_array_metadata(_layout_of(found))))
        self._open_shards: dict[int, _OpenShard] = {}
        self._lock = threading.Lock()

    def _open_shard(self, shard_index: int) -> _OpenShard:
        layout = self.layout
        path = _shard_path(self.directory, shard_index)
        if self._bring is not None and not path.exists():
            self._bring(path)
        descriptor = os.open(path, os.O_RDONLY)
        try:
            file_bytes = os.fstat(descriptor).st_size
            data_bytes = file_bytes - layout.shard_index_bytes
            if data_bytes < 0:
                raise ValueError(f"{path}: {file_bytes} bytes are fewer than its shard index has; the file is cut short.")
            index_bytes = os.pread(descriptor, layout.shard_index_bytes, data_bytes)
            index_body = index_bytes[:-_CRC32C_BYTES]
            if google_crc32c.value(index_body) != int.from_bytes(index_bytes[-_CRC32C_BYTES:], "little"):
                raise ValueError(f"{path}: shard index fails its crc32c check.")
            index = np.frombuffer(index_body, dtype="<u8").reshape(layout.inner_chunks_per_shard, 2)
            written = layout.shard_written_chunks(shard_index)
            offsets, sizes = index[:written, 0].astype(np.int64), index[:written, 1].astype(np.int64)
            if np.any(index[:written] == _UNWRITTEN_CHUNK) or not np.all(index[written:] == _UNWRITTEN_CHUNK):
                raise ValueError(f"{path}: shard index does not list exactly its {written} written chunks.")
            if np.any(offsets + sizes > data_bytes):
                raise ValueError(f"{path}: a shard index entry points past the chunk data.")
            if layout.codec == "raw" and not (
                np.array_equal(offsets, np.arange(written) * layout.inner_chunk_bytes)
                and bool(np.all(sizes == layout.inner_chunk_bytes))
                and data_bytes == written * layout.inner_chunk_bytes
            ):
                raise ValueError(f"{path}: raw inner chunks are not whole and in row order.")
            if layout.codec == "zstd" and not (
                int(offsets[0]) == 0
                and np.array_equal(offsets[1:], offsets[:-1] + sizes[:-1])
                and data_bytes == int(offsets[-1] + sizes[-1])
                and bool(np.all(sizes > _CRC32C_BYTES))
            ):
                raise ValueError(f"{path}: zstd inner chunks are not stored back to back in row order.")
        except BaseException:
            os.close(descriptor)
            raise
        return _OpenShard(descriptor=descriptor, chunk_offsets=offsets, chunk_sizes=sizes, data_bytes=data_bytes)

    def _shard(self, shard_index: int) -> _OpenShard:
        with self._lock:
            shard = self._open_shards.get(shard_index)
            if shard is None:
                shard = self._open_shard(shard_index)
                self._open_shards[shard_index] = shard
            return shard

    def shard_pieces(self, row_start: int, row_stop: int) -> Iterator[tuple[int, int, int]]:
        """Yield (shard_index, local_start, local_stop) covering rows [row_start, row_stop)."""
        if not 0 <= row_start <= row_stop <= self.layout.row_count:
            raise IndexError(f"rows [{row_start}, {row_stop}) fall outside [0, {self.layout.row_count}).")
        shard_rows = self.layout.shard_rows
        cursor = row_start
        while cursor < row_stop:
            shard_index = cursor // shard_rows
            shard_stop = min(row_stop, (shard_index + 1) * shard_rows)
            yield shard_index, cursor - shard_index * shard_rows, shard_stop - shard_index * shard_rows
            cursor = shard_stop

    def viewable(self, row_start: int, row_stop: int) -> bool:
        """Whether rows can be returned as a zero-copy view (raw codec, one shard)."""
        return self.layout.codec == "raw" and len(list(self.shard_pieces(row_start, row_stop))) == 1

    def _mapping(self, shard_index: int) -> mmap.mmap:
        shard = self._shard(shard_index)
        with self._lock:
            if shard.mapping is None:
                shard.mapping = mmap.mmap(shard.descriptor, shard.data_bytes, access=mmap.ACCESS_READ)
            return shard.mapping

    def view_rows(self, row_start: int, row_stop: int) -> U8Array:
        """Zero-copy read-only view of raw rows that lie in a single shard."""
        if not self.viewable(row_start, row_stop):
            raise ValueError(f"rows [{row_start}, {row_stop}) of {self.directory} cannot be viewed without a copy.")
        shard_index, local_start, local_stop = next(self.shard_pieces(row_start, row_stop))
        sample_count = self.layout.sample_count
        flat = np.frombuffer(
            self._mapping(shard_index),
            dtype=np.uint8,
            count=(local_stop - local_start) * sample_count,
            offset=local_start * sample_count,
        )
        return flat.reshape(local_stop - local_start, sample_count)

    def _decode_frame(self, frame: memoryview, destination: memoryview, chunk: int) -> None:
        """Decode the head of one inner chunk's frame, as many bytes as ``destination`` holds; a whole chunk's must end
        there."""
        reader = _decompressor().stream_reader(frame)
        filled = 0
        while filled < destination.nbytes:
            got = reader.readinto(destination[filled:])
            if got == 0:
                raise ValueError(f"{self.directory}: inner chunk {chunk} decodes to {filled} bytes.")
            filled += got
        if filled == self.layout.inner_chunk_bytes and reader.read(1):
            raise ValueError(f"{self.directory}: inner chunk {chunk} decodes to more than {filled} bytes.")

    def _decode_rows_into(self, shard: _OpenShard, local_start: int, local_stop: int, target: U8Array) -> None:
        """Zstd rows [local_start, local_stop) of one shard into ``target``: one preadv for their frames, which lie back to back,
        each checked by its crc32c and decoded no further than its last wanted row."""
        layout = self.layout
        first_chunk = local_start // layout.inner_rows
        stop_chunk = -(-local_stop // layout.inner_rows)
        begin = int(shard.chunk_offsets[first_chunk])
        end = int(shard.chunk_offsets[stop_chunk - 1] + shard.chunk_sizes[stop_chunk - 1])
        encoded = memoryview(scratch("encoded_frames", end - begin))
        _pread_exact(shard.descriptor, [encoded], begin)
        for chunk in range(first_chunk, stop_chunk):
            frame_start = int(shard.chunk_offsets[chunk]) - begin
            frame_stop = frame_start + int(shard.chunk_sizes[chunk]) - _CRC32C_BYTES
            frame = encoded[frame_start:frame_stop]
            # google_crc32c takes read-only bytes only, so the compressed frame is copied once.
            if google_crc32c.value(bytes(frame)) != int.from_bytes(encoded[frame_stop : frame_stop + _CRC32C_BYTES], "little"):
                raise ValueError(f"{self.directory}: inner chunk {chunk} fails its crc32c check.")
            chunk_start = chunk * layout.inner_rows
            first, last = max(local_start, chunk_start), min(local_stop, chunk_start + layout.inner_rows)
            rows = target[first - local_start : last - local_start]
            if first == chunk_start and rows.flags.c_contiguous:
                self._decode_frame(frame, memoryview(rows.reshape(-1)), chunk)
                continue
            decoded = scratch("decoded_chunk", (last - chunk_start) * layout.sample_count)
            self._decode_frame(frame, memoryview(decoded), chunk)
            rows[...] = decoded.reshape(-1, layout.sample_count)[first - chunk_start :]

    def read_rows_into(self, row_start: int, row_stop: int, out: U8Array) -> None:
        """Fill ``out`` [rows, samples] (each row contiguous, e.g. a column slice of a wider array)."""
        layout = self.layout
        if out.shape != (row_stop - row_start, layout.sample_count) or out.dtype != np.uint8 or out.strides[1] != 1:
            raise ValueError(f"out must be uint8 [{row_stop - row_start}, {layout.sample_count}] with contiguous rows.")
        out_row = 0
        for shard_index, local_start, local_stop in self.shard_pieces(row_start, row_stop):
            shard = self._shard(shard_index)
            target = out[out_row : out_row + local_stop - local_start]
            if layout.codec == "raw":
                _pread_exact(shard.descriptor, _row_buffers(target), local_start * layout.sample_count)
            else:
                self._decode_rows_into(shard, local_start, local_stop, target)
            out_row += local_stop - local_start

    @property
    def shard_count(self) -> int:
        return self.layout.shard_count

    def close(self) -> None:
        """Close the shard descriptors; a mapping lives on until its last view is released."""
        with self._lock:
            for shard in self._open_shards.values():
                os.close(shard.descriptor)
            self._open_shards.clear()


def _column_metadata(dtype: np.dtype[Any], length: int, attributes: Mapping[str, Any]) -> dict[str, Any]:
    # 3: Zarr format version 3.
    return {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [length],
        "data_type": _ZARR_DATA_TYPES[dtype],
        # Zarr chunk shapes are positive: an empty column has one unwritten chunk of one value.
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [max(length, 1)]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": False if dtype == np.bool_ else 0,
        "codecs": [_LITTLE_ENDIAN_BYTES_CODEC],
        "attributes": dict(attributes),
    }


def write_column(directory: Path, values: NDArray, attributes: Mapping[str, Any] | None = None) -> None:
    """Write a 1-D Zarr v3 column of a single chunk; an empty column has none."""
    if values.dtype not in _ZARR_DATA_TYPES:
        raise ValueError(f"unsupported column dtype {values.dtype}.")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / _ZARR_METADATA_FILE).write_text(json.dumps(_column_metadata(values.dtype, values.shape[0], attributes or {}), indent=1))
    if values.shape[0]:
        (directory / "c").mkdir(exist_ok=True)
        with open(directory / "c" / "0", "wb") as chunk:
            values.astype(values.dtype.newbyteorder("<"), copy=False).tofile(chunk)
            chunk.flush()
            os.fsync(chunk.fileno())


def open_column(directory: Path) -> tuple[np.memmap[Any, Any], dict[str, Any]]:
    """Memory-map a column written by :func:`write_column`, read-only; return (values, attributes)."""
    metadata = _read_metadata(
        directory, lambda found: _column_metadata(_NUMPY_DATA_TYPES[found["data_type"]], found["shape"][0], found["attributes"])
    )
    length = metadata["shape"][0]
    dtype = _NUMPY_DATA_TYPES[metadata["data_type"]].newbyteorder("<")
    if length == 0:
        return np.zeros(0, dtype=dtype), metadata["attributes"]
    values = np.memmap(directory / "c" / "0", dtype=dtype, mode="r", shape=(length,))
    return values, metadata["attributes"]


# Samples whose code**2 a 32-bit sum holds; it takes twice the vector lanes of a 64-bit one.
_CODE_SUM_SAMPLES = int(np.iinfo(np.uint32).max) // MISSING_CODE**2


def code_sums(codes: U8Array) -> tuple[I64Array, I64Array]:
    """Exact per-row sums of code and code**2."""
    sums = np.zeros(codes.shape[0], dtype=np.int64)
    squares = np.zeros(codes.shape[0], dtype=np.int64)
    _add_code_sums(codes, sums, squares)
    return sums, squares


@compiled(nogil=True)
def _add_code_sums(codes, sums, squares):
    for row in range(codes.shape[0]):
        for start in range(0, codes.shape[1], _CODE_SUM_SAMPLES):
            total = square = np.uint32(0)
            for sample in range(start, min(start + _CODE_SUM_SAMPLES, codes.shape[1])):
                code = np.uint32(codes[row, sample])
                total = np.uint32(total + code)
                square = np.uint32(square + code * code)
            sums[row] += total
            squares[row] += square
