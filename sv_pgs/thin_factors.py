"""One LD block's X'X as V L V' plus a diagonal, with only the directions whose eigenvalue is above a floor.

X [n, p] holds the block's genotypes, standardized, each person's row times its root weight, and with the covariates projected
out. The factor is Nystroem's: for an orthonormal B and Y = X'X B it is Y (B'Y)^-1 Y', which never exceeds X'X. So what it leaves
out is positive semidefinite too, and ``rest``, the left-out part's diagonal, is each record's own and never negative: V L V' +
diag(rest) has the exact diagonal of X'X, and a record that is correlated with no other needs no direction to keep all it says.

``Y`` comes from the block's Gram, p/2 products per person and record once, or straight from the codes, 2 products per person,
record and column of B each time. ``thin_factor`` takes the Gram; ``sketched_factor`` the codes.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ThinFactor:
    """``X'X ~ vectors @ diag(values) @ vectors.T + diag(rest)``: orthonormal ``vectors`` [p, r], ``values`` [r] from the largest
    down, all above the floor, and ``rest`` [p]. ``rest.sum()`` is the trace of all that ``vectors`` leave out."""

    vectors: NDArray[np.float32]
    values: NDArray[np.float64]
    rest: NDArray[np.float64]


@dataclass(frozen=True)
class BlockRows:
    """One block's X, made from its int8 codes a part of the people at a time.

    ``codes`` [p, n], ``means`` and ``scales`` [p]; ``root`` [n] the root of each person's weight, or None for weights of one;
    ``basis`` [n, k] the covariates, each row times its root weight, orthonormalized."""

    codes: NDArray[np.int8]
    means: NDArray[np.float64]
    scales: NDArray[np.float64]
    basis: NDArray[np.float64]
    root: NDArray[np.float64] | None
    people: int = 4096

    def parts(self) -> Iterator[tuple[slice, NDArray[np.float32]]]:
        """The people of a part and their standardized, weighted genotypes [p, people]; the next part reuses its memory."""
        count, samples = self.codes.shape
        mean, inverse = self.means.astype(np.float32)[:, None], (1.0 / self.scales).astype(np.float32)[:, None]
        held = np.empty((count, min(self.people, samples)), dtype=np.float32)
        for start in range(0, samples, self.people):
            chosen = slice(start, min(start + self.people, samples))
            part = held[:, : chosen.stop - start]
            np.subtract(self.codes[:, chosen], mean, out=part, dtype=np.float32)
            part *= inverse
            if self.root is not None:
                part *= self.root[chosen].astype(np.float32)
            yield chosen, part

    def gram(self) -> tuple[NDArray[np.float32], NDArray[np.float64]]:
        """X'X and its diagonal."""
        count = self.codes.shape[0]
        gram, loading, diagonal = np.zeros((count, count), dtype=np.float32), np.zeros((count, self.basis.shape[1])), np.zeros(count)
        for chosen, part in self.parts():
            gram += part @ part.T
            loading += part @ self.basis[chosen].astype(np.float32)
            diagonal += np.einsum("ij,ij->i", part, part)
        single = loading.astype(np.float32)
        gram -= single @ single.T
        return gram, diagonal - np.einsum("ij,ij->i", loading, loading)

    def times(self, right: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """X'X right for ``right`` [p, K], and the diagonal of X'X, in one pass over the codes."""
        count = self.codes.shape[0]
        operand, product = right.astype(np.float32), np.zeros(right.shape)
        loading, diagonal = np.zeros((count, self.basis.shape[1])), np.zeros(count)
        for chosen, part in self.parts():
            product += part @ (part.T @ operand)
            loading += part @ self.basis[chosen].astype(np.float32)
            diagonal += np.einsum("ij,ij->i", part, part)
        return product - loading @ (loading.T @ right), diagonal - np.einsum("ij,ij->i", loading, loading)


    def scores(self, factor: ThinFactor) -> NDArray[np.float32]:
        """Z = X vectors / sqrt(values) [n, r], orthonormal columns: Z' Z of two blocks is all the LD between their directions."""
        turn = (factor.vectors / np.sqrt(factor.values)).astype(np.float32)
        out, loading = np.empty((self.codes.shape[1], turn.shape[1]), dtype=np.float32), np.zeros((self.basis.shape[1], turn.shape[1]))
        for chosen, part in self.parts():
            np.matmul(part.T, turn, out=out[chosen])
            loading += self.basis[chosen].T @ out[chosen]
        out -= self.basis.astype(np.float32) @ loading.astype(np.float32)
        return out


def _below(basis: NDArray[np.float64], image: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Eigenvectors and values, from the largest down, of Nystroem's image (basis' image)^-1 image' for an orthonormal ``basis``
    and ``image`` = A basis. The products come in float32, so A is shifted by their rounding first and the values back after."""
    shift = float(np.finfo(np.float32).eps) * float(np.linalg.norm(image))
    shifted = image + shift * basis
    inner = basis.T @ shifted
    root = shifted @ np.linalg.inv(np.linalg.cholesky((inner + inner.T) / 2.0)).T
    values, turn = np.linalg.eigh(root.T @ root)
    values, turn = values[::-1], turn[:, ::-1]
    return root @ (turn / np.sqrt(values)), values - shift


def _kept(vectors: NDArray[np.float64], values: NDArray[np.float64], diagonal: NDArray[np.float64], floor: float) -> ThinFactor:
    rank = int(np.count_nonzero(values > floor))
    vectors, values = vectors[:, :rank], values[:rank]
    return ThinFactor(vectors.astype(np.float32), values, diagonal - np.einsum("ij,ij,j->i", vectors, vectors, values))


def _orthonormal(values: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.linalg.qr(values)[0]


def factor_of_gram(gram: NDArray[np.float32], diagonal: NDArray[np.float64], floor: float, rng: np.random.Generator,
                   width: int, sharpenings: int = 2) -> ThinFactor:
    """The factor of a Gram held as it is. ``width`` is the first guess of the directions needed; it doubles until the last of them
    is below ``floor``."""
    count = gram.shape[0]
    times: Callable[[NDArray[np.float64]], NDArray[np.float64]] = lambda right: (gram @ right.astype(np.float32)).astype(np.float64)
    basis = np.empty((count, 0))
    while True:
        width = min(width, count)
        fresh = rng.standard_normal((count, width - basis.shape[1]))
        basis = _orthonormal(np.concatenate([basis, fresh], axis=1))
        for _ in range(sharpenings):
            basis = _orthonormal(times(basis))
        vectors, values = _below(basis, times(basis))
        if values[-1] <= floor or width == count:
            return _kept(vectors, values, diagonal, floor)
        basis, width = vectors, 2 * width


def thin_factor(rows: BlockRows, floor: float, rng: np.random.Generator, width: int) -> ThinFactor:
    """The factor by way of the block's Gram: one pass over the codes, whatever the rank."""
    gram, diagonal = rows.gram()
    return factor_of_gram(gram, diagonal, floor, rng, width)


def sketched_factor(rows: BlockRows, floor: float, rng: np.random.Generator, width: int, sharpenings: int = 1) -> tuple[ThinFactor, bool]:
    """The factor from ``1 + sharpenings`` passes over the codes with ``width`` directions, and whether they were enough: the last
    one is below ``floor``."""
    basis = _orthonormal(rng.standard_normal((rows.codes.shape[0], min(width, rows.codes.shape[0]))))
    for _ in range(sharpenings):
        basis = _orthonormal(rows.times(basis)[0])
    image, diagonal = rows.times(basis)
    vectors, values = _below(basis, image)
    return _kept(vectors, values, diagonal, floor), bool(values[-1] <= floor)
