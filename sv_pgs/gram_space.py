"""Stage 2 in Gram space: the quantitative mean-field fit from Stage 0's banded Grams, at a cost that does not depend on n.

For a quantitative trait the likelihood of the covariate-projected problem depends on the data only through
G = Xp'Xp, s = Xp'y and y'Py (n' = n - rank C its residual dimension):

    -2 log p(y | beta, sigma^2) = n' log(2 pi sigma^2) + (y'Py - 2 beta's + beta'G beta) / sigma^2.

Stage 0 streams the genotypes once and stores exactly these in float32 (G) and float64 (s, y'Py): G within each LD
block, R_b, and between genome-adjacent blocks, R_{b,b+1} (``genotype_statistics.LdGramStore``). The mean-field fixed
point (``full_data_fit._FullDataMeanField``, ``mean_field``) reads the data only through the fields
c = s - G mbar (mbar the groups' signed mean sums, ``tie_members``) and the residual's square
||y_P - Xp mbar||^2 = y'Py - 2 mbar's + mbar'G mbar, and its responses only through products with G. So with G_band, the
block-tridiagonal part of G that Stage 0 stores, every sweep and product here costs O(sum_b |b| |band b|) and
reads the band once, never the n samples:

- the sweep (``GramBand.sweep``): at block b, c_b = s_b - R_{b-1,b}' mbar_{b-1} - R_b mbar_b - R_{b,b+1} mbar_{b+1} from
  the current means, then each member's update in the sweep's order, c_b -= R_b[:, g] dm_g after each (exactly
  x_g'r after x_g dm_g has left r), and mbar_b' R_b mbar_b + 2 mbar_{b-1}' R_{b-1,b} mbar_b are added to mbar'G mbar
  once the block's means are final. Where G_band = G (the band holds all the LD) the sweep is the n-space sweep's
  coordinate ascent, update for update, to rounding.

The far field. Whatever LD lies beyond the band (G - G_band: blocks two apart, and other chromosomes) is left out of
the band. True LD between blocks two apart is what Stage 0's partition cuts at the LD's minimum, and its reach is the
data's (``lag_profiles.extent_from_profile``). Chance LD does not vanish: an unlinked pair has r^2 of mean 1/n, so the far
field adds to each field c_j a term sum_{k beyond j's band} G_jk E beta_k, of variance G_jj (1/n) sum_k G_kk E beta_k^2:
relative to the noise's own G_jj sigma^2 that is the far variants' share of the genetic variance over sigma^2, whatever n is.
So no fit sweeps the band.

Memory. The band is read block by block from Stage 0's files, never mapped whole (``LdGramStore.read_gram``); each
block read is charged to the shared ledger (``memory_broker``) while it lives, and a block is kept for later sweeps
and products only as a cache lease of what the ledger has left (on the device and on the host), so the band's size
never enters the job's resident set beyond what the ledger grants.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from sv_pgs._typing import F64Array, I64Array
from sv_pgs.compiled import compiled
from sv_pgs.host_kernels import promoted_product, row_kernel
from sv_pgs.mean_field import law_moments, node_terms
from sv_pgs.memory_broker import HOST, Lease, current_broker, device_pool, grantable, to_host, transient_device_arrays

_EPSILON = float(np.finfo(np.float64).eps)
_FLOAT_BYTES = np.dtype(np.float64).itemsize


@compiled(fastmath={"reassoc", "contract"})
def _proximal_shift(h, kappa, target, base, conditional, weights):
    """The shift of a member's coordinate update under the proximal term -(kappa / 2) (m_j - target)^2 on its mean m_j = E_q b_j
    (``GramBand.sweep``'s), ``base`` and ``conditional`` its nodes' terms (``mean_field.node_terms``): q_j is then its law at shift
    h - kappa (m_j - target), so m_j solves m = M(h - kappa (m - target)), M the law's mean as a function of its shift.
    g(m) = m - M(...) rises with slope at least one (M rises with the shift, by the law's variance), so its root lies within |g(m)|
    of any m: Newton's steps inside that bracket, halving it where a step leaves it, until no double lies strictly inside it."""
    mean = target
    moments = law_moments(h - kappa * (mean - target), base, conditional, weights)
    gap = mean - moments[1]
    lower, upper = (mean - gap, mean) if gap > 0.0 else (mean, mean - gap)
    while gap != 0.0:
        candidate = mean - gap / (1.0 + kappa * moments[2])
        if not lower < candidate < upper:
            candidate = 0.5 * (lower + upper)
        if not lower < candidate < upper:  # also where the shift, and so the gap, is NaN
            break
        mean = candidate
        moments = law_moments(h - kappa * (mean - target), base, conditional, weights)
        gap = mean - moments[1]
        if gap > 0.0:
            upper = mean
        else:
            lower = mean
    return h - kappa * (mean - target)


@compiled(fastmath={"reassoc", "contract"})
def _gram_sweep(
    gram, field, groups, signs, squares, base, conditional, noise, mean, variance, shift, third, fourth, moved, proximal, anchor,
):
    """One block's coordinate ascent in Gram space, in place, the members in the order given.

    ``gram`` is the block's Gram R_b (w x w, float32 as Stage 0 stores it, or float64), ``field`` c_b = x_g' r over the
    block's groups (w), ``groups[j]`` member j's group within the block and ``signs[j]`` its tie sign, ``squares`` the
    groups' ||x_g||^2 (R_b's diagonal), the per-member arrays (``node_terms``' two and the moments) in sweep order, and
    ``moved`` (w) receives each group's signed mean change. Member j's update is the panel sweeps' (``device_sweep``), with its
    projection x_j'r = s_j c_g; after it, c -= R_b[g, :] s_j dm_j over the block (R_b symmetric, so its row g is its
    column g). With ``proximal`` lambda > 0 each update ascends the ELBO less (lambda / 2 sigma^2) ||mbar - a||^2 on the
    groups' signed mean sums, ``anchor`` a - mbar at the block's start per group (``_proximal_shift``). Returns
    (sum_j KL(q_j || p_j), sum_j ||x_j||^2 v_j, the KL terms' pieces' sizes)."""
    width = field.shape[0]
    member_count = groups.shape[0]
    divergence = 0.0
    weighted_variance = 0.0
    sizes = 0.0
    weights = np.empty(base.shape[1])
    for member in range(member_count):
        group = groups[member]
        sign = signs[member]
        omega = squares[group] / noise
        old_mean = mean[member]
        h = (sign * field[group] + squares[group] * old_mean) / noise
        if proximal > 0.0:
            # The member's mean that puts its group's sum at the anchor, the others' held: the term's target.
            h = _proximal_shift(h, proximal / noise, old_mean + sign * (anchor[group] - moved[group]), base[member], conditional[member], weights)
        log_normalizer, new_mean, new_variance, new_third, new_fourth = law_moments(h, base[member], conditional[member], weights)
        step = new_mean - old_mean
        if step != 0.0:
            signed_step = sign * step
            moved[group] += signed_step
            for index in range(width):
                field[index] -= gram[group, index] * signed_step
        mean[member] = new_mean
        variance[member] = new_variance
        third[member] = new_third
        fourth[member] = new_fourth
        shift[member] = h
        pull = h * new_mean
        shrink = 0.5 * omega * (new_mean * new_mean + new_variance)
        divergence += pull - shrink - log_normalizer
        sizes += abs(pull) + shrink + abs(log_normalizer)
        weighted_variance += squares[group] * new_variance
    return divergence, weighted_variance, sizes


@dataclass
class SweepResult:
    """A Gram-space sweep's ELBO pieces: as ``_FullDataMeanField._sweeps``', with ``residual_size`` the size of the residual
    square's own terms, y'Py + 2 |mbar|'|s| + |mbar|'|G_band||mbar| (its rounding bound's scale)."""

    divergence: float
    weighted_variance: float
    residual_square: float
    sizes: float
    residual_size: float


class GramBand:
    """Stage 0's banded Gram, read block by block on demand: R_b within each block and R_{b,b+1} between genome-adjacent
    blocks (float32, as stored) and the groups' squares ||x_g||^2 (R's diagonal, float32-exact), which every target of
    Stage 0 shares, and per target (a column each) the projected scores s (float64, groups x targets) and y'Py.

    ``working_bytes`` sizes the float64 row chunks a stored block is promoted in for a product. Each block read is
    charged to the shared ledger once, for as long as its array lives, and kept on the host for later passes until the ledger evicts
    it; where the fit runs on a device, also there, if the ledger admits it."""

    def __init__(self, statistics: Any, working_bytes: int) -> None:
        self.ld = ld = statistics.ld
        self.block_count = int(ld.block_count)
        widths = np.array([ld.block_width(block) for block in range(self.block_count)], dtype=np.int64)
        self.starts = np.concatenate([[0], np.cumsum(widths)]).astype(np.int64)
        self.group_count = int(self.starts[-1])
        # linked[b]: a stored Gram between block b and block b + 1 (none across a chromosome's end).
        self.linked = np.array([ld.has_adjacent(block + 1) for block in range(self.block_count - 1)], dtype=bool)
        self.sample_count = int(statistics.sample_count)
        self.residual_dimension = float(statistics.sample_count - statistics.covariate_rank)
        self.working_bytes = int(working_bytes)
        blocks = [ld.block(block) for block in range(int(ld.block_count))]
        target_count = int(np.shape(statistics.target_gram)[0])
        self.scores = np.concatenate([np.asarray(block.projected_score, dtype=np.float64) for block in blocks]) if blocks else np.zeros((0, target_count))
        del blocks
        # R_jj stored in float32, kept as R_jj / n in float64: n times it rounds back to the stored float32 exactly (its
        # relative error, two float64 roundings, is far below float32's half unit).
        self.squares = (np.asarray(ld.ld_diagonal(), dtype=np.float64) * statistics.sample_count).astype(np.float32).astype(np.float64)
        covariate_target = np.asarray(statistics.covariate_target, dtype=np.float64)
        pseudo_inverse = np.asarray(statistics.covariate_gram_pseudo_inverse, dtype=np.float64)
        target_gram = np.asarray(statistics.target_gram, dtype=np.float64)
        self.target_square = np.array([
            float(target_gram[target, target] - covariate_target[:, target] @ pseudo_inverse @ covariate_target[:, target])
            for target in range(target_count)
        ])
        self.band_width = max(
            (int(widths[block]) + (int(widths[block - 1]) if block and self.linked[block - 1] else 0)
             + (int(widths[block + 1]) if block + 1 < self.block_count and self.linked[block] else 0)
             for block in range(self.block_count)), default=0,
        )
        self._broker = current_broker()
        self._cache: dict[tuple, tuple[Any, Any]] = {}
        self.read_bytes = 0

    # blocks

    def span(self, block: int) -> slice:
        return slice(int(self.starts[block]), int(self.starts[block + 1]))

    def within(self, block: int, array_module: Any = np) -> Any:
        """R_b (float32) on ``array_module``."""
        return self._block(("within", block), array_module)

    def cross(self, block: int, array_module: Any = np) -> Any:
        """R_{b,b+1} (float32, |b| x |b+1|) on ``array_module``, or None where no Gram links the two blocks."""
        if block < 0 or block + 1 >= self.block_count or not self.linked[block]:
            return None
        return self._block(("cross", block), array_module)

    def _read(self, key: tuple) -> np.ndarray:
        values, lease = _charged_block(self.ld, *key)
        self.read_bytes += int(values.nbytes)
        if lease is not None:
            # Kept on the host as well where the fit runs on a device: a block the device cannot hold is then uploaded
            # from memory at the next pass, not read from the disk again.
            place = (key, "host")
            self._cache[place] = (values, None)
            lease.keep(lambda: self._cache.pop(place, None))
        return values

    def _block(self, key: tuple, array_module: Any) -> Any:
        on_device = array_module is not np
        place = (key, "device" if on_device else "host")
        held = self._cache.get(place)
        if held is not None:
            return held[0]
        host = self._cache.get((key, "host"))
        values = host[0] if host is not None else self._read(key)
        if not on_device:
            return values
        device = array_module.asarray(values)
        pool = device_pool(int(array_module.cuda.runtime.getDevice()))
        if self._broker is not None and pool in self._broker.meters:
            self._keep(place, device, pool)
        return device

    def _keep(self, place: tuple, device: Any, pool: str) -> None:
        lease = self._broker.admit(pool, int(device.nbytes), "a cached Stage 0 Gram block", lambda: self._cache.pop(place, None), allocated=True)
        if lease is not None:
            self._cache[place] = (device, lease)

    def release(self) -> None:
        for _values, lease in self._cache.values():
            if lease is not None:
                lease.release()
        self._cache.clear()

    # products

    def _times(self, matrix: Any, values: Any, xp: Any, transposed: bool = False, absolute: bool = False) -> Any:
        """matrix @ values (or matrix' @ values) in float64, the stored float32 promoted a row chunk at a time; with
        ``absolute``, also |matrix| @ |values|."""
        if xp is np:
            return promoted_product(matrix, values, transposed, absolute)
        rows, columns = int(matrix.shape[0]), int(matrix.shape[1])
        out = xp.zeros((columns if transposed else rows,) + tuple(values.shape[1:]))
        magnitude = xp.zeros_like(out) if absolute else None
        # As many rows as the fit's working set and the device hold in float64, with their magnitudes where those are read.
        step = max(1, grantable(xp, self.working_bytes) // max(1, _FLOAT_BYTES * columns * (2 if absolute else 1)))
        for first in range(0, rows, step):
            last = min(first + step, rows)
            # The promoted rows (and their magnitudes) are transient: reserved on their own and returned when freed.
            with transient_device_arrays(xp):
                chunk = xp.asarray(matrix[first:last], dtype=xp.float64)
                sizes = xp.abs(chunk) if absolute else None
            if transposed:
                out += chunk.T @ values[first:last]
                if absolute:
                    magnitude += sizes.T @ xp.abs(values[first:last])
            else:
                out[first:last] = chunk @ values
                if absolute:
                    magnitude[first:last] = sizes @ xp.abs(values)
            del chunk, sizes
        return (out, magnitude) if absolute else out

    def product(self, values: Any, array_module: Any = np) -> Any:
        """G_band @ values for values over the groups (groups x r, float64), one read of the band."""
        xp = array_module
        values = xp.asarray(values, dtype=xp.float64)
        out = xp.zeros_like(values)
        for block in range(self.block_count):
            own = self.span(block)
            out[own] += self._times(self.within(block, xp), values[own], xp)
            cross = self.cross(block, xp)
            if cross is not None:
                following = self.span(block + 1)
                out[own] += self._times(cross, values[following], xp)
                out[following] += self._times(cross, values[own], xp, transposed=True)
        return out

    # the sweep

    def sweep(
        self, xp: Any, *, member_blocks: tuple, group: I64Array, sign: F64Array, class_index: I64Array, log_density: F64Array,
        scales: F64Array, grid: F64Array, noise: float, mean: F64Array, variance: F64Array, shift: F64Array, third: F64Array,
        fourth: F64Array, field_shift: F64Array | None = None, target: int = 0, proximal: float = 0.0, anchor: F64Array | None = None,
    ) -> SweepResult:
        """One coordinate-ascent sweep of Stage 0's target ``target`` over every block's members in ``member_blocks``'
        order, in place on the members' moments (host arrays), on ``xp`` (numpy, or cupy with ``device_sweep``'s panel
        kernel). ``field_shift`` (groups) is added to every field and to the residual square's linear term,
        s -> s + field_shift: a far field held fixed. ``proximal`` lambda > 0 ascends the ELBO less (lambda / 2 sigma^2)
        ||mbar - anchor||^2 on the groups' signed mean sums instead (that round's minorizer), on the host kernel
        (``_gram_sweep``; the returned residual square is the band's, without the term)."""
        if len(member_blocks) != self.block_count or any(
            members.size and not (self.starts[block] <= int(group[members].min()) and int(group[members].max()) < self.starts[block + 1])
            for block, members in enumerate(member_blocks)
        ):
            # The kernels index a block's fields by its members' groups unchecked: a member outside its block would write
            # past the arrays.
            raise ValueError("every member of a sweep block must be one of the band's block's groups")
        grouped = np.zeros(self.group_count)
        np.add.at(grouped, group, sign * mean)
        scores = self.scores[:, target]
        self._linear = scores if field_shift is None else scores + np.asarray(field_shift, dtype=np.float64)
        self._target_square = float(self.target_square[target])
        if xp is np or proximal > 0.0:
            # Each group's anchor less its sum at the sweep's start, which each block's kernel reads at its own start.
            offsets = np.zeros(self.group_count) if anchor is None else np.asarray(anchor, dtype=np.float64) - grouped
            return self._host_sweep(
                member_blocks, group, sign, class_index, log_density, scales, grid, noise, mean, variance, shift, third, fourth, grouped,
                proximal, offsets,
            )
        return self._device_sweep(xp, member_blocks, group, sign, class_index, log_density, scales, grid, noise, mean, variance, shift, third, fourth, grouped)

    def _block_field(self, block: int, grouped: Any, xp: Any, within: Any) -> Any:
        """c_b = s_b - R_{b-1,b}' mbar_{b-1} - R_b mbar_b - R_{b,b+1} mbar_{b+1} at the current means."""
        own = self.span(block)
        field = xp.asarray(self._linear[own]) - self._times(within, grouped[own][:, None], xp)[:, 0]
        previous = self.cross(block - 1, xp)
        if previous is not None:
            field -= self._times(previous, grouped[self.span(block - 1)][:, None], xp, transposed=True)[:, 0]
        following = self.cross(block, xp)
        if following is not None:
            field -= self._times(following, grouped[self.span(block + 1)][:, None], xp)[:, 0]
        return field

    def _block_quadratic(self, block: int, grouped: Any, xp: Any, within: Any) -> tuple[float, float]:
        """mbar_b' R_b mbar_b + 2 mbar_{b-1}' R_{b-1,b} mbar_b once both blocks' means are final, and the same with
        absolute values (the terms' size)."""
        own = self.span(block)
        values = grouped[own][:, None]
        image, magnitude = self._times(within, values, xp, absolute=True)
        total = float(to_host(values[:, 0] @ image[:, 0]))
        size = float(to_host(xp.abs(values[:, 0]) @ magnitude[:, 0]))
        previous = self.cross(block - 1, xp)
        if previous is not None:
            before = grouped[self.span(block - 1)][:, None]
            image, magnitude = self._times(previous, values, xp, absolute=True)
            total += 2.0 * float(to_host(before[:, 0] @ image[:, 0]))
            size += 2.0 * float(to_host(xp.abs(before[:, 0]) @ magnitude[:, 0]))
        return total, size

    def _finish(self, divergence: float, weighted_variance: float, sizes: float, grouped: np.ndarray, quadratic: float, quadratic_size: float) -> SweepResult:
        linear = float(grouped @ self._linear)
        residual_square = self._target_square - 2.0 * linear + quadratic
        residual_size = abs(self._target_square) + 2.0 * float(np.abs(grouped) @ np.abs(self._linear)) + quadratic_size
        return SweepResult(divergence, weighted_variance, residual_square, sizes, residual_size)

    def _host_sweep(
        self, member_blocks, group, sign, class_index, log_density, scales, grid, noise, mean, variance, shift, third, fourth, grouped, proximal, offsets,
    ) -> SweepResult:
        divergence = weighted_variance = sizes = quadratic = quadratic_size = 0.0
        for block, members in enumerate(member_blocks):
            own = self.span(block)
            within = self.within(block)
            field = self._block_field(block, grouped, np, within)
            base, conditional = np.empty((2, members.shape[0], grid.shape[0]))
            row_kernel(
                node_terms, base.size, np.ascontiguousarray(scales[members]), np.ascontiguousarray(np.broadcast_to(grid, log_density.shape)), self.squares[group[members]] / noise,
                np.ascontiguousarray(class_index[members]), log_density, base, conditional,
            )
            state = [np.ascontiguousarray(values[members]) for values in (mean, variance, shift, third, fourth)]
            moved = np.zeros(own.stop - own.start)
            # A block's groups are its own, so their sums at its start are the sweep's start's (``offsets``).
            part = _gram_sweep(
                within, field, np.ascontiguousarray(group[members] - own.start), np.ascontiguousarray(sign[members]),
                np.ascontiguousarray(self.squares[own]), base, conditional, float(noise), *state, moved, float(proximal), np.ascontiguousarray(offsets[own]),
            )
            for values, piece in zip((mean, variance, shift, third, fourth), state):
                values[members] = piece
            grouped[own] += moved
            divergence += part[0]
            weighted_variance += part[1]
            sizes += part[2]
            terms, size = self._block_quadratic(block, grouped, np, within)
            quadratic += terms
            quadratic_size += size
            del within, field
        return self._finish(divergence, weighted_variance, sizes, grouped, quadratic, quadratic_size)

    def _device_sweep(self, cupy, member_blocks, group, sign, class_index, log_density, scales, grid, noise, mean, variance, shift, third, fourth, grouped) -> SweepResult:
        import cupyx

        from sv_pgs.device_sweep import PANEL, PIECE_COLUMNS, CudaPanelKernels

        node_count = int(grid.shape[0])
        kernels = CudaPanelKernels(cupy, node_count)
        log_density_device, grid_device = (
            cupy.asarray(np.ascontiguousarray(values)) for values in (log_density, np.broadcast_to(grid, log_density.shape))
        )
        noise_device = cupy.full(1, float(noise))
        device_grouped = cupy.asarray(grouped)
        squares = cupy.asarray(self.squares)
        divergence = weighted_variance = sizes = quadratic = quadratic_size = 0.0
        for block, members in enumerate(member_blocks):
            own = self.span(block)
            within = self.within(block, cupy)
            field = self._block_field(block, device_grouped, cupy, within)
            local = cupy.asarray(group[members] - own.start)
            signs = cupy.asarray(sign[members])
            count = members.shape[0]
            state = [cupy.empty(count) for _name in ("mean", "variance", "shift", "third", "fourth")]
            state[0][...] = cupy.asarray(mean[members])
            member_squares = squares[own][local]
            pieces = cupy.empty((count, PIECE_COLUMNS))
            moved = cupy.zeros(own.stop - own.start)
            conditional, base = cupy.empty((count, node_count)), cupy.empty((count, node_count))
            kernels.node_terms(
                log_scale=cupy.asarray(scales[members]), squares=member_squares, classes=cupy.asarray(class_index[members]), log_density=log_density_device,
                grid=grid_device, noise=noise_device, first=0, width=count, conditional=conditional, base=base,
            )
            for first in range(0, members.shape[0], PANEL):
                last = min(first + PANEL, members.shape[0])
                rows, panel_signs = local[first:last], signs[first:last]
                # The panel's own Gram in the members' signs, and their fields: the kernel's c_P and Xp_P'Xp_P.
                gram_rows = cupy.asarray(within[rows], dtype=cupy.float64)
                panel_gram = cupy.ascontiguousarray(gram_rows[:, rows] * panel_signs[:, None] * panel_signs[None, :])
                projection = cupy.ascontiguousarray(field[rows] * panel_signs)
                step = cupy.empty(last - first, dtype=cupy.float64)
                kernels.given_panel(
                    projection=projection, gram=panel_gram, noise=float(noise), conditional=conditional[first:last], base=base[first:last],
                    squares=member_squares[first:last], mean=state[0][first:last], shift=state[2][first:last], steps=step,
                )
                signed_step = step * panel_signs
                # c_b -= R_b[:, g_P] s_P dm_P: R_b's rows g_P (its columns, R_b symmetric), transposed.
                field -= gram_rows.T @ signed_step
                cupyx.scatter_add(moved, rows, signed_step)
                del gram_rows
            kernels.node_moments(
                conditional=conditional, base=base, squares=member_squares, noise=noise_device, first=0, width=count, mean=state[0], variance=state[1],
                shift=state[2], third=state[3], fourth=state[4], pieces=pieces,
            )
            for values, piece in zip((mean, variance, shift, third, fourth), state):
                values[members] = cupy.asnumpy(piece)
            device_grouped[own] += moved
            totals = cupy.asnumpy(pieces.sum(axis=0))
            divergence += float(totals[0])
            weighted_variance += float(totals[1])
            sizes += float(totals[2])
            terms, size = self._block_quadratic(block, device_grouped, cupy, within)
            quadratic += terms
            quadratic_size += size
            del within, field
        return self._finish(divergence, weighted_variance, sizes, cupy.asnumpy(device_grouped), quadratic, quadratic_size)


def _charged_block(ld: Any, kind: str, block: int) -> tuple[np.ndarray, Lease | None]:
    """A stored Gram read from Stage 0's files (``LdGramStore.read_gram``, not mapped): "within", R_b, or "cross", R_{b,b+1}; and
    the lease its bytes are charged to for as long as the array lives, None outside a ledger's scope."""
    shape = (ld.block_width(block),) * 2 if kind == "within" else (ld.block_width(block), ld.block_width(block + 1))
    broker = current_broker()
    values = np.empty(shape, dtype=np.float32)
    lease = None
    if broker is not None:
        lease = broker.reserve(HOST, int(values.nbytes), "a Stage 0 Gram block")
        lease.release_with(values)
    if kind == "within":
        ld.read_gram(block, values)
    else:
        ld.read_adjacent(block + 1, values)
    return values, lease
