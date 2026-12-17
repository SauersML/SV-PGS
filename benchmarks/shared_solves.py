"""How much faster are the traits' curvature solves side by side than one after the other?

    python -m benchmarks.shared_solves PEOPLE RECORDS > times.tsv

Made-up genotypes of independent records, yes/no traits with a weight for each person, sites that hold half of the liability's variance. Every trait
solves with the same number of columns to 8e-6 of the answer, first alone, trait after trait, then side by side in common reads, then in the other
order. Every arm begins with new sites, so it also solves for the sites taken out of the iterations. ``apart`` is the largest difference between the
two ways' answers, in units of the bound they were asked for."""
from __future__ import annotations

import resource
import sys
import time
from functools import partial

import numba
import numpy as np

from sv_pgs.code_products import CodeBlockTile
from sv_pgs.dual_solve import DualGaussian, StreamedDualSource
from sv_pgs.together import side_by_side

BLOCK, ASKED = 8192, 8e-6
CASES = ((1, 2), (8, 2), (32, 2), (1, 36), (8, 36), (32, 36), (1, 132), (8, 132))


class _Codes:
    """The made-up genotypes as the store's source streams them, in memory."""

    array_module = np

    def __init__(self, people: int, records: int) -> None:
        rng = np.random.default_rng(people)
        self.sample_count, self.block_variant_indices, self._tiles = people, [], []
        for start in range(0, records, BLOCK):
            here = np.arange(start, min(start + BLOCK, records))
            frequencies = np.exp(rng.uniform(np.log(0.005), np.log(0.5), here.size))
            carried = np.stack([rng.random((2, people), dtype=np.float32) < frequency for frequency in frequencies]).sum(axis=1, dtype=np.int8)
            codes = (127 * (carried.astype(np.int16) - 1)).astype(np.int8)
            self.block_variant_indices.append(here)
            self._tiles.append(CodeBlockTile(codes, codes.mean(axis=1), codes.std(axis=1), np, 1 << 30))

    def iter_tiles(self):
        yield from enumerate(self._tiles)


def main() -> None:
    people, records = int(sys.argv[1]), int(sys.argv[2])
    source, rng = StreamedDualSource(_Codes(people, records)), np.random.default_rng(1)
    print("people\trecords\tthreads\ttraits\tcolumns\tway\tturn\tseconds\tseconds a trait\treads\tcolumns read\tapart", flush=True)
    for traits in dict.fromkeys(traits for traits, _columns in CASES):
        weights = rng.uniform(0.02, 0.25, (people, traits))
        covariates = np.column_stack([np.ones(people), rng.standard_normal((people, 14))])
        gaussian = DualGaussian(
            source=source, training=np.ones((people, traits)), targets=np.zeros((people, traits)), covariates=covariates, sample_weights=weights,
        )
        variances = np.exp(rng.normal(0.0, 1.5, (records, traits)))
        variances *= 0.5 / variances.sum(axis=0)
        for columns in (columns for several, columns in CASES if several == traits):
            rights = [rng.standard_normal((records, columns)) / np.sqrt(variances[:, trait, None]) for trait in range(traits)]
            bounds = [ASKED * np.sqrt(np.square(right).T @ variances[:, trait]) for trait, right in enumerate(rights)]
            solves = [partial(gaussian.posterior_solve, right, trait, bound) for trait, (right, bound) in enumerate(zip(rights, bounds))]
            first = None
            for turn, way in enumerate(("alone", "together", "together", "alone")):
                gaussian.set_sites(site_precision=1.0 / variances, noise_variance=np.ones(traits))
                before, started = len(gaussian.count.records), time.perf_counter()
                answers = [solve() for solve in solves] if way == "alone" else side_by_side(solves)
                seconds, read = time.perf_counter() - started, gaussian.count.records[before:]
                solved = [answer[0] for answer in answers]
                first = solved if first is None else first
                apart = max(
                    float(np.max(np.sqrt(np.square(mine - other).T @ (1.0 / variances[:, trait])) / bounds[trait])) for trait, (mine, other) in enumerate(zip(solved, first))
                )
                print(
                    people, records, numba.get_num_threads(), traits, columns, way, turn, f"{seconds:.3f}", f"{seconds / traits:.4f}", len(read),
                    sum(record[1] for record in read), f"{apart:.2g}", sep="\t", flush=True,
                )
    print(f"# peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
