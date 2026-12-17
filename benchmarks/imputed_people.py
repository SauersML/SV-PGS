"""Simulated people whose records are imputed from a simulated reference panel.

    python -m benchmarks.imputed_people OUT --beagle <jar> --maps <zip> [--panel 1000] [--people 4000] [--megabases 1]

msprime draws panel and people from one out-of-Africa history (``benchmarks.simulate``), at the pace, with the recombination of a
random stretch of the genome and with the mutations that give them the LD and as many common variants as real people have
(``benchmarks.ld_reach``), and every site that at least
MINIMUM_COUNT panel haplotypes carry is a record. The people are typed at some sites, with errors and phase switches,
and Beagle imputes from the panel. "dense" types every second site, as sequencing does; "sparse" one common site in
SPARSE_STEP bases, as an array does. A typed record is no use here: Beagle returns its call, not a dosage.

Writes to OUT: ``panel.npy`` and ``truth.npy``, the haplotypes [records, haplotypes] as packed bits; ``records.npz``;
``codes_dense.npy`` and ``codes_sparse.npy``, dosage codes [records, people]; ``stated_dense.npy`` and ``stated_sparse.npy``, the r2
that Beagle states for each record (DR2), its mean over the batches. Needs cyvcf2, bgzip and java.
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from benchmarks.ld_reach import AUTOSOMES, SPAN, real_map
from benchmarks.simulate import ANCESTRY, demography
from sv_pgs.dosage_store import encode_dosage_milli

MINIMUM_COUNT = 5
SPARSE_STEP = 5_000
MISSED_ALLELES = 2e-3
"""The share of alternate alleles read as reference; as many reference alleles are read as alternate."""
SWITCHES_PER_MEGABASE = 1.0
MUTATIONS = 1.3 * SPAN * 1.25e-8
"""A base and generation of the history. The 1.3 was chosen for the common variants a megabase and changes no variant's frequency or LD."""
WIDEST_GAP = 100_000
"""A stretch with a wider gap between two places of the map is drawn again: it lies at a centromere or beyond the map's end."""
PAIRS = np.frombuffer(b"0|0\t0|1\t1|0\t1|1\t", dtype=np.uint8).reshape(4, 4)


def stretch(maps: Path, length: int, rng: np.random.Generator):
    """The recombination of a random stretch of the genome, a generation of people."""
    while True:
        chromosome = int(rng.choice(len(AUTOSOMES), p=np.array(AUTOSOMES) / sum(AUTOSOMES))) + 1
        start = int(rng.integers(0, AUTOSOMES[chromosome - 1] * 1_000_000 - length))
        rates = real_map(maps, chromosome, start, length)
        if np.diff(rates.position).max() < WIDEST_GAP:
            print(f"recombination of chromosome {chromosome} from {start}: {100 * rates.total_mass:.2f} cM", flush=True)
            return rates


def simulate(out: Path, maps: Path, panel: int, people: int, megabases: float, seed: int) -> None:
    """Write the haplotypes of both groups and the records they are typed at."""
    import msprime

    rng = np.random.default_rng(seed)
    total, length = panel + people, int(megabases * 1e6)
    counts = {name: int(share * total) for name, share in ANCESTRY.items()}
    counts["CEU"] += total - sum(counts.values())
    rates = stretch(maps, length, rng)
    paced = msprime.RateMap(position=rates.position, rate=SPAN * rates.rate)
    trees = msprime.sim_ancestry(counts, demography=demography(), recombination_rate=paced, random_seed=int(rng.integers(1, 2**31)))
    trees = msprime.sim_mutations(trees, rate=MUTATIONS, model=msprime.BinaryMutationModel(), random_seed=int(rng.integers(1, 2**31)))
    order = rng.permutation(total)
    columns = np.column_stack([2 * order, 2 * order + 1]).ravel()
    carried = trees.sample_count_stat([columns[: 2 * panel]], lambda count: count, 1, windows="sites", polarised=True, span_normalise=False, strict=False)[:, 0]
    kept = np.minimum(carried, 2 * panel - carried) >= MINIMUM_COUNT
    trees = trees.delete_sites(np.flatnonzero(~kept))
    position = trees.sites_position.astype(np.int64) + 1
    of_panel = np.empty((position.size, (2 * panel + 7) // 8), np.uint8)
    of_people = np.empty((position.size, (2 * people + 7) // 8), np.uint8)
    frequency = np.empty(position.size)
    for variant in trees.variants(copy=False):
        alleles = variant.genotypes[columns]
        of_panel[variant.site.id], of_people[variant.site.id] = np.packbits(alleles[: 2 * panel]), np.packbits(alleles[2 * panel :])
        frequency[variant.site.id] = alleles[2 * panel :].mean()
    common = np.minimum(frequency, 1 - frequency) >= 0.05
    steps = np.full(position[-1] // SPARSE_STEP + 1, -1)
    steps[position[common] // SPARSE_STEP] = np.flatnonzero(common)
    sparse = np.zeros(position.size, bool)
    sparse[steps[steps >= 0]] = True
    np.save(out / "panel.npy", of_panel)
    np.save(out / "truth.npy", of_people)
    np.savez(out / "records.npz", position=position, centimorgans=100.0 * rates.get_cumulative_mass(trees.sites_position), frequency=frequency,
             panel_frequency=carried[kept] / (2 * panel), dense=rng.random(position.size) < 0.5, sparse=sparse)
    print(f"{position.size} records, {np.mean(common):.3f} of them common, {sparse.sum()} typed when sparse", flush=True)


def haplotypes(packed: np.ndarray, first: int, last: int) -> np.ndarray:
    """The alleles [records, 2, people] of the people first to last; ``first`` is a multiple of 4."""
    alleles = np.unpackbits(packed[:, first // 4 : (last + 3) // 4], axis=1)[:, : 2 * (last - first)]
    return alleles.reshape(packed.shape[0], -1, 2).transpose(0, 2, 1)


def as_typed(alleles: np.ndarray, frequency: np.ndarray, position: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The alleles [records, 2, people] as they are called: some misread, and exchanged between a switch and the next."""
    wrong = MISSED_ALLELES * np.where(alleles == 1, 1.0, (frequency / (1 - frequency))[:, None, None])
    called = alleles ^ (rng.random(alleles.shape, dtype=np.float32) < wrong)
    people = alleles.shape[2]
    switched = rng.random((position.size, people)) < 1 - np.exp(-SWITCHES_PER_MEGABASE * 1e-6 * np.diff(position, prepend=position[0]))[:, None]
    exchanged = np.logical_xor.accumulate(switched, axis=0)
    return np.where(exchanged[:, None, :], called[:, ::-1], called)


def write_vcf(path: Path, sites: list[bytes], alleles: np.ndarray, length: int, threads: int) -> None:
    names = "\t".join(f"p{person}" for person in range(alleles.shape[2]))
    with open(path, "wb") as sink, subprocess.Popen(["bgzip", "-@", str(threads), "-c"], stdin=subprocess.PIPE, stdout=sink) as process:
        process.stdin.write(f'##fileformat=VCFv4.2\n##contig=<ID=1,length={length}>\n##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'.encode())
        process.stdin.write(f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{names}\n".encode())
        for site, pair in zip(sites, alleles, strict=True):
            text = PAIRS[2 * pair[0].astype(np.intp) + pair[1]].ravel()
            text[-1] = ord("\n")
            process.stdin.write(site + text.tobytes())
    if process.returncode:
        raise SystemExit(f"bgzip failed for {path}")


def impute(out: Path, work: Path, density: str, people: int, beagle: Path, batch: int, threads: int, memory: int, seed: int) -> None:
    """Write ``codes_<density>.npy``, the dosages Beagle gives the people typed at the ``density`` records, and ``stated_<density>.npy``;
    its files go to ``work``."""
    from cyvcf2 import VCF

    records = np.load(out / "records.npz")
    position, frequency, typed = records["position"], records["frequency"], np.flatnonzero(records[density])
    length = int(position[-1]) + 1
    sites = [f"1\t{place}\tv{row}\tA\tC\t.\tPASS\t.\tGT\t".encode() for row, place in enumerate(position)]
    (work / "map").write_text("".join(f"1 . {centimorgans:.8f} {place}\n" for place, centimorgans in zip(position, records["centimorgans"])))
    packed = np.load(out / "panel.npy")
    write_vcf(work / "panel.vcf.gz", sites, haplotypes(packed, 0, packed.shape[1] * 4), length, threads)
    truth = np.load(out / "truth.npy", mmap_mode="r")[typed]
    codes = np.lib.format.open_memmap(out / f"codes_{density}.npy", mode="w+", dtype=np.uint8, shape=(position.size, people))
    stated = np.zeros(position.size)
    for first in range(0, people, batch):
        last = min(people, first + batch)
        called = as_typed(haplotypes(truth, first, last), frequency[typed], position[typed], np.random.default_rng([seed, first]))
        write_vcf(work / "typed.vcf.gz", [sites[row] for row in typed], called, length, threads)
        done = subprocess.run(["java", f"-Xmx{memory}g", "-jar", beagle, f"ref={work / 'panel.vcf.gz'}", f"gt={work / 'typed.vcf.gz'}", f"map={work / 'map'}",
                               f"out={work / 'imputed'}", "impute=true", f"nthreads={threads}"], capture_output=True, text=True)
        if done.returncode:
            raise SystemExit(done.stdout[-3000:] + done.stderr[-3000:])
        part, rows = np.empty((position.size, last - first), np.uint8), 0
        for record in VCF(str(work / "imputed.vcf.gz"), threads=threads):
            row = int(record.ID[1:])
            part[row] = encode_dosage_milli(np.rint(record.format("DS")[:, 0] * 1000.0).astype(np.int64))
            stated[row] += record.INFO["DR2"] * (last - first) / people
            rows += 1
        if rows != position.size:
            raise SystemExit(f"Beagle returned {rows} of {position.size} records")
        codes[:, first:last] = part
        print(f"{density}: {last} of {people} people", flush=True)
    codes.flush()
    np.save(out / f"stated_{density}.npy", stated)


def realized(out: Path, density: str, people: int) -> None:
    """Print the squared correlation of dosage and truth of the imputed records, by frequency."""
    records = np.load(out / "records.npz")
    codes, truth = np.load(out / f"codes_{density}.npy", mmap_mode="r"), np.load(out / "truth.npy", mmap_mode="r")
    minor = np.minimum(records["frequency"], 1 - records["frequency"])
    for low, high in ((0, 1e-3), (1e-3, 1e-2), (1e-2, 5e-2), (5e-2, 0.51)):
        rows = np.flatnonzero(~records[density] & (minor >= low) & (minor < high))
        if not rows.size:
            continue
        rows = rows[:: max(1, rows.size // 200)]
        true = haplotypes(truth[rows], 0, people).sum(axis=1)
        pairs = [np.corrcoef(a, b)[0, 1] ** 2 for a, b in zip(true, codes[rows]) if a.std() > 0 and b.std() > 0]
        print(f"R2\t{density}\t{low}\t{high}\t{rows.size} records\tmean {np.mean(pairs):.3f}\tmedian {np.median(pairs):.3f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--beagle", type=Path, required=True)
    parser.add_argument("--maps", type=Path, required=True, help="the zip of recombination maps (benchmarks.fetch)")
    parser.add_argument("--panel", type=int, default=1_000)
    parser.add_argument("--people", type=int, default=4_000, help="a multiple of 4, as is --batch")
    parser.add_argument("--megabases", type=float, default=1.0)
    parser.add_argument("--batch", type=int, default=2_000, help="people imputed at a time")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--memory-gb", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    simulate(args.out, args.maps, args.panel, args.people, args.megabases, args.seed)
    for density in ("dense", "sparse"):
        with tempfile.TemporaryDirectory() as work:
            impute(args.out, Path(work), density, args.people, args.beagle, args.batch, args.threads, args.memory_gb, args.seed)
        realized(args.out, density, args.people)


if __name__ == "__main__":
    main()
