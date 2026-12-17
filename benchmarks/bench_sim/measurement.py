"""The measurement arm "beagle": genotypes called from reads at simple sites, TR and SV records imputed by Beagle 5.

    python -m benchmarks.bench_sim.measurement --dir <cohort/chr22> --chrom chr22 --beagle <jar> --map <PLINK GRCh38 map>

Each person's SNVs and indels outside repeats are called from simulated reads. The calls are Beagle's target and the
panel's haplotypes, which no person of the cohort carries, its reference. The target is written phased, a correct call as
the person's true haplotypes and a wrong heterozygote at random, because phasing the target takes Beagle longer than all
the rest. So the arm holds no phasing error, and its imputation is slightly too good.

Needs cyvcf2, bgzip and java; ``benchmarks.fetch FOLDER beagle map`` fetches Beagle and the map. Writes observed_beagle.npy, the codes (dosage x 127), and imputation_beagle.npz:
Beagle's DR2, nan at called sites, and each record's realized r2 with the truth.
"""

from __future__ import annotations

import argparse
import subprocess
from collections.abc import Iterable, Iterator
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from cyvcf2 import VCF

from benchmarks.bench_sim.records import STREAM_ROWS
from sv_pgs.dosage_store import CODES_PER_DOSAGE, encode_dosage_milli

SEED = 20260919
MEAN_DEPTH = 30.0
DEPTH_SHAPE = 8.0
READ_ERROR = np.array([0.005, 0.01])
"""The share of wrong reads at an SNV and at an indel."""
ROW_BLOCK = 256
"""Records simulated in one task, which seeds its own random numbers."""
PHASED = np.frombuffer(b"0|0\t0|1\t1|0\t1|1\t", dtype=np.uint8).reshape(4, 4)


def people_block(matrix: np.ndarray, rows: np.ndarray, first: int, last: int) -> np.ndarray:
    """``matrix[rows, first:last]`` of a variant-major memory map, read in whole rows: strided reads are slow on a network disk."""
    block = np.empty((rows.size, last - first), dtype=matrix.dtype)
    for start in range(0, matrix.shape[0], STREAM_ROWS):
        chunk = np.asarray(matrix[start:start + STREAM_ROWS])[:, first:last]
        selected = (rows >= start) & (rows < start + STREAM_ROWS)
        block[selected] = chunk[rows[selected] - start]
    return block


def realized_r2(truth: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """The squared correlation of every record's codes with its true genotypes; 0 where either is constant."""
    result = np.zeros(truth.shape[0])
    for first in range(0, truth.shape[0], STREAM_ROWS):
        true, seen = (np.asarray(matrix[first:first + STREAM_ROWS]).astype(np.float64) for matrix in (truth, observed))
        true -= true.mean(axis=1, keepdims=True)
        seen -= seen.mean(axis=1, keepdims=True)
        scale = (true**2).sum(axis=1) * (seen**2).sum(axis=1)
        result[first:first + STREAM_ROWS] = np.divide((true * seen).sum(axis=1) ** 2, scale, out=np.zeros_like(scale), where=scale > 0)
    return result


def called_genotypes(genotype: np.ndarray, error: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The most likely genotype given simulated reads, whose depth is gamma-Poisson: of equal Phred values, the lowest."""
    depth = rng.poisson(rng.gamma(DEPTH_SHAPE, MEAN_DEPTH / DEPTH_SHAPE, size=genotype.shape))
    error = np.broadcast_to(error, genotype.shape)
    alternate_share = np.stack([error, np.full(genotype.shape, 0.5), 1.0 - error], axis=-1)
    alternate = rng.binomial(depth, np.take_along_axis(alternate_share, genotype[..., None].astype(np.intp), axis=-1)[..., 0])
    likelihood = alternate[..., None] * np.log10(alternate_share) + (depth - alternate)[..., None] * np.log10(1.0 - alternate_share)
    return np.argmin(np.rint(-10.0 * (likelihood - likelihood.max(axis=-1, keepdims=True))), axis=-1).astype(np.uint8)


def phased_call(called: np.ndarray, genotype: np.ndarray, true_first: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Each call's row of PHASED: a right call keeps the true phase, a wrong heterozygote gets a random one."""
    first = np.where(called == genotype, true_first, np.where(called == 1, rng.integers(0, 2, size=called.shape), called // 2)).astype(np.intp)
    return 2 * first + (called.astype(np.intp) - first)


def beagle_allele(alternate: str, row: int) -> str:
    """Beagle refuses two records alike in position and alleles, such as two <INS> of different lengths: a symbolic
    allele gets its record's number."""
    return f"{alternate[:-1]}:v{row}>" if alternate.startswith("<") else alternate


def vcf_lines(sites: list[bytes], phased: np.ndarray) -> bytes:
    text = PHASED[phased].reshape(len(sites), -1)
    text[:, -1] = ord("\n")
    return b"".join(site + line.tobytes() for site, line in zip(sites, text, strict=True))


def write_vcf(path: Path, chrom: str, length: int, samples: list[str], blocks: Iterable[bytes], threads: int) -> None:
    header = ("##fileformat=VCFv4.2", f"##contig=<ID={chrom},length={length}>", '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
              "\t".join(("#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", *samples)))
    with open(path, "wb") as sink, subprocess.Popen(["bgzip", "-@", str(threads), "-c"], stdin=subprocess.PIPE, stdout=sink) as process:
        process.stdin.write(("\n".join(header) + "\n").encode())
        for block in blocks:
            process.stdin.write(block)
    if process.returncode:
        raise SystemExit(f"bgzip failed for {path}")


_TARGET: dict = {}
"""What ``_call_block`` reads, set before its worker processes are forked."""


def _call_block(start: int) -> tuple[np.ndarray, bytes]:
    """The calls of one block of simple sites, and their VCF lines."""
    block = slice(start, start + ROW_BLOCK)
    rng = np.random.default_rng([*_TARGET["seed"], start])
    genotype = _TARGET["truth"][block]
    called = called_genotypes(genotype, _TARGET["error"][block, None], rng)
    return called, vcf_lines(_TARGET["sites"][block], phased_call(called, genotype, _TARGET["first_haplotype"][block], rng))


def call_people(path: Path, chrom: str, length: int, samples: list[str], calls: np.ndarray, threads: int) -> None:
    """Fill ``calls`` [simple sites, people] with the calls of ``_TARGET``'s people, and write them to ``path``."""
    def blocks() -> Iterator[bytes]:
        starts = range(0, calls.shape[0], ROW_BLOCK)
        with Pool(threads) as pool:
            for start, (called, lines) in zip(starts, pool.imap(_call_block, starts)):
                calls[start:start + ROW_BLOCK] = called
                yield lines

    write_vcf(path, chrom, length, samples, blocks(), threads)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--chrom", required=True)
    parser.add_argument("--beagle", required=True)
    parser.add_argument("--map", required=True)
    parser.add_argument("--batch", type=int, default=5000, help="people imputed at a time")
    parser.add_argument("--only-batch", type=int, help="impute this batch only, for batches run side by side; the last to finish joins them")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--memory-gb", type=int, default=40)
    args = parser.parse_args()

    work = args.dir / "beagle"
    work.mkdir(exist_ok=True)
    variants = np.load(args.dir / "variants.npz")
    cls, length = variants["cls"], int(variants["pos"].max()) + 1
    simple, imputed = np.flatnonzero(cls <= 1), cls >= 2
    sites = [
        f"{args.chrom}\t{position}\tv{row}\t{reference}\t{beagle_allele(str(alternate), row)}\t.\tPASS\t.\tGT\t".encode()
        for row, (position, reference, alternate) in enumerate(zip(variants["pos"], variants["refs"], variants["alts"]))
    ]

    reference = work / "reference.vcf.gz"
    if not reference.exists():
        panel = np.load(args.dir / "panel_haps.npy", mmap_mode="r")
        blocks = (slice(start, start + ROW_BLOCK) for start in range(0, cls.size, ROW_BLOCK))
        lines = (vcf_lines(sites[block], 2 * np.asarray(panel[block, 0::2]) + np.asarray(panel[block, 1::2])) for block in blocks)
        write_vcf(reference, args.chrom, length, (args.dir / "panel_samples.txt").read_text().split(), lines, args.threads)

    truth, first_haplotype = (np.load(args.dir / name, mmap_mode="r") for name in ("truth_G.npy", "truth_hapA.npy"))
    starts = range(0, truth.shape[1], args.batch)
    results = [work / f"batch{batch}.npz" for batch in range(len(starts))]
    for batch, first in enumerate(starts):
        if results[batch].exists() or args.only_batch not in (None, batch):
            continue
        last = min(first + args.batch, truth.shape[1])
        codes, dr2 = np.zeros((cls.size, last - first), dtype=np.uint8), np.full(cls.size, np.nan)
        _TARGET.update(
            truth=people_block(truth, simple, first, last), first_haplotype=people_block(first_haplotype, simple, first, last),
            error=READ_ERROR[cls[simple]], sites=[sites[row] for row in simple], seed=(SEED, batch, int(args.chrom.removeprefix("chr")), 5),
        )
        target, calls = work / f"target{batch}.vcf.gz", np.zeros((simple.size, last - first), dtype=np.uint8)
        call_people(target, args.chrom, length, [f"s{person}" for person in range(first, last)], calls, args.threads)
        codes[simple] = calls * np.uint8(CODES_PER_DOSAGE)
        output = work / f"imputed{batch}"
        subprocess.run(["java", f"-Xmx{args.memory_gb}g", "-jar", args.beagle, f"ref={reference}", f"gt={target}", f"map={args.map}",
                        f"out={output}", "impute=true", f"nthreads={args.threads}"], check=True)
        for record in VCF(f"{output}.vcf.gz"):
            row = int(record.ID[1:])
            if imputed[row]:
                codes[row] = encode_dosage_milli(np.clip(np.rint(record.format("DS")[:, 0] * 1000.0), 0, 2000).astype(np.int64))
                dr2[row] = float(record.INFO["DR2"])
        if np.isnan(dr2[imputed]).any():
            raise SystemExit(f"batch {batch}: {int(np.isnan(dr2[imputed]).sum())} TR and SV records are missing from Beagle's output")
        partial = results[batch].with_suffix(".partial.npz")
        np.savez(partial, codes=codes, dr2=dr2)
        partial.replace(results[batch])
        target.unlink()
        print(f"people {last}/{truth.shape[1]}", flush=True)

    if all(result.exists() for result in results):
        observed = np.concatenate([np.load(result)["codes"] for result in results], axis=1)
        np.save(args.dir / "observed_beagle.npy", observed)
        people = np.diff([*starts, truth.shape[1]])
        dr2 = sum(np.load(result)["dr2"] * count for result, count in zip(results, people)) / people.sum()
        np.savez(args.dir / "imputation_beagle.npz", info=dr2, realized_r2=realized_r2(truth, observed))


if __name__ == "__main__":
    main()
