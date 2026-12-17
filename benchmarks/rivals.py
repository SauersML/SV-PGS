"""Other polygenic score methods for benchmarks/methods.py, each run as its authors recommend.

- ``gmrm``: grouped BayesR by Gibbs sampling on the individuals (Orliac et al. 2022, PNAS). Every group of records has
  its own mixture: location or class, by three frequency bins, by low or high linkage disequilibrium. Two chains of
  5,000 iterations, the last 2,000 of each averaged, on records pruned at r^2 0.8 within 1 Mb.
- ``bayesr``: the same sampler with one group.
- ``gvamp``: approximate message passing with a mixture of 23 Gaussians on the individuals (Depope et al. 2026, Cell
  Genomics), with the settings of its README, on the same pruned records. Its estimate is that of the iteration that
  explains the most in training, as in the paper (its section on the parameters for imputed data).
- ``elastic``: LDAK's elastic net on the individuals (Hof and Speed 2025), at its defaults, on every record.
- ``megaprs``, ``megaprs_annotated``: LDAK's MegaPRS from summary statistics with its default BayesR prior and, as its
  authors advise when the linkage disequilibrium comes from the same people, its Gibbs sampler. Of records correlated
  above r^2 0.98 it keeps one, as it asks for on dense data. With more than 10,000 people the correlations come from
  5,000 random ones, as it asks for too. With annotations it runs with ``--no-scale``.
- ``prscs``: PRS-CS (Ge et al. 2019, Nature Communications) on blocks of 4 cM, with its global scale at 1e-4, or
  learned from 100,000 people on, as its authors advise for large samples.

CONTEST.md says how the settings that are not defaults were chosen.

gmrm, gVAMP and LDAK read hard calls, so they get each dosage rounded; MegaPRS does so only for the linkage
disequilibrium. The summary statistics are those of ``methods.Marginal``. A binary trait is fitted as 0 and 1.
``benchmarks/rivals_environment.sh FOLDER`` installs the programs; put FOLDER/bin on the PATH after the Python that
runs this.

    uv run --with h5py python -m benchmarks.rivals

checks each of them on small cases with a known answer.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from benchmarks.methods import (
    CHUNK,
    THREADS,
    WITHOUT_SCALE,
    Marginal,
    annotation_table,
    covariate_basis,
    fit_and_score,
    genetic_blocks,
)

PRUNING = ("--maf", "0.0002", "--indep-pairwise", "1000kb", "0.8")  # Orliac et al. 2022; Depope et al. 2026
CHAINS, ITERATIONS, KEPT, THIN = 2, 5_000, 2_000, 5
MIXTURE = "0 0.00001 0.0001 0.001 0.01 0.1"
FREQUENCY_BINS = (0.01, 0.05)
ENOUGH_PEOPLE, SOME_PEOPLE = 10_000, 5_000
"""From more people than the first LDAK's correlations come from as many random ones as the second, which is what LDAK asks for (CONTEST.md)."""
MEGAPRS_FLOOR = 0.005
"""The minor allele frequency below which LDAK leaves a record out of its correlations unless it is told otherwise."""
LD_SCORE_PEOPLE = 5_000  # enough for a median split of the LD scores
LD_SCORE_WINDOW = 1_000_000
GVAMP_WEIGHTS = np.concatenate([[0.97], 0.03 * 0.5 ** np.arange(1, 23) / (0.5 ** np.arange(1, 23)).sum()])
GVAMP_VARIANCES = ("0,0.0000001,0.0000002238,0.0000005,0.00000112,0.00000251,0.00000561,0.000012565,0.00002812,0.0000629,0.0001408448,0.0003152106,"
                   "0.0007054413,0.001578778,0.001578778,0.003533305,0.007907536,0.01769706,0.03960603,0.0886383,0.1983725,0.4439577,0.9935773")


def run(folder: Path, *command: object) -> subprocess.Popen:
    """Start a program in ``folder`` on one thread a process. MPI must not see the batch system, which it would ask for
    places, and PRS-CS's Python must not see packages outside its own environment."""
    environment = {name: value for name, value in os.environ.items() if not name.startswith(("SLURM_", "PYTHON"))} | dict.fromkeys(THREADS, "1")
    return subprocess.Popen([str(part) for part in command], cwd=folder, env={**environment, "PYTHONNOUSERSITE": "1"})


def finish(*processes: subprocess.Popen) -> None:
    for process in processes:
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, process.args)


def write_plink(prefix: Path, codes, records: dict[str, np.ndarray], people: int) -> np.ndarray:
    """Write the dosages' hard calls as a PLINK file set that counts the first allele; the calls' standard deviations."""
    count = records["position"].size
    calls_of = np.rint(np.arange(256) / 127).astype(np.uint8)  # the code of a dosage is 127 times it
    deviations = np.empty(count)
    with open(f"{prefix}.bed", "wb") as bed:
        bed.write(bytes([0x6C, 0x1B, 0x01]))
        for start in range(0, count, CHUNK):
            part = np.arange(start, min(start + CHUNK, count))
            calls = calls_of[codes(part)]
            ones, twos = np.count_nonzero(calls == 1, axis=1), np.count_nonzero(calls == 2, axis=1)
            deviations[part] = np.sqrt((ones + 4 * twos - (ones + 2 * twos) ** 2 / people) / (people - 1))
            pairs = np.zeros((part.size, -(-people // 4), 4), dtype=np.uint8)
            pairs.reshape(part.size, -1)[:, :people] = np.array([3, 2, 0], dtype=np.uint8)[calls]
            bed.write((pairs @ np.array([1, 4, 16, 64], dtype=np.uint8)).tobytes())
    with open(f"{prefix}.bim", "w") as bim:
        bim.writelines(f"{chromosome}\tv{row}\t{centimorgans:.6f}\t{position}\tA\tC\n" for row, (chromosome, centimorgans, position) in enumerate(zip(records["chromosome"], records["centimorgans"], records["position"])))
    with open(f"{prefix}.fam", "w") as fam:
        fam.writelines(f"p{person} p{person} 0 0 0 -9\n" for person in range(people))
    return deviations


def write_people(path: Path, values: np.ndarray) -> None:
    with open(path, "w") as handle:
        handle.writelines(f"p{person} p{person} " + " ".join(f"{value:.10g}" for value in row) + "\n" for person, row in enumerate(values.reshape(values.shape[0], -1)))


def residual(covariates: np.ndarray, outcome: np.ndarray) -> np.ndarray:
    basis = covariate_basis(covariates)
    return outcome - basis @ (basis.T @ outcome)


def mean_dosages(codes, count: int) -> np.ndarray:
    return np.concatenate([codes(np.arange(start, min(start + CHUNK, count))).mean(axis=1) for start in range(0, count, CHUNK)]) / 127


def pruned(folder: Path, codes, records: dict[str, np.ndarray], covariates: np.ndarray, outcome: np.ndarray, cores: int) -> tuple[np.ndarray, np.ndarray]:
    """Write ``fit.bed`` with the pruned records and ``outcome.phen``; the records' rows, and what turns an effect of a
    standardized record on the standardized outcome into one of a dosage on the outcome."""
    people = outcome.size
    deviations = write_plink(folder / "all", codes, records, people)
    finish(run(folder, "plink2", "--bfile", "all", *PRUNING, "--threads", cores, "--out", "pruned"))
    finish(run(folder, "plink2", "--bfile", "all", "--extract", "pruned.prune.in", "--make-bed", "--threads", cores, "--out", "fit"))
    left = residual(covariates, outcome)
    write_people(folder / "outcome.phen", left)
    rows = np.array([int(line.split()[1][1:]) for line in (folder / "fit.bim").read_text().splitlines()])
    print(f"kept {rows.size} of {deviations.size} records after pruning", flush=True)
    return rows, left.std(ddof=1) / deviations[rows]


def ld_scores(codes, records: dict[str, np.ndarray], rows: np.ndarray) -> np.ndarray:
    """Each of ``rows``' sum of squared correlations, corrected for chance, with the others within the window."""
    dosages = np.asarray(codes(rows)[:, :LD_SCORE_PEOPLE], dtype=np.float32)
    dosages -= dosages.mean(axis=1, keepdims=True)
    dosages /= np.maximum(np.linalg.norm(dosages, axis=1, keepdims=True), 1e-6)
    place = records["position"][rows] + records["chromosome"][rows].astype(np.int64) * 10**10  # no window reaches the next chromosome
    lo, hi = np.searchsorted(place, place - LD_SCORE_WINDOW), np.searchsorted(place, place + LD_SCORE_WINDOW, side="right")
    scores = np.empty(rows.size)
    for start in range(0, rows.size, CHUNK):
        stop = min(start + CHUNK, rows.size)
        first, last = lo[start], hi[stop - 1]
        squares = (dosages[start:stop] @ dosages[first:last].T) ** 2
        position = np.arange(first, last)
        inside = (position >= lo[start:stop, None]) & (position < hi[start:stop, None])
        scores[start:stop] = np.where(inside, squares - (1 - squares) / (dosages.shape[1] - 2), 0.0).sum(axis=1)
    return scores


def groups_of(codes, records: dict[str, np.ndarray], rows: np.ndarray) -> np.ndarray:
    """The groups of Orliac et al. 2022, with a location of its own for repeats and one for structural variants."""
    names, kind = records["class_names"][records["kind"][rows]], records["kind"][rows]
    place = np.select([np.char.startswith(names, "sv_"), np.char.endswith(names, "_repeat"), records["in_exon"][rows] > 0, records["in_gene"][rows] > 0], [4, 3, 2, 1], 0)
    frequency = mean_dosages(lambda part: codes(rows[part]), kind.size) / 2
    bins = np.digitize(np.minimum(frequency, 1 - frequency), FREQUENCY_BINS)
    groups, scores = place * 3 + bins, ld_scores(codes, records, rows)
    high = np.zeros(kind.size, dtype=np.int64)
    for group in np.unique(groups):
        members = groups == group
        high[members] = scores[members] > np.median(scores[members])
    return np.unique(groups * 2 + high, return_inverse=True)[1]


def mixture_sampler(codes, records: dict[str, np.ndarray], covariates: np.ndarray, outcome: np.ndarray, cores: int, grouped: bool) -> tuple[np.ndarray, np.ndarray]:
    count = records["position"].size
    with tempfile.TemporaryDirectory(prefix="gmrm.", ignore_cleanup_errors=True) as directory:
        folder = Path(directory)
        rows, scale = pruned(folder, codes, records, covariates, outcome, cores)
        groups = groups_of(codes, records, rows) if grouped else np.zeros(rows.size, dtype=np.int64)
        print(f"groups of {np.bincount(groups).tolist()} records", flush=True)
        (folder / "groups.txt").write_text("".join(f"v{row} {group}\n" for row, group in zip(rows, groups)))
        (folder / "mixtures.txt").write_text(f"{MIXTURE}\n" * (groups.max() + 1))
        (folder / "dimensions.txt").write_text(f"{outcome.size} {rows.size}\n")
        chains = []
        for chain in range(CHAINS):
            (folder / f"chain{chain}").mkdir()
            chains.append(run(folder, "mpirun", "--oversubscribe", "--bind-to", "none", "-np", max(cores // CHAINS, 1), "gmrm", "--bed-file", "fit.bed", "--dim-file", "dimensions.txt",
                              "--phen-files", "outcome.phen", "--group-index-file", "groups.txt", "--group-mixture-file", "mixtures.txt", "--shuffle-markers", 1,
                              "--seed", 171_014 + chain, "--iterations", ITERATIONS, "--output-thin-rate", THIN, "--out-dir", f"chain{chain}"))
        finish(*chains)
        draws = np.dtype([("iteration", "<u4"), ("effects", "<f8", (rows.size,))])
        posterior = [np.memmap(folder / f"chain{chain}" / "outcome.bet", dtype=draws, mode="r", offset=4) for chain in range(CHAINS)]
        means = np.stack([chain["effects"][-(KEPT // THIN):].mean(axis=0) for chain in posterior])
        print(f"{posterior[0].size} draws a chain; the chains' mean effects correlate at {np.corrcoef(means)[0, 1]:.4f}", flush=True)
        effects = np.zeros(count)
        effects[rows] = means.mean(axis=0) * scale
        return mean_dosages(codes, count), effects


def gvamp(codes, records: dict[str, np.ndarray], covariates: np.ndarray, outcome: np.ndarray, cores: int) -> tuple[np.ndarray, np.ndarray]:
    count = records["position"].size
    with tempfile.TemporaryDirectory(prefix="gvamp.", ignore_cleanup_errors=True) as directory:
        folder = Path(directory)
        rows, scale = pruned(folder, codes, records, covariates, outcome, cores)
        finish(run(folder, "mpirun", "--oversubscribe", "--bind-to", "none", "-np", cores, "gvamp", "--bed-file", folder / "fit.bed", "--phen-files", folder / "outcome.phen", "--N", outcome.size, "--Mt", rows.size,
                   "--out-dir", f"{folder}/", "--out-name", "fit", "--iterations", 35, "--num-mix-comp", GVAMP_WEIGHTS.size, "--CG-max-iter", 100, "--probs", ",".join(f"{weight:.12e}" for weight in GVAMP_WEIGHTS),
                   "--vars", GVAMP_VARIANCES, "--model", "linear", "--run-mode", "infere", "--store-pvals", 0, "--learn-vars", 1, "--rho", 0.1))
        explained = np.loadtxt(folder / "fit_R2trains.csv")[::2]  # of the estimates kept below; every second one is of the other step's
        if explained.size != sum(path.stem.count("_") == 2 for path in folder.glob("fit_it_*.bin")):
            raise RuntimeError(f"gVAMP reports {explained.size} iterations and keeps another number of estimates")
        best = int(explained.argmax()) + 1
        print(f"iteration {best} of {explained.size} explains the most in training, {explained.max():.4f}", flush=True)
        effects = np.zeros(count)
        effects[rows] = np.fromfile(folder / f"fit_it_{best}.bin", dtype="<f8") * scale
        return mean_dosages(codes, count), effects


def ldak_effects(path: Path, count: int) -> np.ndarray:
    effects = np.zeros(count)
    with open(path) as handle:
        next(handle)
        for name, first, _, _, effect in map(str.split, handle):
            effects[int(name[1:])] = float(effect) if first == "A" else -float(effect)
    return effects


def elastic(codes, records: dict[str, np.ndarray], covariates: np.ndarray, outcome: np.ndarray, cores: int) -> tuple[np.ndarray, np.ndarray]:
    count = records["position"].size
    with tempfile.TemporaryDirectory(prefix="elastic.", ignore_cleanup_errors=True) as directory:
        folder = Path(directory)
        write_plink(folder / "all", codes, records, outcome.size)
        write_people(folder / "outcome.phen", outcome)
        write_people(folder / "covariates.txt", covariates)
        finish(run(folder, "ldak", "--elastic", "fit", "--bfile", "all", "--pheno", "outcome.phen", "--covar", "covariates.txt", "--LOCO", "NO", "--max-threads", cores))
        return mean_dosages(codes, count), ldak_effects(folder / "fit.effects", count)


def mega(codes, records: dict[str, np.ndarray], covariates: np.ndarray, outcome: np.ndarray, cores: int, annotated: bool) -> tuple[np.ndarray, np.ndarray]:
    count, marginal = records["position"].size, Marginal(codes, covariates, outcome)
    means, scale = np.empty(count), np.empty(count)
    with tempfile.TemporaryDirectory(prefix="megaprs.", ignore_cleanup_errors=True) as directory:
        folder = Path(directory)
        behind = np.arange(outcome.size)  # the people behind the correlations, and behind the deviations that LDAK divides by
        if behind.size > ENOUGH_PEOPLE:
            behind = np.sort(np.random.default_rng(0).choice(behind, SOME_PEOPLE, replace=False))
        deviations = write_plink(folder / "all", lambda rows: codes(rows)[:, behind], records, behind.size)
        write_people(folder / "covariates.txt", covariates[behind])
        with open(folder / "gwas.txt", "w") as gwas:
            gwas.write("Predictor A1 A2 n BETA SE A1Freq\n")
            for start in range(0, count, CHUNK):
                part = np.arange(start, min(start + CHUNK, count))
                means[part], effects, errors, _ = marginal(part)
                scale[part] = np.sqrt(marginal.degrees * errors**2 + effects**2)  # the outcome's deviation over the dosage's, beyond the covariates
                gwas.writelines(f"v{row} A C {outcome.size} {effect:.10g} {error:.10g} {mean / 2:.8f}\n" for row, effect, error, mean in zip(part, effects, errors, means[part]))
        # LDAK leaves out what is rarer than its default here. A caller that hands over rarer records wants them in.
        rarer = ["--min-maf", 0] if np.minimum(means, 2 - means).min() / 2 < MEGAPRS_FLOOR else []
        finish(run(folder, "ldak", "--calc-cors", "cors", "--bfile", "all", "--covar", "covariates.txt", "--window-kb", 3000, "--max-cor", 0.98, *rarer, "--max-threads", cores))
        prior: list[object] = []
        if annotated:
            table = annotation_table(records)
            for number, values in enumerate(table.values(), start=1):
                (folder / f"annotation{number}").write_text("".join(f"v{row} {value:.6g}\n" for row, value in enumerate(values)))
            prior = ["--annotation-number", len(table), "--annotation-prefix", "annotation", "--no-scale", "YES"]
        finish(run(folder, "ldak", "--mega-prs", "fit", "--summary", "gwas.txt", "--cors", "cors", "--MCMC-solve", "YES", *prior, "--max-threads", cores))
        # LDAK divides each effect by the deviation of the hard calls. The scale of the whole score is lost: it has variance one.
        return means, ldak_effects(folder / "fit.effects", count) * deviations * scale


def global_scale(people: int) -> tuple[str, ...]:
    """PRS-CS's option for its global scale; without it the program learns the scale."""
    return ("--phi=1e-4",) if people < 100_000 else ()


def prscs(codes, records: dict[str, np.ndarray], covariates: np.ndarray, outcome: np.ndarray, cores: int) -> tuple[np.ndarray, np.ndarray]:
    import h5py

    count, marginal, blocks = records["position"].size, Marginal(codes, covariates, outcome), genetic_blocks(records)
    means, scale = np.empty(count), np.empty(count)
    chromosomes = np.unique(records["chromosome"])
    with tempfile.TemporaryDirectory(prefix="prscs.", ignore_cleanup_errors=True) as directory:
        folder = Path(directory)
        panel = folder / "ldblk_1kg_training"  # the program tells the panel's format from "1kg" in its name
        panel.mkdir()
        with open(folder / "gwas.txt", "w") as gwas, open(panel / "snpinfo_1kg_hm3", "w") as index, open(folder / "target.bim", "w") as target:
            gwas.write("SNP A1 A2 BETA SE\n")
            index.write("CHR SNP BP A1 A2 MAF\n")
            for chromosome in chromosomes:
                with h5py.File(panel / f"ldblk_1kg_chr{chromosome}.hdf5", "w") as store:
                    for number, block in enumerate(np.unique(blocks[records["chromosome"] == chromosome]), start=1):
                        rows = np.flatnonzero(blocks == block)
                        means[rows], effects, errors, unit = marginal(rows)
                        scale[rows] = np.sqrt(marginal.degrees * errors**2 + effects**2)  # the outcome's deviation over the dosage's
                        group = store.create_group(f"blk_{number}")
                        group["ldblk"] = (unit @ unit.T).astype(np.float64)
                        group["snplist"] = np.array([f"v{row}" for row in rows], dtype="S")
                        for row, effect, error in zip(rows, effects, errors):
                            gwas.write(f"v{row} A C {effect:.10g} {error:.10g}\n")
                            index.write(f"{chromosome} v{row} {records['position'][row]} A C {means[row] / 2:.8f}\n")
                            target.write(f"{chromosome} v{row} 0 {records['position'][row]} A C\n")
        program = Path(shutil.which("plink2")).parents[1]
        for start in range(0, chromosomes.size, cores):
            finish(*(run(folder, program / "bin" / "python", program / "src" / "PRScs" / "PRScs.py", f"--ref_dir={panel}", f"--bim_prefix={folder / 'target'}", f"--sst_file={folder / 'gwas.txt'}",
                         f"--n_gwas={outcome.size}", f"--chrom={chromosome}", "--beta_std=True", *global_scale(outcome.size), "--seed=1", f"--out_dir={folder / 'fit'}") for chromosome in chromosomes[start : start + cores]))
        effects = np.zeros(count)
        for path in folder.glob("fit_pst_eff_*_chr*.txt"):
            for line in path.read_text().splitlines():
                _, name, _, _, _, effect = line.split()
                effects[int(name[1:])] = float(effect)
        return means, effects * scale


# Each method, the lowest minor allele frequency it is given (MegaPRS's default, PRS-CS's common variants), and whether
# it is scored on hard calls because it is fitted on nothing else.
RIVALS = {
    "gmrm": (lambda *data: mixture_sampler(*data, grouped=True), 0.0, True),
    "bayesr": (lambda *data: mixture_sampler(*data, grouped=False), 0.0, True),
    "gvamp": (gvamp, 0.0, True),
    "elastic": (elastic, 0.0, True),
    "megaprs": (lambda *data: mega(*data, annotated=False), MEGAPRS_FLOOR, False),
    "megaprs_annotated": (lambda *data: mega(*data, annotated=True), MEGAPRS_FLOOR, False),
    "prscs": (prscs, 0.01, False),
}


def known_cases(folder: Path) -> dict[tuple[str, str], np.ndarray]:
    """Two cohorts for ``methods.fit_and_score``: true genotypes, and the same people with every record read with error.
    Each has two traits: every record has an effect, or one in fifty has. The best score of the test people for each:
    the ridge regression on the records with an effect with the true variances, which nothing beats on true genotypes."""
    rng = np.random.default_rng(1)
    people, count, heritability, training = 8_000, 2_000, 0.3, np.arange(8_000) < 4_000
    frequency, haplotypes = np.empty(count), np.empty((count, 2 * people), dtype=bool)
    ends = np.cumsum(rng.integers(1, 20, count))  # blocks of 1 to 19 records, each block with its own strength of LD
    for start, end in zip([0, *ends], [*ends[ends < count], count]):
        frequency[start:end], linked = rng.uniform(0.05, 0.5), rng.uniform(0.5, 0.98)
        haplotypes[start:end] = rng.random((end - start, 2 * people)) < frequency[start]
        for row in range(start + 1, end):
            haplotypes[row] = np.where(rng.random(2 * people) < linked, haplotypes[row - 1], haplotypes[row])
    read = rng.uniform(0.6, 1.0, (count, 1))  # the share of alleles read right; the others are drawn from the population
    readings = np.where(rng.random(haplotypes.shape) < read, haplotypes, rng.random(haplotypes.shape) < frequency[:, None])
    dosages = {"true": haplotypes[:, ::2] + haplotypes[:, 1::2].astype(np.float64),
               "misread": read * (readings[:, ::2] + readings[:, 1::2].astype(np.float64)) + 2 * (1 - read) * frequency[:, None]}
    deviations, covariates, traits, best = dosages["true"][:, training].std(axis=1), rng.normal(size=(people, 2)), {}, {}
    causal = {"all": np.arange(count), "few": np.sort(rng.choice(count, count // 50, replace=False))}
    for trait, rows in causal.items():
        traits[f"genetic_{trait}"] = (rng.normal(size=rows.size) * np.sqrt(heritability / rows.size) / deviations[rows]) @ dosages["true"][rows]
        traits[trait] = 3 + covariates @ [0.5, -0.5] + traits[f"genetic_{trait}"] + rng.normal(size=people) * np.sqrt(1 - heritability)
    kinds = {"kind": np.arange(count) % 3, "class_names": np.array(["snv", "str_vntr_repeat", "sv_deletion"]), "sv_length": 1 + np.arange(count) % 97}
    place = {"chromosome": np.repeat([1, 2], count // 2), "position": 1 + 50_000 * np.tile(np.arange(count // 2), 2), "centimorgans": 0.05 * np.tile(np.arange(count // 2), 2)}
    flags = {"log_tss_distance": rng.uniform(0, 6, count), "in_gene": (rng.random(count) < 0.4).astype(float), "in_exon": (rng.random(count) < 0.05).astype(float)}
    for cohort, values in dosages.items():
        (folder / cohort).mkdir()
        np.save(folder / cohort / "codes.npy", np.rint(127 * values).astype(np.uint8))
        np.savez(folder / cohort / "records.npz", **kinds, **place, **flags)
        np.savez(folder / cohort / "people.npz", covariates=covariates, training=training)
        np.savez(folder / cohort / "traits.npz", **traits)
        for trait, rows in causal.items():
            scaled = values[rows] / deviations[rows, None]
            inputs = np.column_stack([residual(covariates[training], record) for record in scaled[:, training]])
            effects = np.linalg.solve(inputs.T @ inputs + np.eye(rows.size) * rows.size * (1 - heritability) / heritability, inputs.T @ traits[trait][training])
            best[cohort, trait] = effects @ scaled[:, ~training]
    return best


def main() -> None:
    """A method that reads its inputs right and has its effects read back right comes close to the best possible score,
    on the right scale where it has one, for the trait that suits its prior."""
    names, reached = sys.argv[1:] or list(RIVALS), {}
    with tempfile.TemporaryDirectory(prefix="known.", ignore_cleanup_errors=True) as directory:
        for (cohort, trait), best in known_cases(Path(directory)).items():
            with np.load(Path(directory) / cohort / "traits.npz") as traits:
                truth = traits[f"genetic_{trait}"][-best.size:]
            for name in ("the best possible", *names):
                score = best if name == "the best possible" else fit_and_score(name, trait, Path(directory) / cohort, len(os.sched_getaffinity(0)))["genetic_mean"]
                r2, slope = np.corrcoef(score, truth)[0, 1] ** 2, np.cov(score, truth)[0, 1] / score.var(ddof=1)
                print(f"{cohort} genotypes, {trait} causal, {name}: r2 with the genetic value {r2:.4f}, slope {slope:.4f}", flush=True)
                reached[cohort, trait, name] = r2 if name in WITHOUT_SCALE or abs(slope - 1) < 0.1 else 0.0
    wrong = [f"{name} on {cohort} genotypes" for name in names for cohort in ("true", "misread")
             if max(reached[cohort, trait, name] / reached[cohort, trait, "the best possible"] for trait in ("all", "few")) < 0.9]
    if wrong:
        raise SystemExit(f"wrong on the known cases: {', '.join(wrong)}")


if __name__ == "__main__":
    main()
