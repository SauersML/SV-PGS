"""``sv-pgs example``: small made-up data in the files people have, to try the commands on. The truth is known, so what a fit finds can be held against it."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from sv_pgs._typing import F64Array
from sv_pgs.progress import tell
from sv_pgs.tables import write_packed, write_table

PEOPLE, NEW_PEOPLE, RECORDS = 2_000, 200, 600
"""The size of the example: people to learn from, people to predict, and variants."""
DELETIONS, THEIR_SHARE = 0.1, 0.4
"""The share of the variants that are deletions, and the share of the genetic variance that they hold."""
CAUSAL, GENETIC, IMPUTED_R2 = 0.2, 0.5, 0.8
"""The share of the variants that act, the share of the trait's variance that they hold, and how well the deletions are imputed."""
_HEAD = """##fileformat=VCFv4.2
##contig=<ID=chr1,length=248956422>
##contig=<ID=chr22,length=50818468>
##INFO=<ID=SVTYPE,Number=1,Type=String,Description="Type of the structural variant">
##INFO=<ID=SVLEN,Number=1,Type=Integer,Description="Its length">
##INFO=<ID=END,Number=1,Type=Integer,Description="Its last base">
##INFO=<ID=DR2,Number=A,Type=Float,Description="How well the variant is imputed: the squared correlation with the true genotypes">
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
##FORMAT=<ID=DS,Number=A,Type=Float,Description="Imputed copies of the ALT allele, 0 to 2">
"""


def _write_vcf(path: Path, names: list[str], genotypes: F64Array, sites: list[tuple[str, int, str, str, str, int]]) -> None:
    """A line for each site: the calls of the SNVs, and the dosages of the deletions."""
    calls = np.array(["0/0", "0/1", "1/1"])
    with write_packed(path) as handle:
        handle.write(_HEAD + "\t".join(["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", *names]) + "\n")
        for (chromosome, position, name, ref, alt, length), values in zip(sites, genotypes, strict=True):
            facts, form = (f"SVTYPE=DEL;SVLEN=-{length};END={position + length};DR2={IMPUTED_R2}", "DS") if length else (".", "GT")
            shown = [f"{value:.3f}" for value in values] if length else calls[values.astype(np.int64)].tolist()
            handle.write("\t".join([chromosome, str(position), name, ref, alt, ".", "PASS", facts, form, *shown]) + "\n")


def write_example(folder: Path) -> None:
    """Write ``genotypes.vcf.gz`` and ``people.tsv``, and the same for new people, into the new directory ``folder``."""
    folder.mkdir(parents=True)
    rng, everybody = np.random.default_rng(1), PEOPLE + NEW_PEOPLE
    deletion = rng.random(RECORDS) < DELETIONS
    # All variants are common ones: 5% to half of the chromosomes carry them.
    frequency = rng.uniform(0.05, 0.5, RECORDS)
    # A deletion's dosage is what an imputation knows of it; the trait goes by the true genotype.
    known = np.where(deletion, IMPUTED_R2, 1.0)[:, None]
    # 1e-9: the beta distribution has no parameter 0; what is known exactly is drawn below.
    shares = rng.beta(*(np.maximum(part, 1e-9) for part in _beta(frequency[:, None], known)), (RECORDS, 2 * everybody))
    shares = np.where(deletion[:, None], shares, rng.random((RECORDS, 2 * everybody)) < frequency[:, None])
    carried = rng.random(shares.shape) < shares
    dosages, genotypes = (values[:, :everybody].astype(np.float64) + values[:, everybody:] for values in (shares, carried))
    effects = np.where(rng.random(RECORDS) < CAUSAL, rng.normal(size=RECORDS), 0.0)
    genetic = sum(np.sqrt(share) * _standard(effects[chosen] @ genotypes[chosen]) for chosen, share in ((deletion, THEIR_SHARE), (~deletion, 1.0 - THEIR_SHARE)))
    # Adults of 30 to 79 years.
    age, female = rng.integers(30, 80, everybody), rng.random(everybody) < 0.5
    # In cm: men of 55 years are 175 on average, women 13 less, everybody half a millimetre less with each year, and 7 is the spread of what age and sex leave.
    height = 175.0 - 13.0 * female - 0.05 * (age - 55) + 7.0 * (np.sqrt(GENETIC) * _standard(genetic) + np.sqrt(1.0 - GENETIC) * rng.normal(size=everybody))
    sites = []
    for record in range(RECORDS):
        first = record < RECORDS // 2
        # A variant every 20,000 bases, from 20,000,000 on, on two chromosomes. A structural variant has at least 50 bases.
        place, length = 20_000_000 + 20_000 * (record if first else record - RECORDS // 2), int(rng.integers(50, 10_000)) if deletion[record] else 0
        ref, alt = rng.choice(list("ACGT"), 2, replace=False).tolist()
        sites.append(("chr1" if first else "chr22", place, f"{'del' if length else 'snv'}{record + 1}", ref, "<DEL>" if length else alt, length))
    names = [f"P{person + 1:04d}" for person in range(everybody)]
    for start, stop, vcf, table in ((0, PEOPLE, "genotypes.vcf.gz", "people.tsv"), (PEOPLE, everybody, "new_genotypes.vcf.gz", "new_people.tsv")):
        _write_vcf(folder / vcf, names[start:stop], dosages[:, start:stop], sites)
        own = range(start, stop)
        write_table(
            folder / table, ("id", "age", "sex", *(["height"] if start == 0 else [])),
            [(names[person], age[person], "female" if female[person] else "male", *([f"{height[person]:.1f}"] if start == 0 else [])) for person in own],
        )
    tell(
        f"{folder}: {PEOPLE:,} made-up people with {RECORDS} variants, {np.count_nonzero(deletion)} of them deletions. {GENETIC:.0%} of what age and sex leave of their height is genetic, and "
        f"the deletions hold {THEIR_SHARE:.0%} of that"
    )
    tell(f"genotypes.vcf.gz and people.tsv are for a fit; new_genotypes.vcf.gz and new_people.tsv are {NEW_PEOPLE} others, whose height isn't known")


def _beta(frequency: F64Array, r2: F64Array) -> tuple[F64Array, F64Array]:
    """The beta distribution of the chance that a chromosome carries an allele, with this mean, and this share of the genotype's variance."""
    # 1e-9: at an r2 of 1 the distribution would have an infinite size.
    size = 1.0 / np.minimum(r2, 1.0 - 1e-9) - 1.0
    return frequency * size, (1.0 - frequency) * size


def _standard(values: F64Array) -> F64Array:
    return (values - values.mean()) / values.std()
