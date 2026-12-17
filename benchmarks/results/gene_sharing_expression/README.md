# Do different structural variants that break the same gene change its expression alike?

*The question, the definitions, the rules and the expectations were written before anything was counted or measured. What changed afterwards has a section of its own.*

**Question.** A structural variant (SV, 50 bp or more) that takes away part of a gene breaks it, and so do other variants in the same gene. How much of
such a variant's effect does it share with the others, and how much is its own? If most is shared, a score can learn a gene's effect from all of them
together, even for an SV that nobody in the training set carries. `gene_sharing` tests that with simulated traits, where the shared part is called rho as here.
This page asks how large rho is in people.

**Data.** Public only: the expression in lymphoblastoid cells of the 730 people of MAGE, and their SNVs, indels and SVs on all 22 autosomes in the phased
1000 Genomes panel. No score is fitted.

**Genes.** Protein-coding, with a MANE Select transcript in GENCODE 38 (the version MAGE used), and expressed enough to be in MAGE's filtered set. The quarter
that `expression.py` sets aside and the fifty genes of the final comparison in `CONTEST.md` stay out.

**Answer.** Mostly yes: SVs that break the same gene share 87% of their effect on its expression (95% interval 77% to 93%; 622 genes, 115 of them with two such SVs or more, in 730 people),
small variants 79% (66% to 89%), and SVs that lie in an intron only 5%. The second planned way said 11% for the SVs (standard error 20%), because one gene with 44 SVs made most of its
pairs; when each gene counts by its variants, which was decided after that, it says 77% (62% to 91%).

## What came out

`summary.tsv` has every number, and `variants.tsv` every variant that breaks a gene. "Share" is rho, the shared part of the effects' mean square.

| | Genes | with two or more | Mean effect of a lost copy | Share, by the model | Share, by products, each gene by its variants |
|---|---|---|---|---|---|
| SVs | 622 | 115 | -0.61 (-0.68 to -0.54) | 0.87 (0.77 to 0.93) | 0.77 (0.62 to 0.91) |
| Small variants | 1,299 | 383 | -0.39 (-0.44 to -0.35) | 0.79 (0.66 to 0.89) | 0.63 (0.50 to 0.77) |
| Both together | 1,743 | 554 | -0.47 (-0.51 to -0.43) | 0.78 (0.68 to 0.86) | 0.59 (0.50 to 0.69) |
| SVs in introns | 4,695 | 3,047 | 0.00 | 0.05 (0.01 to 0.10) | not made |

Effects are in standard deviations of the gene's expression among people.

1. **Mostly shared,** by the rule: the interval for SVs lies above 0.5.
2. **The control is clean.** The mean product of two harmless SNVs of a gene is -0.0006 (-0.005 to 0.004).
3. **It isn't only the common direction.** Without the mean, which a disease wouldn't have, SVs still share 0.79 (0.63 to 0.89) by the model and 0.70 (0.51 to 0.88) by the products.
4. **An SV beside a small variant of the same gene isn't settled.** Their mean product is 0.01 (-0.11 to 0.14), but that counts pairs, so one gene can decide it here too.
5. **The planned products disagree with the model** for all three groups: 0.11 (standard error 0.20), 0.12 (0.27) and 0.07 (0.22). Why, and what was done, is told below.

**What was expected and what happened**

| | Expected | Came out |
|---|---|---|
| Genes with such SVs, and with two | 600 (300 to 1,200), 100 (40 to 200) | 622 and 115, right |
| The same with two on chromosome 22 | 3 (0 to 8) | 8, just right |
| Mean effect of SVs and of small variants | -0.9 (-1.3 to -0.5), -0.5 (-0.8 to -0.3) | -0.61 and -0.39, right |
| Share for SVs | 0.75 (0.5 to 0.9) | 0.87, right |
| Share for SVs without the mean | 0.4 (0.1 to 0.7) | 0.79, wrong: much more is shared |
| Share for small variants | 0.6 (0.4 to 0.8) | 0.79, just right |
| Share for SVs in introns | 0.2 (0 to 0.5) | 0.05, right |
| Mean expression when a whole gene is lost | -50% (-55% to -40%) | -33% (-43% to -20%), wrong: too little |
| Mean expression when a whole gene is gained | +40% (30% to 55%) | +56% (31% to 102%), just wrong |

A lost gene should take away half. That it takes less here says that some of these deletions are wrong, or miss a part of the gene, or that the other copy makes up for it. This study
can't tell which. The first two could also make the effects of the other SVs look smaller than they are.

## What counts as breaking a gene

Everything refers to the MANE Select transcript. Each variant changes the number of working copies of the gene:

| Variant | Working copies |
|---|---|
| Deletion that removes at least one coding base | one less |
| Insertion of 50 bp or more between two bases of a coding exon | one less |
| Inversion with an end between the first and the last coding base, unless both ends lie in the same intron | one less |
| Duplication of the whole transcript | one more |
| Small variant that makes a stop codon, shifts the reading frame, or changes one of the two bases next to a coding exon, where the cell should destroy the RNA | one less |

The cell should destroy the RNA if the change lies more than 50 bases before the last exon junction. Small variants beyond that point are counted
apart. So are duplications of a part of the gene: with one end in it an intact copy remains, and with both it is unclear.

Two variants of a gene are different if fewer than half of the people who carry either carry both. Otherwise only the one with more carriers counts.

## How it will be judged

All variants of a gene are fitted together by least squares, with MAGE's 66 covariates, to the inverse-normal expression. This gives each one's effect per
lost copy and its error. The effect is taken as

    a mean over all genes + the gene's own part + the variant's own part + error

with normal parts, whose sizes are fitted by maximum likelihood. **The shared part rho** is (mean² + the genes' variance) / (mean² + the genes' variance + the
variants' variance). In a disease the direction differs from gene to gene, so there the mean is part of what a gene's variants share. The share without
the mean is given beside it. Intervals draw the genes again, 2,000 times.

1. Mostly shared: the 95% interval of rho for SVs lies above 0.5. Mostly their own: it lies below. If it is wider than 0.5, there are too few genes, and that
   is the answer.
2. The control: for each variant, the nearest SNV in an intron of the same gene with as many copies among these people. Neighbours share haplotypes, so
   these SNVs show how much two variants of a gene seem to share without breaking anything. Their mean product should be 0.
3. The same for small variants alone, for SVs that lie wholly in an intron, and for an SV beside a small variant of the same gene.
4. Deletions and duplications of a whole gene on the plain scale: one copy less should take away half of the gene's mean expression.

5. **A second way that assumes no normal parts,** added before any effect was seen: rho is the mean product of two effects of a gene over the mean square of
   the same effects, both less what the errors add, with a jackknife over genes. Effects with large errors weigh less. Pairs from different genes give the
   squared mean effect, which isn't 0 if a lost copy mostly lowers expression. Taken off both, it gives the share without the mean. The two ways should
   agree within their errors.

## Changed after the first reading

The two ways did not agree. For SVs the model said 0.87 and the products said 0.11, with a standard error of 0.20. The products count pairs, and one gene
with 44 SVs had 68% of all pairs of SVs. It is a gene with a long repeat in its coding sequence, and its variants hardly change its expression.

- **Each gene by its variants.** The products are now also given with a gene's pairs weighing as much together as its variants. This was settled before the
  numbers it gives were seen. The planned products stay in the table under their old name.
- **The definitions.** Since then two faults were repaired in what counts as breaking: the stop codon was not part of the coding sequence, and
  replaced bases at the start of a coding exon could count as a shifted frame, or a shifted frame as replaced bases. The variants were searched again. That changed 22 of 29,843 lines, all
  of them small variants so near the gene's end that they aren't used here, so every number stayed as it was.

## What was expected

`predicted.tsv`. SVs that break the same gene should act mostly alike, because the cell loses the RNA of that copy either way, and
SVs in introns much less. Chromosome 22 alone should
have about three genes with two such SVs, which is why the whole genome is read.

## What this can't show

- Whether the variants act alike on a disease. This is the first step only, from the variant to the amount of RNA, in one kind of cell.
- Broken proteins whose RNA stays, SVs that the panel's short reads missed, and SVs with many copy numbers, which the panel leaves out.
- One single gene. Most of these variants have one to five carriers here.

## How to repeat it

`inputs.tsv` lists the files with their sizes and SHA-256, 31 GB in all. They are

- the phased panel of each autosome with its index, from `ftp.1000genomes.ebi.ac.uk`, folder `vol1/ftp/data_collections/1000G_2504_high_coverage/working/20220422_3202_phased_SNV_INDEL_SV`
- `chr1.fa.gz` to `chr22.fa.gz`, from `hgdownload.soe.ucsc.edu`, folder `goldenPath/hg38/chromosomes`
- `gencode.v38.basic.annotation.gtf.gz`, from `ftp.ebi.ac.uk`, folder `pub/databases/gencode/Gencode_human/release_38`

With them in `PANELS`, and with 6009e080 or later:

```
alias run='uv run python -m'
run benchmarks.fetch DATA ped
run benchmarks.bench_real.fetch_mage MAGE
for N in $(seq 22); do
  run benchmarks.breaking_variants find --chrom chr$N --vcf PANELS/1kGP_high_coverage_Illumina.chr$N.filtered.SNV_INDEL_SV_phased_panel.vcf.gz \
    --ped DATA/20130606_g1k_3202_samples_ped_population.txt --mage MAGE --gencode PANELS/gencode.v38.basic.annotation.gtf.gz --fasta PANELS/chr$N.fa.gz --out FOUND
done
run benchmarks.breaking_variants measure FOUND --mage MAGE --workers 7
```

The last command took 22 minutes with 7 workers, within 32 GB. It writes `variants.tsv` and `summary.tsv`.
