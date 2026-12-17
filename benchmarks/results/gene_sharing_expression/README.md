# Do different structural variants that break the same gene change its expression alike?

*Written before anything was counted or measured for this question.*

**Question.** A structural variant (SV, 50 bp or more) that takes away part of a gene breaks it, and so do other variants in the same gene. How much of
such a variant's effect does it share with the others, and how much is its own? If most is shared, a score can learn a gene's effect from all of them
together, even for an SV that nobody in the training set carries. `gene_sharing` tests that with simulated traits, where the shared part is called rho as here.
This page asks how large rho is in people.

**Data.** Public only: the expression in lymphoblastoid cells of the 730 people of MAGE, and their SNVs, indels and SVs on all 22 autosomes in the phased
1000 Genomes panel. No score is fitted.

**Genes.** Protein-coding, with a MANE Select transcript in GENCODE 38 (the version MAGE used), and expressed enough to be in MAGE's filtered set. The quarter
that `expression.py` sets aside and the fifty genes of the final comparison in `CONTEST.md` stay out.

**Answer.** Not known yet.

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
  replaced bases at the start of a coding exon could count as a shifted frame, or a shifted frame as replaced bases. The variants were searched again.

## What was expected

`predicted.tsv`. SVs that break the same gene should act mostly alike, because the cell loses the RNA of that copy either way, and
SVs in introns much less. Chromosome 22 alone should
have about three genes with two such SVs, which is why the whole genome is read.

## What this can't show

- Whether the variants act alike on a disease. This is the first step only, from the variant to the amount of RNA, in one kind of cell.
- Broken proteins whose RNA stays, SVs that the panel's short reads missed, and SVs with many copy numbers, which the panel leaves out.
- One single gene. Most of these variants have one to five carriers here.
