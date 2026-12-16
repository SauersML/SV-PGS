# When do structural variants help?

## The rule

> A structural variant (SV) adds to a score once it is strong enough to be found on its own: when the number of people in training
> times the share of the trait's variance that this SV explains is about 30 or more. From 3 to 30 it adds part of its effect, below 3
> next to nothing.

With 100,000 people, 30 means an SV that explains 0.03% of the trait's variance. The rule comes from simulated traits in one region
of one chromosome.

## What decides it

A score without SVs isn't blind to them. The other variants around an SV, called SNPs from here on although small indels and short
repeats are among them, predict part of its genotype and carry that part of its effect. If they predict it with $R^2_j$, and the SV
explains the share $h_j$ of the genetic variance, then

$$(1-R^2_j)\,h_j$$

stays out of reach without the SV. With very many people from the same population, this is what adding the SV brings. With fewer
people, or in another ancestry, it can be less or more: the SV's own effect has to be learned too, but no longer through several
SNPs, and the SNPs may predict the SV less well in another group than in the one the score was trained in.

Before a study you therefore need three numbers:

1. $R^2_j$ of your SVs from the SNPs you have, measured in people with both genotyped.
2. The number of people in training.
3. The share of the genetic variance that you expect in SVs. The genotypes don't tell you this one. Try several.

## What was simulated

- **People:** 120,000, put together from the public 1000 Genomes haplotypes; 20,001 of them held out.
- **Variants:** 10,000 of the 72,508 records in 5 Mb of chromosome 22, among them every SV of 50 bp or more, 176 in all.
- **Traits:** 1% of the other records have an effect, and 1% or 10% of the SVs. A causal SV's effect has 10 times the variance of a
  causal SNV's. All records together explain 5% of the trait.
- **Two scores from the same people:** one with the SVs, one without them.
- **Measure:** $r^2$ between the score and the true genetic value in held-out people. The gain is the $r^2$ with SVs minus the $r^2$
  without them.

One region carries a far stronger signal here than in a real trait. "Like a genome with" gives the number of people that a study of
the whole genome would need to know as much about each causal variant, if the trait has a heritability of 0.5 and 10,000 causal
variants.

## Results

<!-- sv_gain -->
<!-- /sv_gain -->

**The gain depends on the strength of the single SV.** How much of what SNPs miss does the score with SVs recover, by people in
training times the share of the trait's variance that the SV explains?

<!-- sv_gain strength -->
<!-- /sv_gain strength -->

**The fit doesn't reach what is possible at medium strength.** The best score anybody could compute recovers 0.54 from 3 to 10 and 0.75
from 10 to 30 on the same SVs, where ours recovers 0.20 and 0.52. At 30 and more the two agree. In $r^2$ of the whole trait ours gets
about 80% of the possible gain. So a better fit would move the rule down.

**In other ancestries the gain is not larger, against the prediction.** A calculation made before the fits expected more in East Asians
and admixed Africans than in Europeans when the score is trained on Europeans, because an SV's effect carries over better than its
tags do. Measured was the reverse, though the difference is within twice its error. One reason: half of the SVs' variance in admixed
Africans belongs to SVs that the European training people don't carry, and nothing can be learned about those.

## How well SNPs predict SVs in real people

| SNPs predict the SV with $R^2$ | under 1% | 1 to 5% | 5% and more |
|---|---|---|---|
| below 0.2 | 216 | 16 | 1 |
| 0.2 to 0.5 | 152 | 59 | 14 |
| 0.5 to 0.8 | 140 | 95 | 76 |
| above 0.8 | 265 | 200 | 167 |

The table counts 1,401 SVs of 50 bp or more near 419 genes of chromosome 22 in about 585 people of 1000 Genomes, by the
frequency of the rarer allele. Each was predicted from all other records within 1 Mb of the gene, in people that the prediction
wasn't learned from. Under 1% means fewer than 12 copies of the rarer allele to learn from, so those values are noisy. The part that
the other records miss, $1-R^2$, is 0.47 (standard error 0.02) on average for SVs under 1%, 0.26 (0.02) from 1 to 5% and 0.17 (0.01)
from 5% on. With more people to learn from, rare SVs should be predicted better.

## What this can't show

- **Whether SVs matter for your trait.** How much larger their effects are than those of SNVs was put in by hand. The table says what
  follows from it, not which row is true.
- **The size of the gain with all variants.** Two faults of the simulated people push in opposite directions:
  - The set keeps every SV but only one in seven of the other records. These miss 2.2 times as much of an SV as all records do, which
    makes the gain too large. The part missed, $1-R^2$, is 0.60 against 0.47 in real people for SVs under 1%, 0.38 against 0.26 from 1 to 5%
    and 0.13 against 0.17 from 5% on.
  - All people come from a few thousand real haplotypes, and enough SNPs recognise which one a person carries. An SV shuffled among the
    haplotypes, which nothing should predict, is still predicted with a mean $R^2$ of 0.12 in this set and 0.40 from all records. That
    makes the gain too small.

  The first one is larger here, so the gain most likely comes out too large.
- **The whole genome.** This is one region of one chromosome.
- **SVs that the reference panel leaves out,** above all multi-copy and complex ones.

## Run it again

Every fit behind this page is in [`benchmarks/results/sv_gain`](../benchmarks/results/sv_gain/README.md), with the commands.
