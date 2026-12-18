# When do structural variants help?

<!-- version -->
*2 of the 3 results behind this page were made before d0c49a9b (2026-12-17). Since then measured traits are fitted in another way, so the page says how the package did, and not how it does now.*
<!-- /version -->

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

And, if you can get it, how well your SV calls agree with the truth.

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
| Case | Like a genome with | Traits | Share of the genetic variance in SVs | $r^2$ without SVs | Gain (standard error) | Gain per share (standard error) | Gain with the package's default prior |
|---|---|---|---|---|---|---|---|
| 1% of the SVs causal | 86,000 people | 6 | 0.10 | 0.556 | +0.036 (0.030) | +0.36 (0.05) | +0.052 (0.033), 6 of 10 fits not converged |
| 10% of the SVs causal | 82,000 people | 17 | 0.57 | 0.425 | +0.177 (0.021) | +0.31 (0.04) | +0.190 (0.023), 16 of 34 fits not converged |
| Trained on Europeans, 10% of the SVs causal, scored in Europeans | 61,000 people | 14 | 0.45 | 0.479 | +0.147 (0.023) | +0.32 (0.05) | +0.173 (0.028), 6 of 26 fits not converged |
| Trained on Europeans, 10% of the SVs causal, scored in East Asians | 61,000 people | 14 | 0.50 | 0.296 | +0.120 (0.026) | +0.24 (0.05) | +0.136 (0.028), 6 of 26 fits not converged |
| Trained on Europeans, 10% of the SVs causal, scored in South Asians | 61,000 people | 14 | 0.43 | 0.346 | +0.119 (0.027) | +0.28 (0.05) | +0.135 (0.030), 6 of 26 fits not converged |
| Trained on Europeans, 10% of the SVs causal, scored in admixed Americans | 61,000 people | 14 | 0.49 | 0.371 | +0.140 (0.026) | +0.29 (0.05) | +0.161 (0.028), 6 of 26 fits not converged |
| Trained on Europeans, 10% of the SVs causal, scored in admixed Africans | 61,000 people | 14 | 0.58 | 0.183 | +0.106 (0.027) | +0.18 (0.05) | +0.115 (0.029), 6 of 26 fits not converged |
<!-- /sv_gain -->

**The gain depends on the strength of the single SV.** How much of what SNPs miss does the score with SVs recover, by people in
training times the share of the trait's variance that the SV explains?

<!-- sv_gain strength -->
| People x share of the trait's variance | SVs | Recovered (standard error) |
|---|---|---|
| below 1 | 112 | 0.04 (0.02) |
| 1 to 3 | 41 | 0.06 (0.03) |
| 3 to 10 | 93 | 0.20 (0.05) |
| 10 to 30 | 47 | 0.55 (0.09) |
| 30 to 100 | 36 | 0.97 (0.06) |
| 100 and above | 8 | 1.03 (0.05) |
<!-- /sv_gain strength -->

**The fit doesn't reach what is possible at medium strength.** For eight of these traits the best score that anybody could compute is
known. It recovers 0.54 from 3 to 10 and 0.75 from 10 to 30, where ours recovers 0.20 and 0.52 on the same SVs. At 30 and more the two
agree. In $r^2$ of the whole trait ours gets about 80% of the possible gain. Most of the loss seems to come from the prior that the fit
learns: given the true one, it recovers 0.60 and 0.85 in ten traits trained on Europeans, against 0.20 and 0.59 with a learned one in
fourteen. So a better prior would move the rule down.

**In other ancestries the gain is smaller, against the first prediction.** A calculation made before the fits expected more in East
Asians and admixed Africans than in Europeans when the score is trained on Europeans, because an SV's effect carries over better than
its tags do. Measured was the reverse: per share of the variance 0.18 in admixed Africans against 0.32 in Europeans, 0.14 less
(standard error 0.06). There are two reasons:

- Half of the SVs' variance in admixed Africans belongs to SVs that the European training people don't carry, and nothing can be
  learned about those.
- The calculation let the best possible sum of SNPs stand in for each SV. A score has to find out which of many neighbours is the causal
  one. A second calculation includes that. For five traits whose fits its author had not seen it gave 0.31 in Europeans and 0.15 in
  admixed Africans, and the fits gave 0.31 and 0.14.

**Calls with errors: only their r2 with the truth counts.** Simulated calls with an r2 of 0.95 kept 0.88 of what the SVs add, of 0.8 0.56, of 0.5 0.20 and of 0.2 0.02. A calculation made before the fits had said 0.84,
0.55, 0.22 and 0.04. In older fits it made no measurable difference whether alleles are missed or false ones added. On average even badly called SVs didn't make a score worse. By the same calculation, calls that are only
as good as the SNPs' prediction leave about half of the gain.

**An SV with a near twin no longer loses its effect abroad.** If a SNP agrees with the SV in the training people with an $r^2$ of 0.9 or more, the data can hardly tell them apart. Older fits divided the effect between
them, and in a group where the SNP says nothing about the SV the $r^2$ of the score fell by 0.12 (standard error 0.03) when the two were the same in training. With the fit of 7b27ce2f it falls by 0.003 (0.002) there, and
at home by nothing that can be measured. This was tested with neighbours that aren't SVs themselves.

**People of the other ancestry in training help the whole score and its SVs.** With 1,000 admixed Africans among 10,000 training people the $r^2$ in admixed Africans rose from 0.30 to 0.47, and without SVs from 0.19 to
0.30. What SVs add there per share of the variance rose from 0.19 to 0.29 (change +0.095, standard error 0.033), and with 3,000 to 0.34 (+0.144, 0.042). Older fits had shown no measurable change with 1,000.

**A yes/no trait counts as fewer people.** If all that is known is who is ill, 5,000 cases among 10,000 people tell as much as 6,400 people whose trait was measured, 1,000 cases as much as 3,400 and 200 cases as much as 1,200.
For a share $K$ of cases it is $\varphi^2 / (K (1 - K))$ of the people, with $\varphi$ the height of the normal curve at the threshold. With the people counted this way the rule of 30 held in the simulated traits: SVs above it kept
0.95 or more of their effect. With 200 cases the data still gave 0.38 per share of the variance (standard error 0.05), against 0.41 (0.04) with the trait measured. The prior that the fit learns got 0.28 (0.05) of the 0.38, and what it
missed were SVs below 30.

These four come from [`benchmarks/results/sv_pays`](../benchmarks/results/sv_pays/README.md), with 14 to 18 traits each. The first three were measured at 7b27ce2f, the one on yes/no traits
with older fits.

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
from 5% on. With more people to learn from, rare SVs should be predicted better. Each SV has its line in `svs.tsv` of [`expression`](../benchmarks/results/expression);
`python -m benchmarks.expression_tagging --svs benchmarks/results/expression/svs.tsv` made the table from it, at 4416905699a0.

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
