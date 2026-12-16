# When do structural variants help?

*The simulations are still running. "…" marks what has no result yet.*

## The rule

> …

## What decides it

A score without structural variants (SVs) isn't blind to them. The other variants around an SV, called SNPs from here on although
small indels and short repeats are among them, predict part of its genotype and carry that part of its effect. If they predict it
with $R^2_j$, and the SV explains the share $h_j$ of the genetic variance, then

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
- **Traits:** … of the records have an effect. A causal SV's effect has 0, 1, 3, 10 or 30 times the variance of a causal SNV's.
  All records together explain … of the trait.
- **Two scores from the same people:** one without the SVs, one with them and a prior for each class of variant, which is the default.
- **Measure:** $r^2$ between the score and the true genetic value in held-out people. The gain is the $r^2$ with SVs minus the $r^2$
  without them, as mean and standard error over … simulated traits.

One region carries a far stronger signal here than in a real trait. "Like a genome with" gives the number of people that a study of
the whole genome would need to know as much about each causal variant.

## Results

| Case | People in training | Like a genome with | Share of the genetic variance in SVs | $r^2$ without SVs | Gain (standard error) | Gain per share of the genetic variance in SVs (standard error) |
|---|---|---|---|---|---|---|
| SVs have no effect | … | … | 0 | … | … | |
| An SV like an SNV | … | … | … | … | … | … |
| 3 times the variance | … | … | … | … | … | … |
| **10 times (middle case)** | … | … | … | … | … | … |
| 30 times | … | … | … | … | … | … |
| Middle case, fewer people | … | … | … | … | … | … |
| Middle case, more people | … | … | … | … | … | … |
| Middle case, most people | … | … | … | … | … | … |
| **Middle case, most people, signal as weak as in a real trait** | … | … | … | … | … | … |
| Middle case, more of the SVs causal | … | … | … | … | … | … |
| Trained on Europeans, scored in Europeans | … | … | … | … | … | … |
| Trained on Europeans, scored in the other groups | … | … | … | … | … | … |
| Middle case, SV genotypes with errors | … | … | … | … | … | … |

In the middle case the score reaches … of the largest possible gain, that of the best score anyone could compute who knew how the
effects were drawn. With one prior for all variants instead of one for each class, the gain is … there. Fits that didn't finish: …
of …; they are not in the table.

How much of the part that SNPs miss does the score with SVs recover? This table carries over better to other data than the first one:
its rows can be weighted by how well SNPs predict SVs there.

| SNPs predict the SV with $R^2$ | SVs in the simulation | Share recovered with … people (standard error) | Share recovered with … people (standard error) | SVs in real people, by frequency: under 1% / 1 to 5% / 5% and more |
|---|---|---|---|---|
| below 0.2 | … | … | … | 216 / 16 / 1 |
| 0.2 to 0.5 | … | … | … | 152 / 59 / 14 |
| 0.5 to 0.8 | … | … | … | 140 / 95 / 76 |
| above 0.8 | … | … | … | 265 / 200 / 167 |

The last column counts 1,401 SVs of 50 bp or more near 419 genes of chromosome 22 in about 585 people of 1000 Genomes, by the
frequency of the rarer allele. Each was predicted from all other records within 1 Mb of the gene, in people that the prediction
wasn't learned from. Under 1% means fewer than 12 copies of the rarer allele to learn from, so those values are noisy. The part that
the other records miss, $1-R^2$, is 0.47 (standard error 0.02) on average for SVs under 1%, 0.26 (0.02) from 1 to 5% and 0.17 (0.01)
from 5% on. With more people to learn from, rare SVs should be predicted better.

## What this can't show

- **Whether SVs matter for your trait.** How much larger their effects are than those of SNVs was put in by hand. The table says what
  follows from it, not which row is true.
- **The size of the gain with all variants.** The set keeps every SV but only one in seven of the other records, so for SVs under 5%
  the others miss more here than in real people, and the gain comes out too large. Keeping every record would err the other way: all
  simulated people come from a few thousand real haplotypes, so SNPs predict their rare SVs too well. The part missed, $1-R^2$:

  | SV frequency | This set | The same people, every record | Real people |
  |---|---|---|---|
  | under 1% | 0.60 | 0.27 | 0.47 |
  | 1 to 5% | 0.38 | 0.18 | 0.26 |
  | 5% and more | 0.13 | 0.06 | 0.17 |

  In the simulated people the SVs were predicted from SNPs and small indels within 250 kb, learned in 20,000 people.
- **The whole genome.** This is one region of one chromosome.
- **SVs that the reference panel leaves out,** above all multi-copy and complex ones.

## Run it again

…
