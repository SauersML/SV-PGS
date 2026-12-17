# Do the annotations of a structural variant predict which genes it moves?

*All but the answer and "What came out" was written before anything was counted or measured for this question.*

**Question.** `sv-pgs annotate` describes a structural variant (SV, 50 bp or more) by the genes, conserved bases and regulatory elements that it changes. In
real people, does that description tell how large the SV's effect on a gene's expression is, beyond what its type, its length, its frequency and its distance
from the gene say already? It has to hold for genes that the description was not learned on.

**Data.** Public only: the expression in lymphoblastoid cells of the 730 people of MAGE, and their SVs on all 22 autosomes in the phased 1000 Genomes panel.
The annotations come from the public tables that `sv-pgs annotate --help` lists. None was made from expression or from trait associations.

**Genes.** As in `gene_sharing_expression`: those with a MANE Select transcript that are expressed enough to be in MAGE's filtered set. The quarter that
`expression.py` sets aside and the fifty genes of the final comparison in `CONTEST.md` stay out.

**Answer.** Not shown. SVs that change a gene's coding sequence have ten times the mean square effect on its expression that other SVs at the same distance have
(95% interval 3.8 to 16.9), but on genes left out the annotations together don't predict reliably better than type, length, frequency and distance.

## What came out

`summary.tsv` has all numbers, from one run of `judge` over 495,000 pairs of 50,700 SVs and 10,100 genes.

- **The criterion is missed.** The gain in log likelihood on genes left out is 2,552, with a 95% interval from -91 to 5,195. Beside the best SNV near the gene it is
  -3,404 (-6,839 to 32).
- **The groups are as expected, but only one is certain.** SVs in the coding sequence: 10.4 times the mean square effect of others at the same distance (expected 10), and
  20 times beside the best SNV (6.6 to 33.9). SVs that touch only the promoter: 2.8 times (0.5 to 5.2; expected 3). SVs that touch an enhancer: 1.21 times (1.00 to 1.42; expected 1.3).
- **The measure itself is unsteady.** We expected a gain of 40 and got sums in the thousands, and the shuffled annotations are at -2,597. An effect that a normal distribution
  of this width practically rules out costs hundreds, so a few pairs can decide the sum.

**A second analysis, made after this answer had been seen.** `again` measures the same gain where the effects may have any spread around the annotations' line, as in the package's own prior,
and counts how much of the first gain comes from ten pairs. Our guesses before that run: these ten pairs hold more than half of the first gain; with any spread the
annotations gain 40 (5 to 150) and the shuffled ones -3 (-10 to 0). Whatever comes out, it has been chosen after a look at these very pairs, so it can explain the answer above but not replace it.

## How it will be judged

Each SV carried by at least 5 of the people is paired with each gene that starts within 1 Mb of it. The SV's effect on the gene's inverse-normal expression,
for each allele, comes from least squares with MAGE's 66 covariates, together with its error.

The true effect is taken as normal around 0 with variance exp(level + annotations), and the error adds to it. The weights of the annotations are fitted on four
fifths of the chromosomes and judged on the genes of the others, five times, so no gene or neighbour of it is on both sides. Because some changes will be
rare, each weight is held back a little: it is normal around 0 with a standard deviation of 2, for an annotation with a standard deviation of 1.

1. **The baseline** knows the SV's type, length, frequency and distance from the gene's start.
2. **The annotations** come on top: the change of this gene and the share of its coding sequence that is lost or doubled; whether its promoter is touched; how
   well the gene tolerates loss; and the SV's conservation, conserved bases, enhancers, promoters and duplicated share.
3. The measure is the gain in log likelihood on the genes left out, for each pair, with a jackknife over chromosomes. The annotations help if its 95%
   interval lies above 0.
4. **The control:** the same with the annotations exchanged among pairs whose SVs have the same type and tenth of the lengths. Its gain should be 0 or less.
5. Each annotation is also taken out alone, to see which ones carry the gain.

An SV often stands for SNVs near it that do the work. That adds effects that have nothing to do with what the SV does, and makes the annotations look weaker
than they are. So a second run fits each SV beside the SNV that predicts expression best among those within 100 kb of the gene's start.

## What was expected

`predicted.tsv`. A changed coding sequence should matter most and by far, as in Han et al. 2020, where the share of the exons that is removed carried most of
the prediction. Promoters should count for less, enhancers and conservation for little: we don't know which enhancer serves which gene, and Scott et al. 2021
found no other feature than exons and nearness enriched among the SVs that move expression.

## What this can't show

Expression in one kind of cell isn't a trait. An SV that acts only in the brain looks harmless here. And effects on expression say nothing about effects that
go through a changed protein.
