# Do the annotations of a structural variant predict which genes it moves?

*Written before anything was counted or measured for this question.*

**Question.** `sv-pgs annotate` describes a structural variant (SV, 50 bp or more) by the genes, conserved bases and regulatory elements that it changes. In
real people, does that description tell how large the SV's effect on a gene's expression is, beyond what its type, its length, its frequency and its distance
from the gene say already? It has to hold for genes that the description was not learned on.

**Data.** Public only: the expression in lymphoblastoid cells of the 730 people of MAGE, and their SVs on all 22 autosomes in the phased 1000 Genomes panel.
The annotations come from the public tables that `sv-pgs annotate --help` lists. None was made from expression or from trait associations.

**Genes.** As in `gene_sharing_expression`: those with a MANE Select transcript that are expressed enough to be in MAGE's filtered set. The quarter that
`expression.py` sets aside and the fifty genes of the final comparison in `CONTEST.md` stay out.

**Answer.** Not known yet.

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
