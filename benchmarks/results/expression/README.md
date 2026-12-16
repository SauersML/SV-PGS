# Do structural variants help to predict gene expression?

*The fits are running. Everything on this page but the table of `svs.tsv` was written before anyone had looked at a score.*

**Question.** In real people and with a real outcome: does SV-PGS predict better when it also gets the structural variants (SVs, 50 bp or more)?
For which genes, and is it where the other records predict the SV badly?

**Compared.** The expression of genes of chromosome 22 in the 730 people of MAGE, all of them in the public 1000 Genomes panel. A gene's records
are those within 1 Mb of its transcription start. Each gene is held out in about 145 people and trained on the other 585, families whole, with
MAGE's 66 covariates (`benchmarks/expression.py`). Each gene is fitted twice with one commit of SV-PGS: with all records, and without the SVs.
Repeats and small indels are in both.

**Which genes.** 369 of the 419 in `expression.py`. The other fifty are kept for the final comparison of `CONTEST.md`. They are fitted in an order
fixed by a hash of their names, so whatever is finished is a fair sample.

**Answer.** Not known yet.

## How it will be judged

The measure is the share of the expression's variance beyond the covariates that is explained in the held-out people: 1 less the squared error
over that of the covariates alone. The contest's r2 is given beside it.

1. SVs help on average if the 95% interval of the mean gain over the genes lies above 0, and harm if it lies below. Otherwise nothing is shown.
   The interval draws families and stretches of 2 Mb again, because neighbouring genes share SVs and genes share held-out people.
2. A gene gains or loses if its own test passes a false discovery rate of 10%. The test swaps the two fits at random within families.
   Genes beyond ±0.01 are counted too, beside the number that chance alone gives.
3. In the training people the fitted part of the SVs is split into what the other records predict of it and what they don't. The gain is
   regressed on both. The theory says a slope near 1 on the second and near 0 on the first.
4. Kinds of SV are described, not tested.
5. A fit that fails or takes more than 40 minutes is named, and its gene is left out of the means. A fit that ends without having converged counts
   with the scores it gave, and the table says so.

## What was expected

`predicted.tsv`. For most genes nothing should change, and more than half of the whole gain should come from fewer than twenty genes.

## What so few people can't show

- Whether one single gene gains 0.02: with 145 held-out people the standard error is about that large.
- Anything about SVs under 1% frequency, with fewer than 12 copies to learn from. An average gain of 0.001 may stay inside the interval too.
- Other tissues, imputed SVs, or traits made of thousands of small effects.
