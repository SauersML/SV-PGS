# Do structural variants make a score of a real trait better? 241 growth traits of wild yeast

*No fit has ended with a score yet: three stopped at c37523a6 without a certified fixed point. The split, the rule and the expectations on this page were written before the first fit.*

**Question.** For how many of 241 real traits does a score explain more in new strains when it also gets the structural variants (SVs), and which SVs are
behind it?

**Answer.** Not known yet.

**The data.** Loegler et al., Nature 2025 (doi 10.1038/s41586-025-09637-0), deposited under CC BY 4.0 (doi 10.5281/zenodo.15698884): the genomes of wild
yeast strains assembled from long reads, the SVs found in them, the copy number of their genes, and their growth in many media after 24, 38, 40 or 48 hours. The deposit
lacks the SNPs and short indels. They come from the 1,011 yeast genomes of Peter et al., Nature 2018 (doi 10.1038/s41586-018-0030-5), which are the same strains
under the same names. 888 strains have all of these and a value for at least nine traits in ten. A strain without a value for a trait counts as average in that trait's training and isn't scored.
SNPs and indels pass the authors' own filter: depth 10, genotype quality 20, less than 1% missing. Every kind of record needs a frequency of 1% or more;
338,370 records have it, 19,070 of them SVs or copy numbers.

**Compared.** Each trait twice with SV-PGS and twice with ridge regression: with all records, and without the SVs and the genes' copy numbers. Outcomes are turned into
normal scores by rank, as the authors do. A gene's copy number is given as the authors give it to their own analyses: one record for each depth of
reads, half a copy apart, which says whether a strain has more. Covariates are the ploidy and ten components of the common SNPs, the same in both fits.

**The split.** Wild strains are related in groups, some almost identical. Strains that are joined by a chain of pairs with less than 0.1% different bases stay
together; that gives 649 groups, the largest of 31 strains. Whole groups are held out, a fifth of the strains at a time, and every strain once.

## How it will be judged

The gain of a trait is the share of the variance beyond the covariates that the score with SVs explains in held-out strains, less that of the score without
them, over all five fifths.

1. SVs help on average if the 95% interval of the mean gain over the traits lies above 0, and harm if below. The interval draws groups of strains and media again: the same
   medium at another hour or dose is no new evidence.
2. A trait gains or loses surely if its own test passes a false discovery rate of 10%. The test swaps the two fits at random within groups of strains.
3. "For how many" gets three numbers, each beside what chance alone gives: traits with a sure gain, with a gain above .01, and with any gain above 0.
4. The same is said of ridge regression, so that a gain or its absence can't come from SV-PGS alone.
5. For the traits with a sure gain, the kinds of SV and the single records with the largest fitted parts are named. That is a description, not a test.

## What was expected

`predicted.tsv`. In 710 strains only strong effects can be found, and common SVs that sit among well-tagged SNPs add nothing. What SNPs tell badly are genes with many copies, such as the
ones that make strains resist copper or salt. So a few traits should gain a lot and most nothing: a sure gain for 8% of the traits, and a mean gain of .004. Somewhat more than half of
all traits should have a gain above 0, most of them by chance.

## A second guess

*Written on 17 December 2026 by who took the experiment over, before reading the first guess or any score.* With SV-PGS, 10% of the traits have a sure gain (4 to 20%), 25% one above .01 (15 to 40%) and 62%
any gain above 0 (52 to 75%); the mean gain is +.005 (0 to +.012). Ridge regression gains nearly as much, +.004. About 710 strains train, so the scores are weak, and near SNPs already carry much of
what the SVs say. The sure gains should lie where the number of copies of a gene decides, as for copper, salt and arsenic.
