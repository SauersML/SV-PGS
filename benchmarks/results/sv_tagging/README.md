# How well do nearby SNPs and short indels predict each structural variant, over the whole genome?

*The measurement is running. This page was written before any whole chromosome was measured. Its predictions are older than the first number; since then
three megabases of chromosome 22 with 120 SVs have been looked at, and the predictions were left as they were.*

**Question.** A score without structural variants (SVs, 50 bp or more) can hold at most the part of an SV's effect that its neighbours predict, R2. The
rest, 1 - R2, is what the SV itself can add. How large is it, for which SVs, and in whom?

**Measured.** Every SV with at least 3 minor alleles among the 2,590 founders of the public 1000 Genomes high-coverage panel (Byrska-Bishop et al. 2022),
from every SNV and every indel outside simple repeats within 250 kb. The means of the 26 populations are taken out, as a study's ancestry covariates do. If
all chromosomes take too long, every second, third or fourth megabase is measured, chosen by its position alone. Two numbers for each SV:

- *Held out:* the squared correlation with a prediction that was learned, and chosen, in other people. It is certain, but about 2,070 people can't learn the
  weights of thousands of neighbours, so it is too low for a large study.
- *Limit:* the share of the SV's variance that the same neighbours explain by REML. It estimates what very many people reach, and assumes normal weights.

Beside every SV stands an SNV of the same frequency from within 25 kb, measured in the same way without itself: what it lacks is the method's loss, what
the SV lacks beyond it is the SV's own.

**Answer.** Not known yet.

## How it will be judged

1. The main table gives the mean of both numbers by kind and frequency, with every megabase as one draw for the standard error, and the share of SVs, and of
   their variance, with R2 below .2, .2 to .5, .5 to .8 and above .8.
2. Children against the mean of their parents, 594 families: the slope is 1 for a genotype read without error. A kind of SV with a low slope has a low R2
   partly because it is misread, and the table says so.
3. Weights learned in one ancestry group are used in each other one, for records with a frequency of at least 5% in both.
4. A shuffled genotype must give 0 and a copy of a neighbour 1.

## What was expected

`predicted.tsv`.

## What this can't show

- **SVs that aren't in the panel.** Its short reads find about 9,700 SVs per person, assemblies of long reads about 28,000 (Logsdon et al. 2025). Most of the
  missing ones are insertions; the missing deletions lie mostly in repeats and segmental duplications (Zhao et al. 2021). SVs with many copy numbers, and
  complex ones, were found but left out of the phased panel.
- **Rare SVs one by one.** Under 1% there are at most 41 copies to learn from. Means over many SVs still say something; the value of one SV hardly does.
- **How large the effects of SVs are.** That is another question.

The command and the scripts come with the results.
