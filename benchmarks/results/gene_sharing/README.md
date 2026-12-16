# Do variants that break the same gene in the same way help each other in a polygenic score?

*Nothing has been simulated or fitted. The question, the design and the rule were written down first.*

**Question.** Most structural variants (SVs) are too rare to be measured one by one, and one that nobody in training carries gets no
effect at all. But several of them may take away a working copy of the same gene. Can a score learn what they share and still give each
SV an effect of its own?

**The model.** The effect of one allele of variant j is what it does through its genes plus what is its own:

    b_j = sum over genes g of  w_jg c_g  +  d_j

`w_jg` is known: how many working copies of gene g one allele takes away or adds. The shared effects `c_g` and the own effects `d_j` each
have a learned density. With all `c_g` at 0 this is today's score, with all `d_j` of these variants at 0 it is a burden score. In the fit
each gene is one more record, whose dosage is the number of lost copies, or of added ones. Afterwards `b_j` is given for every variant in
the table of `w`, also for those that nobody in training carried, with its two parts beside it.

**What the data can't say.** If the people in training carry only one variant that breaks a gene, its column and the gene's are the same.
The fit then knows the sum, and the prior alone divides it. The same holds for a variant without a carrier: only `c_g` speaks for it, and
the spread of the own effects belongs into its uncertainty.

## What is known

From searches on 16 December 2026, abstracts and excerpts only:

- **The model is known from tests.** [MiST](https://research.fredhutch.org/content/dam/research/hsu/software/MiST.html) and
  [its successors](https://pmc.ncbi.nlm.nih.gov/articles/PMC5069155) split a rare variant's effect into a part shared by the gene and a
  random part of its own, and test both.
- **Scores with rare variants use one side of it.** [RICE](https://www.medrxiv.org/content/10.1101/2024.11.05.24316779.full.pdf),
  [FuncRVP](https://www.biorxiv.org/content/10.1101/2024.07.22.604535.full.pdf) and
  [DeepRVAT](https://pmc.ncbi.nlm.nih.gov/articles/PMC11525182) add burden scores of genes to a common score.
  [RareEffect](https://medrxiv.org/content/10.1101/2024.06.23.24309366) estimates an effect for each variant of a gene, or on request one for
  all its loss-of-function variants together.
- **Not found:** a polygenic score that learns both parts in one fit, or one that does so with SVs. That is no proof that none exists.
- **The possible gain is small on average.** [Burden heritability](https://pmc.ncbi.nlm.nih.gov/articles/PMC10614218/) of rare coding variants
  is about 1.3% of a trait's variance. Who carries such a variant can gain much more, so carriers are scored apart.

## Design

- **People:** the 120,000 simulated people of `sv_gain`, 20,001 of them held out. Their 10,000 records of 5 Mb stay and carry a
  heritability of 0.05, as in `sv_gain`.
- **Genes:** 100 genes with rare variants that break or double them, drawn anew: numbers and frequencies as in public data, each new variant
  in one ancestry group, and a quarter of them SVs. Some have no carrier in training.
- **Shared part:** `b_j = sqrt(rho) c_g + sqrt(1 - rho) d_j`, both drawn from the same density with a tenth of them not 0, so a single
  variant's effect has the same variance whatever rho is. rho is 0, 0.3, 0.7 and 1. In a fifth case rho is 0.7 and an added copy acts
  against a lost one.
- **Strength:** the genes' people x explained variance, per gene with an effect, is 10 (easy) or 1 (about what 100,000 people give for a
  real trait). With 10,000 people in training, and with 99,999 for some traits, because rare variants have more carriers then.
- **Traits:** quantitative, and yes/no with 1,000 and with 200 cases.
- **Three scores from the same people:** own effects only, genes only, both. Each with the true prior and with the learned one.
- **Scored** in all held-out people, by ancestry group, and in those who carry a variant that breaks one of the genes, apart for variants
  without a carrier in training.

## The rule, fixed before the first trait

Differences are paired by trait, in r2 with the true genetic value, or with the liability for yes/no traits, over at least 16 traits per case.
Gene columns come into the package if all of this holds with the *learned* prior:

1. At rho = 0, both is not worse than own effects only by more than 0.001.
2. At rho = 0.7, both is better than own effects only by more than two standard errors, in everybody and in the carriers.
3. In no case is both worse than the better of the other two by more than 0.002.
4. A whole fit takes at most 2% longer.

If this holds with the true prior but not with the learned one, the learning is what has to be repaired, and the columns wait for that.
