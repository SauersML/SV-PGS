# How much could it help a score to know what each variant does to the genome?

<!-- version -->
*Made with ee1f0360 (2026-12-16), the newest of 5 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Question.** `sv-pgs annotate` says for each SNV, indel and SV which genes, conserved bases and regulatory elements it changes. If the effects on a
trait follow function as strongly as published studies say, how much better does a score get when the prior knows these annotations? How much of it reaches
people of other ancestries, and what do useless annotations cost?

**Answer.** If effects follow function as strongly as published, the annotations can raise r2 by 5.5% (standard error 0.8) at 10,000 people, which is four fifths
of what the true prior gives. That is the exact limit, in traits where three very large SVs hold about half of the expected variance; in the small variants' part
of the score alone it is 6.9% (0.9). Whether the package's own fit gets there isn't known yet.

## The exact limit

Exact posterior means on 32 traits, each with three given priors. The gain in r2 is over a prior that knows only the average share with an effect and the
average variance, once for SVs and once for small variants. In brackets the standard error over the traits:

| Traits | Annotations, 10,000 people of all ancestries | True prior, same people | Annotations, 99,999 people, heritability .007 |
|---|---|---|---|
| an SV acts through its elements | +5.5% (0.8) | +6.8% (1.0) | +4.2% (0.5) |
| the same, function raises the size of effects | +3.9% (0.7) | +5.2% (0.7) | +3.0% (0.4) |
| an SV's elements count ten times | +3.9% (0.8) | +4.3% (0.9) | +2.8% (0.4) |

**Other ancestries.** Trained on 10,000 Europeans, r2 rises by .026 (.003) in Europeans and by .022 (.004) in admixed Africans. As a share of the r2 without
annotations that is 3.4% and 4.0%. So the annotations help both about equally, and don't close the gap between them.

**What the package can reach by design.** An annotation in the package shifts a density: it changes how large effects are, and only a class has a density of its own.
We first asked what is left if every record of a class has the same share of variants with an effect and one size, and the annotations change only that size.
Over the averages, r2 then rises by .008 (standard error .003), a fifth of the annotations' .037. The true sizes give no more. We had guessed three quarters, and **that was wrong**.

But this is not the package's limit. Its density is broad, and a shift of a broad density also moves how many variants have a noticeable effect. In two of the traits that were
read by then, fits with the true variance gained more than this prior allows. The right limit takes densities in the package's own form,
one for each class, as near to the truth as they come, and lets the annotations shift them. Its r2 is .7099 over the 32 traits. The annotations' exact law gives .7151, the averages .6779, and
the same densities without a shift .6789. So the package's form can hold .032 of the annotations' .037, and **.005, a seventh, is out of reach by design** (standard error .002, on twelve traits
compared one by one). For SVs it is .006 of .068, for small variants .008 of .030. To reach the rest, an annotation would have to change a density's shape, which says how many variants have an effect,
and not only shift it. These densities are given: a fit has to learn them, so it gets less.

**The predictions.** Five of the seven for the exact limit are in `summary.tsv`, and all five lie in their ranges, those for tenfold SVs near the lower end. The
other two are ratios. The annotations reach .80 (.04) of the true prior's gain; expected was .65, between .45 and .85. The gain in Africans over the gain
in Europeans is .85 (.10); expected was 1.5, between 1.0 and 2.5. **That one was wrong:** we thought that the right variant would matter more for them.

The annotations were made before two repairs of the gene table: a change of the stop codon counted as untranslated, and some replacements of several bases at the
start of an exon had the wrong name. The traits don't depend on them, because their truth comes from other tables.

## How the traits are drawn

*This part and all that follows was written before any trait was drawn or fitted, except where it says otherwise.*

Real haplotypes of chromosome 22 with their SVs, as in the other studies here. Each stretch of functional sequence is an element, and an element matters for
the trait with a probability that follows its published enrichment, which is the heritability of common SNVs in such sequence over their number:

| Element | Enrichment | From |
|---|---|---|
| coding exon with a conserved element | 19.8 | Sullivan et al. 2023: conserved among mammals and in an exon, 34 traits of UK Biobank |
| other coding exon | 7.2 | Sullivan et al. 2023: nonsynonymous |
| conserved element outside exons | 6.15 | Sullivan et al. 2023: conserved among mammals, not in an exon, 63 studies |
| promoter-like element | 5.1 | Hujoel et al. 2019: promoters |
| enhancer-like element | 2.5 | Hujoel et al. 2019: enhancers |
| anything else | what makes the mean of all small variants 1 | |

- **A small variant** has the probability of the strongest element that it lies in. On average 1% of the small variants have an effect.
- **An SV follows the same law through what it removes or doubles:** each element in it matters with that element's probability, and the effects of those
  that matter add up. An SV without any element counts as one variant of ordinary sequence.
- Whether function raises the *number* of variants with an effect, as here, or the *size* of their effects isn't settled. The first is the main case, the
  second a check.
- A second set of traits gives an SV ten times the variance for each element, because it removes an element that an SNV only alters.

**The truth isn't made of the annotations that are tested.** It comes from other tables: RefSeq's exons, conserved elements among 100 vertebrates, and ENCODE's
fourth registry of regulatory elements. The annotations read GENCODE, phyloP over 241 mammals and the third registry. So they can only be as good as such
tables agree.

## What is compared

1. **The upper limit, without the engine:** the exact posterior mean by Gibbs sampling, given the true prior; given the best prior that a function of the
   annotations can make; and given a prior that knows only the shares and variances of SVs and of small variants.
2. **The engine:** fitted with no annotations but length and frequency; with the true expected variance as an annotation; with the three annotations that we
   expect most from, which are the change of the gene, the conservation and the promoters; with these three taken from another variant of the same sort, which
   makes them useless; and with both. All annotations of `sv-pgs annotate` come after the three.
3. **All SVs in one class of their own,** without annotations and with the three. In the package a long deletion is in one class with the short ones, although
   in these traits an SV has an effect more often than a small variant (.068 against .010 on these records), and an SV with an effect has about 11 times the
   variance, because a few SVs change many elements. An annotation moves only how large effects are. So a part of what a fit loses may come from the classes and
   not from missing annotations. A class of SVs has a border at 50 bases. Beside it stands a prior without one: the density of effects changes smoothly with a
   variant's length, as far as the data ask for it. In these fits every column has the length as an annotation, too.

Quantitative traits, and yes/no traits with 200, 1,000 and 5,000 cases among 10,000 people. Training on all ancestries and on Europeans alone. Accuracy is the
squared correlation with the true genetic value in held-out people, by ancestry, and also for the SVs' part alone.

**Three searches** for the prior are run side by side on the same traits, because the package's own hardly ever tries an annotation's weight: the package as it
is, one that tries every weight, and one in which a model of the fit's criterion decides which weights are worth trying. Fits in which an annotation's weight
was never tried say nothing about that annotation, and fits that end without a certificate may not be the solution. Both are counted apart.

## What was expected

`predicted.tsv`; the guesses for the three annotations and for the SVs' class were added before any fit, but after the numbers in point 3 were known. The gain should be modest here, because one variant in seven of the region is in the set and each signal has few candidates. Published gains of
annotations are 3 to 4% with one million SNPs and 11% with seven million (SBayesRC). It should be largest where the data say little: few cases, and other
ancestries, for whom the right variant matters more than a good tag.

## What is known already

- **SBayesRC** (Zheng et al. 2024) learns from about a hundred annotations how many SNPs have effects and how large they are: 14% more accurate in Europeans and 34% in
  Africans than SBayesR with fewer SNPs and no annotations. **LDpred-funct** (Márquez-Luna et al. 2021) and **PolyFun** (Weissbrod et al. 2020) set each
  SNP's prior variance from its annotations before the fit. All three are for SNPs.
- **For SVs** there are scores of how harmful a single SV is, such as CADD-SV and the regulatory disruption score of Han et al. 2020. The latter predicts the
  change in expression mostly from the share of a gene's exons that is removed.
- We found no polygenic score with a functional prior for SVs, and no published split of the heritability of SVs by function. That is what we found, and no
  claim to be the first.

## Make it again

    uv run python -m benchmarks.function_prior describe --help
    uv run python -m benchmarks.function_prior limit --cohort COHORT --function FUNCTION --people 10000 --heritability 0.05 --out LIMIT.tsv

`describe` writes FUNCTION from the cohort and the public tables. `limit` takes about 5 minutes on 16 cores and 7.2 GB. `--european` trains on Europeans alone.
The rows here come from a173cbb7, whose sampler also holds an effect that is certain.

## What this can't show

**What SVs do in general.** Three of the 176 SVs hold 91% of the variance that is expected from all SVs, and 48% of that from all records. Each changes 252 to
628 conserved elements outside exons, so it almost surely has an effect, in every trait. The traits differ in the sizes and signs of these three effects, not in
which SVs matter. So a difference between two priors for SVs is about three very large ones, and its standard error over the traits is too small for any wider
statement. (Counted before any pair of fits was read.)

Whether real effects follow function in this way: the traits are drawn to do so. `function_expression` asks that in real data. The enrichments were
measured for common SNVs; that SVs follow them through what they remove is an assumption.
