# How much does each type of variant matter, and does the fit know how sure it is?

<!-- version -->
*Made with d74448e6 (2026-12-17), the newest of 3 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

*Written before the first fit for this question.*

**Question.** A fit gives every variant an effect and says how sure it is of it. What does that say about types of variants: how much of a trait's genetic
variance is in deletions, does a structural variant (SV, 50 bp or more) do more than a small one, do a few variants carry most of it? And are the
intervals right? Until they are, whatever the package reports about this is experimental.

**Answer.** The first isn't known yet, and to the second the answer is no: on 59 simulated traits with 10,000 people in training, the fit's 90% intervals held the genetic variance in 85% and the deletions' share of it in 34%. The report therefore gives estimates without intervals. Measured traits are drawn by a sampler since then, and that isn't in these numbers.

## The definitions

$b_j$ is the effect of one more allele of variant $j$, in standard deviations of the trait, or of the liability of a yes/no trait. $x_j$ is the genotype, and
$g=\sum_jx_jb_j$ a person's genetic value. The types are SNVs, short insertions and deletions, those in repeats, and each class of SVs. "All SVs" is
given beside them, and so are SNVs and short indels together: the data often can't say which of two linked small variants acts. $g_c$ is the part of $g$ that comes from type $c$. Variances are over the people in training.

| Quantity | Definition | It is about |
|---|---|---|
| **The genetic variance** | $\mathrm{Var}(g)$, in variances of the trait | this genome |
| **1. Share of the genetic variance** | $\mathrm{Cov}(g_c,g)/\mathrm{Var}(g)$ | this genome |
| The part of it that is shared with other types | $\mathrm{Cov}(g_c,g-g_c)/\mathrm{Var}(g)$ | this genome |
| Share per variant | the share over the type's share of the variants | this genome |
| **2. Effect against small variants** | mean $b_j^2$ of the type over mean $b_k^2$ of its partners: for each of its variants the 20 nearest SNVs and short indels in the same bin of minor allele frequency | the source |
| Variance beyond small variants | the type's number of variants times the difference between the mean $b_j^2\mathrm{Var}(x_j)$ of the type and of its partners | the source |
| **3. How many variants hold half, and 80%** | the fewest variants whose $b_j^2\mathrm{Var}(x_j)$ add up to that part of the type's sum | this genome |
| Effective number of variants | $3\,(\sum v_j)^2/\sum v_j^2$ over the type's $v_j=b_j^2\mathrm{Var}(x_j)$: as many variants with normal effects are as concentrated (O'Connor et al. 2019) | this genome |
| Share of variants with an effect above .01, .03 and .1 | the share with $\lvert b_j\rvert$ above it | this genome |
| **4. Slope with frequency** | the power $s$ at which $b_j^2/(2p(1-p))^s$ has no trend along $\log 2p(1-p)$, over bins of frequency | the source |
| Slope with length | the same along the log10 of the length, SVs only | the source |

**Variance shared through LD.** If a deletion and an SNV are often inherited together and both raise the trait, part of the variance belongs to neither
alone. Half of it is counted for each. So the shares always add up to exactly 1. A share can be below 0 if a type's effects mostly work against
those of its neighbours. The second row says how much of a share is of this kind.

**This genome or the source.** The share asks what the variants in these people do. Whether SVs matter more than SNVs *as a kind* is another question.
If both kinds get their effects from the same source, one large deletion can still give SVs twice the mean square by luck, and a fit that
finds this is right about the genome and wrong about the kind. So the interval of a source quantity also has to hold the luck of which
variants were hit.

**Copy numbers** have no allele. They count in 1 and 3, not in 2 and 4.

**Why the slopes are taken like this.** Until 17 December they were lines through the logs of the bins' mean squares. In a draw where nothing acts in one of the bins, that log has no lower end.
With the true law given, such intervals held the slope with frequency in 3 of 13 traits for the small variants. The new slope needs no log of a mean. With effects known exactly, 1,000 records and 3% of
them acting, its intervals held the true power in 87 to 91% of 120 made-up traits, the old ones in 62 to 67%. With about 50 acting among 10,000 records it's 77 to 88%, so there it is still too sure.
What it does on fits isn't known yet.

**Yes/no traits.** The fit's effects are log odds. All ratios, shares, counts and slopes are the same on both scales as long as effects are small. Only the fixed sizes
need the liability: one unit of log odds is $K(1-K)/\varphi(\Phi^{-1}(1-K))$ of it, with $K$ the share of cases in the population.

**Badly measured genotypes** hide variance. The report's share is that of the genotypes as measured. The true share of SVs is larger if their genotypes are read
badly, because part of their variance is lost and SNPs beside them take over another part. With $q$ the reliability of the SV's genotype and $t$ how well the measured SNPs predict
the true SV, the SV keeps $q(1-t)/(1-qt)$ of its variance. Dividing by $q$ alone, as this page first said, falls short where SNPs tag the SV. The report doesn't
correct for this, because a fit doesn't give $t$; the studies show how much it matters.

## The estimate and its interval

Every quantity is a function of the effects. It's worked out in many draws of all effects from the fit's posterior. For variances and shares the estimate is the mean over the draws:
then the shares of all types add up to 1, and none is low only because its draws are lopsided. A ratio, a slope or a count keeps the median, because a few extreme draws would decide its mean.
The 90% interval goes from the draws' 5% to their 95% point. For a source quantity, each variant also gets a random weight in each draw (exponential, a Bayesian bootstrap).
This needs no second fit.

The learned prior itself isn't used, because its variance can be far off in both directions. `docs/model.md` has it up to 3.4 times too large. In [`correctness`](../correctness), with
1,000 people, 600 records and an effect on each of them, the median fit learned .10 to .25 of the true variance for SVs and .44 to .99 for common small variants. The draws also hold
what the data say, so how much of this reaches the shares is for the studies to show.

**"The data can't tell"** stands instead of a verdict where the interval holds both half and twice the neutral value: a share equal to the type's share of the
variants, a ratio of 1. For a slope it's both -.5 and .5, and for a count an upper end more than four times the lower one. An interval "before the data" to compare
with doesn't exist, because the model leaves the overall size of the effects open.

**A ratio can be open where a difference isn't.** In draws where hardly anything acts among the partners, the ratio has no upper end: with the true law its interval ran from .02 to 9,105. Where its ends
are more than 100 times apart, the report gives no number for it. The variance beyond small variants stays finite there. Its interval waits, like all others, until they are shown to hold.

## How it will be judged

The studies of `drivers` are used: 1,024 settings of twelve knobs, with known effects. Their fits are kept, so nothing is fitted for this. In 64 of
them **SVs get their effects exactly like all other variants**. That tells a true rate of 5% to about 2 or 3 points; more such studies follow if the intervals hold in the
rest. The truth of a genome quantity comes from the effects that were drawn, that of a source quantity from the law they were drawn from.

1. **Coverage:** of the 90% intervals, 87 to 93% hold the truth, for each type and each third of the studies by strength (people x heritability / causal variants). A true share of exactly 0 is
   counted apart: there the upper end is what matters.
2. **Bias:** the mean estimate is within 10% of the mean truth, in the same groups, for the whole genetic variance too. A mean over all can hide that SVs always come out too low
   and small variants too high. So the rule has to hold for each type on its own, and for its variants in each of four bins by their largest $r^2$ with a variant of the other
   kind: below .2, .2 to .5, .5 to .8, and above. The $r^2$ says nothing about which variants have an effect, so a fit whose posterior is right has no bias in any bin. "Within" and
   "beyond" 10% are said only where the whole 95% interval lies there; everything else is "not clear".
3. **SVs just like small variants:** the ratio is 1 on average, and at most 5% of the traits have an interval wholly above 1.
4. **What fools it,** each read from its knob: errors in SV genotypes, near copies, ancestry and few cases; and hidden SVs, from the fits that didn't get them. Each is
   corrected or named as a limit.
5. **Beside other tools** on the same studies: GREML with one component per type, stratified LD score regression, and SBayesS or SBayesRC.

**Real links between variants.** In the coalescent's people an SV is any site that was given that name. Real SVs are rarer, and small variants tell them less well. So the first 128
settings are fitted once more with people made of the real haplotypes of chromosome 22 (`panel_people`), whose SVs are the real ones among their real neighbours. **Rule 2 has to hold
there.** If it holds only where the links are weak, the command says so for the variants where it doesn't.

**Are the links really weaker, or are real SVs only rarer?** Mostly weaker, but so are those of small variants. `people.tsv` splits both by allele frequency, over 64 settings and
without a fit; each share has a standard error of about 2 points. 61% of the real SVs have no small variant with an $r^2$ of .2 or more, against 28% in the coalescent's people. Of these
34 points,

- 7 are frequency: as frequent as the coalescent's SVs, the real ones would be at 54%;
- 17 belong to the haplotypes: small variants, drawn at random and asked the same at the same frequencies, are at 44% in real haplotypes and at 27% in the coalescent's people;
- 9 are the SVs' own.

Written down before the split was seen: at least half of the gap stays at the same frequencies (right, 26 of 34 points), and small variants differ by less than 10 points (wrong, 18).
Why the real haplotypes link their variants less isn't shown. Chromosome 22 recombines more than most, and the genotypes, those of SVs above all, are read from short reads with errors.
The studies have up to two records per kilobase. With all variants of a real genome, all these shares would be smaller.

Until 1 to 3 hold, every row of the report says "experimental, no interval", it draws no conclusions, and this page names the coverage reached so far.
`sv-pgs fit` writes it as `variant_types.tsv`, with estimates alone. Rule 2 isn't tested yet, so these can be biased. Its intervals follow with draws that hold what they say.

**First with the exact posterior.** (Written on 17 December, before any of these runs.) The package's learned prior is being repaired, so its fits come later. The exact posterior under the prior that the effects
came from doesn't depend on that (`drivers --methods reference --keep`). It shows what the report can say at best, on the 128 settings with real haplotypes. What follows from it:

- Rules 1 and 2 hold: the report's definitions are right, and what a fit misses is the fit's fault.
- The intervals hold but the estimates are beyond 10%: the report takes the mean over the draws in place of the median. The median of a skewed share lies below its mean.
- The intervals don't hold: the definitions are repaired before any further fit of the package.

I expect the intervals to hold the truth in 87 to 93% for all SVs and for the small variants, and the share of all SVs to be within 10% in every bin of $r^2$. For single classes of SVs, of which few act, I expect
the median to be 10 to 30% too low, so the second case.

*Later on 17 December, still before these runs:* what the second case asks for is done already. On [traits that evolved](#traits-that-evolved) the median gave deletions .37 (.11) of their true variance with the true prior,
so variances and shares have the mean as their estimate now.

**Known before the first fit here:** for traits that few variants carry, the intervals are too narrow. In blocks of 10 variants in LD, where the exact answer can be worked out,
the posterior that the draws come from states .39 to .81 of the real squared error of single effects. Averaging over the fit's solutions doesn't repair it.
This comes from a separate check that isn't in this repository yet.

For traits with many small effects the learned prior is the problem, because the draws take it as known. In `prior_sweeps`, 90% intervals for people's genetic values held .76
of the true values with the fit's own draws and .75 with draws that respect LD, both under the fixed prior. They held .88 when the noise and one overall variance of the
effects moved too (means of five traits; on traits whose effects follow the annotations .72, .75 and .80). So better draws alone won't make the intervals here right. For
shares, one overall variance is hardly enough either: it moves all types together, and a share is about the difference between them.

**The prior doesn't know these types.** Its class of deletions holds those of one base and those of 5,000, and only a smooth curve over the length tells them apart. In the
fits that tried the weights of its classes, the classes stayed alike (`prior_sv_class` at 6337da87). So draws were tried in which SVs have a variance of
their own that moves along ([`posterior_draws`](../posterior_draws), 144 fits). Their 90% intervals for the SVs' genetic variance held the truth in 75% of the fits with a certificate and
in 71% of the others. With the fit's own law it was 31 and 29%, and with one variance for all types 49 and 33%. **So a variance of its own helps most and isn't enough, and the report
has no intervals for now.** A type with few variants says little about its own variance, so its share will be shown under three widths of the prior on that variance: a
standard deviation of .5, 1 and 2 for its logarithm. Where they differ clearly, the share depends on the prior and not on the data. In smaller
simulations without strong LD, such a variance for each type had held the truth in 83 to 93% of the cases. From a correlation of .8 on, the draws also have to respect LD: averaged over
the prior they then held it in 84 to 99%, and in 37 to 97% if they took the variants as independent.

The variance of each type starts from a fixed value that neither the fit nor the truth sets. Only the shape of the prior counts the data a little twice: it is the learned one, and has
seen them through its curve over the length. With the true shape in its place
the same intervals held in 91% of the fits with a certificate (standard error 4) and in 81% of the others (4). So the shape may be all that is missing in the first, and isn't in the second.
But certificates are more frequent at a heritability of .05 (25 of 48 fits) than at .2 (30 of 96), so part of this difference may be the settings'.

The genetic variance and the shares are also worked out over the 3,000 people of each study who weren't in training. Among the people in training, chance correlations between
distant variants count as well.

## What is expected

`predicted.tsv`. In words:

- **The estimates are fair for the share, the intervals too narrow.** The posterior treats variants as independent and takes the learned prior as known. I expect about 60% of the 90%
  intervals to hold the true share, not 90%.
- **The whole genetic variance comes out somewhat too large where LD is strong.** The posterior draws neighbours independently. In truth, if one of two look-alikes has more
  of an effect, the other has less, and that keeps the variance down.
- **Large differences come out too small.** Where SVs carry much of the variance, the fit has learned too little about them so far, so their share comes out too low.
- **Weak types fare worst.** Theory says that with many small effects an interval which takes the prior as known is too narrow by the factor $L=l/(1+l)$, with $l$ = people x the
  type's variance / its number of variants. Such 90% intervals hold the truth in 12, 30, 59, 78 and 87% of the cases at $l$ = .1, .3, 1, 3 and 10. With few larger effects this forecast
  is too dark. There $l$ has to count per variant *with* an effect, as the thirds by strength here do. In simulations without LD such intervals then held the truth in 31 to 69% of the
  cases at $l$ = 3, in 50 to 84% at 10, 67 to 89% at 30 and 74 to 90% at 100.
  With few effects in LD it gets much worse. For pairs of an SV and a small variant such intervals held the truth in 56 to 93% of the cases at a correlation of .5, in 26 to 86% at .8
  and in 0 to 69% at .95: the fit gives the effect to one of the two and is sure of it. So how well small variants tell the SVs that matter, their best $r^2$ with one of them, should
  separate good from bad coverage better than the strength does. Both are shown. All of this was added before any of the 1,024 studies had been fitted.
- **SVs just like small variants** come out near 1, but too often "certainly" above it.
- **Half of the variance can be counted, 80% hardly.** The last part sits in effects too small to see, where the fit repeats its prior. The variants that hold 95% are
  worked out as well, to show this; I don't expect the package to report them. The effective number of variants should do better for strong types, because it rests on
  the largest effects.
- **For more than half of the traits** the answer to "do SVs do more?" is that the data can't tell.

- **The more strongly SVs are linked to small variants, the more of their variance goes to those.** For the share of all SVs I expect a bias of about -10% below an $r^2$ of .2, -15% from .2 to
  .5, -25% from .5 to .8 and -40% above, and small variants too high by about as much variance. So the rule should fail for strong links, and may just hold for weak ones. This was
  written before any of the 1,024 studies or the 128 with real haplotypes had been fitted for this page.

## Traits that evolved

*Written on 17 December, before the first of these fits.* In [`evolved_traits`](../evolved_traits) nobody sets the effects, and there the learned prior's own expectation is 82 times the true
variance in the median fit. The report never uses that expectation. After the data, the variants' own variances add up to 70% of the truth for single letters, 66% for indels and 57%
for deletions, over 285 traits. Would the intervals say so?

The kept fits can't tell, because they hold each effect's mean and mean square and no draws. So the 72 traits of the 24 `middle` regions are fitted again, with the learned prior
and with the true one given, and `evolved_traits` works out the 5%, 50% and 95% points and the truth for three numbers of each type: its share of the genetic variance, that share times the
genetic variance, and the sum of its variants' own variances. The traits of one region count together in the standard errors. In 77 of the 285 kept fits the learned prior had ended at one width for
all effects, or at nothing; such fits are also counted apart, because their intervals may miss for that reason. A trait in which nothing of a type acts doesn't count for that type.

A posterior that is right has no shortfall on average: where it is unsure, its draws reach above the truth as often as below. A shortfall of the mean therefore can't show as
uncertainty. It shows as intervals that lie below the truth more often than above it.

- **I expect** the intervals of the genetic variance to hold the truth in 40% of the traits with the learned prior and in 65% with the true one, those of the deletions' share in 60 and 70%, and
  with the learned prior the truth to lie above the interval at least four times as often as below it.
- **What follows:** at 87% or more in every type, intervals can be shown for traits like these. Below that they stay out of the report. If the truth lies above more than 10% of the intervals, where
  5% would be right, the draws don't show the shortfall, and the report has to say it in words.

*Added on 17 December, before any of these intervals was read.* The fits above are at b2fd9e43. Since 57966598 a measured trait's intervals come from an average over several priors, which brought
nine-in-ten intervals for a person's genetic value from 80% to 86 to 88% on 27 simulated traits. The report draws from the same law, so the 72 traits are fitted once more with the average. With
the true prior given there is nothing to average, and that half isn't repeated.

- **I expect** the average to help, but not enough: the genetic variance held in 55% of the traits, the deletions' share in 65%, and the truth above the interval at least twice as often as below it.
- **What follows:** the rule above goes by these fits, because this is what the package gives now. The first ones show what the average changed.

**Result: no, neither version comes near the bar, and the average over priors didn't help the deletions.** ([`evolved.tsv`](evolved.tsv); the average at d74448e6; 90% intervals, standard errors in brackets.)

| Held in | Learned prior, before | Learned prior, averaged | True prior |
|---|---|---|---|
| Genetic variance | 64% (7) | 85% (5) | 86% (4) |
| Single letters' part of it | 58% (7) | 78% (4) | 73% (4) |
| Short indels' part | 62% (6) | 68% (5) | 74% (4) |
| Deletions' part | 29% (6) | 31% (7) | 78% (7) |
| Deletions' share | 34% (8) | 34% (7) | 75% (8) |
| Traits | 59 of 72 | 59 of 72 | 64 of 72 |

- The average did more for the total than I expected (55%) and nothing for the deletions' share, where I had expected 65%. The truth lies above the deletions' interval in 63% of the traits and below it in 6%.
- So the shortfall doesn't show as uncertainty, and the report keeps saying in words that its variances are usually too small. It shows no intervals.
- With the true prior the deletions' intervals hold far more often, but no type reaches 87% there either. Their estimates gain less: the variants' own variances add up to 57% of the truth with the learned prior and to
  67% with the true one.
- **What's missing:** both runs were stopped after 100 minutes. In both, the learned fits of regions 1, 4, 9 and 19 are missing, and the trait with many effects in region 8, because some of them took too long. Those are the
  hard ones, so the full numbers may be worse.
- Only traits in which a deletion acts count for the deletions. Even a posterior that is right on average needn't hold 90% of such a selection.
- A measured trait's effects are drawn by a sampler since then. These numbers are the last ones for the old way.

## What it can't show

- Near copies can't be told apart. A count of variants is a count of signals as far as the people resolve them.
- An SV that isn't in the data acts through its neighbours, and its variance is counted for them.
- These are regions of simulated genomes with at most 6,000 variants and 8,000 people.

## How to repeat it

```
uv run --with msprime python -m benchmarks.drivers --points 0 1024 --workers 8 --keep KEPT --out drivers.jsonl
uv run --with msprime python -m benchmarks.variant_effects KEPT drivers.jsonl --out benchmarks/results/variant_effects --workers 8
```

```
uv run python -m benchmarks.panel_people FOLDER --workers 8
uv run --with msprime python -m benchmarks.drivers --points 0 128 --methods reference package without_svs --panel FOLDER/panel --workers 8 --keep KEPT --out real.jsonl
uv run --with msprime python -m benchmarks.variant_effects KEPT drivers.jsonl real.jsonl --panel FOLDER/panel --out benchmarks/results/variant_effects --workers 8
```

The first makes the fits of [`drivers`](../drivers) and keeps each fit's posterior. The second fits nothing: it simulates each study's people again from its seed and
writes `summary.tsv`, `traits.tsv`, `knobs.tsv`, `links.tsv` and `counts.tsv`. The other three do the same with the 128 studies on real haplotypes beside them.

The traits that evolved, once `python -m benchmarks.evolve` has made the regions in GENOMES:

```
uv run --with msprime python -m benchmarks.evolved_traits fit --genomes GENOMES --strengths middle --seeds 0 24 --plan main --methods svpgs given --workers 8 --out evolved.jsonl
uv run python -m benchmarks.evolved_traits intervals evolved.jsonl --out benchmarks/results/variant_effects/evolved.tsv
```

`people.tsv` comes from commit 6e511b4a, which holds its script. It takes 4 minutes on 4 cores, after `panel_people`:

    git checkout 6e511b4a
    uv run --with msprime python -m benchmarks.sv_links FOLDER/panel --points 0 64 --workers 3 --out people.tsv
