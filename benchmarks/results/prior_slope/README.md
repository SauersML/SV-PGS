# Can a fit learn how effect sizes change with allele frequency before anything else?

*The first fits of this comparison had been handed in, and none had been read, when this page was written.*

**Answer.** Not known yet.

## The question

Rare variants tend to have larger effects per allele than common ones. A usual way to write that is a prior variance per allele proportional to
Var(genotype)^a. With a = 0 every allele's effect has one variance, with a = -1 every standardized genotype's has. Real traits lie between the two.

A fit starts from a = 0. It can move away from it, because a function of the allele frequency is part of its prior, but only after its other stages, and in
strong LD it often stops before that: with true effects at a = -1, starting there instead gained .069 in r2 (`../prior_untried`). A start set by hand at -1
would only move the fault to the traits whose slope is 0. So the slope is learned, as one number and first of all.

## What is compared

Two versions of the package on the same traits, people and data, one after the other on the same processors:

- `base`: the start at a = 0. Each trait of a group already has its own lattice of effect sizes, and one trait's failure ends no other's fit.
- `learned`: the same, and first the slope. With one variance for every effect, the fit finds that variance at a = -.38, then the slope with the most evidence along
  the line on which the effects' summed variance stays. The slope only shifts where the prior starts: no penalty weight is freed, and all later stages are as before.

The slope has a normal prior with mean -.38, the average over 25 traits of Schoech et al. 2019 (Nat Commun 10:790), and standard deviation .5. The spread between those
traits, .08, would hold every fit near -.38 whatever its people show.

The traits:

- 16 in strong LD (3,000 people, 1,800 records, 10% of them causal, heritability 0.2) with the true slopes -1, -.7, -.38 and 0, each with the same seeds;
- the 82 traits of the comparisons before: 32 where SVs often have an effect, and 50 of ten other kinds, ten of these yes/no traits.

For strong LD the fixed starts a = -.4 and a = -1 are fitted as well, to see whether the learned slope reaches the best of them.

## How it will be judged

It goes into the package if all of this holds, `base` to `learned`:

1. Over the 82, r2 isn't lower on average, and no kind of trait is more than .002 lower on average.
2. No fewer fits converge, among the 82 and in strong LD.
3. In strong LD with a true slope of -1, r2 rises by at least .035, half of what trying every penalty weight gained there (`../prior_untried`).
4. In strong LD with the true slopes 0, -.38 and -.7, none is more than .002 lower on average.

If only the yes/no traits fail 1 or 2, it goes in for quantitative traits alone.

If not every fit is done when it is judged (written on the evening of 16 December 2026, before any of the 82 had been read with a learned slope): a trait counts once both
versions have finished it. It takes at least 24 of the 32 SV traits, three of the five seeds of each other kind, and in strong LD 12 of the 16 seeds at each true slope; with
fewer nothing is decided. Slow fits finish last, so the seeds that every kind has finished are also counted by themselves, and rules 1 and 2 have to hold there too. Traits
that aren't finished are named. What happens if the prior's change with length (`../prior_sv_class`) goes in as well is written there.

Quantitative traits can be fitted over the genotypes or over a band of their Gram matrix, and only the first way is meant to stay. SV traits 16 to 31 and the ten of `sv_per_record` and `sv_per_base` are fitted over the genotypes, all other
quantitative ones over the band, each trait in the same way by every version. This was written before any fit over the genotypes had been read. The rules above hold for all traits
together. The 26 over the genotypes are also counted by themselves, and there the mean r2 must not be lower either.

## What is expected

`predicted.tsv`, and: slopes from -1.1 to -.75 where the true one is -1; most of the 82 between -.6 and -.2; seven to ten solves more in the first stage, which takes three
to seven today; at most three fits of the 98 that converge in one version only.

The learned slope will lie too near to -.38. The variance isn't searched again for each slope, and where common variants have more partners in LD than rare ones, that holds the
slope back. The test of this step compares it with a full search.

## What this can't show

- What real traits gain. All these effects follow one straight line in log Var(genotype), which is the form the fit looks for.
- How large the gain is in real LD. Up to 100 kb, LD in the simulated people is close to that of 122 unrelated people from 1000 Genomes
  (`../speed_100k` has the numbers; an earlier version of this page said that it reached too far, which was wrong). How the records of a strong LD region are chosen
  hasn't been compared with real data.
- A slope that bends or differs between classes of variants. The function of the allele frequency can still open later, as before.
- Anything about many more people, where the data outweigh where a prior starts.
