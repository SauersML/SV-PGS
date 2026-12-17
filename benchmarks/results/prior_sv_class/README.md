# Does a fit need a class of its own for structural variants?

*The fits of the first comparison run since the evening of 16 December 2026; none has been read. Everything on this page was written before that.*

**Answer.** Not known yet.

## The question

The default prior can give each class of variants its own density. But SVs are not a class: a deletion of 5,000 bases is in one class with the deletions of a
single base, and insertions likewise. A fit can tell them apart only by the annotation `sv_length`, which changes how large the effects are and not how many
variants have one. If one SV in ten has an effect and one in a hundred of the other records, no density of this prior says so. Does a fit get better when all
SVs are in one class of their own?

## What is compared

The default prior (`full`) twice on the same traits, people and data, one after the other on the same processors, both with the search that tries every
penalty weight before a fit may end (`../prior_untried`):

- `full`: the classes as the package makes them,
- `full_sv_class`: the same, with all SVs in one class and the shorter variants in theirs.

32 traits (`sv_10_often`, seeds 0 to 31, heritability 0.05): 10% of the SVs and 1% of the other records have an effect, and an SV's has ten times the
variance. 10,000 people train; there are 10,000 records with 176 SVs. The other parts of `../medium_svs` are measured on the same traits.

On the first 16 of them the criterion V is calculated for each class's weight on its location and width, as `../prior_untried` describes, for both
divisions: with the one weight that all classes share, and with one weight for each class.

## How it will be judged

1. On these traits the mean r2 rises, and the 95% interval of the paired difference lies above 0. If it doesn't, the package keeps its classes.
2. If it does, the ten scenarios of the contest and `sv_1`, where SVs are like the other records, decide about harm: none may lose more than .002 in mean r2.
3. Then it is confirmed once on traits that nobody has fitted.

A gain would show that the share of variants with an effect has to differ by length. It would not by itself put a border at 50 bases into the package:
the short and long classes it once had were given up because a border set by hand has no place in this prior. The form that fits is a smooth function of
length that moves the share as well as the size, and this comparison says what it could win.

If V is higher than at infinity for the SVs' own weight but not for the shared one, the SVs' class needs a weight of its own as well, and that is tested next.

## A density that changes smoothly with length

The form that the last section asks for, written down before any fit with it:

    log density of a record = shared + its class's difference + log(length in bases) x one learned function

A record of one base has its class's density as it is. The function can raise the share of records with an effect as the length grows, or lower it. No
length is a border. Like a class's difference, it is held at zero by a penalty whose weight is learned, so it is there only where the data ask for it.

It is compared with the default prior on the same 32 traits, and on 16 traits of `sv_1`, whose SVs are like the other records. Neither side tries every
weight. The default prior with all SVs in one class of their own runs beside them as the yardstick: that class has exactly the border these traits were
drawn with. Every other part of the prior is the same on both sides, the function of allele frequency among them. The r2 of the SVs' own part of the
score is reported apart from the whole.

It goes into the package if all of this holds:

1. On the 32 traits the 95% interval of the paired difference in r2 lies above 0.
2. On `sv_1` the mean r2 falls by no more than .001, and in none of the contest's ten scenarios by more than .002.
3. No fewer fits converge, and no fit fails.

If it wins less than two thirds of what the yardstick wins, that is said here, and the form isn't changed on the same traits: a second form would need new ones.

Expected: +.030 in r2 on the 32 traits (.010 to .060), about two thirds of the yardstick's gain, because a function of the logarithm of length can't jump
at 50 bases; -.0005 on `sv_1` (-.002 to .001).

## If not every fit is done when it is judged

*Written on the evening of 16 December 2026. Of these comparisons one pair had been read by then: on `sv_1`, seed 6, both prior weights of the length function end at
infinity and r2 is the same.*

A trait counts once both versions have finished it. It takes at least 24 of the 32 SV traits, all 16 of `sv_1`, and three of the five seeds of each of the contest's ten
scenarios; with fewer nothing is decided. Slow fits finish last and could differ from the others, so among the ten scenarios the seeds that every scenario has finished are
also counted by themselves, and the second rule has to hold there too. Traits that aren't finished are named.

## Two ways to fit

Quantitative traits can be fitted over the genotypes or over a band of their Gram matrix, and only the first way is meant to stay. SV traits 16 to 31 and the ten of `sv_per_record` and `sv_per_base` are fitted over the genotypes, all other
quantitative ones over the band, each trait in the same way by every version. This was written before any fit over the genotypes had been read. The rules above hold for all traits
together. The 26 over the genotypes are also counted by themselves, and there the mean r2 must be higher too.

## Is it the length function, or a weight that was never tried?

*Written on the night of 16 December 2026, before any fit of this comparison.* The default prior already has an annotation for length: it can raise or lower the variance of an
effect with the record's length, but not change the shape of its distribution. Its weight starts at infinity, and a fit can end with a certificate without ever having tried it.
In one trait outside this comparison the default prior never tried it, and opening that one weight won at least as much as the length function. So a gain of the length function
over the default prior can be a gain of the annotation.

SV traits 8 to 31 are therefore fitted twice more, over the genotypes, with a search that gives no certificate before it has asked every weight: without and with the length function.
The length function goes into the package only if, in addition to the rules above, the 95% interval of the paired difference in r2 between these two lies above 0. If it doesn't, the
search is what needs the repair, not the prior. It is also counted in how many traits the default prior never tried the length annotation while the fit with the length function uses it.

Expected: +.005 in r2 (-.010 to .020), much less than against the default prior.

## Together with the learned slope

`../prior_slope` changes the same prior and is judged at the same time. If both go in, they go in together only if the fits with both show it: on at least 16
traits, with SV traits, traits of the other kinds and yes/no traits among them, the mean r2 lies no more than .002 below that of the better single change, and no fewer fits
converge than with neither. Otherwise the one that wins more r2 goes in first, and the other is measured again on top of it.

## What is expected of the first comparison

`predicted.tsv`: a gain of .010 in r2 (.002 to .020). In V, the SVs' own weight lies above infinity in at least half of the 16 traits and the shared one in
fewer than a quarter.

**What was known before.** The true prior given for the SVs alone is being tried in `../medium_svs`; no result of it had been seen here. With the package's
classes, 47 converged default fits had tried the classes' weights and left them at infinity.

## What this can't show

- What a real trait would gain. These traits draw SVs by exactly the border that the new class has, so a gain here is an upper end. The signal in this
  region is also far above that of a real trait, and nobody knows how often real SVs have an effect.
- Whether SVs should be one class or several. 176 of them are few for more than one.
- Where the border between a short variant and an SV should be. Here it is the one of the public call set, 50 bases.
