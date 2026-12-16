# Does a fit need a class of its own for structural variants?

*No fit of this comparison has been started. Everything on this page was written before any of them.*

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

## What is expected

`predicted.tsv`: a gain of .010 in r2 (.002 to .020). In V, the SVs' own weight lies above infinity in at least half of the 16 traits and the shared one in
fewer than a quarter.

**What was known before.** The true prior given for the SVs alone is being tried in `../medium_svs`; no result of it had been seen here. With the package's
classes, 47 converged default fits had tried the classes' weights and left them at infinity.

## What this can't show

- What a real trait would gain. These traits draw SVs by exactly the border that the new class has, so a gain here is an upper end. The signal in this
  region is also far above that of a real trait, and nobody knows how often real SVs have an effect.
- Whether SVs should be one class or several. 176 of them are few for more than one.
- Where the border between a short variant and an SV should be. Here it is the one of the public call set, 50 bases.
