# Does a fit miss parts of its prior because it never tries them?

*The third part, strong LD, is done. The first two are still being fitted; all of their text was written before any fit was read.*

**Answer.** In strong LD, yes: once every weight is tried, r2 rises from .514 to .586 (+.071, 95% interval +.053 to +.090, 16 traits), because the fit then learns
its curve over frequency, but only 3 of those 16 fits converge. A prior that begins with one variance per standardized genotype, which these traits have,
gains as much without trying any weight, and all of its fits converge. For the contest's traits and for SVs it isn't known yet.

## The question

The default prior can give SVs, other classes and every annotation their own curves. A fit begins with all of these switched off (their penalty weights
at infinity) and learns one density for all records first. The search with the annotations begins where that ended. If nothing is left to gain there, the
fit is certified at once, and no curve was ever tried. `a26e96a3e` made a fit say so ("4 of 9 penalty weights were never tried") but didn't change it.
Does it cost accuracy, and does it help to try every weight before a fit may end?

## What is compared

The default prior (`full`) twice, on the same traits, people and data: SV-PGS as it is on main, and with one change: a fit isn't certified before a plan
was free to switch on every weight that is still off. A weight is tried as before, once, in the middle of its range.

| Traits, all at heritability 0.05 with 10,000 people and 10,000 records | Seeds | What for |
|---|---|---|
| `sv_10_often`: 10% of the SVs and 1% of the other records have an effect, an SV's with ten times the variance | 0 to 31 | the gain |
| the ten scenarios of the contest | 0 to 4 | harm, and gains elsewhere |

`../medium_svs` measures on the first set how much there is to win.

## How it will be judged

The change goes into the package if all of these hold:

1. On `sv_10_often` the mean r2 rises, and the 95% interval of the paired difference lies above 0.
2. In none of the ten scenarios does the mean r2 fall by more than .002.
3. No certified fit is left with a weight that was never tried.
4. A fit takes on average no more than half as long again.
5. Over all traits, no more fits end without converging than before, but for two.

If it does, it is confirmed once on the contest's seeds 7 to 9. If 3 holds and 1 doesn't, one try in the middle of the range isn't enough, or the
criterion itself rejects the SVs' own density. The criterion over the whole range then decides between the two.

**Added on 2026-12-16, before any of these fits was read: if some are still running.** The decision falls on 2026-12-17 at 10:00 (US Central). It is made on
the finished pairs if at least 24 of the 32 `sv_10_often` traits and at least 4 of the 5 in each scenario are there, and otherwise it waits. A pair is
missing only because it hasn't finished, never for its result. Slow fits are the likelier ones to be missing, so a running fit counts in rule 4 with the time
it has already taken. The missing traits are named. When they are done the table is completed, and if the rules then fail, the change is taken out again.

Every trait gets a line of its own: r2 with both versions and whether each fit converged. A fit is made again on a finer lattice where the first one is too
coarse. Where that second fit didn't converge, it was dropped so far; the line then also says which of the two has the higher bound, and by how much.

## What is expected

`predicted.tsv`. Where one density is the truth (`infinitesimal`, `sparse`), nothing should change. Two expectations don't fit into that table: r2 changes by more
than .001 in 70% of the `sv_10_often` traits (40% to 100%), and a fit takes 1.3 times as long (1.1 to 1.8).

**What was known before.** On 14 seeds of `sv_10_often` the default prior and one density give the same r2 to five decimals in most traits, and most of
those fits name a weight that was never tried. No fit with the change had been made.

**Added on 2026-12-16, before any of these fits was read.** In 47 converged default fits of `sv_10` and `sv_10_often`, the weights that were never tried
are those of the annotations and no others. The first search, which has no annotations, did try the classes' weights and left them at infinity. So the change
can switch on annotations in such fits, but it gives the classes' densities no new chance. The rule and the prediction stay as they were.

## The second part: is one try in the middle enough?

A weight at infinity is tried once, in the middle of its range, and only where the Laplace form of the criterion V is already above its value at infinity.
On 16 traits of `sv_10_often` (seeds 0 to 15), fitted with the change, V is calculated for each weight that ended at infinity: at 17 places from one end of
the range to the other, and at two beyond the upper end. The other weights and the fixed point are held. `range.tsv` will hold every value.

| What is found | What follows |
|---|---|
| In more than one of ten weights V is higher somewhere than at infinity, by more than the fit's tolerance, and the middle misses it | a weight has to be tried where V is highest |
| The middle is higher, but its Laplace form is not | the Laplace form may not decide whether a weight is tried |
| V differs from its value at infinity at the upper end | the range ends too early |
| V is higher than at infinity for a class with a weight of its own, but not with the one that all classes share (below) | each class gets its own weight |
| None of these | the criterion itself prefers one density. Then the SVs' own density has to come from another kind of prior and not from the search |

**Expected.** Take a weight l on one direction, with penalty l s x^2 / 2 and a log likelihood g x - a x^2 / 2, and let z^2 = g^2 / a. V is highest at
l s = a / (z^2 - 1), if z^2 > 1, and is (z^2 - 1 - log z^2) / 2 above its value at infinity. The middle of the range is about l s = a, where V is higher
than at infinity once z^2 > 2 log 2. So with one direction the middle misses at most .03 nats. The best place is above the middle where the signal is weak
(z^2 < 2), as in a class with few records. Only a penalty on many unequal directions can hide more. We expect that the middle misses a gain in at most one of
ten weights, and that V at the upper end is that at infinity.

**One weight for all classes.** How far a class's density may be shifted or widened against the common one is held by a single weight for all classes
together. In V, freeing a weight l costs log(1 + a / l) / 2 for each direction with curvature a. The other classes have thousands of records, so their a is
large, and at the weight that the SVs need they pay for a freedom they don't use. On the same 16 fits V is therefore also calculated with one weight for each
class, over the same places, the others at infinity. At infinity both forms are the same model.

**Corrected on 2026-12-16, before any of it was calculated.** This page first expected V to be higher for the SVs with a weight of their own. But SVs are not a
class of the package: long and short deletions are in one, and so are insertions. That expectation can therefore only be tested where SVs have a class, which
`../prior_sv_class` does. With the package's classes we expect V to be higher than at infinity in fewer than a quarter of the traits, with either form.

**Also known before, 2026-12-16.** A calculation without LD (1,500 independent effects, one class of 30, 176 or 700 with effects up to four times as large,
90 weights): 56 weights were better somewhere than at infinity by more than 1/128 nat. The middle missed 10 of these, by .63 nats at most and otherwise by no
more than .08. V did not rise again beyond the upper end. In 15 of the 46 weights that the middle freed it had less than half of the best gain, so it
matters that the search climbs on after a release.

## The third part: strong LD, and effects that don't depend on frequency

**Why.** In strong LD the prior that a fit learns predicts clearly worse than the best one, and `../prior_starts` finds that a better starting density
doesn't help. These traits' effects have one variance per standardized genotype. A fit starts with one variance per allele, and only its curve over
frequency can correct that: a linear slope of -1 is the truth. In all eight fits of `../prior_starts` this curve was never tried.

**Compared.** 3,000 people, 1,800 records in strong LD, 10% of them causal, heritability 0.2. The seven traits on which the loss was found (seeds 8, 9, 10,
11, 13, 14 and 15), and 16 that nobody has used (32 to 47), which decide. Each is fitted three times:

| Fit | Version | Prior variance of an effect |
|---|---|---|
| `full` | before the change | one per allele, times a curve over frequency |
| `full_all_tried` | with the change | the same |
| `per_genotype` | before the change | one per standardized genotype, times the same curve |

`per_genotype` is given what the first two have to find out. It shows how much there is to win and is no proposal.

**How it is read**, on seeds 32 to 47:

- If `per_genotype` gains at least .02 in r2, the assumed effect sizes are the cause of at least this much of the loss. If it gains less than .01, they aren't.
- If `full_all_tried` closes at least half of that gain, the change repairs it. If it doesn't although the slope is learned, the slope isn't enough.
- A mean loss of more than .002 against `full` counts against the change, as in the ten scenarios.

**Expected** (also in `predicted.tsv`): both gain .045 in r2, the slope that is learned lies between -1.4 and -0.6 in at least 13 of the 16 traits, and V rises
by more than 5 nats in as many. **Known before:** the r2 of `full` on the seven traits, and that an older version once found this curve in seed 13, with V 16.8
nats higher and r2 .527 in place of .422. Nothing is known about seeds 32 to 47.

### What was found

On seeds 32 to 47 (`fits.tsv`; the seven known traits agree):

| Fit | r2 | less `full` (95% interval) | better in | converged |
|---|---|---|---|---|
| `full` | .514 | | | 15 of 16 |
| `full_all_tried` | .586 | +.071 (+.053 to +.090) | 15 | 3 |
| `per_genotype` | .583 | +.069 (+.051 to +.086) | 16 | 16 |
| `ridge` | .460 | -.055 (-.077 to -.032) | 0 | 16 |
| `true_prior` | .630 | +.116 (+.094 to +.138) | 16 | |

- **The assumed effect sizes are the cause of this much of the loss,** by the first rule: `per_genotype` gains well over .02.
- **The change repairs it,** by the second rule: it closes all of that gain, and no trait loses.
- **It costs the certificate.** In 12 of the 13 fits that didn't converge, the package put back an earlier state of the search, one with a higher bound
  (`earlier_state`). Such a fit predicts better here, but nothing shows that no more was to be gained.
- **The slope is learned:** between -1.4 and -0.6 in 15 of 16 traits. `full` learned it in one, seed 35, where both fits are the same.
- **V agrees.** It is higher for `per_genotype` than for `full` in all 16 traits, by 2 to 28 nats and by more than 5 in 15. For `full_all_tried` it is known in only
  3 of the 16, since a fit that returns an earlier state has no V for it: 23, 12 and 0 nats higher.
- **.047 are left** between `per_genotype` and the true prior, and the size of the effects doesn't explain them.

**Against what was expected:** both gains are larger than the .045 (.02 to .065) written down before. The slope came out as expected. That V rises by more than 5 nats
in at least 13 traits can't be judged for `full_all_tried`; `per_genotype` does it in 15.

`ridge` and `true_prior` were added after the first of these fits had been read, as something to compare with. `ridge` is one Gaussian for every standardized effect, with
its variance and the noise at the maximum of the exact likelihood. `true_prior` is the posterior mean under the prior that drew the effects, with the noise known, by four
Gibbs chains of 24,000 sweeps; no method can be expected to beat it.

### Making it again

From a clean checkout, on Linux:

    git fetch origin tag experiment/prior_sweeps/930eabbb tag experiment/prior_untried/627546ed
    uv run --with msprime python benchmarks/prior_study/strong_ld.py frequency OUT --seeds 32 33 34 35 --at-once 4

The four traits take about ten minutes on 16 cores and less than 40 GB of memory. All 23 are seeds 8 to 11, 13 to 15 and 32 to 47.


## What this can't show

- That these curves are learned as well as they could be. It only asks whether they are tried.
- What a real trait would gain: the signal in this region is far above that of a real trait, and its effects may depend on frequency in another way. In the third part
  the true slope is -1, far from the 0 where a fit begins; traits whose slope is nearer to 0 should gain less.
- Whether strong LD is needed for the gain, or only a slope far from 0. All traits of the third part have both.
