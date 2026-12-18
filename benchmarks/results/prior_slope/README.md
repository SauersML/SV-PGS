# Can a fit learn how effect sizes change with allele frequency before anything else?

<!-- version -->
*Made with 89febc33 (2026-12-16), the newest of 4 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

*Not settled outside strong LD. An earlier version of this page said that there is nothing to gain there; that claimed more than these fits show (see "What the 82 traits can't decide").*

**Answer.** In strong LD it can: r2 rises by .008 (95% interval .003 to .014) where effects depend on allele frequency as they do on average in 25 real traits (a slope of -.38), by .027
(.014 to .041) at -.7, which fits stronger selection, and by .074 (.058 to .090) only at -1, which takes more selection than is estimated for real traits. Outside strong LD it isn't settled. On 58
simulated measured traits r2 changed by +.000 (-.003 to +.003), and on ten yes/no traits by -.023 (-.064 to +.018). The rule written before wasn't met, but with so few traits it would mostly
have failed with a small true gain too.

**What the package does now is not what was measured here.** Since 17 December 2026 it learns such a slope, with a narrower prior: N(-.5, .15^2), from published slopes of real traits, where every number on this
page was made with N(-.38, .5^2). Right after it, it learns the structural variants' own variance. Neither has a result on this page. A narrower prior should gain less where the true slope is -1 and lose less where few
people have the disease. The comparison on new traits that was to
decide whether this start stays wasn't made: the package is being changed to learn its prior from samples of the effects, and that needs no such start. Until then the start stays in, in a form that nobody has measured.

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

*Written shortly before midnight on 16 December 2026; no r2 of the slope on any of the 82 traits had been read.* Quantitative traits are about to have one way to fit, over the
genotypes. So the 82 are fitted once more on the version with that one way, without and with the slope: exactly the two versions between which the choice is. This comparison
decides if enough of its traits finish; the one described above, on an older version and partly over the band, is shown beside it and decides only if they don't. The rules stay as they are.

A fit's prior also has weights that let effects change with allele frequency, and `base` often ends without having tried them. So for each trait it is said whether those weights were never
tried, tried or in use at the end, in both versions, and the gain is given for each of these groups: neither version gets what an opened weight has won.

## What is expected

`predicted.tsv`, and: slopes from -1.1 to -.75 where the true one is -1; most of the 82 between -.6 and -.2; seven to ten solves more in the first stage, which takes three
to seven today; at most three fits of the 98 that converge in one version only.

The learned slope will lie too near to -.38. The variance isn't searched again for each slope, and where common variants have more partners in LD than rare ones, that holds the
slope back. The test of this step compares it with a full search.

## Strong LD, measured

| True slope | r2 of `base` | r2 of `learned` | Difference (95% interval) | Converged, of 16 | Learned slope: mean (range) |
|---|---|---|---|---|---|
| -1 | .510 | .585 | +.074 (+.058 to +.090) | 15 and 16 | -1.08 (-1.23 to -1.00) |
| -0.7 | .594 | .621 | +.027 (+.014 to +.041) | 14 and 15 | -0.82 (-0.94 to -0.67) |
| -0.38 | .700 | .708 | +.008 (+.003 to +.014) | 15 and 16 | -0.55 (-0.74 to +0.02) |
| 0 | .775 | .775 | -.000 (-.003 to +.003) | 16 and 15 | -0.22 (-0.52 to +0.64) |

- **Rules 3 and 4 hold.** So does the strong LD part of rule 2: 60 of the 64 fits converge from the start at 0 and 62 with the learned slope, though one fewer at a true slope of 0.
- **Single traits can lose:** 5 of the 64 lose more than .002, the worst .015, at a true slope of 0.
- **The learned slope comes out steeper than the true one** at all four, by .08 at -1 up to .22 at 0, and scatters widely where the true one is 0. Expected was, wrongly, that it
  would stay too near to -.38.
- **Which row is realistic:** Schoech et al. 2019 estimate -.38 on average over 25 traits. First simulations of traits under selection, not published yet, give about -.3 to -.5 with
  selection as strong as they estimate, about -.5 to -.8 with stronger selection, and -1 only with selection harder than any published estimate.
- **Time:** the prior's search took no longer than before at any of the four slopes. With 3,000 people and 1,800 records this says nothing about large studies.

`fits.tsv` has these 128 fits first. One true slope at a time, each into a folder of its own, from a clean checkout:

    uv run --with msprime python benchmarks/prior_study/strong_ld.py slope OUT --slope=-0.38 --seeds 32 33 34 35 --at-once 4

## The other 82 traits, measured

The two versions with one way to fit, without and with the slope. Both runs were stopped after two hours; 68 traits had both fits by then.

| Traits | Number | r2 of `base` | Difference (95% interval) | Converged |
|---|---|---|---|---|
| SVs often have an effect | 22 | .573 | +.001 (-.003 to +.006) | 18 and 17 |
| `infinitesimal` | 4 | .397 | +.001 (-.002 to +.003) | 3 and 3 |
| `sparse` | 5 | .776 | -.001 (-.006 to +.004) | 5 and 5 |
| `classes` | 3 | .587 | +.002 (-.034 to +.037) | 1 and 0 |
| `sv_per_record` | 5 | .524 | -.001 (-.030 to +.029) | 3 and 3 |
| `sv_per_base` | 4 | .589 | -.009 (-.051 to +.033) | 4 and 3 |
| `annotated` | 5 | .571 | +.002 (-.006 to +.010) | 3 and 4 |
| `wrong` | 5 | .685 | +.001 (-.005 to +.007) | 5 and 5 |
| `structured` | 5 | .591 | +.003 (-.002 to +.008) | 5 and 5 |
| yes/no, 20% cases | 5 | .251 | +.004 (-.006 to +.015) | 4 and 4 |
| yes/no, 5% cases | 5 | .117 | -.050 (-.141 to +.041) | 2 and 3 |
| **all measured traits** | 58 | .587 | +.000 (-.003 to +.003) | 47 and 45 |
| **all** | 68 | .528 | -.003 (-.009 to +.003) | 53 and 52 |

- **Rule 1 fails:** the mean over all is lower, and so are two kinds by more than .002, `sv_per_base` and yes/no traits with 5% cases. **So does rule 2:** one fit fewer converges.
- **For measured traits alone** it fails as well, on `sv_per_base` and on two fits fewer that converge.
- **There were too few SV traits for the rule,** 22 of the 24 it asks for. By the letter nothing is decided there. For yes/no traits all ten are in.
- **The unfinished fits speak against the slope, not for it.** For five traits (`sv_10_often` 2, 15, 24, 29 and `sv_per_base` 3) `base` took two to six minutes, and with the slope the fit was still running
  after more than 70. `sv_10_often` 3, 9 and 16, `infinitesimal` 0 and `classes` 3 have only the fit of `base`, which took most of the time itself; `sv_10_often` 7, 20 and 30 and `classes` 4 have none.
- **Long fits are not the slope's doing.** 14 of 75 fits of `base` took over 25 minutes, and 15 of 73 with the slope, mostly for other traits. In 18 of the 24 that ended, the search over the prior had come back to a place it had already planned from, in both versions.
- **What is lost with 5% cases in this comparison** comes mostly from one trait, whose r2 falls from .194 to .017. The evidence for its two ends differs by about a tenth of a nat, so 500 cases can't tell them apart.

### What the 82 traits can't decide

*Written after the result, on 17 December 2026.*

- **The rule could hardly be met.** No kind of trait was allowed to be more than .002 lower, but with three to five traits a kind the standard errors go up to .013 for measured traits and are .033 for
  5% cases. Had the slope gained .005 in every kind, rule 1 would have held in 24 of 100 such comparisons, and in 43 with a gain of .010. For measured traits alone it is 41 and 66. So a failed rule doesn't
  say that there is no gain. This should have been worked out before the rule was written.
- **The loss with 5% cases depends on the version.** An older pair of versions, one of those the rule was first written for, has 38 of the same traits. There the same five traits change by -.003 (standard error .005) and not
  by -.050, and all 38 by +.0016 (.0013), 17 up and 8 down by more than .002. These rows are `base, older` and `learned, older` in `fits.tsv`; their measured traits were fitted over the band.
- **Another series of simulations finds a gain,** in smaller studies outside strong LD, and no loss on a few hundred yes/no traits. It isn't on a page of its own yet, so it is only mentioned here.
- **All versions compared here share a fault:** the criterion V can come out far too high in places, and a search that finds such a place stays there. It was found after these fits.

So the slope was to be compared again, by the rule below.

## The comparison that was to decide

*Not made (afternoon of 17 December 2026).* None of these fits was run, so whether the slope helps outside strong LD stays open. It would have judged a start that is about to go. The rule stands here as it was
written. One trait with 100,000 people and 100,000 records has been fitted without and with the slope since: r2 rose from .4315 to .4446 and, with another seed for the fit's random numbers, from .4333 to .4543, in 1.6
and 2.0 times the seconds (`../speed_100k`). By condition 5 below that would have been too slow.

*Written on the morning of 17 December 2026, before any of its fits.* Two versions of the package, without and with the learned slope, on 456 traits on which no version with the learned slope has been fitted
(10,000 people, 10,000 records, heritability .05):

| Group | Traits | Seeds |
|---|---|---|
| measured, 120 | the eight kinds of the table above | 40 to 52 |
| | SVs often have an effect (`sv_10_often`) | 64 to 79 |
| yes/no, 336 | 20% cases: `binary_20` | 40 to 63 |
| | 10%: `sv_10_often_binary_10` | 0 to 71 |
| | 5%: `binary_5`, `sparse_binary_5`, `infinitesimal_binary_5` | 40 to 63 |
| | 2%: `sparse_binary_2`, `infinitesimal_binary_2` | 40 to 63 |
| | 2%: `sv_10_often_binary_2` | 0 to 71 |
| | 1%: `sparse_binary_1`, `infinitesimal_binary_1` | 40 to 63 |

Every trait is fitted by itself. Its two fits run one after the other on the same single core, for every other trait the one with the slope first. A fit gets six hours.

*Changed later that day, still before any of its fits:* the learned start went into the package first, for the slope's gain in strong LD and because no loss outside it has been shown. It is the start described at the top
of this page, so the two versions compared are the package as it is and the same commit without that start. The conditions are unchanged, but they now decide whether it stays. If one fails, it comes out again. "The slope
goes in" below reads "the start stays in".

The slope goes into the package if all of this holds:

1. **Measured traits gain:** the 95% interval of the mean change in r2 lies above 0.
2. **Yes/no traits don't lose:** the lower end of that interval lies above -.01.
3. **No kind loses clearly:** none of the 19 has a 99.5% interval wholly below 0.
4. **Convergence:** over all traits, the share of converged fits falls by at most 5 points. A fit stopped after six hours counts as not converged.
5. **Time:** at most 1.25 times the sweeps and at most 1.25 times the seconds, summed over all traits.
6. **Lost traits:** a trait is lost to a version if its fit is stopped, FAILS, or has r2 below .01 where the other version has over .05. Of the traits lost to one version only, those lost with the slope aren't
   significantly more than the others (one-sided sign test, 5%: five to none, seven to one, nine to two). A trait that FAILS only with the slope is looked into, and its cause repaired, before anything goes in.
7. **Strong LD:** rules 3 and 4 from above hold again on seeds 48 to 63.

The means of 1 to 3 are over traits with both fits, since a stopped fit has no r2; they are also given with 0 for a stopped or FAILED fit. All lost traits are named. If yes/no traits fail, the slope doesn't go in for
measured ones alone: first the reason is looked for.

**Can the rule be met?** With the spread of the fits so far (.012 for a measured trait's change, .055 for a yes/no trait's), condition 1 holds with probability .80 if measured traits truly gain .003, .47 if .002 and .02 if
nothing. Condition 2 holds with .92 if yes/no traits don't change, and with .02 if they lose .01. All seven together hold with about .55 at a true gain of .003 for measured traits and none for yes/no traits, and about .7 at .005
(taking them as independent).

**Which versions** *(added later that morning, still before any of its fits).* This comparison was to wait until V is repaired. It no longer does. Both versions have a check before every solve instead: a step is solved only
where the evidence is expected to rise, which refuses the places a wrong V would lead to. V itself can still be too high. The rule above is unchanged.

**Large single losses are counted apart** *(added at the same time).* The slope is learned as if every record acted. Exact calculations with one learned number of this kind, not published yet, show that its stated error is
honest then, but too small where few records act: at a heritability of .2 the squared error is 2.4 times what is stated with one in twenty acting. So for every trait that changes by more than .05 in r2, down or up, it
is said how large the change is, what share of the records acts, and which slope was learned. Expected: more losses above .05 where .5 to 1% of the records act than in the three `infinitesimal_binary` kinds and
`infinitesimal`, where all do. This count decides nothing here; a correction for it would be another version, with a rule of its own.

**A third version was stopped before this comparison.** It learned more numbers in the same step: an SV's own variance and what each annotation adds. On 25 development traits (seeds 0 to 7, no strong LD) its r2 was .021 lower
than without any of it (standard error .008; 5 traits up and 19 down by more than .002; worst -.153, a trait with 5% cases), and .019 (.008) lower than with the slope alone. Annotations that are pure noise got
factors of up to 10. None of these fits met the search's own criterion. The likely reason is the one named above: with one variance for every effect, few large effects look like properties of the records they
happen to sit on. It isn't in the package.

`fits.tsv` has these fits too (10,000 people, 10,000 records, one core each). In a checkout of each of the two commits named there, with the cohort `wide` for `sv_10_often` and `small` for all others:

    uv run python -m benchmarks.prior_study.arms fit --cohort <cohort> --arm full --train 10000 --scenarios sparse --heritabilities 0.05 --seeds 0 --out OUT

## Together with a learned width

*Written on the evening of 16 December 2026, before any fit with both.* Another change to the first stage learns how wide the distribution of the effects' variances is, and starts
there in place of a second search. Both changes meet in the same stage, and a wider distribution could take over part of what the slope explains, or the other way round. With both,
the slope is learned first, then the grid of variances is made, then place and width are searched on it.

The test is the 16 strong LD traits (seeds 32 to 47) at the true slopes -1 and 0, each fitted with neither change, with the slope, with the width and with both. A slope that isn't
there would show at 0. Both go in together if

1. at each of the two true slopes the mean r2 with both is at most .002 below the better single change,
2. at the true slope 0 it is at most .002 below that with neither,
3. of the 32 fits no fewer converge than with the better single change, and none ends without having learned anything, and
4. at the end of the search for the width the slope promises no more evidence than the fit's tolerance in every fit. Otherwise slope and width are searched in turns and everything is
   measured again.

If the first point fails, the change that causes it is named before anything is altered. Width before slope is fitted for comparison; it is taken only if its mean r2 is more than .002
higher at one of the two slopes and not lower at the other. These seeds have been used before, so what goes in is measured once more on seeds 48 to 63.

Expected: r2 within .003 of the slope alone at both true slopes; at 0 a learned slope between -.35 and -.1 on average, as without the width (-.22).

## What this can't show

- What real traits gain. All these effects follow one straight line in log Var(genotype), which is the form the fit looks for.
- How large the gain is in real LD. Up to 100 kb, LD in the simulated people is close to that of 122 unrelated people from 1000 Genomes
  (`../speed_100k` has the numbers; an earlier version of this page said that it reached too far, which was wrong). How the records of a strong LD region are chosen
  hasn't been compared with real data.
- A slope that bends or differs between classes of variants. The function of the allele frequency can still open later, as before.
- Anything about many more people, where the data outweigh where a prior starts.
