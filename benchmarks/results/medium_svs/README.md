# Why does the fit lose structural variants of medium strength?

<!-- version -->
*Made with 00588216 (2026-12-16), the newest of 2 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

*From "The question" to "What is expected" everything was written before the fits.*

**Answer.** Mostly through the prior it learns: given the true prior, the same fit closes .93 (standard error .02) of the gap in r2 to the best possible score, and
given only the SVs' own prior .68 (.05). Exact averaging under the learned prior closes .12 (.03). This is over all records of a trait; for the SVs of medium
strength alone the split was never measured.

## What was found

The fits and their r2 are in `../error_profile/fits.tsv`, made with `a4c4258a` and `00588216`, all from before the package sampled measured traits. The gap is .078 (.007) in r2.

| Made right | Traits | It closes, in r2 | Share of the gap | What was expected |
|---|---|---|---|---|
| the true prior instead of the learned one | 32 | .073 (.007) | .93 (.02) | .75 (.5 to 1) |
| the exact posterior under the learned prior | 16 | .010 (.002) | .12 (.03) | .2 (0 to .4) |
| the SVs' own prior given, the rest learned | 32 | .054 (.007) | .68 (.05) | .6 (.35 to .9) |
| the exact posterior, learning SVs and others apart | 32 | .069 (.007) | .88 (.03) | .7 (.4 to 1) |

- All four lie in the range that was written down before. Without the fits that didn't converge and the chains that differ, the shares are .93, .12, .70 and .87.
- By rule 1 the prior is repaired first, as far as r2 can say. A class of the SVs' own is most of that repair, and 176 SVs are enough to learn it from. `../own_class` says how it is with fewer.
- **The .88 may be too low.** Exact learning had a prior that gives the true size of an ordinary effect a chance of about .004 here (see `../own_class`). The other three rows don't use it.
- **Not measured:** what each score holds of the SVs that explain 3 to 30 times what one person's data can tell. Rule 1 asks for it as well, and rule 2 rests on it alone.

## The question

Of a structural variant (SV) that explains 3 to 10 times what one person's data can tell, the best possible score holds .54 and the package's fit
.20. At 10 to 30 times it is .75 and .52 (`../ceilings`). Which half of the fit loses this: the prior it learns, or the approximation of the posterior?
And if it is the prior: is it that the SVs have none of their own?

## What is compared

The same traits, people and data in all scores; one thing is made right at a time. 32 traits (`sv_10_often`, seeds 0 to 31, heritability 0.05): 10% of the
SVs and 1% of the other records have an effect, and an SV's has ten times the variance. 10,000 people train, 20,001 are held out, and there are 10,000
records with 176 SVs (the set `wide` of `benchmarks/prior_study`).

| Score | Prior | Posterior |
|---|---|---|
| `one_density`, the fit | learned, one density for all records | the package's |
| `oracle` | the true one | the package's |
| `svs_given` | the SVs' true one, the rest learned | the package's |
| `exact_under_one_density` | what the fit learned | exact |
| `exact_under_svs_given` | what that fit learned | exact |
| `exact_together` | a share and a variance, learned for all records together | exact |
| `exact_by_class` | the same, learned for SVs and others apart | exact |
| `exact`, the best | the true one | exact |

At the commit of these fits `one_density` stands for the package's default prior, `full`, too: on these traits both came out the same to five decimals
in r2. The default prior can give each class of variant its own density, but SVs aren't a class: a long deletion is in one class with all short ones
(`prior_sv_class` at 6337da87). In the default fits of these traits that converged, the classes' densities were tried and left off, and the annotations, of which
one is an SV's length, were never tried (`../prior_untried`).

## How it will be read

The gap is `exact` less `one_density`: in r2, and in what is held of the SVs that explain 3 to 30 times what one person's data can tell. What is held is
measured in the held-out people on the part of an SV that the other records don't predict, and each SV counts by the variance of that part. A part's
share is the piece of the gap that closes when it alone is made right. Errors are over the seeds. The shares are not added up: two parts can close the
same piece.

1. The part with the largest share is repaired first. If the next one is within two standard errors of the difference, both are named.
2. `exact_by_class` says whether there are too few SVs to learn from. If it closes at least half of what `svs_given` closes in 3 to 30, they are enough,
   and a fit could learn the SVs' prior.
3. A trait whose two chains differ by .005 or more in r2 is marked, and the table is given with and without it.

## What is expected

| Share of the gap | in r2 | held of the SVs, 3 to 30 |
|---|---|---|
| the true prior instead of the learned one | .75 (.5 to 1) | .8 (.5 to 1) |
| the exact posterior under the learned prior | .2 (0 to .4) | .15 (0 to .4) |
| the SVs' own prior given, the rest learned | .6 (.35 to .9) | .7 (.45 to 1) |
| the exact posterior, learning SVs and others apart | .7 (.4 to 1) | .75 (.4 to 1) |

The reason: among all records about one in 86 has an effect, among the SVs one in ten. A prior learned for all together therefore asks an SV for about
two nats more evidence than the true one does, which is what decides at medium strength and hardly matters at a high one.

**What was known before.** `exact` for all 32 traits, and `one_density` for 11 of them (seeds 0 to 10) at an earlier commit: that is where the gap comes
from. No other score of the table had been made for any of these traits.

## What this can't show

- Anything about traits where SVs are no more often causal than other records.
- What a real trait would gain. The signal here is about 60 times that of a real trait in this region, and the simulated people are mosaics of few
  haplotypes (`../ceilings` has what that does).

## How to run it

The experiment is finished, and `benchmarks/prior_study/medium_svs.py` has left main. The commit below has it, with the commands for the fits and the exact scores at its top. Its `shares`
gives the table above, and did so there:

    git checkout e4737871
    uv run python -c "
    from pathlib import Path
    from benchmarks.prior_study.ceiling_tables import read
    from benchmarks.prior_study.medium_svs import shares
    for line in shares(read(Path('benchmarks/results/error_profile/fits.tsv')), []):
        print(line['made_right'], *(line[name] for name in ('seeds', 'closed', 'closed_se', 'share', 'share_se')))"

