# Does a fit with a weak signal need a first stage with one variance for all effects?

<!-- version -->
*Made with 706add37 (2026-12-16), the newest of 12 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** It repairs one fault, and with a second start, as main had it on 16 December 2026, it costs nothing. In nine traits chosen for their hard fits, five end at a score of almost no size
without the stage; with the stage and a second start those come within .0004 of ridge's r2 or above it, and the other four lose nothing. In 24 fresh traits with a signal the two
together change r2 by +.0002 (standard error .0002), 21 fits converge instead of 19, and 1 instead of 2 ends at nothing where ridge finds a signal. The stage alone does harm: in 15 traits
that nobody chose it lowers r2 by .034 (standard error .030), and `sparse` seed 1 has no result with it.

**Question.** SV-PGS learns the distribution of the effects from the data. With 5,000 people and a heritability of .007 the data say little about it, and
many fits ended at "no effects". Does it help to learn one variance for all effects first, and the distributions from there?

**Compared.** First, nine traits chosen because their fits were hard, with the default prior, and one of them again with one density for all classes. Every version fits the same 10,000 records of the
same 5,000 people, a fixed draw from the 10,000 that the cohort has for training; 5,000 others are held out.
Second, the contest's ten scenarios with seeds 0 and 1, which nobody chose, on all 10,000 training people: `no_stage` against `stage` alone.
Third, the 27 fresh traits of [`convergence`](../convergence), on 10,000 people: `no_stage` against `stage_second_start`, both on main of 16 December.

| Method | What it does |
|---|---|
| `no_stage` | Starts at the densities of the classes. |
| `stage` | Learns one variance for all effects first, then the densities, then the annotations. |
| `stage_second_start` | As `stage`. Where that search ends without a certificate, the densities are also learned from their own start, and the better end stays. In main since ab7ae9c6. |
| `stage_goes_on` | As `stage`, and the first search doesn't end at a step that was only cut short. |
| `stage_keeps_weights`, `..._halved`, `no_stage_goes_on`, `stage_goes_on_keeps_weights` | The other changes to the search that were open that day, alone and together. |
| `ridge` | One Gaussian for all effects, its variance at the maximum of the exact likelihood. |

## What was found in the traits chosen for hard fits

r2 with the true genetic value; * marks a fit without a certificate:

| Trait, heritability, seed | `ridge` | `no_stage` | `stage` | `stage_second_start` | `stage_goes_on` |
|---|---|---|---|---|---|
| `infinitesimal`, .007, 1 | .1364 | .0057* | .1362 | .1362 | .1362 |
| `infinitesimal`, .007, 2 | .1603 | .0662* | .1599* | .1599* | .1575* |
| `infinitesimal`, .007, 4 | .0331 | .0095* | .0346 | .0346 | .0346 |
| `structured`, .007, 0 | .0313 | .0095* | .0318 | .0318 | .0318 |
| `annotated`, .007, 4 | .0111 | .0002* | .0112* | .0112* | .0112* |
| `sparse`, .007, 4 | .0502 | .0506 | .0508 | .0508 | .0508 |
| `sv_per_base`, .007, 1 | .0679 | .0855 | .0709* | .0855 | .0796* |
| `wrong`, .007, 3 | .0009 | .0004 | .0005 | .0005 | .0005 |
| `wrong`, .05, 1 | .1187 | .2202 | .2340* | .2202 | .2323* |

- **The five that ended at nothing** are the first five rows. The genetic variance in their posterior is below .000002, where .007 is true. So the fit is also sure
  of it: its 90% intervals hold the true genetic value in at most 0.2% of the people. With the stage they do in 53 to 70%, which is still far too few; ridge's do in 66 to 86%.
- **The stage alone loses in one trait** (`sv_per_base`), and in another it ends 6.6 nats lower (`wrong`, heritability .05). The second start repairs both.
- **`stage_goes_on`** brings nothing beyond the second start. The remaining changes give the same r2 as the version they were added to, but for
  `stage_goes_on_keeps_weights`: it ends .39 nats higher in `wrong` at .05 (r2 .226) and has .143 in `infinitesimal`, seed 2.
- **Time:** in the first four rows a fit takes 27 to 87 s with the stage and the second start, 151 to 364 s without. `annotated` takes longer with them, 340 s against 178.

## What was found in the traits that nobody chose

- In the 15 quantitative traits that both versions finished, r2 is .034 lower with the stage alone (standard error .030), and 7 fits are certified instead of 12.
- **A sixteenth has no result with the stage** within two hours, `sparse` seed 1. Without it: r2 .811 in 94 s. So the mean makes the stage look better than it was.
- The largest losses are `sparse` seed 0 (.689 to .299) and `sv_per_record` seed 0 (.451 to .240), the largest gain `infinitesimal` seed 0 (.387 to .450).
- **Yes/no traits:** in two of the four r2 falls to less than half (`binary_20` seed 0, .270 to .092; `binary_5` seed 0, .153 to .066). In main the stage is off for them.

## What was found in the 27 fresh traits

`stage_second_start` is main at `7ebc3d52`, `no_stage` the same fit with the stage switched off (`706add37`: one line; the packages differ besides in comments and in a
report that no fit uses), on one machine. The rule was set
before the fits: the stage earns its place if fewer traits end at nothing where ridge finds a signal, here and in the nine hard ones, and r2 isn't lower by more than two standard errors.

| 24 traits with a signal | `no_stage` | `stage_second_start` |
|---|---|---|
| Converged | 19 | 21 |
| Ended at nothing; of them ridge finds a signal | 3; 2 | 2; 1 |
| r2 less ridge's (standard error) | .161 (.039) | .161 (.039) |
| Seconds for all 27 on 4 cores; median | 6,293; 73 | 6,458; 81 |

- **It earns its place:** counted with the nine hard traits, 1 ends at nothing where ridge finds a signal, against 7 without the stage. r2 is the same (+.0002, standard error .0002).
- **What it saves are weak signals.** `wrong` .007 seed 5 ends with a slope of .39 instead of 5,491, though its r2 is only .010, as ridge's is. Like the five hard traits its bound on the evidence is
  higher with the stage, but only by .08 to .28 nats.
- **`annotated` .007 seed 5** ends at nothing with both. The evidence can't choose between its ends, so it stays open ([`convergence`](../convergence)).
- In `sparse` .05 seed 7 the two ends lie 12.7 nats apart, both certified, with r2 .803 and .802.

## What this can't show

- **How often a weak signal is saved.** The nine traits favour the stage, since most were chosen because `no_stage` had ended at nothing in them. In the fresh ones it is one trait of 24.
- **Other sizes.** All of it is with 5,000 or 10,000 people and 10,000 records.
- **That a certified end is the best one.** In every certified fit of the nine traits 14 or 21 of the prior's 21 penalty weights were never tried. In `wrong` at .05 that
  hides the end .39 nats higher.
- **What the search itself ends at in `wrong` at .05.** Its four uncertified fits (`stage`, `stage_halved`, `stage_goes_on`, `stage_keeps_weights`) went back to the visited place
  with the highest ELBO, without its penalty. That favours the freer prior, so their r2 of .232 to .234 may not be the search's own.

## Making it again

From a clean checkout, on Linux. The people are mosaics of public haplotypes (`benchmarks/prior_study/README.md`). They and their traits are made on the
main branch; the last command then fits one trait with one version:

    uv run --locked python -m benchmarks.prior_study.cohort small COHORT
    uv run --locked python -m benchmarks.prior_study.traits --cohort COHORT/small
    git fetch origin tag experiment/first_stage/fcd0115f && git checkout fcd0115f
    uv run --locked python -m benchmarks.prior_study.arms fit --cohort COHORT/small --arm full --train 5000 --scenarios infinitesimal --heritabilities 0.007 --seeds 1 --out OUT

The 27 fresh traits, first with main's package and then without the stage:

    git checkout 7ebc3d52
    uv run --locked python -m benchmarks.prior_study.convergence FOLDER --people 10000 --hours 1.5 --jobs 4
    git fetch origin tag experiment/first_stage/706add37 && git checkout 706add37 -- sv_pgs
    uv run --locked python -m benchmarks.prior_study.convergence FOLDER --people 10000 --hours 1.5 --jobs 4

`ridge` is `--arm exact_gaussian`, and a method that ends in `_one_density` is `--arm one_density`. A fit takes 26 to 509 s on 4 cores and less than 4 GB of memory. The traits that nobody chose were fitted by the contest's
command (`../contest`), without the stage at f614e62c and with it at 506a8515, on 8 cores. `no_stage_goes_on` is 5b690bb7 with the change that 41e4f98c makes. `evidence`, the criterion V at a fit's last end, was printed by a line added to the fit; the rest is in its `result.json`.
In `fits.tsv`, `converged` is the fit's certificate, and `posterior_variance` the genetic variance in its posterior.
