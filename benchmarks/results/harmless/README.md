# What must not change a score, and does it?

<!-- version -->
*Made with f948bbdf (2026-12-17), the newest of 2 versions here.*
<!-- /version -->

**Question.** Does a score stay the same when the data are written down differently, and nothing about the trait has changed?

**Answer.** Yes, up to the chance in the fit itself. A measured trait's law is learned from draws. Six changes leave the draws as they are, and in 64 of 64 traits no score moves at all:
fitting again, one thread, saving and loading, records that don't vary, another trait beside it, the trait twice. Everything else sends the draws another way, even a last digit. Then a
person's score moves about as far as with another seed: .12 of its posterior standard deviation for the person it moves most, in the median trait, and .55 at the most. A yes/no trait's
prior is searched for without draws; where the search converged, 171 of 171 such comparisons stay within 1e-4 of the scores' spread. Records given twice are different: every copy gets an
effect of its own, which costs a measured trait .005 in r2 on average.

**Compared.** Data made up as in [correctness](../correctness/README.md): 1,000 people in training and 500 to score, 600 records in blocks of 10, with no LD or strong LD. Measured traits: every
record causal or one in twenty, heritability .05 or .2, eight new traits of each of the eight settings, fitted with f948bbdf. Yes/no traits: strong LD, heritability .2, 30% or 5%
cases, ten traits of each of four settings, fitted with ecf34d31. The public fit runs once on each trait as it is, and once after every change. "Converged" means that the search for the prior ended by its
own criterion. All 64 measured fits did.

| `kind` | The rule, for the largest change of any of the 500 scores |
|---|---|
| `rounding` | at most 1e-4 of the scores' spread. The fit does the same arithmetic, perhaps in another order |
| `redrawn` | at most half a posterior standard deviation of that person. The likelihood is the same and the draws are others; another seed moves nobody by more in these 64 traits |
| `bounded` | at most .18 posterior standard deviations. The search may end at another state, but it certifies that it stopped within 1/128 nat of its optimum, and two such states are at most sqrt(2 x 2/128) apart |
| `measured` | none. The change says something about the trait; how far the scores move is the result |
| `wrong` | must break the rules, or the comparison notices nothing |

## Measured traits

The median and largest change are in posterior standard deviations of the person who moves most.

| Change | kind | holds | median | largest | largest, of the scores' spread | change of r2 |
|---|---|---|---|---|---|---|
| again | `rounding` | 64 of 64 | 0 | 0 | 0 | +0.0000 |
| saved and loaded | `rounding` | 64 of 64 | 0 | 0 | 0 | +0.0000 |
| one thread | `rounding` | 64 of 64 | 0 | 0 | 0 | +0.0000 |
| the last digit of the trait | `redrawn` | 64 of 64 | 4.7e-07 | 0.09 | 0.06 | +0.0001 |
| people in another order | `redrawn` | 64 of 64 | 3e-06 | 0.25 | 0.26 | +0.0001 |
| the other allele counted | `redrawn` | 63 of 64 | 0.11 | 0.55 | 0.93 | -0.0006 |
| other units | `redrawn` | 64 of 64 | 0.0014 | 0.23 | 0.95 | +0.0002 |
| covariates in other units, and twice | `redrawn` | 64 of 64 | 5.6e-07 | 0.16 | 0.15 | +0.0000 |
| records that don't vary | `rounding` | 64 of 64 | 0 | 0 | 0 | +0.0000 |
| records in another order | `redrawn` | 63 of 64 | 0.12 | 0.51 | 2.59 | +0.0002 |
| another seed | `redrawn` | 64 of 64 | 0.12 | 0.50 | 1.51 | +0.0020 |
| beside a trait of noise | `rounding` | 64 of 64 | 0 | 0 | 0 | +0.0000 |
| twice in a group | `rounding` | 64 of 64 | 0 | 0 | 0 | +0.0000 |
| exact copies of records | `measured` | no rule | 0.26 | 0.57 | 2.07 | -0.0049 |
| near copies of records | `measured` | no rule | 0.28 | 1.18 | 2.87 | -0.0056 |
| records of noise | `measured` | no rule | 0.45 | 1.99 | 2.44 | -0.0090 |
| the trait given to other people | `measured` | no rule | 2.71 | 9.59 | 49 | -0.4010 |
| the trait's sign lost | `wrong` | must not | 4.64 | 19 | 11 | -0.8109 |

- **The rule was written before the numbers,** after eight other traits had shown which changes keep the draws: a change belongs to `redrawn` if its median is at most 1.5 times another
  seed's, and the limit is the largest change by another seed, .499, rounded up to the next .05. The other allele (.92 times) and the records' order (1.06 times) come closest; the rest
  are near 0. Both go past the limit in the same one trait of 64, by .05 and .01.
- **Without LD a last digit mostly stays a last digit,** and with strong LD it can grow to a tenth of a standard deviation: there the draws move between records that tell nearly the same.
- **Copies.** An exact copy moves the scores as much as a near one, about twice as far as another seed. Copies double the variance that the prior gives to a site.
- **More records of noise,** a tenth of all, cost .009 in r2.

## Yes/no traits

The median and largest change are of the scores' spread for `rounding`, and in posterior standard deviations of the person for the rest.

| Change | kind | converged: holds | median | largest | one or both did not: holds | median | largest |
|---|---|---|---|---|---|---|---|
| again | `rounding` | 19 of 19 | 0 | 0 | 21 of 21 | 0 | 0 |
| saved and loaded | `rounding` | 19 of 19 | 0 | 0 | 21 of 21 | 0 | 0 |
| one thread | `rounding` | 19 of 19 | 0 | 0 | 21 of 21 | 0 | 0 |
| the last digit of the trait | `rounding` | 19 of 19 | 7.7e-13 | 1.2e-05 | 18 of 21 | 2.6e-12 | 0.0076 |
| people in another order | `rounding` | 19 of 19 | 6.2e-13 | 2.4e-05 | 18 of 21 | 3.2e-12 | 0.25 |
| the other allele counted | `rounding` | 19 of 19 | 3.2e-09 | 2.4e-05 | 19 of 21 | 3e-08 | 0.0071 |
| other units | `rounding` | 19 of 19 | 6.7e-13 | 2.3e-05 | 17 of 21 | 1.3e-12 | 0.0053 |
| covariates in other units, and twice | `rounding` | 19 of 19 | 1.3e-12 | 8.3e-06 | 19 of 21 | 5.6e-12 | 0.0063 |
| records that don't vary | `rounding` | 19 of 19 | 0 | 0 | 21 of 21 | 0 | 0 |
| records in another order | `bounded` | 18 of 18 | 0.00067 | 0.17 | 19 of 22 | 0.00057 | 3.47 |
| another seed | `bounded` | 18 of 19 | 4.9e-09 | 0.20 | 20 of 21 | 8.9e-05 | 0.21 |
| beside a trait of noise | `bounded` | 19 of 19 | 3.4e-13 | 2.4e-10 | 21 of 21 | 2.5e-12 | 0.0056 |
| twice in a group | `bounded` | 19 of 19 | 3.4e-13 | 2.4e-10 | 21 of 21 | 2.5e-12 | 0.0056 |
| exact copies of records | `bounded` | 13 of 16 | 0.13 | 0.73 | 20 of 24 | 0.12 | 1.09 |
| near copies of records | `measured` | no rule | 0.12 | 0.93 | no rule | 0.16 | 2.87 |
| records of noise | `measured` | no rule | 0.21 | 0.96 | no rule | 0.32 | 24 |
| the trait given to other people | `measured` | no rule | 2.31 | 27000 | no rule | 2.41 | 4.95 |
| the trait's sign lost | `wrong` | must not | 3.96 | 9.04 | must not | 5.19 | 9.87 |

In two traits that did not converge another order of the records loses far more than any rule allows: r2 goes from .397 to 0 and from .641 to .499.

| Column of `changes.tsv` | |
|---|---|
| `commit` | the version of the package that made the row |
| `largest_of_spread`, `root_mean_square_of_spread` | the change of the 500 scores over their standard deviation |
| `largest_in_deviations` | the largest change of a person's score over its posterior standard deviation |
| `holds` | whether the rule of its `kind` holds |
| `spread_changed` | the scores' standard deviation after the change over the one before |
| `r2`, `r2_changed` | the accuracy against the true genetic values, before and after |
| `converged`, `converged_changed` | whether each of the two fits says it converged |

One record, records without LD, and few records with LD have exact answers in `tests/test_exact_posterior.py`, against sums over the whole prior and long
Gibbs runs. They are not repeated here. `tests/test_unchanged_scores.py` asks one trait of each kind.

**Again:** `uv run python benchmarks/harmless.py OUT --draws 0 10 --at-once 8`; the measured traits here are draws 1300 to 1307 of the eight settings without cases.
