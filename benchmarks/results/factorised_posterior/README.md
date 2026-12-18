# Where does a fit that knows the true prior lose against the exact posterior when many variants act?

<!-- version -->
*Made with d3ac9a76 (2026-12-17), the newest of 2 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** In its approximation, which treats the variants' effects as independent given the data (mean field). On ten evolved traits the exact posterior's r2 is .025 (standard error .011)
above the fit's, and a mean-field calculation outside the package, given the true noise, lands where the fit does, .003 (.003) below it. The traits were picked, so .025 is not the size for other traits.

**Question.** In [`exact_posterior`](../exact_posterior/README.md) mean field lost hardly anything, with a weak signal. In [`evolved_traits`](../evolved_traits/README.md) the fit with the true prior stays below the exact
posterior on several traits on which many variants act. Is that the approximation, the search for solutions, the number of solutions, or the noise, which the fit has to estimate?

**What is compared.** Ten traits `many` of `evolved_traits`: six on which the loss had been noticed, the two with the largest known loss (`weak_4`, `middle_2`) and two without one (`middle_9`, `harsh_27`); 10,000 people to train and about 10,000 records in 2 Mb each, r2 with the true genetic value in the people outside. The prior and the noise are the true ones, and everything
is computed from the products of all records at once.

- `exact`: Gibbs sampling, 8 chains of 1,500 sweeps, in the program `factorised` 4 of 1,000. Four of the eight chains alone differ from all by at most .0014 in r2.
- `factorised`: solutions of mean field from random orders of the records, and averages of them by their evidence, as a whole or with weights for each stretch of records ("places"), as the package does.
- `stretches`: every stretch of neighbouring records has its exact posterior, given the *means* of all others. It is also "exact inside stretches" in the program `factorised`.
- The package's fit is the row with the prior `true` at 6e4ae5e7 in `evolved_traits/scores.tsv`.

| r2 | Package | Mean field, 16 solutions with places | Exact | Stretches of 512, 5 rounds | of 1,024, 5 rounds | of 1,024, 20 rounds |
|---|---|---|---|---|---|---|
| `weak_4` | .308 | .307 | .379 | .374 | .377 | .379 |
| `middle_2` | .349 | .342 | .414 | .381 | .392 | .392 |
| `weak_2` | .736 | .733 | .740 | .696 | .739 | .740 |
| `weak_20` | .508 | .484 | .562 | .565 | .571 | .566 |
| `middle_0` | .289 | .292 | .321 | .331 | .324 | .318 |
| `middle_19` | .449 | .455 | .471 | .460 | .471 | .471 |
| `strong_18` | .314 | .313 | .345 | .356 | .345 | .344 |
| `strong_21` | .395 | .384 | .415 | .392 | .411 | .405 |
| `middle_9` | .636 | .639 | .598 | .605 | .595 | .598 |
| `harsh_27` | .343 | .345 | .335 | .338 | .335 | .337 |
| **mean** | .433 | .429 | .458 | .450 | .456 | .455 |

`ways.tsv` has every way, with its distance from the exact means, |X (m - m_exact)|^2 / noise in the people in training (`from_exact`), and its correlation with the exact score outside (`with_exact`).

- **It isn't the search.** On `weak_20` and `harsh_27` mean field was also started from the exact means. It ends in the solution that is the highest of 64 from random orders.
- **More solutions don't mend it.** On `weak_20` the averages of 16 have an r2 of .484 to .506, those of 64 one of .488 to .502, and the exact posterior .563.
- **Why there:** in `weak_20`, with each acting record weighted by its part of the trait, half of the weight is on records with 11 or more near copies (r2 above .8) and with another acting record at an r2 of .84 or more. Mean field settles on one of them.
- **The exact posterior isn't above the fit on every trait.** It is .038 below on `middle_9` and .008 on `harsh_27`. A posterior mean is the best guess on average over traits, not on each.

**Can the other stretches be held at their means?** Then all chains of a sampler could share one residual. The rule, written before the ten traits were read: with stretches of 1,024 and at most 5 rounds r2 is on average within .002 of the
exact one, and no trait loses more than .010. It was missed: -.0022 (.0024) on average, and -.022 on `middle_2`, which 20 rounds don't mend. With 512, `weak_2` loses .045 after 5 rounds and .001 after 20. So the chains need a residual each.

**Expected before the runs, and wrong:** that stretches would come within .001 on average with a worst trait of .006, and that expectation propagation would win the loss back. It didn't converge in 80 rounds (`ep`), so nothing is said about it.

**What this doesn't show.** How much the approximation costs in general, since the traits were picked. Whether the intervals stay right when the other stretches are held at their means. Anything about a learned prior, or about 100,000 people.
Of fifteen traits chosen, five weren't run, because their regions had no products yet.

**Command.** The scripts are not in the main branch. The commit d3ac9a76 holds them, at the tag `experiment/factorised_posterior/d3ac9a76`. `GENOMES` are the regions of `evolved_traits`:

    git checkout experiment/factorised_posterior/d3ac9a76
    uv run python -m benchmarks.evolved_traits law_cohort --genomes GENOMES --region weak_20 --out LAWS
    uv run python -m benchmarks.factorised LAWS/weak_20 weak_20_many weak_20.npz
    uv run python -m benchmarks.stretches OUT LAWS/weak_20=weak_20_many LAWS/weak_4=weak_4_many

On 8 cores the first program takes 2 to 4 minutes a trait, and 8 to 20 more for expectation propagation, with 4 GB; the second takes 1 to 3 minutes a trait with 2 GB.
