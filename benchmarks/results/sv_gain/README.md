# What do structural variants add to a score?

<!-- version -->
*Made with 13864218 (2026-12-16). Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Question.** Does a polygenic score get better when it sees structural variants (SVs) of 50 bp or more beside SNVs, indels and short
repeats? When does an SV help, and does it help more in ancestries the score wasn't trained on?

**What was compared.** The same simulated people, traits and noise, fitted with the SVs and without them, under three priors: the
package's default (`full`), one density for all records (`one_density`) and the prior the effects were drawn from (`oracle`). The
traits have a heritability of 0.05, 1% of the records are causal, and a causal SV has 10 times the variance of a causal SNV. In `sv_10`
1% of the SVs are causal, in `sv_10_often` 10%.

**Answer.** Yes, once a single SV is strong enough to be found: with 10,000 people and 10% of the SVs causal, which puts 57% of the
genetic variance into SVs, r2 with the true genetic value rises from 0.43 to 0.60, by 0.177 (standard error 0.021, 17 traits). Of what
only an SV carries the score recovers nearly all from 30 people x explained variance on, but 0.55 (0.09) from 10 to 30 and 0.20 (0.05)
from 3 to 10, where the best possible score gets 0.75 and 0.54 on the eight traits for which it is known. Trained on Europeans, the gain
per share of the genetic variance in SVs is smaller in admixed Africans than in Europeans, 0.18 against 0.32 (difference 0.14, standard
error 0.06, 14 traits).

**What it doesn't show.**
- One region of 5 Mb with one in seven of its records, but every SV. SVs lack neighbours there, so the gain most likely comes out too
  large. [`docs/when_svs_help.md`](../../../docs/when_svs_help.md) has the numbers.
- Whether annotations help. All 45 fits of `full` that converged never tried a weight for them (`note` in `fits.tsv`). The other 28 didn't
  converge. They are in every mean and marked. The answer rests on `one_density`, of whose 75 fits one didn't converge.

**Files.**
- `fits.tsv` has a row per fit and group of people scored, `svs.tsv` one per causal SV and group. Both come from the fits.
- `compare.tsv` says which fits are compared. `summary.tsv`, `recovered.tsv`, `groups.tsv` and
  `learned.tsv` are made from the others; the last one says whether what is learned of an SV holds in other ancestries.
- The columns are explained in `benchmarks/prior_study/sv_gain.py`.

**Again,** from a clean checkout of the commit in `fits.tsv`. `FITS` and `TAGS` are folders of your own. `COHORT` is the cohort `wide`: on
the main branch `uv run python -m benchmarks.prior_study.cohort wide FOLDER` makes it from the public files, in `FOLDER/wide`.

```
uv run python -m benchmarks.prior_study.traits --cohort COHORT --seeds 32 --scenarios sv_10 sv_10_often --heritabilities 0.05
uv run python -m benchmarks.prior_study.arms fit --cohort COHORT --arm one_density --measurement truth --train 10000 \
    --train-group all --scenarios sv_10_often --heritabilities 0.05 --seeds 3 --out FITS
```

The second command makes one fit, `trained all, seed 3, method one_density, variants all`. `--measurement without_svs` leaves the SVs out, and
every other row is the same command with its own values. Then the tables:

```
uv run python -m benchmarks.prior_study.tagging --cohort COHORT --vcf PANEL --ped PEDIGREE --out TAGS
uv run python -m benchmarks.prior_study.sv_gain --cohort COHORT --results FITS --tagging TAGS/tagging.npz --out benchmarks/results/sv_gain
```

**Time.** A fit took 1 to 57 minutes on 4 cores, half of them less than 4 minutes, and at most 5.7 GB of memory. All 168 took 19 hours
together, the tables 2 minutes. Sixteen fits made again with one thread in the matrix library instead of four moved r2 by at most
0.000005.
