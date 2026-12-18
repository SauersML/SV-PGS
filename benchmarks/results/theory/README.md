# Can theory say beforehand what structural variants add to a score, at home and in other ancestries?

<!-- version -->
*Made with 52db1e10 (2026-12-16), the newest of 6 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** The first calculation couldn't. It said that a score trained in Europeans gains 1.9 times as much from structural variants (SVs, 50 bp or
more) in admixed Africans as in Europeans. In nine simulated traits it gains 0.63 times as much (95% range 0.10 to 1.17), so that was wrong. A second
calculation, made after this miss, was then right for five traits whose fits its author hadn't seen: a gain per share of the SVs' variance of 0.31 in
Europeans and 0.15 in admixed Africans, where the fits gave 0.31 (standard error 0.04) and 0.14 (0.05). For traits as weak as real ones a third
version was right at a heritability of 0.008 and wrong at 0.05, where it said 1.5 to 2.3 times what the fits gain. After the first miss, theory had
Europeans and admixed Africans in the right order wherever the training people were Europeans, and the size within a factor of 2.3.

## What was compared

The gain is the r2 of the score with the true genetic value, with the SVs less without them. Divided by the SVs' share of the genetic variance, it says how
much of what lies in SVs a score reaches only through their own genotypes.

- **The fits** are those of [`sv_gain`](../sv_gain/README.md) trained in 10,000 simulated Europeans: 10,000 records of 5 Mb of chromosome 22 with all 176 SVs, 5% of the trait explained by
  them. 10% of the SVs and 1% of the other records have an effect, and a causal SV's has 10 times the variance. Each trait was fitted with and without the SVs, with
  one prior for each class of variant (`full`, the default), one for all records (`one_density`) and the prior the effects were drawn from (`oracle`).
- **The predictions** are in `predicted.tsv`. `prediction` names the way it was made, `written` the time on 16 December 2026, `commit` the code that gives it, and `seen` what was known by then.
- **The score of each prediction** is in `summary.tsv`, made from the two by `benchmarks/theory_score.py`, which also has the rule.

## The first prediction: wrong

Gain per share with its standard error, seeds 0 to 8. Measured with one density, whose fits all converged:

| Scored in | By hand | Calculated from simulated family trees | Measured | Verdict on the calculation |
|---|---|---|---|---|
| Europeans | | 0.20 | 0.33 (0.07) | right |
| East Asians | | 0.37 | 0.23 (0.07) | right |
| Admixed Africans | | 0.38 | 0.21 (0.07) | wrong |
| South Asians | 0.3 | | 0.30 (0.08) | |
| Admixed Americans | 0.3 | | 0.31 (0.07) | |
| Admixed Africans over Europeans | 1.2 (0.9 to 1.6) | 1.9 (1.6 to 2.4) | 0.63 (0.10 to 1.17) | wrong |

**By the rule, the ratio of 1.9 was wrong, and the range by hand, 0.9 to 1.6, is not decided:** the measured range reaches into it, but the measured value lies below.
Europeans and East Asians count as right only because the measured errors are so wide. We don't take that as a success. The same fits with the default prior
decide less, as five of the nine traits converged both with and without the SVs.

Three things to know about the rule:

- **It was written down before the first fit was seen, but in a note outside this repository.** So were the predictions by hand. No commit shows that, and nobody can check it. For the
  calculation the code was committed on 16 December 2026 at 13:06, before the fits, and it gives the same numbers again.
- It didn't say what happens if the measured range touches one prediction and misses the other. That was settled after the numbers were seen.
- The range counted as right around the calculated ratio, 1.6 to 2.4, was chosen by judgement, because the simulated history of the populations isn't the real one.

## Why it was wrong

After the miss the calculation was made again for the same nine traits, from their genotypes and true effects and without any fit. `seen` says `these fits` for
these rows, and they get no verdict: they were made with the miss in mind, so agreement proves nothing.

| Version | Europeans | East Asians | Admixed Africans |
|---|---|---|---|
| `best sum`, as in the first prediction | 0.20 | 0.33 | 0.32 |
| `best sum, other weights counted` | 0.18 | 0.30 | 0.30 |
| `closest record` | 0.35 | 0.28 | 0.20 |
| `closest record, other weights counted` | 0.34 | 0.27 | 0.19 |
| `all neighbours, other weights counted` | 0.32 | 0.24 | 0.18 |
| `background`, made for weak signals | 0.39 | 0.27 | 0.23 |
| **The fits** | **0.33 (0.07)** | **0.23 (0.07)** | **0.21 (0.07)** |

**What the score without SVs can use in their place.** The first calculation gave it the best possible sum of all other records, as if that were known. A real score has to learn from the
trait which of the neighbours carries the effect, and 10,000 people don't suffice for that. Two things speak for this cause:

- Given the true prior, the fits gain 0.43 (0.09) in Europeans and 0.26 (0.08) in admixed Africans, where the first calculation says 0.27 and 0.37 for the same prior and traits. So it was the calculation that was off,
  not what the fits learned.
- It is the only change that turns the order of the groups around, and the version with it held on new traits, below.

Two other suspects matter little. Small weights on records without an effect had been left out, which hardly changes the gains. The calculation had assumed another set of SVs, which explains a part
of the miss in Europeans and none in Africans.

## The second prediction: seeds 9 to 13, unseen

All versions were written down for five more traits before their fits were known. Gain per share, one density:

| Version | Europeans | East Asians | Admixed Africans | South Asians | Admixed Americans |
|---|---|---|---|---|---|
| `best sum` | 0.22 | 0.27 | 0.21 | 0.28 | 0.27 |
| `best sum, other weights counted` | 0.20 | 0.24 | 0.19 | 0.26 | 0.25 |
| `closest record` | 0.36 | 0.20 | 0.16 | 0.24 | 0.29 |
| `closest record, other weights counted` | 0.33 | 0.17 | 0.15 | 0.21 | 0.26 |
| `all neighbours, other weights counted` | 0.31 | 0.16 | 0.15 | 0.20 | 0.25 |
| **The fits** | **0.31 (0.04)** | **0.25 (0.09)** | **0.14 (0.05)** | **0.23 (0.07)** | **0.25 (0.02)** |

Compared trait by trait:

- **`all neighbours`, the version named beforehand as the one that counts, is right in all five groups.** Two of these say little: in Europeans two standard errors are 0.14, just under the limit of 0.15, and in East Asians the
  fits gain 0.10 more than it says, with a standard error of 0.06.
- **`best sum` is wrong in admixed Africans:** 0.06 too high, with a paired standard error of 0.013. In Europeans it is 0.09 too low, which five traits don't decide.
- **`closest record` can't be told apart from `all neighbours`** on these traits.
- The first prediction, from simulated family trees, is wrong on these five in both groups: 0.20 and 0.38 against 0.31 and 0.14.

## The third prediction: traits as weak as real ones, with every record

All 72,508 records of the region, seeds 200 to 215, 10,000 people in training. The fits are in [`sv_gain_all_records`](../sv_gain_all_records/README.md). The version that counts was named before any of
them existed: `background`, which takes the many weak effects of the other records together and the SVs one by one on top. Gain per share with the true prior, compared trait by trait:

| Trained in, heritability | | Europeans | East Asians | Admixed Africans | South Asians | Admixed Americans |
|---|---|---|---|---|---|---|
| Europeans, 0.05 | `background` | 0.34 | 0.28 | 0.20 | 0.36 | 0.32 |
| | the fits | 0.15 (0.06) | 0.12 (0.06) | 0.10 (0.04) | 0.17 (0.07) | 0.15 (0.07) |
| | verdict | **wrong** | **wrong** | **wrong** | **wrong** | **wrong** |
| all groups, 0.05 | `background` | 0.32 | 0.38 | 0.32 | 0.37 | 0.37 |
| | the fits | 0.17 (0.04) | 0.22 (0.06) | 0.22 (0.04) | 0.25 (0.04) | 0.23 (0.04) |
| | verdict | **wrong** | **wrong** | **wrong** | **wrong** | **wrong** |
| all groups, 0.008 | `background` | 0.14 | 0.20 | 0.11 | 0.11 | 0.11 |
| | the fits | 0.10 (0.05) | 0.14 (0.06) | 0.09 (0.04) | 0.08 (0.05) | 0.08 (0.04) |
| | verdict | right | right | right | right | right |
| Europeans, 0.008 | `background` | 0.24 | 0.14 | 0.10 | 0.18 | 0.18 |
| | the fits | 0.19 (0.06) | 0.10 (0.05) | 0.08 (0.02) | 0.14 (0.04) | 0.14 (0.04) |
| | verdict | right | right | right | right | right |

- **At 0.05 it says 1.5 to 2.3 times too much, in every group and wherever the training people come from.** It spreads the other records' effects over all of them, where the true prior knows that few have one. So its score without SVs comes out too low, with an r2 of 0.40
  against 0.43 in Europeans, and what that score misses looks like a gain of the SVs. This was named as its weak spot beforehand.
- **At 0.008 it is right, but always on the high side:** by 0.02 to 0.06 in all five groups, wherever the training people come from.
- **With one density at 0.05** it is wrong in every group as well: it says 0.12 to 0.21, and the fits gain 0.02 to 0.06.
- **With one density at 0.008** the fits gain 0.001 to 0.003. It says 0.01 trained in all groups and 0.01 to 0.05 trained in Europeans. By the rule that counts as right, as the rule allows 0.05, but it says only that there is
  next to nothing to gain without a better prior.
- **What it is worth to know that few records have an effect:** 0.036 (0.008) in the r2 without SVs at 0.05, trained and scored in Europeans, 0.033 (0.006) trained and scored in all groups, and 0.012 (0.005) at 0.008, trained on all groups or on Europeans. That is the fits' r2 less the calculated one on the same traits.
- **`all neighbours`, which held above, isn't a way out.** At 0.05 it is right in all five groups trained in all groups, and in four of five trained in Europeans. But its r2 without SVs is only half of the fits', 0.22 against 0.43
  trained and scored in Europeans, so it gets the gain right beside a score that is far off. It takes all other causal records as known, one at a
  time, and here about 145 of them lie within reach of each other instead of 23.
- **Another author's calculation held at 0.05.** The exact posterior means in `sv_gain_all_records` give 0.17 in Europeans and 0.11 in admixed Africans. We had written before the fits that we expected it to be right there
  and `background` to be wrong. Trained in all groups it gives 0.25 for all people together, where the fits gain 0.21 (0.03). At 0.008 it gives 0.19 for all people together, where the fits gain 0.09 (0.04).

**The set trained in all groups at 0.05 came last.** By then this page already said that `background`'s 0.32 to 0.38 would be too high. That was so, but the prediction itself stays wrong.

`background` was written down twice: first as a mean over 24 other traits of the same recipe (`from other traits`, 17:38), then for these 16 traits with their own noise (18:02). The second counts.

**Weaker signals and 16,000 people**, from the first calculation, also stand in `predicted.tsv`. They share its fault, so we expect them to be wrong.

## A rule for other ancestries: what it got right and wrong

A second, separate piece of theory was written down on 16 December 2026 at 14:40, before any fit trained in Europeans was seen, again in a note outside this repository. It was
tested on ten traits (seeds 0 to 9) fitted with the true prior:

- **Wrong:** how well all other records together, with weights learned in Europeans, predict an SV in another group doesn't tell the gain there. It gave .83 per share in admixed Africans, where the fits
  gain .26, and .20 in Europeans, where they gain .45. This test counts how much the score's squared error falls; in r2 the fits gain .25 and .44.
- **Right:** SVs that nobody in training carries bring nothing (-.02, standard error .02). In admixed Africans they hold .55 of the SVs' variance.
- **Not decided:** a score learns the same share of an SV's own effect in every group. No group differs by more than two standard errors, but in admixed Africans two standard errors are .23, more than
  the .20 allowed beforehand.

The best possible score under the true prior, computed for 20 other traits of the same kind before these fits were seen, gains .38 per share in Europeans, .34 in East Asians, .23 in admixed Africans,
.36 in South Asians and .34 in admixed Americans. The fits with the true prior gain .44, .31, .25, .39 and .38. The traits aren't the same, so only the averages can be compared.

## What this can't show

- **How much SVs add in real people.** That also depends on how much of a trait's variance lies in SVs, which was chosen here.
- **Real admixture and real SVs:** people are mosaics of the 1000 Genomes haplotypes, with every SV read without error.
- **Few traits:** five decide little between versions that lie close together.

## Run it again

The scores, from the tables in this repository, in seconds:

    uv run python -m benchmarks.summarize

The predictions, on up to 16 cores. The first one was wrong, so its code is no longer in the main branch. It is kept at the tag `experiment/theory`:

    git checkout experiment/theory
    uv run --with stdpopsim==0.3.0 --with msprime==1.4.5 python -m benchmarks.sv_study_prediction --out trees --draws 60 --workers 12
    git checkout main

The others. `wide` and `full` are the two cohorts, with 10,000 and with all 72,508 records:

    uv run python -m benchmarks.sv_study_by_trait --cohort wide --tagging tagging.npz --seeds 0 1 2 3 4 5 6 7 8 --workers 4 --out traits-0-8
    uv run python -m benchmarks.sv_study_by_trait --cohort wide --tagging tagging.npz --seeds 9 10 11 12 13 --workers 4 --out traits-9-13
    uv run python -m benchmarks.sv_study_by_trait --cohort full --seeds $(seq 200 215) --trained EUR --heritability 0.05 --workers 8 --out full-EUR-0.05
    uv run python -m benchmarks.sv_study_by_trait --cohort full --draw 24 --trained EUR --heritability 0.05 --workers 8 --out other-EUR-0.05

The last two are repeated for `--trained all` and for `--heritability 0.008`. Then

    uv run python -m benchmarks.theory_score --trees trees --traits traits-0-8 traits-9-13 full-* other-*

The first command takes 19 minutes on 12 cores, the two on `wide` 8 minutes together, and each one on `full` 5 to 20 minutes and 28 GB on 16 cores. The cohorts and the traits are made by `benchmarks/prior_study`, and `tagging.npz`, which says how well its neighbours predict each SV, by `benchmarks/prior_study/tagging.py`;
[`sv_gain`](../sv_gain/README.md) has those commands.
