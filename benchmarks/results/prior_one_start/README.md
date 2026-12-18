# Does the search for the prior need three starts at every place of its penalty weights?

<!-- version -->
*Made with 396cccdb (2026-12-17), the newest of 4 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** Not without LD. From one start, where the search stands, 540 fits end with the same mean r2 to six decimals and take 510 s instead of 901. One
problem of 270 ends .1 nats lower in the evidence, with an r2 of .90703 instead of .90712. Weak yes/no traits with LD lose nothing either: four of them, from eight
seeds each, reach at least the r2 of the last version with three starts.

## What was compared

For each place of the penalty weights the fit finds the most likely prior. It did so three times: from where the search stood, from the flat density, and from
the best of a grid of log-normals. The starts were there to find a better maximum far away. `one start` keeps the first alone.

| `method` | What it is |
|---|---|
| `the true prior` | the posterior means under the prior that drew the effects: no method can be expected to beat it |
| `one density, ...` | the fit of one density of effect sizes for all records |
| `annotated, ...` | the fit with the annotation, which starts from that one |
| `..., three starts` | the package at `1d86522e` |
| `..., one start` | the same without the two others (`1bb5c991`) |

Each problem has 600 records with one annotation and no LD, so nothing but the search of the prior decides the score. `../prior_unlinked` describes the problems and the
columns. Here they are seeds 500 to 529 in each of nine scenarios. Each fit ran on one core, 16 at a time.

## What was found

| Fits | Mean r2, three starts | One start | Converged, three | One | Seconds, three | One |
|---|---|---|---|---|---|---|
| one density | .682597 | .682597 | 259 | 259 | 208 | 90 |
| annotated | .682914 | .682914 | 267 | 267 | 687 | 400 |

- **Every fit was made twice** with each version, in the order three, one, one, three. r2 came out the same; the seconds of the second time were 214 and 692
  against 95 and 435. The first 72 fits, during which the package is compiled, are left out.
- **The one problem that ends lower** is seed 520 with slope 2 and all records acting, both with and without the annotation.

## Weak yes/no traits, with LD

Do more seeds end without a score when the search has one start? Four draws of the setting `strong_ld_0.05_causal_h0.2_cases_0.05` of `benchmarks/correctness.py`: 600
records in strong LD, 5% of them causal, 1,000 people of whom about 50 are cases. Each was fitted from eight seeds, and r2 is that of the score with the true genetic value
in 500 new people. `weak_yes_no.tsv` has the 64 fits.

| Draw | r2 with three starts (`156b8488`), mean and range | r2 with one (`396cccdb`) | Median seconds, three | One |
|---|---|---|---|---|
| 1 | .054 (.040 to .066) | .109 (.108 to .111) | 13.1 | 17.8 |
| 3 | .497 (.496 to .498) | .500 (.499 to .501) | 9.9 | 17.5 |
| 4 | .414 (.414 to .414) | .414 (.414 to .414) | 16.7 | 18.0 |
| 6 | .053 (.053 to .053) | .055 (.055 to .055) | 7.4 | 14.2 |

- **No seed ends at an r2 of .01 or less**, with either version. That was the condition, set beforehand, for bringing the three starts back: more such seeds of draw 1 with one.
  On an earlier version with one start (`3afec6dd`) two of eight had ended at .0013.
- **How much the seed matters.** On draw 1 it moved a score by up to .76 of the scores' spread, now by .04; on draw 3 by .10, now by .02. On draw 4 it is slightly more: .21
  instead of .15. On draw 6 the older version's scores had next to no spread, 4e-9 against .06 now.
- **It is not the start alone.** More than 600 commits lie between the two versions, and the newer one averages over 12 to 22 solutions instead of 2. So this shows that
  today's fit doesn't lose these traits, not what one start does by itself, and the seconds say nothing about the starts.
- One of the 64 fits didn't converge: draw 4, seed 1, with three starts. The medians leave out seed 0, during which the package is compiled.

## What it doesn't show

- **Much about LD.** 28 simulated traits with LD were compared on an earlier version of the search: r2 was .0029 higher with one start on average, one trait lost
  .0004, and the 24 that aren't yes/no took a quarter of the evaluations. Their rows are not in this folder.
- **That three starts never help.** On that earlier version one of these problems lost more: with the annotation, seed 520 ended 106 nats lower and at an r2 of .907
  instead of .911, because the annotation stayed unused. Of forty small strange data sets, two yes/no traits with 5 cases and 1 case lost .062 and .026, while
  another fit no longer collapsed and gained .179.
- **What the evidence is worth.** It can come out far too high in fits with LD, which was being repaired when this was measured.

## Make it again

About 3 minutes for each version on 16 cores, with less than 10 GB:

    git checkout 1d86522e -- sv_pgs
    uv run python -m benchmarks.prior_study.unlinked --method 'three starts' --commit $(git rev-parse 1d86522e) --slopes 0 1 2 --shares 0.05 0.2 1 --seeds 500 530 --workers 16
    git fetch origin tag experiment/prior_one_start/1bb5c991 && git checkout 1bb5c991 -- sv_pgs
    uv run python -m benchmarks.prior_study.unlinked --method 'one start' --commit $(git rev-parse 1bb5c991) --slopes 0 1 2 --shares 0.05 0.2 1 --seeds 500 530 --workers 16
    git checkout HEAD -- sv_pgs

The weak yes/no traits, about 10 minutes on 8 cores:

    git fetch origin tag experiment/prior_one_start/15d1d87c && git checkout 15d1d87c
    for c in 156b8488 396cccdb; do mkdir -p OUT/$c && git archive $c sv_pgs tests benchmarks pyproject.toml | tar -x -C OUT/$c; done
    uv run python benchmarks/weak_yes_no_seeds.py all 4 8 $(realpath OUT)
