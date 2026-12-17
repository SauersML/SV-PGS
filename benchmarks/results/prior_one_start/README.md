# Does the search for the prior need three starts at every place of its penalty weights?

**Answer.** Not without LD. From one start, where the search stands, 540 fits end with the same mean r2 to six decimals and take 510 s instead of 901. One
problem of 270 ends .1 nats lower in the evidence, with an r2 of .90703 instead of .90712.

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

## What it doesn't show

- **Anything about LD.** 28 simulated traits with LD were compared on an earlier version of the search: r2 was .0029 higher with one start on average, one trait lost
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
