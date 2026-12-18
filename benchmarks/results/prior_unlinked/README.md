# How close does the learned prior come to the true one when no variants are in LD?

<!-- version -->
*Made with 627546ed (2026-12-16), the newest of 2 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** Within .013 in r2 once every penalty weight is tried, and within .017 before. Trying them raises r2 by .0043 (standard error .0008), from .6891 to
.6934, where the true prior reaches .7061: before, the fit used the annotation in 5 of 144 problems, and now in 90. The price is that 82 fits are certified
instead of 142, and that a fit takes 33 seconds instead of 5.

## What was compared

Without LD nothing but the search of the prior decides the score, and its r2 with the genetic value of new people is an exact formula. Each problem
has 600 records with one annotation. A share of them has an effect, whose log variance rises by `annotation_slope` per unit of the annotation, which runs
from -1 to 1; at slope 0 the annotation means nothing. Seeds 500 to 515 for each of nine scenarios.

| `method` | What it is |
|---|---|
| `the true prior` | the posterior means under the prior that drew the effects: no method can be expected to beat it |
| `one density, ...` | the fit of one density of effect sizes for all records |
| `annotated, ...` | the fit with the annotation, which starts from that one |
| `..., before` | the package at `ed5f4199` |
| `..., every weight tried` | the same, but a fit isn't certified before each of its penalty weights was tried (`627546ed`) |

Columns of this experiment: `annotation_slope` and `share`, the problem's own; `evidence`, the criterion at the end of the fit; and the logarithms of the two
penalty weights, `density_weight` and `annotation_weight`. `inf` means that the density is a Gaussian, or that the annotation isn't used. `heritability` and
`people` are empty: an estimate's precision, uniform on 100 to 800, takes their place. `slope` is that of the effects on the score, not the annotation's.

## What was found

What trying every weight adds to r2 of the annotated fit, with its standard error over 16 problems:

| Slope of the annotation | 5% not zero | 20% not zero | 100% not zero |
|---|---|---|---|
| 0 | -.0010 (.0018) | +.0001 (.0005) | .0000 (.0000) |
| 1 | -.0014 (.0023) | +.0044 (.0015) | +.0081 (.0007) |
| 2 | +.0028 (.0040) | +.0112 (.0024) | +.0142 (.0009) |

- **With few effects it doesn't help on average.** The changes there go both ways, from -.034 to +.030.
- **A lost certificate is no sign of a worse fit.** In the 60 fits that lose theirs the evidence is higher in all, and r2 changes by +.0077 (.0015): it rises
  in 53 and falls in 7, by .034 at most. Where both are certified it changes by +.0018 (.0006).
- **The density alone gains nothing.** Its fits stay the same in all but two of the 144 problems. Trying a weight only once can miss a better place for it.

## What it doesn't show

- Anything about LD, several classes of variants, or yes/no traits. In fits with LD the gain can be smaller or larger; `../prior_untried` measures that.
- That nothing was known beforehand. The same problems were fitted once before with another script, with the same result, and this page was written after that.

## Make it again

About 5 minutes for `before` and 10 for `every weight tried`, on 15 cores with less than 10 GB:

    git checkout ed5f4199 -- sv_pgs
    uv run python -m benchmarks.prior_study.unlinked --method before --commit $(git rev-parse ed5f4199) --slopes 0 1 2 --shares 0.05 0.2 1 --seeds 500 516 --workers 15
    git fetch origin tag experiment/prior_unlinked/627546ed && git checkout 627546ed -- sv_pgs
    uv run python -m benchmarks.prior_study.unlinked --method 'every weight tried' --commit $(git rev-parse 627546ed) --slopes 0 1 2 --shares 0.05 0.2 1 --seeds 500 516 --workers 15
    git checkout HEAD -- sv_pgs

All 720 rows were made again this way from the repository alone, and each came out the same but for its seconds (both tables are at commit 2b3c20bd).
