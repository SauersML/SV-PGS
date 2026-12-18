# Do weights at each place of the genome, with 16 orders instead of 64, make whole fits better?

<!-- version -->
*Made with 21cb42d0 (2026-12-17), the newest of 6 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** On one simulated trait of 100,000 people and 100,000 records yes: r2 .4380 with 16 orders beside .4271 with 64 orders and one weight for each solution, one run each.
On 240 small problems it makes no difference, -.0002 (standard error .0002), so the smaller number of orders costs nothing there. In regions with very many linked records, two of six
fits lost .004 and .008 until each place was weighed beside the average elsewhere; since then none of the six loses more than .0022.

## The question

[The study before this one](../place_weights/README.md) had a known prior and only averaged. Here the package learns the prior, finds its own solutions and cuts the genome itself, into
stretches of 512 records that join where one set of weights explains the trait better. Does the gain survive, and are 16 random orders enough?

## The small problems

The 12 settings of [the study of intervals](../correctness/README.md), draws 0 to 19 of each: 1,000 people in training, 600 records, without LD or with strong LD, every record causal or one in
twenty, quantitative and yes/no traits. Every row is in `fits.tsv`. `by itself` weighs a place as if every other place had the first solution. `beside the others` is what the package does: a
place is weighed beside the average elsewhere.

| r2, all 240 | less | difference (standard error) |
|---|---|---|
| beside the others, 16 orders | one weight, 64 orders, same main | -.0002 (.0002) |
| by itself, 8 orders | one weight, 64 orders | -.0008 (.0003) |
| by itself, 16 orders | one weight, 64 orders | -.0002 (.0002) |
| by itself, 64 orders | one weight, 64 orders | +.0002 (.0001) |
| by itself, 8 orders | by itself, 64 orders | -.0010 (.0003) |
| by itself, 16 orders | by itself, 64 orders | -.0004 (.0002) |

All of the loss with 8 orders lies in strong LD. That is why the package tries 16.

## Regions with many linked records

Simulated regions of 2 Mb with about 10,000 records. `given` is the fit with the prior the effects were drawn from, `learned` the package. The same fit's solutions, averaged in two ways:

| r2 | 64 orders: places | one weight | 16 orders: places | one weight |
|---|---|---|---|---|
| middle 21, given | .6626 | .6620 | .6625 | .6610 |
| middle 0, given | .2884 | .2894 | .2890 | .2895 |
| middle 4, given | .1932 | .1954 | .1959 | .1957 |
| strong 6, given | .1266 | .1260 | .1267 | .1260 |
| middle 21, learned | .6655 | .6660 | .6635 | .6645 |
| middle 0, learned | .2577 | .2579 | .2583 | .2585 |

With every place weighed by itself, the first two were .6546 and .2852 with 64 orders: a signal that linkage shares between two places counted in both.

## 100,000 people and 100,000 records

One quantitative trait. These fits aren't in `fits.tsv`, because they come from one run each and from different days' commits.

| | r2 | seconds | peak, GB |
|---|---|---|---|
| places, 16 orders (442f4527) | .4380 | 273 | 7.2 |
| one weight, 64 orders (17da1483) | .4271 | 312 | 10.6 |

An earlier pair, with every place weighed by itself, gave .4435 beside .4227. None of these fits counts as converged, because some of the prior's weights were never tried.

## How much is left to chance

Four separate sets of 16 orders, on 16 fits of the dense regions. Between the sets, the scores of people outside training differ by .02 to .25 of the scores' own standard deviation, in
the median by .08; in one fit all orders end at the same solution. An estimate of this from a single fit's own orders was tried in two forms. Leaving out one order at a time gave up to
three times too little. Comparing halves of the orders was mostly right within a factor of two, but only for people outside training, whom the fit doesn't have. So the package doesn't
report it.

## What this doesn't show

- Nothing about log loss or the area under the curve for yes/no traits; only r2 was measured, with 5% and 30% cases.
- The 100,000 people are one trait. Where the gain comes from, and how large it is for other traits, isn't known.

## The command

    uv run python benchmarks/correctness.py fits OUT --methods main=70898675 sixteen=21cb42d0 --draws 0 20 --at-once 16

It takes 16 cores, 64 GB and about 40 minutes for two methods. The rows with every place by itself come from e65bb3d7 (8 orders), 420cfaf3 (16) and 0062cba5 (64), beside 757d4df4.
