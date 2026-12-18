# Does the search for the prior find more when it looks along each penalty weight's whole range?

<!-- version -->
*Made with 57d7bfb4 (2026-12-16), the newest of 2 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** A little, at six times the cost. On two traits the criterion V rose by .23 nats in one and fell by .18 in the other, while the search
took 2,483 s instead of 402 and 1,942 s instead of 308. Neither fit that searched the whole range ended within its limit, so there is no r2 for
them, and this search does not go into the package.

**Question.** Each part of the prior beyond one common density has a penalty weight, and a fit begins with all of them at infinity, that is, switched
off. To see whether one should be released, the search tries it once, in the middle of its range. V can have its better place elsewhere in that
range. Does looking everywhere find releases that one place misses, and what does it cost?

**Compared.** The same search twice: with one place for each weight (`ff8ccc4db`, `one place`), and with every basin of V along the weight's range
(`57d7bfb4b`, `whole range`). Two traits, sparse and annotated, seed 0, heritability 0.05: the set `wide` of
`benchmarks/prior_study`, 10,000 people in training, 10,000 records, 16 penalty weights in the annotated search. The two versions ran one after the other on the same seven processors.

## What was found

The first pass over both stages, without and then with annotations. "Places" are values of a weight that were tried, "climbs" the
searches over the remaining weights that this took.

| Trait | Search | V at its end | Certified | Places | Climbs | Seconds |
|---|---|---|---|---|---|---|
| sparse | one place | -13970.8564 | yes | 88 | 240 | 402 |
| sparse | whole range | -13970.6287 | no | 516 | 1,835 | 2,483 |
| annotated | one place | -13983.5825 | no | 153 | 309 | 308 |
| annotated | whole range | -13983.7592 | no | 613 | 1,954 | 1,942 |

- **The gain on sparse came before any annotation was tried.** The search without annotations released one weight of the density, worth .228 nats, and took
  144 s for it instead of 27. The annotated search then tried 421 more places for 2,339 s and added nothing.
- **More places did not mean a higher V.** On annotated the search along the range ended .177 nats lower: it took other releases first.
- **It gives certificates away.** On sparse the search for one place was certified. The other one was not: at one of its places the quadratic
  model of the evidence is not finite.
- r2 is known for `one place` only: .5247 on sparse and .6277 on annotated. The fit of sparse returned an earlier state than the one its search had ended
  at, a fault that is described in `../prior_loops`, so its r2 is not that of the search. For annotated this was not recorded.

## What stays open

One place in the middle is not always enough. In a separate check with 600 independent effects, two of the traits gained 5.2 and 6.2 nats and .023 and
.018 in r2 when a weight of the density was released near one end of its range. A narrower version was not tried: only the weights of the density, only in the
search without annotations, and only at places where the quadratic model at the closed weight promises a gain. It needs a tighter error bound for V first.

## What this can't show

- Whether the higher V on sparse predicts better.
- Anything about more than one seed of a trait, larger data or yes/no traits.

## The command

`fits.tsv` has one row for each fit, `searches.tsv` one for each search inside it; a fit repeats its searches on a finer lattice. The counts come from two
scripts that wrap a fit. They are on a commit of their own, beside the search along the range:

    git fetch origin tag experiment/prior_range/c3c67b92
    git worktree add RANGE c3c67b92 && git worktree add PLACE ff8ccc4db
    cd RANGE    # or PLACE
    PYTHONPATH=$PWD uv run python RANGE/benchmarks/prior_range/count_scan.py fit --cohort WIDE/chr22 --arm full --train 10000 --scenarios sparse \
        --heritabilities 0.05 --seeds 0 --band --out OUT

`WIDE/chr22` is the set `wide`; `../contest` has the command that makes it. Seven cores, 4.3 GB; a fit takes 15 minutes with one place, and with the whole range it was stopped after 65.
