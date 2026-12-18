# Does a fit predict better when it returns the visited state with the best V?

<!-- version -->
*Made with ee4955a6 (2026-12-16), the newest of 2 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** Hardly any difference was found. r2 was the same in 21 of 22 traits and .0001 lower in the last, the only one where the two versions seem to have returned different states.
The rule was dropped for a simpler one that main has had since.

**Question.** The search for the prior maximizes V, the evidence with the penalties and their volumes. It can end below a state it has visited, and the fit then
goes back to that state. Which of two states is better was read from the ELBO, which a freer prior always raises. Is the fit better when a lower bound on V of each state decides?

**Compared.** `main` (`0387fa770`) goes back to the state with the highest ELBO wherever that is above the end's. `best V` (`ee4955a61`) compares the Laplace lower bound on V
of both states, each at its own penalty weights, and takes the higher. The two sets:

- **Strong LD:** 16 traits of 3,000 people and 1,800 records with strong LD, a tenth of the records causal, heritability .2 (`benchmarks/prior_study/strong_ld.py`, seeds 32 to 47).
- **Wide:** six traits of 10,000 people and 10,000 records, heritability .05 (the set `wide` of `benchmarks/prior_study`).

## What was found

r2 and slope are the same in all 16 traits with strong LD, and no fit went back to an earlier state. In the wide set:

| Trait | r2, main | r2, best V | Difference |
|---|---|---|---|
| annotated, seed 0 | .6273 | .6272 | -.0001 |
| binary 20, seed 0 | .1270 | .1270 | +.0000 |
| classes, seed 0 | .7050 | .7050 | +.0000 |
| classes, seed 1 | .5982 | .5982 | +.0000 |
| sparse, seed 0 | .5605 | .5605 | +.0000 |
| sv per record, seed 0 | .4600 | .4600 | +.0000 |

- **Annotated, seed 0, is the only pair that can differ by the rule.** A visited state had an ELBO .14 nats above the end's, but its bound on V was no higher (.005 above, within the
  tolerance of 1/128), so `best V` returned the end. `main` goes by the ELBO and must have returned the visited state; it didn't record that.
- **On classes, seed 1, both return an earlier state.** Its ELBO is .25 nats above the end's and its bound on V .05.
- **The rule and the search ask at different times.** In one strong-LD trait (seed 37) the first of the two searches, the one without annotations, had visited a state whose
  bound on V was 3.9 nats above its end. The rule was asked only after the second search, which had started from the lower end. So nothing changed, although the first search had lost something.
- **Two searches are compared by where they end, not by what they return.** A constructed trait showed it: one search visits -480.4 and ends at -495.9, another ends at
  -487.1, and the fit is -487.1. This holds for both versions here and needs a repair of its own.

Main has had a simpler rule since `7aca7c2c`: both states are compared less the penalty at the weights the search ended at. It needs no bound on V, and a state with a weight released
that the search ended without never wins. It wasn't fitted here.

## What this can't show

- Whether the state with the higher V predicts better: one pair returned different states, and there the two bounds on V were as good as equal.
- How often a larger fit ends below a state it visited.
- Yes/no traits with few cases: only one trait, with 20 % cases, is yes/no.

## The command

    git fetch origin tag experiment/prior_ends/ee4955a6
    git worktree add RULE ee4955a610798b2b87764b39912f8cb0989bcedd && git worktree add MAIN 0387fa770520492f04e86c5a7a3403bfbaec3bbc
    cd RULE    # or MAIN
    PYTHONPATH=$PWD uv run python -m benchmarks.prior_study.arms fit --cohort WIDE/chr22 --arm full --train 10000 --scenarios sparse --heritabilities 0.05 --seeds 0 --out OUT
    uv run --with msprime python benchmarks/prior_study/strong_ld.py search_end OUT --seeds 32 33 34 35

`WIDE/chr22` is the set `wide`; `../contest` has the command that makes it. Seven cores and 4.5 GB a fit of the wide set, 2 to 21 minutes; four cores and 25 to 101 seconds a fit with strong LD.
Three pairs of the wide set ran side by side, so their seconds are no comparison of speed.
