# Do yes/no scores get better if no solve ends before a look beyond its end?

<!-- version -->
*Made with f7c632fd (2026-12-17).*
<!-- /version -->

**Answer.** No. With the look, r2 changed by -.0002 (standard error .0005) over 234 yes/no traits, and in none of the four settings did it rise by more than
its standard error. The fits took 1.7% more processor time. So the look was taken out.

**The question.** A solve for the effects ends when its last two gains promise little more. Among near copies the gains can shrink before they grow again, so a
solve can end with several nats left. The look checked this before each end: for every piece of linked records whose law is wider than its data alone allow, it
tried the directions in which the objective curves downward, and Newton's step. If that found more than the tolerance, the solve went on from there.

**Compared.** Whole fits of the package with the look and without it, on the same people, records and traits, both in one process and in turn. 1,000 people in
training and 500 to score, 600 records in blocks of ten with strong LD, yes/no traits of heritability .2 on the scale of the log odds. One record in twenty acts or
all do; 30% or 5% of the people are cases. The simulation is the one of [`correctness`](../correctness).

**The bar, set before the run:** a higher mean r2 where one record in twenty acts, and a lower one nowhere.

| Acting | Cases | Traits | r2 without | Change with the look (standard error) | Processor time | Times it went on, of all looks |
|---|---|---|---|---|---|---|
| 1 in 20 | 30% | 59 | .6453 | -.0006 (.0011) | +5.4% | 369 of 9,271 |
| all | 30% | 59 | .6008 | -.0014 (.0011) | +.7% | 131 of 7,939 |
| 1 in 20 | 5% | 56 | .3632 | +.0014 (.0015) | +1.1% | 56 of 9,245 |
| all | 5% | 60 | .3463 | -.0001 (.0000) | +1.6% | 13 of 8,930 |

- **It does find ways on, but they don't lead to better scores.** 66 of the 234 traits got another score. In 9 of them r2 rose by more than .001 and in 13 it
  fell by more. The largest changes were +.082 and -.065.
- **The rise at 5% cases is one trait.** Without the one that gained .082, the mean change there is -.0001.
- **It didn't help fits to settle:** 10 of 234 converged without it and 8 with it.
- The intervals of the scores hold as many people as before, 76%.

## What it does not show

- Anything about measured traits. Their prior is learned from samples since 3148e3c1, without these solves.
- Whether single solves end too early. They do now and then, as the last column shows. It says that whole fits don't gain from repairing it.
- Anything about real genotypes, or about more people or records.

The run made 240 pairs. Six have no readable row in its log and are left out; the run's own sums over all 240 differ from the table by .0001 at most.

`people_variance` is the share of people whose true value lies in the score's 90% interval. `sweeps`, `solves`, `looks` and `went_on` count what a fit did, and
`cpu_seconds` is its processor time with that of the processes it started. The type of processor wasn't written down.

## To run it again

The look and this script are not in main any more. The tag holds the script on top of f7c632fd, which made the fits. It takes about half an hour on 16
processors, with less than 1 GB for each of the 16 processes.

    git fetch origin tag experiment/look_beyond/472f826c
    git checkout 472f826c
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
    uv run --locked python benchmarks/look_beyond.py . 16 100 160 strong_ld_0.05_causal_h0.2_cases_0.3 strong_ld_1_causal_h0.2_cases_0.3 \
        strong_ld_0.05_causal_h0.2_cases_0.05 strong_ld_1_causal_h0.2_cases_0.05 2> fits.log
