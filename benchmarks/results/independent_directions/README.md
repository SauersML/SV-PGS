# How many of the prior's directions have a response of their own?

**Answer.** About a fifth: of 810 directions, 152 (a weak quantitative trait) and 154 (a yes/no trait with 10% cases) give the whole curvature matrix as exactly as
all 810 do. That takes .39 and .38 of the time, not the third or less it was meant to take, so the fit doesn't do it. These are two fits of one simulated cohort.

**Question.** When a fit opens a closed penalty weight, it asks how the posterior responds to every direction of the prior's coefficients, and each direction
costs a solve with the genotypes. Directions that do nearly the same to all records could share one solve. How many are left then, and is it faster?

**Compared.** The first complete curvature matrix of a fit, in the state the fit had reached, for 30,000 people and 99,537 records. One way solves for every direction
by itself, as the fit does. The other takes what each direction does to every record's mean and variance, in units of the posterior's own spread, brings each
direction to length one, and solves for the leading singular vectors instead, down to a share of the largest singular value. Both are measured against all
directions solved to a relative 1e-9. An error is the largest difference of an entry over the root of its two diagonal entries.

| Singular values above | Kept, quantitative | Largest error | Kept, yes/no | Largest error |
|---|---|---|---|---|
| all directions | 810 | 3.3e-6 | 810 | 2.0e-7 |
| 1e-7 | 152 | 1.3e-6 | 154 | 5.3e-8 |
| 1e-6 | 142 | 6.1e-6 | 144 | 3.4e-7 |
| 1e-5 | 124 | 6.0e-5 | 129 | 1.0e-5 |
| 1e-4 | 102 | 9.6e-4 | 107 | 1.7e-5 |
| 1e-3 | 79 | .0062 | 84 | 8.5e-4 |
| 1e-2 | 54 | .037 | 59 | .0039 |

All of these are solved to 8.3e-6, the accuracy the fit asked for. `matrices.tsv` has every run with its seconds, also those solved to 1e-2 only.

## How it was judged

Before the runs, the shared way was to go into the fit if it needed at most a quarter of the directions, made no larger error, and took at most a third of the
time, in both traits. It met the first two and missed the third: 51.6 s against 104.0 and 159.7 s, and 32.8 s against 87.0 and 85.5 s. The quantitative trait's
share is uncertain, .32 or .50 by one run or the other. The yes/no trait's is .38 by both.

Fewer directions save less time than their number suggests. A likely reason is that all directions in one solve share its passes over the genotypes, but
that wasn't measured here.

## What this can't show

- How the count changes with other traits, more people or more classes of variants. Both fits have the same genotypes.
- Whether an error of a percent is good enough to decide which weights to open. That needs whole fits.
- The time on a graphics card.
- The time of the solver that came later. These fits used the package of 74997bf1.

The two times for all directions of the quantitative trait, 104.0 and 159.7 s, are the same calculation at the start and near the end of one run. Differences in
seconds smaller than that mean nothing.

## Making it again

    git fetch origin tag experiment/independent_directions/7b9be1a0 && git checkout experiment/independent_directions/7b9be1a0
    export NUMBA_NUM_THREADS=15 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    uv run --with msprime==1.4.5 python -m benchmarks.independent_directions WORK quantitative
    uv run --with msprime==1.4.5 python -m benchmarks.independent_directions WORK yesno

Each run stops at its first complete matrix, after 24 and 36 minutes on 16 cores of an EPYC 7763, with 12 GB of memory. The first one also simulates the cohort `100k`
of `../speed_100k`, which takes 8 to 10 minutes, 39 GB of memory and 11 GB of disk. With `2k 2000` behind it the command goes
through simulation and fit of a small cohort in about two minutes, but those fits end before they ask for a complete matrix, so nothing is measured there.
