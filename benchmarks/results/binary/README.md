# Does the fit of a yes/no trait learn how much genetic variance there is, and how good are its risks?

<!-- version -->
*Made with ecc5f118 (2026-12-16), the newest of 7 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** It learns too little: 0.3 to 0.8 where about 1 is true. Its score explains 0.020 ± 0.002 less of the genetic value than ridge regression
that is told the true variance when half the people are cases, and 0.012 ± 0.001 less when a tenth are. With the evidence correction, which isn't in
main, it learns 0.5 to 1.5 and gains 0.007 ± 0.004 and 0.0005 ± 0.0002, which still leaves it 0.013 ± 0.004 and 0.011 ± 0.001 below ridge.

± is one standard error over four simulated traits. Main is `b5ba8d11` here and the correction `b22106ef`, fitted in one run.

## What was compared

5,000 people in training and 10,000 others to score; 3,000 variants without linkage disequilibrium, all of them causal with normal effects; genetic
variance 1 on the scale of the log odds, which is a heritability of 0.23 there. `r2` is the squared correlation of the score with the true genetic
value on that scale, `learned_variance` the posterior mean of the sum of squared effects. `slope` in these rows is the calibration slope of the whole
prediction, with the covariate in it, which has a variance of 0.09 there; the script now gives the slope of the genetic score alone.
`quantitative` fits the zeros and ones as numbers. A method's name has the commit it was fitted with, and what was set differently, if anything:

| Commit | What it is | In main |
|---|---|---|
| `0a85245a` | before the yes/no fit was repaired | yes |
| `1541bc38` | the repair: a bound with the logistic likelihood itself | no; the repair came in with later changes |
| `c125e488`, `b5ba8d11` | main with the repair | yes |
| `62a031c8` | main with the evidence correction: the prior is learned on the bound plus an estimate of what the factorized posterior leaves out | **no** |
| `b22106ef`, `ecc5f118` | its next version, the same code twice | **no** |

Everything said about the correction can be repeated only from those last three commits.

## What else the rows show

- **The repair helped.** With half the people cases, the AUC rose by 0.0045 ± 0.0002. With a tenth, three of the four old fits didn't end within
  20 minutes.
- **Yes/no or as numbers makes little difference here.** On main the AUC of `binary` is 0.0008 ± 0.0006 and 0.0010 ± 0.0005 below that of `quantitative`.
- **Many fits say that they didn't converge**: three of eight on main, five of eight with the correction, six with its first version. A fit is
  repeated on a grid of variances twice as fine. If that repeat doesn't meet its criterion, the coarser fit is returned with this warning. In
  those five that is what happened, and `note` has the reason. Where the reason is missing, it wasn't stored. Allowing 40 trials without a gain in
  place of 8 (the constant `EB_STALL_TRIALS`) changed no result.
- **One version gives two answers for two of the eight traits**, both with half the people cases. Rounding decides whether the finer fit meets its
  criterion, and so which of the two is returned. The other six agree to 0.0001 in r2.

| Seed | r2 | Learned variance | Returned grid | Processor and kernel |
|---|---|---|---|---|
| 1 | 0.2382 | 1.379 | 132 | EPYC 7763 |
| 1 | 0.2249 | 1.299 | 66 | EPYC 9534 with the Cooperlake, Sandybridge or Nehalem kernel |
| 3 | 0.2208 | 0.887 | 136 | EPYC 9534 with the Cooperlake kernel |
| 3 | 0.2044 | 0.833 | 68 | EPYC 7763; EPYC 9534 with the Sandybridge or Nehalem kernel |

## What this doesn't show

- Anything about linkage disequilibrium, where the correction took far longer, or about traits with few causal variants.
- Anything about 1% cases: with about 55 of them no method finds much.
- Which version is faster. Eight fits ran at a time, on different processors.
- How methods compare on realistic traits. The contest's yes/no traits belong to `CONTEST.md`; its seeds 20 to 29 haven't been looked at and are kept
  for the comparison that decides there.

## Run it again

```
git fetch origin tag experiment/binary/ecc5f118
uv run python -m benchmarks.polygenic_binary --commit experiment/binary/ecc5f118 --out fits.tsv --workers 8
```

This takes 15 to 40 minutes on 16 cores, by processor, and 2 GB of memory for each fit; main takes about half of that. `--methods` adds `quantitative` and `ridge`, `--cases 0.01` the
rare trait. For a kernel, set `OPENBLAS_CORETYPE` to its name; those fits had `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `NUMBA_NUM_THREADS` at 1. The
oldest fits had `--limit 1200`. In rows made before the script stored them, the Python version, the threads, the memory and the kernel are empty.
