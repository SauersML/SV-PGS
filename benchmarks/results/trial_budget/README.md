# Should the search for the prior keep its trials for as long as it climbs?

<!-- version -->
*Made with 1b18cd89 (2026-12-17), the newest of 2 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** Not in this form: it fails the rule set before. With about 40 cases among 2,000 people, four of ten diseases gain a certificate and one loses its own, but
one disease loses 0.030 in r2, more than the 0.02 allowed. The mean falls by 0.005 (95% -0.0115 to +0.0014), so whether it lowers the mean is not certain.

**Question.** The search for the prior's penalty weights ends without a certificate when eight trials in a row bring no certified rise of the evidence. Before the
first certified state, such a search can still be climbing: the objective of its trials rises, only the evidence there can't be certified yet. With the change, a trial that
ends more than the tolerance above the highest place so far starts the count of eight again, until the first certified state. Do more fits with few cases then reach a
certificate, and do they predict better?

## What is compared

- `before`: commit caf32d97. `more_trials`: commit 1b18cd89, which is caf32d97 with this change alone.
- **People, records and diseases** are those of [forty_cases](../forty_cases/README.md): 2,000 simulated people in training, 20,000 records, 2% of all people ill. `rare` are ten
  diseases with causes of their own, `own` is one more that is not among the ten. The scores of the ridge methods on the same diseases are there too.
- `r2` is that of the score with the true genetic value in the held-out people, both beyond the covariates.

## The rule

It was fixed before the ten `rare` diseases were fitted, but it was not written down in this repository:

1. If none of the ten gains a certificate, the change is dropped.
2. Otherwise it is kept only if, over all eleven, the mean of r2 doesn't fall by more than two standard errors, no disease loses more than 0.02, and none takes more than
   twice the sweeps.

## What came out

| `rare`, seed | r2 before | r2 with the change | certified before | certified with the change |
|---|---|---|---|---|
| 0 | 0.0064 | 0.0027 | no | yes |
| 1 | 0.0190 | 0.0184 | no | no |
| 2 | 0.0004 | 0.0012 | no | no |
| 3 | 0.0063 | 0.0037 | no | yes |
| 4 | 0.0032 | 0.0017 | no | no |
| 5 | 0.0044 | 0.0032 | yes | no |
| 6 | 0.0473 | 0.0177 | no | no |
| 7 | 0.0238 | 0.0222 | no | no |
| 8 | 0.0055 | 0.0036 | no | yes |
| 9 | 0.0089 | 0.0002 | no | yes |
| mean | 0.0125 | 0.0075 | 1 of 10 | 4 of 10 |

- **It fails on disease 6.** The rest of the rule holds: over all eleven the mean falls by 0.0046, 1.8 standard errors, and no fit takes more than 1.5 times the sweeps.
- **Nine of the ten get worse,** among them all four that gain a certificate, each by less than 0.01. A search that goes on longer predicts no better here.
- A certificate says that the search has ended at a maximum of the evidence, not that the score is good.

## What it does not show

All eleven share the same people and records, so an interval says what other diseases would give here, and nothing about other people. Each version was fitted once.
Traits with a strong signal were not part of this. The cause of the losses was not looked for: that the prior with the most evidence predicts worse with so few cases
is a guess that fits the table.

## The command

COMMIT is the full hash of either commit. The one that isn't in main has a tag: `git fetch origin tag experiment/trial_budget/1b18cd89`. The first command needs
main from 7738ccfc on. The others run in a checkout of COMMIT.

    uv run --with msprime python -m benchmarks.simulate 5k 1 COHORT
    uv run --with msprime python -m benchmarks.rare_disease prepare --cohort COHORT --people 2000 --cases 0.02 --traits 10 --seed 61 --out ILL
    uv run --with msprime python -m benchmarks.contest fit --cohort ILL --out OUT --traits '*' --limit 3000 --methods svpgs --commit COMMIT --workers 4
    uv run --with msprime python -m benchmarks.contest rows --cohort ILL --out OUT --traits '*' --methods svpgs > fits.tsv

The rows call the method `svpgs`; it was renamed for each commit afterwards. The people of this table were made before the first command had their recipe: it gives the same
genotypes and records, and covariates within 1.6e-6. A fit took 4 to 36 minutes on 4 cores and at most 1.1 GB.
