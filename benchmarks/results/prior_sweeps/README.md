# Does the score get better when Gibbs sweeps follow the fit?

**Answer.** Not everywhere, so they stay out. With 100 sweeps, r2 falls by .009 (standard error .006) on traits with few large effects, and the rule
allowed .002. It rises by .022 (.004) in strong LD with many causal variants and by .014 (.006) on traits with 20% cases; with 5% cases nothing is certain.

## The question

A fit ends with a posterior that treats variants in LD as independent, averaged over up to 64 solutions. Can Gibbs sweeps take the place of that average?
The sweeps start from the fit's effects and hold its learned prior and its noise.

## What is compared

Every trait is fitted once and every method starts from that fit, so each difference is within a trait.

| `method` | What it is |
|---|---|
| `package` | the fit as it is |
| `effects_100` | 100 sweeps over the effects. **This one was judged.** |
| `effects_10` to `effects_1600` | the same with other numbers of sweeps; `_with_intervals` also draws intervals |
| `first_solution` | the first of the fit's solutions alone |
| `effects_from_first_solution_*` | the sweeps, started from that one |
| `effects_noise_*` | the noise moves too |
| `effects_noise_variance_*` | the noise and one overall variance of the effects move too |
| `effects_noise_prior_*` | the noise and the whole prior move too |
| `effects_true_noise_1600`, `long_chain_from_zero` | with the true noise; 20,000 sweeps that start from zero effects |

| `scenario` | The trait |
|---|---|
| `infinitesimal`, `sparse`, `annotated`, `wrong` | many small effects; few large ones; effects that follow the annotations; effects from another family than the prior's |
| `null` | no effects at all, whatever `heritability` says |
| `binary_20`, `binary_5` | yes or no, with 20% and with 5% cases |
| `dense_ld_10pct_causal` | 10% of 1,800 variants in strong LD are causal; the six seeds are those whose exact answer was known |

For a method with sweeps, `converged` is that of the fit it starts from. `seconds` is the time of the sweeps alone, and for `package` that of the fit. Two
columns are this experiment's own: `coverage`, the share of true values inside the 90% interval, and `score_variance`.

## The rule

The sweeps replace the average only if all of these hold:

- On traits with 20% cases r2 rises on average, and no trait loses more than .01.
- The slope comes nearer to 1 or stays within .05 of it.
- A trait without effects gets no larger score.
- No other kind of trait loses more than .002 on average.

The last one failed. The second was first judged in mixed units, see below. In log odds the mean slope went from 1.71 to 1.76 with 100 sweeps, so the
sweeps didn't bring it nearer to 1. The rule was written before the runs, but in working notes and not in a commit, so this repository can't show its date.

## Few cases

The five traits with 5% cases were fitted later and had no part in the decision. With 100 sweeps r2 goes from .073 to .079, by .006 (.008): one trait gains
.035, one loses .007, and in the three whose scores are almost worthless nothing changes. Sweeps don't repair a fit that learned a wrong prior; what goes
wrong in those three is on the page `prior_parts`.

## What this can't show

- That sweeps harm traits with few large effects. The loss is one and a half standard errors, from five traits.
- Much about traits without effects. Four of the five fits ended in time, and their scores were zero with and without sweeps.
- What sweeps do after a change to the prior. With the noise and the whole prior free as well, r2 in strong LD rises by .051 (.006) instead of .022, so
  there the learned prior costs about as much as the average over solutions.
- How costly the sweeps are. Several traits ran at once, and where the whole prior moves each of them took threads for all processors. Alone on 5 cores the
  1600 sweeps of `effects_noise_prior_1600` took 7 seconds in place of the 593 in the table. The processor was not recorded.
- Differences of less than about .011 between rows of `effects_noise_prior_*`. Somebody else made 54 rows of three traits again (`repeated.tsv`): 50 agree in
  all six digits, and the four others are all of this method. Its r2 depends on the type of processor. On an EPYC 9534 it is the published one, for the
  sparse trait with seed 1 and for strong LD with seed 11, there with 1, 3 and 5 threads alike. On an EPYC 7763 it differs by up to .011.
- Anything about 100,000 people, other chromosomes or real traits. The people are mosaics of public haplotypes, and the traits are simulated.

The mean `slope` of `wrong` says nothing: in the trait with seed 1 the score is almost zero.

The yes/no traits are drawn on the liability scale and their scores are log odds. Until 16 December 2026 their `slope` compared the two as they
were, and a value near 1 looked right by chance. It now counts one unit of liability as 1.795 in log odds for 20% cases and as 2.182 for 5%, the best
logistic slope of the drawn risk. The package's five traits with 20% cases have 1.29, 4.43, 0.98, 0.86 and 1.01: right in most, and far too small a score in the trait with seed 1. `coverage` had the same
fault and is empty for these traits. r2 has no unit and stays.

## Do it again

The sweeps were never on the main branch. Column `scripts_commit` names the commit that holds the scripts, and each has a tag. The traits in strong LD ran on
a version of the package that was never on the main branch either. `930eabbb` holds that version's package files and the scripts, without its history.

The people and their traits, from the main branch:

    export UV_PYTHON=3.12
    python -m benchmarks.fetch FILES
    uv run --with cyvcf2 python -m benchmarks.prior_study.cohort --vcf FILES/VCF --ped FILES/PED --repeats FILES/REPEATS --refseq FILES/REFSEQ \
        --chrom chr22 --size 15000 --test-fraction 0.33333 --region 25000000 30000000 --records 10000 --out COHORT/chr22
    uv run --with cyvcf2 --with pandas --with threadpoolctl python -m benchmarks.prior_study.traits --cohort COHORT/chr22 --seeds 5 --heritabilities 0.05

`FILES/VCF` and the others are the files that the first command names. Then the fits of these traits:

    git fetch origin tag experiment/prior_sweeps/86013216 && git checkout experiment/prior_sweeps/86013216
    export ACC_LONG=0
    uv run python benchmarks/sweeps_after_fit/after_fit.py COHORT/chr22 5000 0.05 infinitesimal,sparse,annotated,wrong,null 0,1,2,3,4 OUT 4
    uv run python benchmarks/sweeps_after_fit/ladder.py COHORT/chr22 10000 0.05 binary_20 0,1,2,3,4 OUT 4 learned

The same command makes `binary_5`, with the tag `experiment/prior_parts/77ccc7f5` in place of this one.

And those in strong LD, which need no files:

    git fetch origin tag experiment/prior_sweeps/930eabbb && git checkout experiment/prior_sweeps/930eabbb
    uv run --with msprime python benchmarks/sweeps_after_fit/dense_fit.py 0.1 0.2 9,10,11,13,14,15 OUT 3

The last number is how many traits run at once. Each command took up to two hours on 16 processors with 64 to 80 GB of memory; `null` takes longer than that.
Three of the fits are being repeated from this repository alone; `repeated.tsv` will hold them.

Each fit writes a JSON file with one entry for each method: `after_fit.py` to `OUT/full`, the other two to `OUT`. A row of `fits.tsv` is one entry; its `r2`, `slope`, `coverage`, `score_variance` and
`seconds` are the row's. The entries are called:

| `method` | In the JSON file |
|---|---|
| `package` | `engine` |
| `first_solution` | `the first solution alone` |
| `effects_N`, `effects_N_with_intervals` | `A effects only, N sweeps`, the same with `, with intervals` |
| `effects_from_first_solution_N` | `A from the first solution, N sweeps` |
| `effects_noise_N` | `N effects and noise, N sweeps` |
| `effects_noise_variance_N` | `V effects, noise, one variance, N sweeps` |
| `effects_noise_prior_N` | `B effects, noise and prior, N sweeps` |
| `effects_true_noise_1600` | `A with the true noise, 1600 sweeps` |
| `long_chain_from_zero` | `A long chain from zero` |
