# The contest: SV-PGS against other polygenic score methods

This plan is fixed before the first comparison. A later change is a new commit that says why.

## Question

In people no method has seen, how much of the reachable accuracy does each method get, with and without structural variants in its input?

## Methods

| Name | Method | Reads |
|---|---|---|
| `svpgs` | SV-PGS, one commit for all its fits | individuals |
| `gmrm` | GMRM, grouped BayesR | individuals, hard calls |
| `bayesr` | the same sampler with one group | individuals, hard calls |
| `gvamp` | gVAMP | individuals, hard calls |
| `elastic` | LDAK's elastic net | individuals, hard calls |
| `lasso` | bigstatsr's penalized regression | individuals |
| `ridge` | GBLUP | individuals |
| `sbayesrc`, `sbayesrc_plain` | SBayesRC with and without annotations | summary statistics |
| `megaprs`, `megaprs_annotated` | MegaPRS, BayesR prior | summary statistics |
| `ldpred2` | LDpred2-auto | summary statistics |
| `prscs` | PRS-CS-auto | summary statistics |

Settings are the authors' recommendations and are listed at the top of `methods.py` and `rivals.py`. Versions are pinned in `rivals_environment.sh` and `r_environment.sh`. Summary-statistic methods get the training people's own linkage disequilibrium.

## Data

- People are mosaics of the public 1000 Genomes high-coverage haplotypes on chromosome 22 (`prior_study/cohort.py`), with five ancestry groups.
- Genotypes are true, so methods that read hard calls lose nothing. A second table has repeats and structural variants measured with error, where they do lose something.
- Traits are the ten scenarios of `prior_study/traits.py` that have a genetic value, with seeds 0 to 4. Every scenario stays in the table, whoever wins it.
- `all` has every record. `small` has no structural variant and no tandem repeat, while the trait still depends on them.
- Methods that take annotations get the class, length, gene and exon membership, distance to the nearest gene start and four columns of noise. None gets the prior the effects came from.

## Sizes

1. 10,000 training people at heritability 5%, where every method runs.
2. 100,000 training people at heritability 0.7% and 5%.

## Measures

- **Main:** `genetic_r2`, the squared correlation of the score with the true genetic value in the test people, both beyond the covariates.
- **Also reported:** the outcome's R2 or AUC beyond the covariates, the calibration slope, wall time from genotypes to scores, and peak memory of all processes, on the same number of cores.
- **Comparison:** the paired difference in `genetic_r2` from SV-PGS over the five seeds, with a 95% t interval. A method is called better or worse in a scenario only when that interval excludes zero.
- **The gain from structural variants** is a method's `all` less its `small`. **The gain from the model** is SV-PGS less another method on the same records.

A method that fails or is not run is reported as such and never as beaten.
