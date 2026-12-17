# SV-PGS

SV-PGS trains Bayesian polygenic scores on SNVs, short indels, structural variants, tandem repeats and copy
numbers in one model. Every record gets a prior whose variance is learned from the data: a density per variant
class, and smooth functions of the record's annotations (its length, its frequency, and any other column of the
genotype store). No variant is dropped for being rare unless you ask for a floor.

It covers quantitative and binary traits, adjusts for covariates, and fits several models (traits, or folds of one
trait) in one run.

## Install

Linux and Python 3.12 or later. The package reads the machine's memory and CPUs from `/proc`, so it does not run on
macOS or Windows.

```bash
git clone https://github.com/SauersML/SV-PGS
cd SV-PGS
uv sync                # CPU
uv sync --extra gpu    # NVIDIA GPU, CUDA 12
uv run sv-pgs version
```

A GPU is used when one is present. Whether that makes a whole fit faster or cheaper has not been measured yet.

## Fit and score

This simulates 2,000 people, fits a model on four fifths of them and scores the rest. On four processor cores the first fit
took under five minutes:

```bash
uv run python examples/simulate.py                         # writes store, cohort.npz and people.npz
uv run sv-pgs fit   store cohort.npz model
uv run sv-pgs score model store people.npz scores.npz
```

`fit` and `score` never overwrite their output. From Python, `sv_pgs.artifact.load_model` and `predict` do what `score` does.

Before you use your own data, read [what the files hold](docs/formats.md). Three things matter most:

- Imputed genotypes must be posterior mean dosages, with a `quality` column that says how well each record is imputed.
- Relatives of the test people must be left out of training. The fit does not look for them.
- Where `converged` is false, the scores are the best state the fit reached, not its solution.

## The biobank pipeline

`all-of-us workspace-run --config run_config.json` goes from imputed VCF or BCF batches to held-out accuracy. It was
written for the All of Us Researcher Workbench and expects that programme's phenotype tables, ancestry predictions
and sample crosswalk. It converts the genotypes to a store, builds phenotypes and family-aware folds, can add people with
long-read calls and directly called structural variants, fits every trait with and without structural variants, and
compares the two on held-out people. A rerun goes on after the last finished step. Within the fit it keeps the linkage
disequilibrium and every finished group of traits; the traits that were being fitted start again.

- The steps, in order: `_STEPS` in [`all_of_us/pipeline.py`](all_of_us/pipeline.py), and a module of [`all_of_us/`](all_of_us) for each.
- A config to start from: [`launcher/workspace/run_config.template.json`](launcher/workspace/run_config.template.json)
- The other commands: `uv run sv-pgs --help` and `uv run all-of-us --help`

## Where things are

| | |
|---|---|
| [`docs/model.md`](docs/model.md) | the model and the equations the code solves |
| [`docs/formats.md`](docs/formats.md) | input and output files |
| [`docs/what_drives_accuracy.md`](docs/what_drives_accuracy.md) | what the experiments say about when a score is good, and what costs accuracy |
| [`docs/when_svs_help.md`](docs/when_svs_help.md) | when structural variants improve a score, and by how much |
| [ASHG 2026 poster](https://github.com/SauersML/SV-PGS/tree/poster-ashg2026/docs/poster/ashg2026) | its scripts and figures, at a tag |
| `examples/` | the simulated data above |
| `sv_pgs/` | the library: the store, the fit, the model and its scores |
| `all_of_us/` | the biobank pipeline, one module per step; the library imports nothing of it |
| [`launcher/workspace/`](launcher/workspace/README.md) | that pipeline as Google Batch jobs, under one cost limit |
| [`benchmarks/`](benchmarks/README.md) | comparisons with other methods on simulated and real data, timings, and the pre-registered analysis plans |
| `tests/` | |

In the library, a fit goes through these modules in this order:

1. `fit_model` checks the request and opens the genotypes (`dosage_store`).
2. `genotype_statistics` passes once over the store and divides it into LD blocks (`ld_partition`).
3. `annotation_design` and `scale_mixture_ep` make the prior and learn it from the data.
4. `stage2_wiring` and `full_data_fit` fit the effects under it, with `mean_field`, `dual_solve` and `binary_likelihood`.
5. `artifact` and `fast_scoring` save the model and score people.

`compute_budget` and `memory_broker` say what of the machine a fit may use. Two modules serve only the biobank pipeline:
`sv_pgs.all_of_us` makes its phenotypes, and `cohort` chooses its people and their folds.

## Tests

```bash
uv run pytest -m "not slow"
```

CI runs these on the CPU for every push to `main` and every pull request. Tests that need a GPU are skipped where
there is none.

## License

AGPL-3.0-or-later
