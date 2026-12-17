# SV-PGS

A polygenic score predicts a trait from a person's genome. SV-PGS learns one from people whose genotypes and trait are
known, and it puts all kinds of variants into one Bayesian model: SNVs, short indels, structural variants, tandem repeats and
copy numbers. From the data it learns how large the effects of each kind tend to be, and how they depend on a variant's
length, its frequency and any other column you give it.

- It fits quantitative and yes/no traits, and adjusts for covariates.
- One run can fit several traits, or the folds of one.
- No variant is dropped for being rare unless you ask for a floor.

In simulations a structural variant raises the accuracy once it is strong enough to be found:
[when they help, and by how much](docs/when_svs_help.md). How SV-PGS compares with other methods, also where it loses, is in the
[benchmarks](benchmarks/README.md#results).

## Install

You need Linux and Python 3.12 or later. The package reads the machine's memory and processors from `/proc`, so it does not run
on macOS or Windows.

```bash
git clone https://github.com/SauersML/SV-PGS
cd SV-PGS
uv sync                # on the processors
uv sync --extra gpu    # or with an NVIDIA graphics card
```

A graphics card needs only NVIDIA's driver, best version 575 or later; CUDA comes with the install. There is nothing to choose:
the same commands use every card they find. A fit's first lines say which part runs on the cards and which on the processors, and
how much memory both need and have. Part of every fit runs on the processors, also with a card. As many measured traits are fitted
at once as every card has room for, and with several cards each has some of the people. Yes/no traits are fitted side by side on one
card, and one after the other on several, which each hold a part of the genotypes.

To use only some of the cards, name them, as in `CUDA_VISIBLE_DEVICES=0`; with nothing after the `=`, the work runs on the
processors. If a card can't be used, the log says why and what the work runs on instead; if you named it, the command ends. Whether
a card makes a whole fit faster or cheaper has not been measured yet.

## Try it

This simulates 2,000 people with 500 variants, learns a score from four fifths of them and predicts the rest:

```bash
uv run python examples/simulate.py                         # writes store, cohort.npz and people.npz
uv run sv-pgs memory store cohort.npz                      # what the next line runs on, and its memory
uv run sv-pgs fit   store cohort.npz model
uv run sv-pgs score model store people.npz scores.npz
```

How good is the prediction? This prints the share of the trait's variance that it explains in the people it has not seen:

```bash
uv run python -c '
import numpy as np
cohort, scores = np.load("cohort.npz"), np.load("scores.npz")
trait = cohort["targets"][scores["sample_indices"], 0]
print(np.corrcoef(trait, scores["linear_predictor"][:, 0])[0, 1] ** 2)'
```

On four processor cores all of it took two minutes, nearly all for the fit, and printed 0.47. In this simulation genotypes and
age can explain 0.52 at most; the rest is chance.

`fit` and `score` never overwrite their output. From Python, `sv_pgs.artifact.load_model` and `predict` do what `score` does.

Before you use your own data, read [what the files hold](docs/formats.md). Three things matter most:

- Imputed genotypes must be posterior mean dosages, with a `quality` column that says how well each record is imputed.
- Relatives of the test people must be left out of training. The fit does not look for them.
- Where `converged` is false, the fit did not settle, and the warning says why. A measured trait is learned from two starts far from
  each other: they gave different scores, or what they learned still moved. For a yes/no trait the search for its prior stopped early.
  The scores can then be far from the best ones. Before you use them, compare them with the trait in people who weren't in the fit.

## Where things are

| | |
|---|---|
| [`docs/model.md`](docs/model.md) | the model and the equations the code solves |
| [`docs/formats.md`](docs/formats.md) | input and output files |
| [`docs/when_svs_help.md`](docs/when_svs_help.md) | when structural variants improve a score, and by how much |
| [`docs/what_drives_accuracy.md`](docs/what_drives_accuracy.md) | when a score is good, and what costs accuracy |
| `sv_pgs/` | the library |
| `all_of_us/` | the biobank pipeline: a module per step, and those that make its phenotypes, choose its people and compare its scores; the library imports nothing of it |
| [`launcher/workspace/`](launcher/workspace/README.md) | that pipeline as Google Batch jobs, under one cost limit |
| [`benchmarks/`](benchmarks/README.md) | comparisons with other methods, timings, and the analysis plans written in advance |
| [ASHG 2026 poster](https://github.com/SauersML/SV-PGS/tree/poster-ashg2026/docs/poster/ashg2026) | its scripts and figures, at a tag |

A fit goes through the library in this order:

| Step | Modules |
|---|---|
| Check the request, open the genotypes | `fit_model`, `dosage_store` |
| Read every genotype twice for each variant's mean, spread, copies and product with the traits | `product_statistics`, `genotype_statistics` |
| Lay out each trait's fit, and what its prior can depend on | `stage2_wiring`, `annotation_design` |
| A measured trait: sample its effects and learn the law they follow | `learned_fit`, `law_learning`, `posterior_chains` |
| A yes/no trait: learn its prior and solve for the effects under it | `scale_mixture`, `prior_search`, `full_data_fit`, `mean_field`, `dual_solve`, `binary_likelihood` |
| Save the model, score people | `artifact`, `fast_scoring` |

`compute_budget` and `memory_broker` decide what of the machine a fit may use.

## The biobank pipeline

`all-of-us workspace-run --config run_config.json` goes from VCF or BCF batches of imputed or called genotypes to held-out accuracy. It was
written for the All of Us Researcher Workbench and expects that programme's phenotype tables, ancestry predictions
and sample crosswalk. It converts the genotypes to a store, builds phenotypes and family-aware folds, can add people with
long-read calls and directly called structural variants, fits every trait with and without structural variants, and
compares the two on held-out people. A rerun goes on after the last finished step. With `--through direct_sv` it stops before
the first fit, and the same command without it goes on from there. Within the fit a rerun keeps the linkage
disequilibrium and every finished group of traits; the traits that were being fitted start again.

- The steps, in order: `_STEPS` in [`all_of_us/pipeline.py`](all_of_us/pipeline.py), and a module of [`all_of_us/`](all_of_us) for each.
- Its input files, the public files it needs, and every key of the config: [`docs/biobank.md`](docs/biobank.md)
- A config to start from: [`launcher/workspace/run_config.template.json`](launcher/workspace/run_config.template.json)
- The other commands: `uv run sv-pgs --help` and `uv run all-of-us --help`

## Tests

```bash
uv run pytest -m "not slow"
```

CI runs these on the processors for every push to `main` and every pull request. Tests that need a graphics card are skipped
where there is none. On a machine with one, `uv run pytest -m cuda` runs all of them, and fails if the card can't be used.

## License

AGPL-3.0-or-later
