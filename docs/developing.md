# Working on SV-PGS

```bash
git clone https://github.com/SauersML/SV-PGS
cd SV-PGS
uv sync                # with an NVIDIA card: uv sync --extra gpu
uv run sv-pgs --help
```

## Where things are

| | |
|---|---|
| `sv_pgs/` | the library |
| `all_of_us/` | the biobank pipeline: a module per step, and those that make its phenotypes, choose its people and compare its scores; the library imports nothing of it |
| [`launcher/workspace/`](../launcher/workspace/README.md) | that pipeline as Google Batch jobs, under one cost limit |
| [`benchmarks/`](../benchmarks/README.md) | comparisons with other methods, timings, and the analysis plans written in advance |
| [`docs/model.md`](model.md) | the model and the equations the code solves |
| [`docs/formats.md`](formats.md) | the files of the Python functions and of the pipeline |
| [ASHG 2026 poster](https://github.com/SauersML/SV-PGS/tree/poster-ashg2026/docs/poster/ashg2026) | its scripts and figures, at a tag |

A fit goes through the library in this order:

| Step | Modules |
|---|---|
| Check the request, open the genotypes | `fit_model`, `dosage_store` |
| Read every genotype twice for each variant's mean, spread, copies and product with the traits | `store_block_source` |
| Say what each variant does to genes and regulatory elements | `known_genes`, `gene_changes`, `function_annotations` |
| Lay out each trait's fit, and what its prior can depend on | `stage2_wiring`, `annotation_design` |
| A measured trait: sample its effects and learn the law they follow | `learned_fit`, `trait_data`, `law_learning`, `posterior_chains` |
| A yes/no trait: learn its prior and solve for the effects under it | `scale_mixture`, `prior_search`, `full_data_fit`, `mean_field`, `dual_solve`, `binary_likelihood` |
| What a trait's fit hands on, save the model, score people | `trait_fit`, `artifact`, `fast_scoring` |

`compute_budget` and `memory_broker` decide what of the machine a fit may use.

From Python, `sv_pgs.fit_model.fit` takes a `FitRequest`, and `sv_pgs.artifact.load_model` and `predict` score people. The command line stands on `results` and
`genotype_files`, which call the same functions.

## The biobank pipeline

`all-of-us workspace-run --config run_config.json` goes from VCF or BCF batches of imputed or called genotypes to held-out accuracy. It was
written for the All of Us Researcher Workbench and expects that programme's phenotype tables, ancestry predictions
and sample crosswalk. It converts the genotypes to a store, builds phenotypes and family-aware folds, can add people with
long-read calls and directly called structural variants, fits every trait with and without structural variants, and
compares the two on held-out people. A rerun goes on after the last finished step. With `--through direct_sv` it stops before
the first fit, and the same command without it goes on from there. Within the fit a rerun keeps the linkage
disequilibrium and every finished group of traits; the traits that were being fitted start again.

- The steps, in order: `_STEPS` in [`all_of_us/pipeline.py`](../all_of_us/pipeline.py), and a module of [`all_of_us/`](../all_of_us) for each.
- Its input files, the public files it needs, and every key of the config: [`docs/biobank.md`](biobank.md)
- A config to start from: [`launcher/workspace/run_config.template.json`](../launcher/workspace/run_config.template.json)
- The other commands: `uv run sv-pgs --help` and `uv run all-of-us --help`

## Tests

```bash
uv run pytest -m "not slow"
```

CI runs these on the processors for every push to `main` and every pull request. Tests that need a graphics card are skipped
where there is none. On a machine with one, `uv run pytest -m cuda` runs all of them, and fails if the card can't be used.
