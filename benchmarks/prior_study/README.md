# Simulated people from public haplotypes, and traits whose true prior is known

Most experiments in `benchmarks/results/` use these people. This is how to make them; the other pages only name a cohort.

## The people

```
uv run python -m benchmarks.prior_study.cohort small FOLDER
```

fetches the public files (phased 1000 Genomes haplotypes of chromosome 22, the pedigree, two UCSC tables; about half a
gigabyte, each checked against its sha256), builds the cohort in `FOLDER/small` and checks its genotypes too. The seed is
fixed: everybody gets the same people.

| Name | People | Held out | Records | Where |
|---|---|---|---|---|
| `small` | 15,000 | 5,000 | 10,000: all 176 SVs, and one in seven of the others | 25 to 30 Mb |
| `wide` | 120,000 | 20,001 | those of `small` | 25 to 30 Mb |
| `full` | those of `wide` | 20,001 | all 72,508 | 25 to 30 Mb |
| `large` | 120,000 | 20,001 | 100,000: all 2,011 SVs, and a draw of the others | whole chromosome |
| `chromosome` | 120,000 | 20,001 | 40,000, likewise | whole chromosome |

A fit trains on a fixed draw of the people who are not held out, as many as `--train` says.

**What these people can't show.** Each is a mosaic of 3,108 real haplotypes. So the neighbours of a record partly recognise
which haplotype a person carries, and predict even an SV whose alleles were shuffled among the haplotypes, which nothing can
tag. SVs therefore look better tagged here than they are in real people, most of all in `full`.

## The traits

```
uv run python -m benchmarks.prior_study.traits --cohort FOLDER/small
```

draws every scenario at heritabilities 0.007 and 0.05 with seeds 0 to 4. `traits.py` describes each scenario and writes down
the prior its effects come from, so a fit can be given the truth.

## The fits

```
uv run python -m benchmarks.prior_study.arms fit --cohort FOLDER/small --arm full --train 5000 --scenarios sparse --out RESULTS
```

fits one arm: the package's own prior (`full`), simpler ones, the true one (`oracle`), or an exact posterior without the
engine (`exact_gaussian`, `exact_oracle`). `arms.py` describes them.
