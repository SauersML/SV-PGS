# Should the package learn what the variants of a gene share?

<!-- version -->
*Made with ff92a7e3 (2026-12-16). Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

*The fits wait until the learned prior has passed its own tests. None has been read.*

These are the traits that decide it. The question, the model, the design, the rule and what is expected are in [`gene_sharing`](../gene_sharing/README.md), and were
written there before a fit was read:

- **Traits:** seeds 1000 to 1127 on the first set of 100 genes, seeds 2000 to 2127 on the second, each with nothing shared (rho 0) and with 0.7 of the effect shared. These
  variants have the strength that 100,000 people would give them in a real trait.
- **People:** 10,000 of all ancestry groups to train, 20,001 held out.
- **Scores:** own effects only, genes only, and both, each with the package's default prior, learned from the data.
- **Limit** for "not worse": 0.0033 in r2 of the whole trait.

`fits.tsv` has a row per fit, `carriers.tsv` how the people who carry such a variant do, and `sets.tsv` the two sets of genes side by side and together. What the best
scores reach on these very traits is in `predicted.tsv`.

`predicted.tsv` was calculated without a fit, by a script that has left main since. GENES and SECOND_GENES are the two cohorts that `benchmarks/prior_study/genes.py` writes:

    git checkout 20f2a1122ccc5aeed7f63b0cd10a5b1e77c51b34
    uv run python -m benchmarks.prior_study.gene_prediction cohort --set ', new traits' GENES 1000 128 --set ', second genes, new traits' SECOND_GENES 2000 128 --out predicted.tsv
