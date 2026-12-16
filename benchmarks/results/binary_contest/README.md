# How good is SV-PGS for yes/no traits with 50, 10 and 2% cases, beside the best other methods?

*Nothing has been fitted yet. This page and `predicted.tsv` were written before the traits were drawn.*

## What is compared

The people, records and methods are the contest's (`CONTEST.md`): 10,000 people in training and 5,000 others to score, mosaics of the public 1000
Genomes haplotypes, 10,000 records in 5 Mb of chromosome 22, true genotypes. The traits are new: `cases_50`, `cases_10` and `cases_2` in
`prior_study/traits.py`, heritability 0.05 on the liability scale, seeds 100 to 123. A seed has the same liability at all three shares of cases, so
what differs between them is only how much a yes or no tells. With 2% cases there are about 200 of them.

- `svpgs`: main, one commit for all fits.
- `ldpred2` and `megaprs`: the two best other methods on the contest's yes/no traits so far.
- SV-PGS with the evidence correction follows on the same traits once its commit is fixed. It isn't in main.

The contest's own seeds for its yes/no traits aren't touched here.

## How it will be judged

`r2` is the squared correlation of the score with the true genetic value in the people held out. For each share of cases, SV-PGS less each of the two
others on the same seeds, with a 95% t interval over the 24 traits. Above zero is better, below is worse, and anything else is level. All 24 seeds
count. A fit of SV-PGS that fails or takes more than two hours counts as a trait without a score and is named. A fit that ends without having converged
counts with the score it gave.

All traits share the same people and records. The interval says what other traits would give here, and nothing about other people.

## What is expected

From the contest's working table with 20% and 5% cases, where SV-PGS reaches 0.251 and 0.073, LDpred2 0.255 and 0.090 and MegaPRS 0.255 and 0.083:

- About level with half the people cases, slightly behind with a tenth, and 0.01 behind with 2%, because SV-PGS learns too little genetic variance
  when cases are few (`results/binary`).
- With 2% cases, SV-PGS gives the same score to everybody in some of the 24 traits.
