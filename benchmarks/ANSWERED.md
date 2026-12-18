# Questions whose folders have left

Each had a folder in `results/`, with its question, its rule and what was expected. All of them stand at 6337da87: `git show 6337da87:benchmarks/results/NAME/README.md` shows the page. "No" counts as much as
"yes". Numbers marked with * were on no page and in no table; those who ran the fits told them.

## Answered

| Question | Answer | Name | Version |
|---|---|---|---|
| Are many yes/no traits of the same people as good when fitted at once, and how much cheaper? | As good, and not cheaper, in one small run: with eight traits, 15,000 people and 30,000 records r2 is .0003 lower on average*, the scores differ by at most .045 of their spread*, where .125 was allowed, and a trait costs .65 core hours together and .63 alone*. Only one of the eight converged, either way. At the planned size, 30,000 people and 100,000 records, seven of eight fits ended alone, and eight together didn't within five hours. By `many_traits.py` | many_traits | ddc6839d; the planned size d0df6722 |
| Does the evidence in the training data, a mean-field bound with the determinant of the linked effects, pick the right width for one log-normal over all effects' variances? | No. On one of three traits its choice was within .005 of the best r2*: .507 where .509 was the best, but .164 for .173, and .215 to .240 for .236 to .257 in two orders of the records. On 18 more weak traits the chosen width lost .049 and .039 against the true law*, and the best width still .040 and .029*: one width for all records is the wrong shape. By `prior_study/widths.py COHORT OUT TRAIT...` | widths | 76f56b24 has the program |

## Asked, and not answered

| Question | How far it came | Name | Version |
|---|---|---|---|
| Is a whole fit cheaper with a graphics card? | On 36 cores three of four yes/no traits with 100,000 people and records ended, after 4,676, 5,586 and 2,552 s*, and the fourth not within more than six hours. The same fit never ran on a card. Its page holds no command, so this can't be made again as it stands | card_fits | cf7720ad |
| Does a card solve many small matrices at once faster than processors? | 500 of size 1,000 took 3.74 s on 36 cores and 1.27 s on 63 faster ones. No card was measured. By `batched_factors.py` | batched_factors | c948f67c |
| Does a whole genome show which prior a trait has? | Only trials ran, 20 data sets in two regions: with 100,000 people a quarter of a megabase hardly tells the priors apart, the best evidence of each lies within .3 nats of no effects at all*. How many regions it takes isn't known. By `prior_study/many_regions.py` | many_regions | 6337da87 has the program |
| Does a fit need a class of its own for structural variants? | Fits ran from 16 December on, and nobody knows how many ended. One pair was read, on one trait: the same r2. A measured trait's law now has a number of its own for the share of structural variants that act, so the question is asked in another way | prior_sv_class | not known |
| How good is the package for yes/no traits with 50, 10 and 2% cases, beside LDpred2 and MegaPRS? | No fit was made for it. What few cases do is asked in `contest_few_cases` | binary_contest | none |
| What do structural variants add for other methods when every variant of the region is there? | BayesR, LDpred2, MegaPRS and LDAK's elastic net each fitted one trait on 16 December, for time and memory only: 61 to 1,544 s and at most 10 GB on 8 cores*. Nobody has read how accurate these four fits are | contest_all_records | not known |
| How well do nearby SNPs and short indels predict each structural variant, over the whole genome? | No measurement over the whole genome is known. On chromosome 22, for 1,401 SVs near 419 genes in about 585 people, the other records miss .47 (standard error .02) of an SV's variance under 1% frequency, .26 (.02) from 1 to 5% and .17 (.01) from 5% on ([where this comes from](../docs/when_svs_help.md#how-well-snps-predict-svs-in-real-people)) | sv_tagging | not known |
| Do a hundred diseases of the same people show together which priors diseases have, so that one with few cases gets a better one? | The program was written and never run. Whether the learned laws of other traits help a trait's own is asked by `averages/join_laws.py` now. By `prior_study/shared_prior.py`, on the pieces that `many_regions` makes | shared_prior | f87fb18e has the program |
