# Questions whose folders have left

Each had a folder in `results/`, with its question, its rule and what was expected. Those of the first and the last table stand at 6337da87: `git show 6337da87:benchmarks/results/NAME/README.md` shows the page. "No" counts as much as
"yes". Numbers marked with * were on no page and in no table; those who ran the fits told them.

## Answered

| Question | Answer | Name | Version |
|---|---|---|---|
| Are many yes/no traits of the same people as good when fitted at once, and how much cheaper? | As good, and not cheaper, in one small run: with eight traits, 15,000 people and 30,000 records r2 is .0003 lower on average*, the scores differ by at most .045 of their spread*, where .125 was allowed, and a trait costs .65 core hours together and .63 alone*. Only one of the eight converged, either way. At the planned size, 30,000 people and 100,000 records, seven of eight fits ended alone, and eight together didn't within five hours. By `many_traits.py` | many_traits | ddc6839d; the planned size d0df6722 |
| Does the evidence in the training data, a mean-field bound with the determinant of the linked effects, pick the right width for one log-normal over all effects' variances? | No. On one of three traits its choice was within .005 of the best r2*: .507 where .509 was the best, but .164 for .173, and .215 to .240 for .236 to .257 in two orders of the records. On 18 more weak traits the chosen width lost .049 and .039 against the true law*, and the best width still .040 and .029*: one width for all records is the wrong shape. By `prior_study/widths.py COHORT OUT TRAIT...` | widths | 76f56b24 has the program |
| Which way of averaging a posterior with many solutions is best, when the law of the effects and the noise are given? | Sampling, where records are strongly linked. Against the average over 64 random orders, Gibbs chains that work inside pieces of the genome raise r2 by .0107* (standard error .0023) on 80 small measured traits in strong LD, as much as the exact posterior does (.0107*, .0024), and by .0092* (.0025) on 80 yes/no traits. Without LD there is one solution, and nothing to gain: +.0004* (.0003). Expectation propagation inside pieces gains as much on the small traits (.0105*, .0027) but loses .075* (.013) on five traits with few large effects on real haplotypes. A mixture of solutions inside each piece gains nothing (-.0004*, .0013). On real haplotypes the sampler gains .017* (.006) on six annotated traits; on eight with few large effects it isn't ahead (-.010*, .009), and neither is the exact posterior under the same learned law (-.006*, .005). The sampler's settings were chosen on these same traits, and the seeds set aside for a last comparison were never fitted. By `averages/compare.py` | averages | d94327e1; the six and eight traits on haplotypes 13e84287 |
| How few different genotype rows do people carry in a short run of records? | Few enough to multiply by them. In simulated histories 100,000 people have 44 to 51 different rows in 8 common records, 165 to 212 in 16 and 630 to 896 in 32*, at one record per 510 to 540 bases. Real people share less: 2,500 of the 1000 Genomes have 54, 183 and 516, which is 1.6 to 2.3 times as many as 2,500 simulated ones*. Wrong alleles matter as much as history: 32 records have 62 different haplotypes without errors, 333 with one wrong allele in 10,000 and 808 with one in 1,000*. `sv_pgs/shared_rows.py` is built on this. By `shared_rows.py` | shared_rows | bb08db0f has the program |
| Can the law of the effects be learned from regions of the genome taken by themselves, and does the exact evidence reject a useless annotation? | No, and yes, on one made-up measured trait of 100,000 people with 100,000 records in 64 regions. By themselves the regions ask for more variance than the truth has: at the true law the slope of the exact log evidence in the log variance is +63.6* (standard error 11.7), because what the other regions explain is still in the trait. With their true part taken off it is +7.1* (7.8), and on a trait drawn from the model alone -6.7* (7.0). So a law has to be learned from all records together, as `averages/learn_law.py` does. An annotation drawn at random that multiplies the variance of a fifth of the records by 5 costs 19.6 nats* (7.2), and 9.2* (3.8) on the trait drawn from the model alone. Whether the evidence prefers the true law to the log-normal that was in use then is not settled by this. By `averages/law_slopes.py` | law_slopes | f87fb18e has the program |
| How many chains and reads of the genotypes does the sampler need for a measured trait whose law is given? | 16 chains with 2 reads left out and 8 averaged, if the borders of the pieces move from read to read. In seven cases with 100,000 people they lose .0006* of r2 against endless chains, .0011* in the worst case; 32 chains lose .0004* and .0009*, and 16 chains with 2 + 4 reads .0011* and .0017*. With borders that stay, 2 + 8 reads lost .0016* (standard error .0006) more in these cases. The package's borders stay since 75a15846. On one trait with a million records 16 chains with fixed borders were .0008* (.0003) ahead of 16 with moving ones, by another program. For chains that go on under the law they were learned with, 4 reads and 16 chains are enough at that size, with fixed borders and three runs of each: against 32 chains the r2 differs by -.00001* (.00011) on a weak trait and by +.00026* (.00018) on one with 10,000 effects, and against 32 chains with 4 + 24 reads by -.00001* (.00013) and -.00029* (.00018). In a small case, a weak trait with 20,000 records and an r2 of .011, 16 chains lose .0007* (.0003) against 32 and .0010* (.0005) against the long ones. By `averages/reads_needed.py`, and the last two comparisons by another program at 4598b58c | reads_needed | ee5ed7ad has the program |
| Can the sweeps over the widths of a law's columns do without most of their inversions? | No, by the rule written before: a draw may move by at most 1e-6 of its standard deviation. With the information inverted at every 20th sweep only, and the covariance changed by steps of rank two in between, a draw moved by up to 8.9e-6 for a trait that says nothing about its law*, 2.9e-7 for a weak one* and 6.9e-7 for a strong one* (made-up information about 44 numbers, ten seeds of 2,000 sweeps each). No choice of a width changed. 60 sweeps took 1.7 to 1.9 ms instead of 3.1 to 3.8* | widths_anew | 35c258f0 has the change |

## Answered since, of older versions

These stand at 7b27ce2f: `git show 7b27ce2f:benchmarks/results/NAME/README.md`. ± is one standard error. All but `look_beyond`, which is about yes/no traits, were made before d0c49a9b (17 December 2026), when measured traits
began to be sampled. So what is said of the search and of its prior holds for yes/no traits at most.

### The search for the prior

| Question | Answer | Name | Version |
|---|---|---|---|
| Does the search settle, and on something? | Not reliably: of 24 fresh traits with a signal 21 converged with 10,000 people and 17 with 30,000 | convergence | 22f9c7f3 and 7 more |
| Which part of the learned prior costs accuracy on yes/no traits? | The density of effect sizes, .014 with 20% and .057 with 5% cases, but neither is clearly above zero (ten traits) | prior_parts | 3a8b2712 |
| Does a fit with a weak signal need a first stage with one variance for all effects? | It repairs one fault, and with a second start it costs nothing: r2 +.0002 ± .0002 in 24 traits. Alone it does harm | first_stage | 706add37 and 11 more |
| Where does a weak signal get lost? | In learning the prior: five of nine weak traits end at "no effect", and with the true prior given none is lost | weak_signal | bf1e0094 |
| Does the search miss a better prior because of where it starts? | No: from a better start four traits end at most 4.1 nats higher, and r2 changes by -.0007 | prior_starts | a4c61bcf and 2 more |
| Does it need three starts at every place? | Not without LD: 540 fits from one start have the same mean r2 to six decimals, in 510 s instead of 901 | prior_one_start | 396cccdb and 3 more |
| How close does the learned prior come to the true one without LD? | Within .013 in r2 once every penalty weight is tried, .017 before; but 82 fits are certified instead of 142 | prior_unlinked | 627546ed and 1 more |
| Does a fit miss parts of its prior because it never tries them? | In strong LD the size of effects at the start is what is wrong: with the right one r2 rises by .069 (.051 to .086, 16 traits). Trying every weight and keeping the search's end leaves .020 | prior_untried | 02bc3f1e and 3 more |
| Can a fit learn first how effects change with frequency? | In strong LD yes: +.008 (.003 to .014) at a slope of -.38 and +.027 at -.7. Outside it isn't settled | prior_slope | 89febc33 and 3 more |
| Does looking along each penalty weight's whole range find more? | A little, at six times the cost: V rose by .23 nats in one trait and fell by .18 in the other | prior_range | 57d7bfb4 and 1 more |
| Can one pass over the records tell which parts are worth trying? | Not by itself: what it skips raises V by up to 9.6 nats | prior_release | b1eb88a0 |
| Does it help to return the visited state with the best V? | Hardly: the same r2 in 21 of 22 traits, .0001 lower in the last | prior_ends | ee4955a6 and 1 more |
| Is the rewritten search better? | No: r2 -.0037 (-.0248 to .0173) on the 6 of twelve traits that both finished, and 2.7 times the time | prior_loops | 268bf873 and 2 more |
| Should the search keep its trials for as long as it climbs? | No: with about 40 cases four of ten diseases gain a certificate, but one loses .030 in r2, where .02 was allowed | trial_budget | 1b18cd89 and 1 more |
| How many of the prior's directions have a response of their own? | About a fifth, 152 and 154 of 810 in two fits, but using them takes .39 of the time, where a third was asked | independent_directions | fd89a071 and 2 more |
| In strong LD the fit prefers a wrong prior. What cures it? | None of three changes: the best wins back 30 to 38% of the lost r2. The cause is the bound, which puts the learned prior about 21 nats above the true one | wrong_priors | 4a2078f9 and 3 more |
| Does SV-PGS return nothing where ridge regression finds something? | It did, on 8 weak traits of 42. With other starts of the search 7 or 8 of the 8 got a score, and the traits beside them lost .019. Whether today's fit does is asked in `contest_sizes` | silent | b85dbb88 and 3 more |

### Other solutions, sweeps and averages

| Question | Answer | Name | Version |
|---|---|---|---|
| How long does a fit have to search for other solutions? | Four random orders are too few: scores differ by .16 of their spread from those after 64, and r2 is .242 instead of .259 (one trait). How many are enough isn't known | mode_search | f614e62c |
| May the orders stay inside runs of 1,024 records, or keep panels together? | By r2 yes, by the scores themselves no: for one of three traits they moved two to three times as far as from one draw to the next | search_orders | 32aaeb7b |
| Should each place in the genome have its own weights? | In a small model with a known prior yes: r2 +.004 to +.010 with 64 places | place_weights | dac8df51 |
| Do such weights make whole fits better? | On one large trait yes, .4380 beside .4271, one run each; on 240 small problems no difference, -.0002 ± .0002 | place_weights_fits | 21cb42d0 and 4 more |
| Should a fit weigh its solutions by more than their bound? | Not settled: +.0040 ± .0002 over eight settings, but the determinant was taken with a limit that doesn't belong there | solution_weights | 66a5776c |
| Does the score get better when Gibbs sweeps follow the fit? | Not everywhere: +.022 ± .004 in strong LD, +.014 ± .006 with 20% cases, -.009 ± .006 on traits with few large effects | prior_sweeps | 930eabbb and 1 more |
| Do yes/no scores get better if no solve ends before a look beyond its end? | No: -.0002 ± .0005 over 234 traits, for 1.7% more time | look_beyond | f7c632fd |

### Intervals and the approximation

| Question | Answer | Name | Version |
|---|---|---|---|
| Are the 90% intervals too narrow because the prior is taken as known? | Not by that alone: averaging over the prior they hold 80% of the people, against 78% and 80% without | interval_coverage | c8f9eb78 and 2 more |
| Do they hold when all effects are drawn together? | No, but more than the fit's own: 83% ± 1.4 of the people, against 76% | posterior_draws | d9308125 and 1 more |
| Does a fit that knows the true prior lose anything when the signal is weak? | Hardly: r2 .0007 ± .0005 below the exact posterior at a heritability of .008 | exact_posterior | e70000a0 and 1 more |
| And when many variants act? | Yes, by treating effects as independent: .025 ± .011 on ten evolved traits, which were picked | factorised_posterior | d3ac9a76 and 1 more |

### The law of the effects from elsewhere

| Question | Answer | Name | Version |
|---|---|---|---|
| Can it be learned from the test statistics alone? | Not well enough: .047, .197 and .069 in r2 below the true law on three traits, one draw each | law_from_statistics | e1008612 |
| Can published numbers about other traits replace learning it? | Not as a fixed law: with 5% and 1% cases r2 is .069 and .007 where the true law has .414 and .135 | published_law | ddc6839d |
| Can most of the genome get a simple prior? | No: r2 falls by .037 to .061 in three of four traits, where .001 was allowed | quiet_pieces | a6b97a43 and 3 more |
| Can diseases learn from each other where effects lie? | Not enough to build it: with all of it known r2 rises 1.2 times at 2,000 cases, where 1.5 was asked | shared_places | fe86a9f5 and 2 more |
| Can theory say beforehand what structural variants add? | The order of ancestries yes, after a first miss; the size within a factor of 2.3 | theory | 52db1e10 and 5 more |

### Time and memory

| Question | Answer | Name | Version |
|---|---|---|---|
| Can small fits predict what a large one costs? | The simple steps yes, 31 of 48 checks within 25%; a whole fit's time no | time_law | b833ed38 and 5 more |
| Does a fit need tables of the correlation between records? | No: r2 +.0001 ± .0001 without them, every fit faster, and 24 GB instead of 191 at 400,000 records | without_tables | a7bd5467 and 1 more |
| Is a fit faster when it sweeps inside windows? | No: 37 minutes against 21 with a million records, and r2 .0012 lower | window_rounds | aa711fe8 and 11 more |
| Does a fit end elsewhere when a sweep updates a thousand records at once? | Not for traits measured in everybody. Else every second solve does, at no loss on average, in a third to a fifth of the time | pieces_or_panels | 3ac80fc6 and 2 more |
| Can all yes/no traits share one Gram matrix? | Yes, with the weights and the prior held: 65 passes instead of 66, and the same solution | wide_blocks | e7f6aada |
| Can a few functions of the people stand in for every yes/no trait's weights? | No: with 16 functions a step is sure to halve the error for only 4 of 20 traits | weight_functions | 2f1c674c and 1 more |
| How much do many traits save by sharing a product with all genotypes? | More than half: a column costs .41 and .47 as much with 32 traits as with one | read_widths | 5961fcb5 |
| Does a whole fit of a million records and 100,000 people end? | Not while the prior was searched for: three fits were cut off after 70 to 157 minutes. Since the effects are sampled it takes about six minutes on 16 cores (`speed_100k`), with r2 .33 where ridge regression has .146 on the same people | million_records | ddc6839d and 2 more |

### The structural variants

| Question | Answer | Name | Version |
|---|---|---|---|
| Where does the fit lose accuracy, in the prior it learns or in its approximation? | In the prior, for traits where a tenth of the structural variants have large effects: of .078 ± .007 in r2 below the best possible score the approximation costs .005 to .010. One density for all records was three quarters of the loss | error_profile | 00588216 |
| Why does the fit lose structural variants of medium strength? | Through the prior it learns: with the true one it closes .93 ± .02 of the gap in r2 to the best possible score, with the exact posterior under the learned one .12 ± .03 | medium_svs | 00588216 and 1 more |
| Do variants that break the same gene help each other when the trait is a yes or a no? | Nothing goes wrong, and 10,000 people are too few to see a gain: +.002 ± .010 with 10% cases and +.001 ± .003 with 2%, true prior given, 192 fits. With 100,000 people, the true law held and an exact chain, the gene's record adds .046 ± .019 of r2 within the genes' variants at 10% cases and .005 ± .001 at 1%, where the normal calculation says .044 and .006; with genes ten times stronger .256 ± .040 and .103 ± .028. One draw of about 24,000 variants each; a learned law and linked variants were not tried | gene_sharing_yes_no | 59accff7 |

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
| Can the prior be learned on a sample of the genome's regions and then held for all records? | Not known. With the old search and one draw of regions for each share, 100,000 people and 100,000 records on 35 megabases: r2 was .031 higher than with the prior learned on all records at an eighth of the regions and .031 higher at a sixteenth on one trait (.426 with all), .001 lower and .038 higher on a weak one (.134 with all)*. A sample can only win like this where the prior learned on all records is a bad one, and it was: the true law gave .477 on the first trait*. The search has gone since, so the question would have to be asked again with a law learned from samples. By `prior_regions.py` | prior_regions | e08c133c has the program |
| On which traits does another method beat SV-PGS? | 14 bets and a search with a Gaussian process, both written before the first fit. No table was made of their runs. The settings where the package lost most, or was expected to, are in [`yardstick`](results/yardstick) now, which answers the question for them. By `hunt.py` | hunt | 7b27ce2f has the program |
| A hundred diseases related as papers report, in overlapping groups and some the other way round: what do rare ones gain, and is it more than published ways bring on the same people? | Twelve of the sixty parts were fitted on 17 December, never joined, and nobody has read an r2 from them. What rare ones gain in families of ten stands in [`shared_effects`](results/shared_effects), MTAG on the same people beside it. By `prior_study/reported_relations.py` | reported_relations | 6849f061 has the page and the program |
