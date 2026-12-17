# Benchmarks

Nothing here is needed to use the package. Run a benchmark from a checkout, as `uv run python -m benchmarks.NAME`; its
docstring says what it measures, which arguments it takes and which packages it needs beyond the locked ones, such as
`uv run --with msprime` for the simulated cohorts.

`python -m benchmarks.fetch FOLDER` fetches the public files that the cohorts are made from, and checks each against the one our
results were made from. `python -m benchmarks.bench_real.fetch_mage FOLDER` does the same for the gene expression.

| Question | Where | Data |
|---|---|---|
| Is one commit faster, smaller in memory or more accurate than another? | `compare_commits.py` | simulated (`simulate.py`) |
| How long does a whole fit of 100,000 people take, and where does the time go? | `speed.py`; the fits are in `results/speed_100k/` | simulated (`simulate.py`) |
| Where is SV-PGS more accurate than the best other methods, and where less? | `contest.py`; the plan is `CONTEST.md` | public 1000 Genomes haplotypes, and gene expression |
| How well do the other records around a gene predict its structural variants? | `expression_tagging.py` | public 1000 Genomes genotypes |
| Is the learned prior better than simpler ones, and how far is it from the true one? | `prior_study/` | public 1000 Genomes haplotypes |
| Do structural variants raise accuracy in All of Us? | `bench_real/` | a finished run of the biobank pipeline, inside the workspace |
| How much genetic variance does the fit of a yes/no trait learn? | `polygenic_binary.py` | simulated |
| Is the fit close to the exact posterior? | `gibbs.py`, which `tests/test_exact_posterior.py` runs | simulated |
| Where did a run spend its time? | `profile_log.py`, `round_timeline.py` | the run's progress log |

## Results

Each experiment has a folder in `results/` with every fit, the tables made from them, and the command that makes it again.
`results/README.md` explains the files.

<!-- results -->
| Question | Answer | Folder |
|---|---|---|
| Does a card solve many small matrices at once faster than processors? | Not known yet. | [`batched_factors`](results/batched_factors) |
| Does the fit of a yes/no trait learn how much genetic variance there is, and how good are its risks? | It learns too little: 0.3 to 0.8 where about 1 is true. Its score explains 0.020 ± 0.002 less of the genetic value than ridge regression that is told the true variance when half the people are cases, and 0.012 ± 0.001 less when a tenth are. With the evidence correction, which isn't in main, it learns 0.5 to 1.5 and gains 0.007 ± 0.004 and 0.0005 ± 0.0002, which still leaves it 0.013 ± 0.004 and 0.011 ± 0.001 below ridge. | [`binary`](results/binary) |
| How good is SV-PGS for yes/no traits with 50, 10 and 2% cases, beside the best other methods? | Not known yet. | [`binary_contest`](results/binary_contest) |
| What do directly called SVs add when only a quarter of the people were called, and do they invent effects? | They add a little and invent nothing. With a strong signal (heritability .05 on 1,200 variants) r2 with the true genetic value rises by .0126 ± .0005, an eighth of what the true genotypes would add (.106); with a signal as in a real trait it rises by .0016 ± .0009, or by .0029 ± .0004 where the called people's trait is shifted. Where SVs have no effects the calls cost at most .0016 ± .0005, and at most 1 in 3,000 gets a clear effect, also with the shift. | [`called_svs`](results/called_svs) |
| Is a whole fit cheaper with a graphics card? | Not known yet. | [`card_fits`](results/card_fits) |
| How much can structural variants add at most, and how close does the fit come? | Given the genotypes of the structural variants (SVs), the best possible score reaches an r2 of .64 instead of .42 where 10% of the SVs have an effect, and .60 instead of .55 where 1% do. The package's fit loses SVs of medium strength: where people x (share of the trait's variance that the SV explains) is 3 to 10, it holds .17 (standard error .05) of an SV and the best score .53 (.06); at 10 to 30 it holds .53 (.08) against .79 (.06). From 30 on both hold all of it, and below 3 there is little to hold. With a signal about as weak as a real trait's (heritability .0008 here), the best score's r2 is .062 instead of .013 where 10% of the SVs have an effect; where 1% do, the gain of .027 (.018) isn't clear of chance. | [`ceilings`](results/ceilings) |
| Where is SV-PGS more accurate than other polygenic score methods, and where less? | SV-PGS is behind in two of twelve scenarios. It loses to ridge regression where every variant has a small effect (.020 in r2, 95% interval .005 to .035). Where many SVs matter (`sv_10_often`) one of its ten fits did not finish in two hours, which counts as behind; in the other nine it is level with the best method. On yes/no traits LDpred2 and MegaPRS have the higher means, within the error. Over the first ten scenarios together it is ahead of every method that ran properly, by .031 (.020 to .042) for the closest, LDAK's elastic net. This is no evidence of a win: its prior was developed on these same traits, and in eight of those ten scenarios five traits are too few to tell it from the best other method. | [`contest`](results/contest) |
| What do structural variants add for other methods when every variant of the region is there? | Not known yet. | [`contest_all_records`](results/contest_all_records) |
| With few cases or weak power, is SV-PGS as accurate as the best other method? | Not known yet. | [`contest_few_cases`](results/contest_few_cases) |
| On 24 fresh traits per scenario, where is SV-PGS more accurate than other methods, and where less? | Not known yet. | [`contest_fresh`](results/contest_fresh) |
| Is SV-PGS right about how sure it is? | Not known yet. | [`correctness`](results/correctness) |
| What drives the accuracy of SV-PGS: people, heritability, the share of causal variants, or something else? | Not known yet. | [`drivers`](results/drivers) |
| Where does the fit lose accuracy: in the prior it learns, or in its approximation? | Not known yet. | [`error_profile`](results/error_profile) |
| Do structural variants help to predict gene expression? | Not known yet. | [`expression`](results/expression) |
| How much could it help a score to know what each variant does to the genome? | Not known yet. | [`function_annotations`](results/function_annotations) |
| Do the annotations of a structural variant predict which genes it moves? | Not known yet. | [`function_expression`](results/function_expression) |
| Do variants that break the same gene in the same way help each other in a polygenic score? | Not known yet. | [`gene_sharing`](results/gene_sharing) |
| Do different structural variants that break the same gene change its expression alike? | Not known yet. | [`gene_sharing_expression`](results/gene_sharing_expression) |
| Why does the fit lose structural variants of medium strength? | Not known yet. | [`medium_svs`](results/medium_svs) |
| How long does a fit have to search for other solutions? | Four random orders are not enough. For one trait at 30,000 people they give scores that differ from those after 64 orders by .16 of their standard deviation (at most .125 was allowed), and an r2 with the genetic value of .242 instead of .259. How many are enough is not known yet. | [`mode_search`](results/mode_search) |
| Is the rewritten search of the prior better than the one in main? | No. Over the 6 of twelve traits that both searches finished, r2 is -.0037 (95% interval -.0248 to +.0173); the rule asked for +.01 with the whole interval above zero. The rewritten search ran over 3,000 seconds on the other 6, of which main finishes 5 in 175 to 1,410 seconds, and took 2.7 times as long on those it finished. Main keeps its search, and the rewritten one was never part of it. | [`prior_loops`](results/prior_loops) |
| Which part of the learned prior costs accuracy on yes/no traits? | The learned density of effect sizes, not what the records' frequency, length and annotations say. With the true density in its place r2 rises by .014 for 20% cases and by .057 for 5% cases, but each number rests on one or two of five traits, and neither is clearly above zero. In the two traits where the learned variance ran away, the bound on the evidence is higher than at the true prior, so a better search alone would keep the bad fit. | [`prior_parts`](results/prior_parts) |
| Does the search for the prior find more when it looks along each penalty weight's whole range? | A little, at six times the cost. On two traits the criterion V rose by .23 nats in one and fell by .18 in the other, while the search took 2,483 s instead of 402 and 1,942 s instead of 308. Neither fit that searched the whole range ended within its limit, so there is no r2 for them, and this search does not go into the package. | [`prior_range`](results/prior_range) |
| Can one pass over the records tell which switched-off parts of the prior are worth trying? | Not known yet. | [`prior_release`](results/prior_release) |
| Can a fit learn how effect sizes change with allele frequency before anything else? | Not known yet. | [`prior_slope`](results/prior_slope) |
| Does the fit miss a better prior because of where its search starts? | No. From a better starting density four traits in strong LD end at most 4.1 nats higher, and r2 doesn't change (mean -.0007, from .4789), while a simpler search on the same data reaches .545. The likely reason was found afterwards and is not shown here: the simpler search assumes another size of effects, which the fit could only learn with its curve over frequency, and it never tried that curve. | [`prior_starts`](results/prior_starts) |
| Does a fit need a class of its own for structural variants? | Not known yet. | [`prior_sv_class`](results/prior_sv_class) |
| Does the score get better when Gibbs sweeps follow the fit? | Not everywhere, so they stay out. With 100 sweeps, r2 falls by .009 (standard error .006) on traits with few large effects, and the rule allowed .002. It rises by .022 (.004) in strong LD with many causal variants and by .014 (.006) on traits with 20% cases; with 5% cases nothing is certain. | [`prior_sweeps`](results/prior_sweeps) |
| How close does the learned prior come to the true one when no variants are in LD? | Within .013 in r2 once every penalty weight is tried, and within .017 before. Trying them raises r2 by .0043 (standard error .0008), from .6891 to .6934, where the true prior reaches .7061: before, the fit used the annotation in 5 of 144 problems, and now in 90. The price is that 82 fits are certified instead of 142, and that a fit takes 33 seconds instead of 5. | [`prior_unlinked`](results/prior_unlinked) |
| Does a fit miss parts of its prior because it never tries them? | In strong LD the fit begins at the wrong size of effects, and trying every weight doesn't yet get it out. Begun with one variance per standardized genotype, which these traits have, r2 rises from .514 to .583 (+.069, 95% interval +.051 to +.086, 16 traits) and every fit converges. With every weight tried it is .586, but most of those fits return a state that their search had already left; where the search's end is kept, .534 remains. For the contest's traits and for SVs it isn't known yet. | [`prior_untried`](results/prior_untried) |
| Can most of the genome get a simple prior, and only the rest the full one? | No. With the full fit's effects kept in the tenth of the genome with the strongest associations and one variance for all effects elsewhere, r2 with the genetic value falls by .037 to .061 in three of four simulated traits (standard errors .003 to .007), where .001 was allowed. In the fourth it rises by .010 (.005), which is not explained yet. | [`quiet_pieces`](results/quiet_pieces) |
| What will a run over many people and many yes/no diseases give, and what can go wrong on the way? | Not run yet. The page says what we expect, written before the first fit. | [`rehearsal`](results/rehearsal) |
| Can diseases learn from each other where in the genome effects lie? | Not known yet. | [`shared_places`](results/shared_places) |
| How long does a whole fit of 100,000 people take, and where does the time go? | It depends on the trait. With 30,000 people, 100,000 records and 16 cores, one simulated trait with 1,000 causal records took 15 minutes to converge (f614e62c), and 28 on an older processor (8d4c36ac, with the same r2). Another draw of 1,000 causal records took 43 minutes on a third processor. With 10,000 causal records the fit wasn't done after 55 minutes, and with 100 not after 52. A disease that 10% of the people have took 21 minutes; one that 1% have got no score at all (84a23460, and again at 5b690bb7). With 100,000 people no fit has converged yet. One ran to its end in 3.8 hours on 16 cores (8d4c36ac), and it was two fits: the first lost the release of the only two annotations it tried, ended uncertified and was refused; about 45 minutes of the time are a second fit from the start, solved from the genotypes. That one isn't certified either: it never tried the annotations, and its search for other modes hadn't settled after 64 orders. Another was in its second search when it was stopped after 3.5 hours on 64 cores (61903549), and it lacked two of the changes named below. | [`speed_100k`](results/speed_100k) |
| How much of a causal SV does the best score hold if near copies of it are around? | Not decided. Two formulas were to be told apart on 28 structural variants (SVs) with near copies: the best score holds .73 of what is the SV's own, one formula says .66 (off by .070, standard error .073), the other .83 (off by -.101, .058). Both are within two standard errors. | [`sv_copies`](results/sv_copies) |
| What do structural variants add to a score? | Yes, once a single SV is strong enough to be found: with 10,000 people and 10% of the SVs causal, which puts 57% of the genetic variance into SVs, r2 with the true genetic value rises from 0.43 to 0.60, by 0.177 (standard error 0.021, 17 traits). Of what only an SV carries the score recovers nearly all from 30 people x explained variance on, but 0.55 (0.09) from 10 to 30 and 0.20 (0.05) from 3 to 10, where the best possible score gets 0.75 and 0.54 on the eight traits for which it is known. Trained on Europeans, the gain per share of the genetic variance in SVs is smaller in admixed Africans than in Europeans, 0.18 against 0.32 (difference 0.14, standard error 0.06, 14 traits). | [`sv_gain`](results/sv_gain) |
| What do structural variants add when every variant is there and the signal is as weak as in a real trait? | Not known yet. | [`sv_gain_all_records`](results/sv_gain_all_records) |
| How well do nearby SNPs and short indels predict each structural variant, over the whole genome? | Not known yet. | [`sv_tagging`](results/sv_tagging) |
| What drives the time and memory of a fit, and can small fits predict a large one? | Not known yet. | [`time_law`](results/time_law) |
| How much does each type of variant matter, and does the fit know how sure it is? | Not known yet. | [`variant_effects`](results/variant_effects) |
| Does a fit need tables of the correlation between records? | Not known yet. | [`without_tables`](results/without_tables) |
| Real traits of 13,950 yeast offspring: is SV-PGS better than ridge regression, and how long does it take? | Not known yet. | [`yeast_crosses`](results/yeast_crosses) |
<!-- /results -->

## Where things are

**In `bench_real/`**, `SV_GAIN_PRESPEC.txt` and `FASTPGS_SCREEN_PRESPEC.txt` are the analysis plans. Each says when it was
written, what had been seen by then, and every later amendment. `sv_gain_meta.py` and `fastpgs_meta.py` carry them out. A
replication in newer participants was planned ([its plan](https://github.com/SauersML/SV-PGS/blob/071cc54520b015b2a72a23f4998ef71f2c052698/benchmarks/bench_real/SV_REPLICATION_PRESPEC.txt))
and dropped on 16 December 2026; no result of it is reported here. `aou_rivals.py`
fits other methods on the same people as a run: LDpred2, and if asked lassosum2 and C+T, whose cost its docstring gives. Only
aggregates leave the workspace.
