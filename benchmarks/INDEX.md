# Where the numbers come from

Made by `python -m benchmarks.index` from the pages, the results' folders and git's history. Don't edit it. **Nothing here was run again for it:** a
row without a problem has all it takes to be made again, and nobody has checked by this that the same numbers come out.

- **44 of 97 results** have a script, a command, commits that git has, data, a time and an answer, and no known fault.
- **7 have no answer, no fits and name no version.** 5 more have no answer and no fits here, but name versions, so numbers may stand
  on the page. This table can't tell a plan from a result that nobody has summed up: read the page before it goes.
- **63 of the 69 about the package's fits** name no commit since d0c49a9b (2026-12-17). Measured traits are fitted in another way since then, so these results say
  how the package did on them, and not how it does now.
- **37 of 79 paragraphs and tables** with measured numbers on the other pages name no result. In a plan, such as `CONTEST.md`, most of these are limits and sizes and
  not measurements.

## Results

`Script` is on main, or at the commit behind it. `Commits` are those of the fits, or those that the page names if its tables have none, the newest first. `Time` is the sum over
the fits that stored theirs, each on the cores it had.

| Result | Script | Commits | Newest | Seeds | Data | Time | Problems |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [ancestry](results/ancestry) | `own_effects.py`, `ancestry.py` | c27ced7e, c9f1c9cf, 0023af03 and 10 more | 2026-12-17 | 0 to 9 |  | 136 h in 2586 fits | has no command; c27ced7e: the penalty weights were judged by another evidence, so compare these fits only with each other; doesn't say what the data are |
| [binary](results/binary) | `polygenic_binary.py` at e80787fa | ecc5f118, b22106ef, 62a031c8 and 4 more | 2026-12-16 | 0 to 3 | made up | 5 h on 16 cores |  |
| [called_svs](results/called_svs) | `called_svs.py` at 6b27f6da | 6b27f6da | 2026-12-16 | 0 to 39 | made up | 1.2 h in 1600 fits |  |
| [card_sweeps](results/card_sweeps) | `card_sweeps.py` | 7c049120 | 2026-12-17 |  | made up | 0.0995 h in 108 fits |  |
| [ceilings](results/ceilings) | `sv_value.py` at 4b595f44, `prior_study/tagging.py`, `prior_study/ceiling.py`, `prior_study/ceiling_tables.py` | da5fcc69, 13864218 | 2026-12-16 | 0 to 31 | traits made up on public 1000 Genomes haplotypes | 95.1 h in 714 fits |  |
| [contest](results/contest) | `r_environment.sh`, `rivals_environment.sh`, `prior_study/cohort.py`, `prior_study/traits.py`, `contest.py` | 23ddda21, d53a11a2, 3a9b702d and 9 more | 2026-12-17 | 0 to 9 | traits made up on public 1000 Genomes haplotypes | 76.8 h in 1240 fits |  |
| [contest_few_cases](results/contest_few_cases) |  | d3707deb, 1c515e1e | 2026-12-17 |  |  |  | names no script; doesn't say what the data are; doesn't say how long it takes |
| [contest_fresh](results/contest_fresh) |  |  |  |  |  |  | no answer yet, no fits here, and no version named |
| [contest_realistic](results/contest_realistic) | `prior_study/cohort.py`, `averages/learn_law.py` | e264103a, 8219318f, 5ab2e913 and 1 more | 2026-12-17 |  | traits made up on public 1000 Genomes haplotypes |  | no answer yet and no fits here, but the page names versions: read it, it can hold numbers |
| [contest_sizes](results/contest_sizes) | `prior_study/cohort.py`, `sizes.py` | 307f6956, 0c139f4c, b5d6f555 and 3 more | 2026-12-17 |  | traits made up on public 1000 Genomes haplotypes |  | has no command; git doesn't have 44117e98, f561d2c4; doesn't say how long it takes |
| [convergence](results/convergence) | `prior_study/convergence.py` at 7ebc3d52, `prior_study/cohort.py`, `prior_study/traits.py`, `prior_study/arms.py` | 22f9c7f3, 94c9d4b9, 7ebc3d52 and 5 more | 2026-12-16 |  | made-up traits on public 1000 Genomes haplotypes | the page says 12 minutes |  |
| [correctness](results/correctness) | `correctness.py`, `coverage_parts.py` at 6f25ce44 | b4f54eb3, 1d8f0355, 1e5c91de and 2 more | 2026-12-17 | 0 to 99, 1000 to 1059 |  | 26.5 h in 5120 fits | b4f54eb3, 1d8f0355: a measured trait's learned law had too much variance where covariates explain a record; b4f54eb3, 1d8f0355, 1e5c91de: the yes/no sampler went on past the end of an effect's likelihood; 1e5c91de: the penalty weights were judged by another evidence, so compare these fits only with each other; b4f54eb3, 1d8f0355, 1e5c91de: structural variants without their own strength, as the stores have no `sv_length`; repaired in 9657e357; doesn't say what the data are |
| [drivers](results/drivers) | `run.py`, `drivers_map.py` |  |  |  | made up |  | no answer yet, no fits here, and no version named |
| [error_profile](results/error_profile) |  | 00588216, a4c4258a | 2026-12-16 | 0 to 31 | traits made up on public 1000 Genomes haplotypes | 69.2 h in 352 fits | names no script |
| [estimated_genotypes](results/estimated_genotypes) | `prior_study/cohort.py`, `prior_study/traits.py`, `estimated_genotypes.py` |  |  |  | traits made up on public 1000 Genomes haplotypes |  | no answer yet, no fits here, and no version named |
| [evolved_traits](results/evolved_traits) | `evolve.py`, `evolved_law.py` at 9bb1103e, `evolved_traits.py`, `law_test.py` | 89faba7a, 65a65b04, 6e4ae5e7 and 5 more | 2026-12-17 | 0 to 47 | made up | 68.2 h in 2153 fits | no answer yet |
| [exact_posterior](results/exact_posterior) | `prior_study/exact_posterior.py` at e70000a0 | e70000a0, c38a9884 | 2026-12-16 | 200 to 215 | traits made up on public 1000 Genomes haplotypes | 23 h in 384 fits |  |
| [expression](results/expression) | `reproduce.py`, `rivals_environment.sh`, `bench_real/fetch_mage.py` at a7d79ec7, `expression.py` at a7d79ec7, `expression_tagging.py` at a7d79ec7, `contest.py`, `expression_gain.py` at a7d79ec7 | 975db33a, c04cf75f | 2026-12-16 | 0 to 4 | public 1000 Genomes genotypes and MAGE expression | 55.8 h in 658 fits |  |
| [factorised_posterior](results/factorised_posterior) | `evolved_traits.py`, `factorised.py` at d3ac9a76, `stretches.py` at d3ac9a76 | d3ac9a76, 6e4ae5e7 | 2026-12-17 |  | made up | the page says 2 to 4 minutes | d3ac9a76: the penalty weights were judged by another evidence, so compare these fits only with each other |
| [few_cases](results/few_cases) | `run.py`, `drivers_map.py` |  |  |  | made up |  | no answer yet, no fits here, and no version named |
| [few_cases_sources](results/few_cases_sources) | `few_cases_sources.py` at 07a8ce9a | 07a8ce9a | 2026-12-17 |  |  |  | doesn't say what the data are; doesn't say how long it takes |
| [first_stage](results/first_stage) | `prior_study/cohort.py`, `prior_study/traits.py`, `prior_study/arms.py`, `prior_study/convergence.py` at 7ebc3d52 | 706add37, 7ebc3d52, 2a82a05d and 9 more | 2026-12-16 | 0 to 7 | made-up traits on public 1000 Genomes haplotypes | 9.47 h in 219 fits |  |
| [forty_cases](results/forty_cases) | `rare_disease.py`, `contest.py` | 6e763e4f, 1cc1fb89, 361636e6 and 11 more | 2026-12-17 | 0 to 9 | made up | 45.8 h in 272 fits |  |
| [function_annotations](results/function_annotations) | `prior_study/cohort.py`, `function_prior.py` at 44169056 | a3d97b7a, ee1f0360, f5243ea7 and 2 more | 2026-12-17 | 0 to 31 | made-up traits on public 1000 Genomes haplotypes, and public tables of the human genome |  | doesn't say how long it takes |
| [function_expression](results/function_expression) | `bench_real/fetch_mage.py` at 44169056, `function_expression.py` at 44169056 |  |  |  | public 1000 Genomes genotypes and MAGE expression |  | names no commit; doesn't say how long it takes |
| [gene_columns](results/gene_columns) | `prior_study/gene_prediction.py` | ff92a7e3 | 2026-12-16 |  |  |  | has no command; no answer yet; doesn't say what the data are; doesn't say how long it takes |
| [gene_sharing](results/gene_sharing) | `gene_ceiling.py`, `prior_study/gene_gain.py`, `prior_study/gene_prediction.py`, `prior_study/genes.py` | ff92a7e3, 03d2e24f, f79859e6 and 1 more | 2026-12-16 | 0 to 31 | made up | 64.5 h in 1152 fits | has no command; no answer yet |
| [gene_sharing_expression](results/gene_sharing_expression) | `bench_real/fetch_mage.py` at 44169056, `breaking_variants.py` at 44169056 |  |  |  | public 1000 Genomes genotypes and MAGE expression | the page says 22 minutes | names no commit |
| [gene_sharing_yes_no](results/gene_sharing_yes_no) |  | 59accff7 | 2026-12-16 | 0 to 15 | made up | 3.65 h in 192 fits | names no script |
| [harmless](results/harmless) | `harmless.py` | 2ba1e8b8, ecf34d31 | 2026-12-17 | 0 to 9 |  | 18.1 h in 2276 fits | doesn't say what the data are |
| [hunt](results/hunt) | `r_environment.sh`, `rivals_environment.sh`, `hunt.py` |  |  |  | made up |  | no answer yet, no fits here, and no version named |
| [independent_directions](results/independent_directions) | `independent_directions.py` at 7b9be1a0, `closed_weights.py` at fd89a071 | fd89a071, 7b9be1a0, 74997bf1 | 2026-12-17 |  | made up | 0.304 h in 26 fits |  |
| [independent_pieces](results/independent_pieces) | `independent_pieces.py` at eb94b166 | eb94b166 | 2026-12-16 |  | traits made up on public 1000 Genomes haplotypes | the page says 15 minutes |  |
| [interval_coverage](results/interval_coverage) | `prior_study/convergence.py` at bf1e0094, `prior_study/arms.py` | c8f9eb78, 4f41fd8b, 975db33a | 2026-12-16 | 5 to 7 | made-up traits on public 1000 Genomes haplotypes | 3 h on 16 cores |  |
| [law_from_statistics](results/law_from_statistics) | `law_test.py` | e1008612 |  |  | made up | 0.198 h in 8 fits | `law_from_statistics.py` is in no commit that the page names; git doesn't have e1008612 |
| [ld_pieces](results/ld_pieces) | `ld_pieces.py` at cd9aaa30 | cd9aaa30 | 2026-12-17 |  | traits made up on public 1000 Genomes haplotypes | the page says 2 minutes |  |
| [learn_on_genotypes](results/learn_on_genotypes) | `averages/learn_law.py`, `averages/learn_on_genotypes.py`, `law_test.py`, `run_commit.py`, `averages/slope_shift.py` at 29a9f076 | 35b6215d, 810c95fe, 17d09b91 and 1 more | 2026-12-17 | 0 to 7 | made up | 1.6 h in 136 fits | 810c95fe: the learned law of a measured trait ran away, so its r2, intervals and laws don't count; 35b6215d, 810c95fe: a measured trait's learned law had too much variance where covariates explain a record; 810c95fe: a law learned outside the package took its scale from everybody, not from the people of the fit; 17d09b91, fda3bdd7: the penalty weights were judged by another evidence, so compare these fits only with each other |
| [learning_schedules](results/learning_schedules) | `law_test.py`, `averages/learn_law.py` | d74448e6 | 2026-12-17 |  | made up | 0.259 h in 30 fits | d74448e6: the penalty weights were judged by another evidence, so compare these fits only with each other |
| [likelihood](results/likelihood) | `likelihood.py` |  |  |  |  |  | no answer yet, no fits here, and no version named |
| [limits](results/limits) | `summarize.py` | 906c0c47, 73a17071, b08edabc and 4 more | 2026-12-17 |  |  | 0.343 h in 82 fits | 11dfdba0, ea08d964: the learned law of a measured trait ran away, so its r2, intervals and laws don't count; b08edabc, 11dfdba0, ea08d964, 76b07aec, c112d02f: a measured trait's learned law had too much variance where covariates explain a record; doesn't say what the data are |
| [look_beyond](results/look_beyond) | `look_beyond.py` at 472f826c | f7c632fd | 2026-12-17 | 100 to 159 |  | the page says half an hour | f7c632fd: a measured trait's learned law had too much variance where covariates explain a record; f7c632fd: structural variants without their own strength, as the stores have no `sv_length`; repaired in 9657e357; doesn't say what the data are |
| [medium_svs](results/medium_svs) | `prior_study/medium_svs.py` | 00588216, a4c4258a | 2026-12-16 |  | traits made up on public 1000 Genomes haplotypes |  | doesn't say how long it takes |
| [million_records](results/million_records) | `panel_parts.py`, `panel_cohort.py`, `million_ridge.py` at ae6d5bb3, `million_logistic_ridge.py` at ae6d5bb3, `run_commit.py`, `million_sweeps.py` at ae6d5bb3 | ddc6839d, ad9e7b4e, b6c83605 and 1 more | 2026-12-17 | 0 to 99, 20261217 | traits made up on public 1000 Genomes haplotypes | 58.1 h in 381 fits |  |
| [mode_search](results/mode_search) | `polygenic_traits.py` at 13058112 | f614e62c, 13058112 | 2026-12-16 |  | made up |  | has no command; doesn't say how long it takes |
| [one_strong_record](results/one_strong_record) | `one_strong_record.py` | 7b633120, 156b8488, 9d87c1e6 and 3 more | 2026-12-17 | 0 to 143 |  | 5.3 h in 864 fits | 7b633120, 156b8488: the penalty weights were judged by another evidence, so compare these fits only with each other; doesn't say what the data are |
| [own_class](results/own_class) | `prior_study/own_class.py` | e976bc07, b463a9cb, 0474563e | 2026-12-16 | 0 to 31 | traits made up on public 1000 Genomes haplotypes | 5.97 h in 2912 fits |  |
| [packed_codes](results/packed_codes) | `imputed_people.py` at 5d61db29, `stored_size.py` at 5d61db29, `store_speed.py` at 5d61db29, `true_read.py` at 5d61db29 | 9a0bc370, 3df07cfa, ace88a13 and 3 more | 2026-12-17 |  | made up | the page says 28 minutes |  |
| [pieces_or_panels](results/pieces_or_panels) | `pieces_or_panels.py` at e1557c11 | 3ac80fc6, e1557c11, 28f1fe1e | 2026-12-17 | 0 to 8 | made up | the page says half an hour |  |
| [place_weights](results/place_weights) |  | dac8df51 | 2026-12-17 |  |  |  | names no script; doesn't say what the data are; doesn't say how long it takes |
| [place_weights_fits](results/place_weights_fits) | `correctness.py` | 21cb42d0, 70898675, 0062cba5 and 3 more | 2026-12-17 | 0 to 19 | made up | 11.4 h in 1440 fits |  |
| [posterior_draws](results/posterior_draws) | `posterior_draws.py` at cf3fdc0f, `posterior_steps.py` at d9308125 | d9308125, cf3fdc0f | 2026-12-17 | 1000 to 1011 |  | 4.43 h in 1008 fits | doesn't say what the data are |
| [prior_ends](results/prior_ends) | `prior_study/strong_ld.py` at 0387fa77, `prior_study/cohort.py`, `prior_study/traits.py`, `prior_study/arms.py` | ee4955a6, 0387fa77 | 2026-12-16 | 0 to 1, 32 to 47 | made-up traits, some on public 1000 Genomes haplotypes | 2 h on 8 cores |  |
| [prior_loops](results/prior_loops) | `prior_study/arms.py` | 268bf873, 8d4c36ac, e02d5109 and 1 more | 2026-12-16 | 0 to 2 | traits made up on public 1000 Genomes haplotypes | 138 h in 102 fits |  |
| [prior_one_start](results/prior_one_start) | `correctness.py`, `prior_study/unlinked.py` at 1d86522e, `weak_yes_no_seeds.py` at experiment/prior_one_start/15d1d87c | 396cccdb, 156b8488, 1bb5c991 and 1 more | 2026-12-17 | 0 to 7, 500 to 529 | made up | 0.3 h on 16 cores | 396cccdb, 156b8488: the penalty weights were judged by another evidence, so compare these fits only with each other; 396cccdb, 156b8488: structural variants without their own strength, as the stores have no `sv_length`; repaired in 9657e357 |
| [prior_parts](results/prior_parts) | `sweeps_after_fit/ladder.py` at 77ccc7f5 | 3a8b2712 | 2026-12-16 | 0 to 4 |  | 3.3 h in 30 fits | doesn't say what the data are |
| [prior_range](results/prior_range) | `prior_range/count_scan.py` at c3c67b92 | 57d7bfb4, ff8ccc4d | 2026-12-16 | 0 | traits made up on public 1000 Genomes haplotypes | 1.72 h in 14 fits |  |
| [prior_release](results/prior_release) |  | b1eb88a0 | 2026-12-16 |  | traits made up on public 1000 Genomes haplotypes | 1.09 h in 1291 fits | names no script |
| [prior_slope](results/prior_slope) | `prior_study/strong_ld.py` at 82609d56, `prior_study/cohort.py`, `prior_study/traits.py`, `prior_study/arms.py` | 89febc33, 8ceae7f1, 67fa5611 and 1 more | 2026-12-16 | 0 to 6, 8 to 19, 21 to 29, 31 to 47 | made up, in part on public 1000 Genomes haplotypes | 39.8 h in 350 fits |  |
| [prior_starts](results/prior_starts) | `prior_study/strong_ld.py` at 385ee0d4 | a4c61bcf, e6a85863, 85f23eea | 2026-12-16 | 9 to 10, 13, 15 | made up | 0.25 h on 8 cores |  |
| [prior_sweeps](results/prior_sweeps) | `prior_study/cohort.py`, `prior_study/traits.py`, `sweeps_after_fit/after_fit.py` at 77ccc7f5, `sweeps_after_fit/ladder.py` at 77ccc7f5, `sweeps_after_fit/dense_fit.py` at 930eabbb | 930eabbb, 3a8b2712 | 2026-12-16 | 0 to 4, 9 to 11, 13 to 15 | traits made up on public 1000 Genomes haplotypes | 15 h in 810 fits |  |
| [prior_unlinked](results/prior_unlinked) | `prior_study/unlinked.py` at 2b3c20bd | 627546ed, ed5f4199 | 2026-12-16 | 500 to 515 | made up | 0.25 h on 15 cores |  |
| [prior_untried](results/prior_untried) | `prior_study/strong_ld.py` at ef53ecac | 02bc3f1e, 4333d6f7, 627546ed and 1 more | 2026-12-16 | 8 to 11, 13 to 15, 32 to 47 | made up | 2 h on 16 cores |  |
| [published_law](results/published_law) | `averages/yes_no.py`, `prior_study/known_law.py`, `law_test.py` | ddc6839d | 2026-12-17 | 0 to 3 | traits made up on public 1000 Genomes haplotypes |  | doesn't say how long it takes |
| [quiet_pieces](results/quiet_pieces) | `quiet_ceiling.py` at 602fb0c7, `quiet_pieces.py` at 602fb0c7 | a6b97a43, 602fb0c7, f614e62c and 1 more | 2026-12-16 |  | made up | the page says 11 minutes |  |
| [read_widths](results/read_widths) | `read_widths.py` at 5961fcb5 | 5961fcb5 | 2026-12-16 |  | made up | 0.165 h in 150 fits |  |
| [rehearsal](results/rehearsal) |  |  |  |  | traits made up on public 1000 Genomes haplotypes | the page says 200 to 6,000 seconds | names no script; names no commit |
| [related_diseases](results/related_diseases) | `prior_study/related_diseases.py` | ce4e83f8 | 2026-12-17 | 0 to 59 | traits made up on public 1000 Genomes haplotypes | the page says 22 minutes |  |
| [related_traits](results/related_traits) | `related_traits.py` | 5ef85e73, c9738320, 2b6e0da2 | 2026-12-17 |  | made up |  | no answer yet and no fits here, but the page names versions: read it, it can hold numbers |
| [reported_relations](results/reported_relations) | `prior_study/reported_relations.py` | f95e3299 | 2026-12-17 |  | traits made up on public 1000 Genomes haplotypes |  | no answer yet and no fits here, but the page names versions: read it, it can hold numbers |
| [search_orders](results/search_orders) | `many_traits.py`, `search_orders.py` at 32aaeb7b | 32aaeb7b | 2026-12-16 |  |  | 2.07 h in 12 fits | doesn't say what the data are |
| [shared_class](results/shared_class) | `prior_study/shared_class.py`, `prior_study/shared_class_likelihood.py` |  |  |  | traits made up on public 1000 Genomes haplotypes |  | no answer yet, no fits here, and no version named |
| [shared_effects](results/shared_effects) | `prior_study/chains_together.py`, `prior_study/shared_effects.py` | ce4e83f8 | 2026-12-17 | 0 to 29 | traits made up on public 1000 Genomes haplotypes | the page says 4 to 10 minutes |  |
| [shared_places](results/shared_places) | `prior_study/shared_places.py` | fe86a9f5, 94a2b321, caf583d7 | 2026-12-16 | 0 to 9 | traits made up on public 1000 Genomes haplotypes | the page says 20 minutes |  |
| [silent](results/silent) | `prior_study/cohort.py`, `prior_study/traits.py`, `contest.py`, `silent.py` | d4a9190a, 0c139f4c | 2026-12-17 | 330 to 341 | traits made up on public 1000 Genomes haplotypes | 2.47 h in 81 fits | no answer yet |
| [simulated_ld](results/simulated_ld) | `ld_reach.py` |  |  |  | traits made up on public 1000 Genomes haplotypes | the page says 2 minutes | names no commit |
| [solution_weights](results/solution_weights) | `correctness.py`, `solution_weights_shapes.py` at 66a5776c, `solution_weights_candidate.py` at 66a5776c, `solution_weights.py` at 66a5776c, `solution_weights_ridge.py` at 66a5776c, `solution_weights_table.py` at 66a5776c | 66a5776c | 2026-12-17 | 410 from 1 to 599 | made up | 23.6 h in 2605 fits |  |
| [speed_100k](results/speed_100k) | `ld_reach.py`, `speed.py`, `scale_fit.py` at 5b0175a8 | b08edabc, 5ab2e913, c5a4da47 and 39 more | 2026-12-17 | 0 to 1 | traits made up on public 1000 Genomes haplotypes | the page says two minutes | b08edabc, 5ab2e913: a measured trait's learned law had too much variance where covariates explain a record; c5a4da47: the penalty weights were judged by another evidence, so compare these fits only with each other |
| [sv_copies](results/sv_copies) | `prior_study/ceiling.py`, `prior_study/ceiling_tables.py` | da5fcc69 | 2026-12-16 | 100 to 163 | traits made up on public 1000 Genomes haplotypes | 0.596 h in 54 fits |  |
| [sv_gain](results/sv_gain) | `prior_study/sv_gain.py`, `prior_study/cohort.py`, `prior_study/traits.py`, `prior_study/arms.py`, `prior_study/tagging.py` | 13864218 | 2026-12-16 | 0 to 17 | traits made up on public 1000 Genomes haplotypes | 113 h in 1008 fits |  |
| [sv_gain_all_records](results/sv_gain_all_records) |  | cd0941b2, a941fb4e, c38a9884 and 1 more | 2026-12-16 | 200 to 215 |  | 146 h in 1536 fits | names no script; doesn't say what the data are |
| [sv_grid](results/sv_grid) | `sv_grid_theory.py` at 44169056, `sv_grid.py` at c22111b7 | c22111b7 | 2026-12-17 |  | traits made up on public 1000 Genomes haplotypes | 46 h in 116 fits |  |
| [sv_losses](results/sv_losses) | `averages/sv_in_law.py`, `sv_sites.py`, `sv_losses.py` | 41ce36a2, f908de81, 591f4350 and 6 more | 2026-12-17 |  | made up |  | f908de81, b08edabc: a measured trait's learned law had too much variance where covariates explain a record; doesn't say how long it takes |
| [sv_pays](results/sv_pays) | `prior_study/altered.py`, `prior_study/cohort.py`, `prior_study/traits.py`, `prior_study/tagging.py`, `sv_study_by_trait.py` at 125a8730, `sv_pays.py` at 125a8730, `prior_study/arms.py` | a6be28f8, c03e1396, b69653a6 and 1 more | 2026-12-16 | 0 to 17 | made-up traits on public 1000 Genomes haplotypes | 21 h on 8 cores |  |
| [theory](results/theory) | `theory_score.py` at 44169056, `sv_study_prediction.py` at experiment/theory, `prior_study/cohort.py`, `prior_study/tagging.py`, `sv_study_by_trait.py` at 44169056 | 52db1e10, 8330be9f, 008bbbd0 and 3 more | 2026-12-16 | 0 to 13, 200 to 215 | made-up traits on public 1000 Genomes haplotypes | 3 h on 16 cores |  |
| [time_law](results/time_law) | `time_law.py` at 2831ead6, `factor_spread.py` at b833ed38 | b833ed38, 9a2e9299, 8eabc60f and 3 more | 2026-12-16 | 0 to 2 | made up | 4.66 h in 928 fits |  |
| [traits_in_one_read](results/traits_in_one_read) | `averages/traits_beside.py` at 6eeda0b6 | 73a17071, 5568d390 | 2026-12-17 | 0 |  | 1.15 h in 27 fits | 5568d390: a measured trait's learned law had too much variance where covariates explain a record; 5568d390: a law learned outside the package took its scale from everybody, not from the people of the fit; doesn't say what the data are |
| [trial_budget](results/trial_budget) | `rare_disease.py`, `contest.py` | 1b18cd89, caf32d97 | 2026-12-17 | 0 to 9 | made up | 3.53 h in 22 fits |  |
| [variant_effects](results/variant_effects) | `run.py`, `variant_effects.py`, `panel_people.py`, `evolve.py`, `evolved_traits.py`, `sv_links.py` at 6e511b4a | d74448e6, b2fd9e43, 6e511b4a | 2026-12-17 |  | made up | the page says 4 minutes |  |
| [weak_signal](results/weak_signal) | `prior_study/convergence.py` at bf1e0094 | bf1e0094 | 2026-12-16 | 0 to 4 | made-up traits on public 1000 Genomes haplotypes | the page says 3 to 83 minutes |  |
| [weight_functions](results/weight_functions) | `many_traits.py`, `weight_functions.py` at 6d8c265a | 2f1c674c, 6d8c265a | 2026-12-16 |  | made up |  | doesn't say how long it takes |
| [wide_blocks](results/wide_blocks) | `wide_blocks.py` at e7f6aada | e7f6aada | 2026-12-16 |  | made up | 9.63 h in 414 fits |  |
| [window_rounds](results/window_rounds) | `speed.py` | aa711fe8, d6df38c4, d2d6d0a8 and 9 more | 2026-12-17 | 1 | made up | 14.5 h in 12 fits |  |
| [without_tables](results/without_tables) |  | a7bd5467, b28a991e | 2026-12-16 | 0 to 2 | made up | 3.08 h in 26 fits | names no script |
| [wrong_priors](results/wrong_priors) | `wrong_priors.py` at 1267177f | 4a2078f9, ecf34d31, 438e008b and 1 more | 2026-12-17 | 20 from 0 to 76 |  | 1.81 h in 120 fits | doesn't say what the data are |
| [yardstick](results/yardstick) | `yardstick.py` | b43345b9, 3103129b, b94947e4 | 2026-12-17 | 1000200 to 1000211 | made up | 41.1 h in 954 fits | b43345b9: the penalty weights were judged by another evidence, so compare these fits only with each other |
| [yeast_crosses](results/yeast_crosses) | `yeast_crosses.py`, `methods.py`, `contest.py` | 431b6d6c | 2026-12-17 |  | public yeast crosses or strains | the page says five minutes | no answer yet and no fits here, but the page names versions: read it, it can hold numbers |
| [yeast_strains](results/yeast_strains) | `yeast_strains.py` | c37523a6 | 2026-12-16 |  | public yeast crosses or strains |  | no answer yet and no fits here, but the page names versions: read it, it can hold numbers |

## Numbers on other pages

One row for each section with measured numbers: the results it links to, and how many problems each has above.

| Page | Section | With numbers | Rests on |
| --- | --- | --- | --- |
| [README.md](../README.md) | SV-PGS | 1 | yardstick: 1 open; [when_svs_help.md](../docs/when_svs_help.md) |
| [README.md](../README.md) | Try it | 1 | [what_drives_accuracy.md](../docs/what_drives_accuracy.md); [files.md](../docs/files.md); its own commands |
| [docs/what_drives_accuracy.md](../docs/what_drives_accuracy.md) | What drives accuracy | 2 | ceilings |
| [docs/what_drives_accuracy.md](../docs/what_drives_accuracy.md) | 1. It matters most whom the score was trained on | 1 | sv_gain |
| [docs/what_drives_accuracy.md](../docs/what_drives_accuracy.md) | 2. A variant counts once it is strong enough to be found | 3 | ceilings |
| [docs/what_drives_accuracy.md](../docs/what_drives_accuracy.md) | 3. SVs help if their effects are larger than other variants', and then with every method | 5 | sv_gain; contest; ceilings; called_svs; sv_gain_all_records: 2 open; expression |
| [docs/what_drives_accuracy.md](../docs/what_drives_accuracy.md) | 4. In a small study, a measured trait loses most by what the fit has to learn | 3 | correctness: 5 open; learn_on_genotypes: 4 open |
| [docs/what_drives_accuracy.md](../docs/what_drives_accuracy.md) | 5. For yes/no traits the fit learns too little, and ridge regression can be better | 1 | binary; forty_cases; correctness: 5 open |
| [docs/what_drives_accuracy.md](../docs/what_drives_accuracy.md) | What we had expected, wrongly | 1 | sv_gain; ceilings |
| [docs/when_svs_help.md](../docs/when_svs_help.md) | The rule | 2 | sv_gain |
| [docs/when_svs_help.md](../docs/when_svs_help.md) | What was simulated | 2 | sv_gain |
| [docs/when_svs_help.md](../docs/when_svs_help.md) | Results | 8 | sv_pays; sv_gain |
| [docs/when_svs_help.md](../docs/when_svs_help.md) | How well SNPs predict SVs in real people | 2 | expression; sv_gain |
| [docs/when_svs_help.md](../docs/when_svs_help.md) | What this can't show | 1 | sv_gain |
| [docs/files.md](../docs/files.md) | `accuracy.tsv`: how good the first model is in the people held out from it | 1 | no source: “Column --- --- trait , kind the trait, and …” |
| [docs/files.md](../docs/files.md) | `held_out_scores.tsv`, and the table that `sv-pgs score` writes | 2 | correctness: 5 open |
| [docs/files.md](../docs/files.md) | `variant_types.tsv`: what each type of variant contributes | 3 | variant_effects; evolved_traits: 1 open |
| [docs/running.md](../docs/running.md) | Graphics cards | 1 | no source: “There is nothing to choose: the commands use every …” |
| [docs/running.md](../docs/running.md) | What each variant does to genes | 1 | no source: “sv-pgs annotate STORE TABLES before the fit adds more: …” |
| [docs/formats.md](../docs/formats.md) | What each variant does | 2 | no source: “writes annotations into a store that sv-pgs import made, …”; no source: “--- --- gene_change what happens to a gene, the …” |
| [docs/formats.md](../docs/formats.md) | The scores | 3 | correctness: 5 open |
| [docs/biobank.md](../docs/biobank.md) | Choices | 1 | likelihood: 1 open |
| [benchmarks/README.md](../benchmarks/README.md) | Benchmarks | 1 | no source: “Question Where Data --- --- --- Is a version …” |
| [benchmarks/CONTEST.md](../benchmarks/CONTEST.md) | Methods | 1 | no source: “Name Method Reads Lowest allele frequency --- --- --- …” |
| [benchmarks/CONTEST.md](../benchmarks/CONTEST.md) | Data | 1 | no source: “- People are mosaics of the public 1000 Genomes …” |
| [benchmarks/CONTEST.md](../benchmarks/CONTEST.md) | Measured outcomes | 1 | no source: “- The genetic value is unknown. The main measure …” |
| [benchmarks/CONTEST.md](../benchmarks/CONTEST.md) | Seeds | 3 | no source: “- 5 and 6 settle open options of the …”; no source: “- megaprs with more than 10,000 people, whose correlations …”; no source: “- sbayesrc_plain , the same: its default, 0.383, with …” |
| [benchmarks/CONTEST.md](../benchmarks/CONTEST.md) | Fresh traits | 2 | no source: “- What: 24 traits for each of the ten …”; no source: “- A scenario's verdict: each method's genetic_r2 less SV-PGS's …” |
| [benchmarks/CONTEST.md](../benchmarks/CONTEST.md) | Few cases and weak power | 5 | no source: “- Traits: the effects of sparse and of infinitesimal …”; no source: “- Measures: r2 with the true genetic value, and …”; no source: “- No score: beside each verdict the table counts, …”; no source: “- Verdict: for each of the two kinds of …”; no source: “- Cost: the other methods need about 17 minutes …” |
| [benchmarks/CONTEST.md](../benchmarks/CONTEST.md) | Many acting variants and few cases, against ridge regression | 2 | no source: “- Traits: infinitesimal with 0.5, 1, 2 and 5% …”; no source: “- Expected: in r2 over the four case shares …” |
| [benchmarks/CONTEST.md](../benchmarks/CONTEST.md) | Rare diseases in 100,000 people | 6 | no source: “- Diseases: 48 made-up ones in one new cohort …”; no source: “- Methods: logistic_ridge with the genes' share of the …”; no source: “- Limits of the other tools: written on 17 …”; no source: “- gblup was taken out the same day at …”; no source: “- Verdict: failed , passed and open as for …”; no source: “- Expected , in r2 over the best logistic …” |
| [benchmarks/CONTEST.md](../benchmarks/CONTEST.md) | Sizes | 2 | no source: “1. 10,000 training people at heritability 5%, where every …”; no source: “2. 100,000 training people at heritability 0.7% and 5%. …” |
| [benchmarks/CONTEST.md](../benchmarks/CONTEST.md) | Measures | 4 | no source: “- Main: genetic_r2 , the squared correlation of the …”; no source: “- Main comparison: for each other method, records all …”; no source: “- Also reported: the outcome's R2 or AUC beyond …”; no source: “The time limit is two hours for one fit …” |
| [benchmarks/CONTEST.md](../benchmarks/CONTEST.md) | The final comparison | 4 | no source: “- What: seeds 10 to 14, all ten scenarios, …”; no source: “- Limits: two hours and 8 cores for a …”; no source: “- Ahead of a method in one comparison: SV-PGS …”; no source: “- Ran properly: in at least 80% of the …” |
