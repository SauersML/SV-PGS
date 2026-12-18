# Where the numbers come from

Made by `python -m benchmarks.index` from the pages, the results' folders and git's history. Don't edit it. **Nothing here was run again for it:** a
row without a problem has all it takes to be made again, and nobody has checked by this that the same numbers come out.

- **44 of 99 results** have a script, a command, commits that git has, data, a time and an answer, and no known fault.
- **3 of 99** name a commit from d0c49a9b on, since when a measured trait's effects are sampled. What the others say of measured traits is about
  a fit that the package no longer has.
- **51 of 83 paragraphs and tables** with measured numbers on the other pages name no result. In a plan, such as `CONTEST.md`, most of these are limits and sizes and
  not measurements.

## Results

`Script` is on main, or at the commit behind it. `Commits` are those of the fits, or those that the page names if its tables have none, and `Newest` is the day of the latest. `Time` is the sum over
the fits that stored theirs, each on the cores it had.

| Result | Script | Commits | Newest | Seeds | Data | Time | Problems |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [ancestry](results/ancestry) | `own_effects.py`, `ancestry.py` | 9182be2e, dc1b7045, c9f1c9cf and 10 more | 2026-12-17 | 0 to 9 |  | 136 h in 2586 fits | has no command; c27ced7e: the penalty weights were judged by another evidence, so compare these fits only with each other; doesn't say what the data are |
| [batched_factors](results/batched_factors) | `batched_factors.py` |  |  |  |  |  | names no commit; doesn't say what the data are; doesn't say how long it takes |
| [binary](results/binary) | `polygenic_binary.py` | 0a85245a, 1541bc38, c125e488 and 4 more | 2026-12-16 | 0 to 3 | made up | 11.3 h in 127 fits |  |
| [binary_contest](results/binary_contest) |  |  |  |  | traits made up on public 1000 Genomes haplotypes |  | names no script; names no commit; no answer yet; doesn't say how long it takes |
| [called_svs](results/called_svs) | `called_svs.py` at 6b27f6da | 6b27f6da | 2026-12-16 | 0 to 39 | made up | 1.2 h in 1600 fits |  |
| [card_fits](results/card_fits) |  |  |  |  |  |  | names no script; names no commit; doesn't say what the data are; doesn't say how long it takes |
| [card_sweeps](results/card_sweeps) | `card_sweeps.py` | 7c049120 | 2026-12-17 |  | made up | 0.0995 h in 108 fits |  |
| [ceilings](results/ceilings) | `sv_value.py` at 4b595f44, `prior_study/tagging.py`, `prior_study/ceiling.py`, `prior_study/ceiling_tables.py` | da5fcc69, 13864218 | 2026-12-16 | 0 to 31 | traits made up on public 1000 Genomes haplotypes | 95.1 h in 714 fits |  |
| [contest](results/contest) | `r_environment.sh`, `rivals_environment.sh`, `prior_study/cohort.py`, `prior_study/traits.py`, `contest.py` | 83fc9e9f, 60f1a579, a9629492 and 9 more | 2026-12-17 | 0 to 9 | traits made up on public 1000 Genomes haplotypes | 76.8 h in 1240 fits |  |
| [contest_all_records](results/contest_all_records) |  |  |  |  |  |  | names no script; names no commit; no answer yet; doesn't say what the data are; doesn't say how long it takes |
| [contest_few_cases](results/contest_few_cases) |  | 1c515e1e, d3707deb | 2026-12-17 |  |  |  | names no script; no answer yet; doesn't say what the data are; doesn't say how long it takes |
| [contest_fresh](results/contest_fresh) |  |  |  |  |  |  | names no script; names no commit; no answer yet; doesn't say what the data are; doesn't say how long it takes |
| [contest_realistic](results/contest_realistic) | `prior_study/cohort.py`, `averages/learn_law.py` | ddc6839d, 5ab2e913, 8219318f and 1 more | 2026-12-17 |  | traits made up on public 1000 Genomes haplotypes |  | has no command; 8219318f, e264103a: the learned law of a measured trait ran away, so its r2, intervals and laws don't count; 5ab2e913, 8219318f, e264103a: a measured trait's learned law had too much variance where covariates explain a record; 5ab2e913, 8219318f, e264103a: a law learned outside the package took its scale from everybody, not from the people of the fit; 5ab2e913, 8219318f, e264103a: the yes/no sampler went on past the end of an effect's likelihood; no answer yet; doesn't say how long it takes |
| [contest_sizes](results/contest_sizes) | `prior_study/cohort.py`, `sizes.py` | f561d2c4, 44117e98, 0c139f4c and 3 more | 2026-12-17 |  | traits made up on public 1000 Genomes haplotypes |  | has no command; git doesn't have f561d2c4, 44117e98; no answer yet; doesn't say how long it takes |
| [convergence](results/convergence) | `prior_study/convergence.py`, `prior_study/cohort.py`, `prior_study/traits.py`, `prior_study/arms.py` | 7ebc3d52, 89fcd77b, 94c9d4b9 and 5 more | 2026-12-16 | 0 to 7 | traits made up on public 1000 Genomes haplotypes | 45.5 h in 698 fits |  |
| [correctness](results/correctness) | `correctness.py`, `coverage_parts.py` at 6f25ce44 | 39fd5627, caa2e4d5 | 2026-12-16 | 0 to 99 |  | 14.9 h in 3200 fits | doesn't say what the data are |
| [drivers](results/drivers) | `drivers.py`, `drivers_map.py` |  |  |  | made up |  | names no commit; no answer yet; doesn't say how long it takes |
| [error_profile](results/error_profile) |  | a4c4258a | 2026-12-16 | 0 to 31 | traits made up on public 1000 Genomes haplotypes | 69.2 h in 352 fits | names no script |
| [estimated_genotypes](results/estimated_genotypes) | `prior_study/cohort.py`, `prior_study/traits.py`, `estimated_genotypes.py` |  |  |  | traits made up on public 1000 Genomes haplotypes |  | names no commit; no answer yet; doesn't say how long it takes |
| [evolved_traits](results/evolved_traits) | `evolve.py`, `evolved_law.py` at 9bb1103e, `evolved_traits.py`, `law_test.py` | 6e4ae5e7, 89faba7a, 781b3d2c and 5 more | 2026-12-17 | 0 to 47 | made up | 68.2 h in 2153 fits | git doesn't have 65a65b04; no answer yet |
| [exact_posterior](results/exact_posterior) | `prior_study/exact_posterior.py` at e70000a0 | e70000a0, c38a9884 | 2026-12-16 | 200 to 215 | traits made up on public 1000 Genomes haplotypes | 23 h in 384 fits |  |
| [expression](results/expression) | `expression.py`, `rivals_environment.sh` | c04cf75f, 975db33a | 2026-12-16 | 0 to 4 | public 1000 Genomes genotypes and MAGE expression | 55.8 h in 658 fits |  |
| [factorised_posterior](results/factorised_posterior) | `evolved_traits.py`, `factorised.py` at d3ac9a76, `stretches.py` at d3ac9a76 | 6e4ae5e7, d3ac9a76 | 2026-12-17 |  | made up | the page says 2 to 4 minutes | d3ac9a76: the penalty weights were judged by another evidence, so compare these fits only with each other |
| [first_stage](results/first_stage) | `prior_study/cohort.py`, `prior_study/traits.py`, `prior_study/arms.py`, `prior_study/convergence.py` | 623263d5, 5b690bb7, 71a7d028 and 9 more | 2026-12-16 | 0 to 7 | traits made up on public 1000 Genomes haplotypes | 9.47 h in 219 fits |  |
| [forty_cases](results/forty_cases) | `rare_disease.py`, `contest.py` | 9faa4094, 4186cf79, caf32d97 and 11 more | 2026-12-17 | 0 to 9 | made up | 45.8 h in 272 fits |  |
| [function_annotations](results/function_annotations) | `function_prior.py` | a173cbb7, f5243ea7, ee1f0360 and 2 more | 2026-12-16 | 0 to 31 |  |  | doesn't say what the data are; doesn't say how long it takes |
| [function_expression](results/function_expression) | `function_expression.py` |  |  |  | public 1000 Genomes genotypes and MAGE expression |  | has no command; names no commit; doesn't say how long it takes |
| [gene_columns](results/gene_columns) | `prior_study/gene_prediction.py` | ff92a7e3 | 2026-12-16 |  |  |  | has no command; no answer yet; doesn't say what the data are; doesn't say how long it takes |
| [gene_sharing](results/gene_sharing) | `prior_study/gene_gain.py`, `prior_study/gene_prediction.py`, `prior_study/genes.py` | b2fd360c, ff92a7e3, f79859e6 and 1 more | 2026-12-16 | 0 to 31 | made up | 64.5 h in 1152 fits | has no command; no answer yet |
| [gene_sharing_expression](results/gene_sharing_expression) | `breaking_variants.py` | 6009e080 | 2026-12-16 |  | public 1000 Genomes genotypes and MAGE expression | the page says 22 minutes |  |
| [gene_sharing_yes_no](results/gene_sharing_yes_no) |  | 59accff7 | 2026-12-16 | 0 to 15 | made up | 3.65 h in 192 fits | names no script |
| [harmless](results/harmless) | `harmless.py` | ecf34d31, 2ba1e8b8 | 2026-12-17 | 0 to 9 |  | 18.1 h in 2276 fits | doesn't say what the data are |
| [hunt](results/hunt) | `r_environment.sh`, `rivals_environment.sh`, `hunt.py` |  |  |  | made up |  | names no commit; no answer yet; doesn't say how long it takes |
| [independent_directions](results/independent_directions) | `independent_directions.py` at 7b9be1a0, `closed_weights.py` at fd89a071 | 74997bf1, 7b9be1a0, fd89a071 | 2026-12-17 |  | made up | 0.304 h in 26 fits |  |
| [independent_pieces](results/independent_pieces) | `independent_pieces.py` at eb94b166 | eb94b166 | 2026-12-16 |  | traits made up on public 1000 Genomes haplotypes | the page says 15 minutes |  |
| [interval_coverage](results/interval_coverage) | `prior_study/convergence.py`, `prior_study/arms.py` | 975db33a, 4f41fd8b, c8f9eb78 | 2026-12-16 | 5 to 7 | traits made up on public 1000 Genomes haplotypes | 7.9 h in 108 fits |  |
| [law_from_statistics](results/law_from_statistics) | `law_test.py` | e1008612 |  |  | made up | 0.198 h in 8 fits | `law_from_statistics.py` is in no commit that the page names; git doesn't have e1008612 |
| [ld_pieces](results/ld_pieces) | `ld_pieces.py` at cd9aaa30 | cd9aaa30 | 2026-12-17 |  | traits made up on public 1000 Genomes haplotypes | the page says 2 minutes |  |
| [learn_on_genotypes](results/learn_on_genotypes) | `averages/learn_law.py`, `averages/learn_on_genotypes.py`, `law_test.py`, `run_commit.py` | fda3bdd7, 17d09b91 | 2026-12-17 | 0 to 7 | made up | 1.2 h in 120 fits |  |
| [learning_schedules](results/learning_schedules) | `law_test.py`, `averages/learn_law.py` | d74448e6 | 2026-12-17 |  | made up | 0.259 h in 30 fits | d74448e6: the penalty weights were judged by another evidence, so compare these fits only with each other |
| [likelihood](results/likelihood) | `likelihood.py` |  |  |  |  |  | has no command; names no commit; no answer yet; doesn't say what the data are; doesn't say how long it takes |
| [look_beyond](results/look_beyond) | `look_beyond.py` at 472f826c | f7c632fd | 2026-12-17 | 100 to 159 |  | the page says half an hour | f7c632fd: a measured trait's learned law had too much variance where covariates explain a record; doesn't say what the data are |
| [many_regions](results/many_regions) | `prior_study/many_regions.py` |  |  |  | made up |  | has no command; names no commit; no answer yet; doesn't say how long it takes |
| [many_traits](results/many_traits) | `many_traits.py` | 84a23460, d0df6722 | 2026-12-16 |  | made up |  | no answer yet; doesn't say how long it takes |
| [medium_svs](results/medium_svs) | `prior_study/medium_svs.py` |  |  |  | traits made up on public 1000 Genomes haplotypes |  | has no command; names no commit; doesn't say how long it takes |
| [million_records](results/million_records) | `panel_parts.py`, `panel_cohort.py`, `million_ridge.py` at ae6d5bb3, `million_logistic_ridge.py` at ae6d5bb3, `run_commit.py`, `million_sweeps.py` at ae6d5bb3 | ad9e7b4e, 0434be1f, b6c83605 and 1 more | 2026-12-17 | 0 to 99, 20261217 | traits made up on public 1000 Genomes haplotypes | 58.1 h in 381 fits |  |
| [mode_search](results/mode_search) |  | f614e62c | 2026-12-16 |  | made up |  | `polygenic_traits.py` is in no commit that the page names; has no command; doesn't say how long it takes |
| [one_strong_record](results/one_strong_record) | `one_strong_record.py` | 0cd3b9c4, 2b6e0da2, e00102c6 and 3 more | 2026-12-17 | 0 to 143 |  | 5.3 h in 864 fits | 156b8488, 7b633120: the penalty weights were judged by another evidence, so compare these fits only with each other; doesn't say what the data are |
| [own_class](results/own_class) | `prior_study/own_class.py` |  |  |  | traits made up on public 1000 Genomes haplotypes | the page says half an hour | names no commit |
| [packed_codes](results/packed_codes) | `imputed_people.py`, `stored_size.py` at 5d61db29, `store_speed.py` at 5d61db29, `true_read.py` at 5d61db29 | 5d61db29, 3df07cfa, 9a0bc370 and 3 more | 2026-12-17 |  | made up | the page says 28 minutes |  |
| [pieces_or_panels](results/pieces_or_panels) | `pieces_or_panels.py` at e1557c11 | 28f1fe1e, e1557c11, 3ac80fc6 | 2026-12-17 | 0 to 8 | made up | the page says half an hour |  |
| [place_weights](results/place_weights) |  | dac8df51 | 2026-12-17 |  |  |  | names no script; doesn't say what the data are; doesn't say how long it takes |
| [place_weights_fits](results/place_weights_fits) | `correctness.py` | 757d4df4, e65bb3d7, 420cfaf3 and 2 more | 2026-12-17 | 0 to 19 | made up | 11.4 h in 1440 fits |  |
| [posterior_draws](results/posterior_draws) | `posterior_draws.py` at cf3fdc0f, `posterior_steps.py` at d9308125 | cf3fdc0f, d9308125 | 2026-12-17 | 1000 to 1011 |  | 4.43 h in 1008 fits | doesn't say what the data are |
| [prior_ends](results/prior_ends) | `prior_study/strong_ld.py`, `prior_study/arms.py` | ee4955a6, 0387fa77 | 2026-12-16 | 0 to 1, 32 to 47 | traits made up on public 1000 Genomes haplotypes | 2.53 h in 44 fits |  |
| [prior_loops](results/prior_loops) | `prior_study/arms.py` | e02d5109, 268bf873, 8d4c36ac | 2026-12-16 | 0 to 2 | traits made up on public 1000 Genomes haplotypes | 138 h in 102 fits |  |
| [prior_one_start](results/prior_one_start) | `correctness.py`, `prior_study/unlinked.py`, `weak_yes_no_seeds.py` at 15d1d87c | 1d86522e, 1bb5c991, 156b8488 and 1 more | 2026-12-17 | 0 to 7, 500 to 529 | traits made up on public 1000 Genomes haplotypes | 0.846 h in 1144 fits | 156b8488, 396cccdb: the penalty weights were judged by another evidence, so compare these fits only with each other |
| [prior_parts](results/prior_parts) | `sweeps_after_fit/ladder.py` at 77ccc7f5 | 3a8b2712 | 2026-12-16 | 0 to 4 |  | 3.3 h in 30 fits | doesn't say what the data are |
| [prior_range](results/prior_range) | `prior_range/count_scan.py` at c3c67b92 | ff8ccc4d, 57d7bfb4 | 2026-12-16 | 0 | traits made up on public 1000 Genomes haplotypes | 1.72 h in 14 fits |  |
| [prior_release](results/prior_release) |  | b1eb88a0 | 2026-12-16 |  | traits made up on public 1000 Genomes haplotypes | 1.09 h in 1291 fits | names no script |
| [prior_slope](results/prior_slope) | `prior_study/strong_ld.py`, `prior_study/arms.py` | 6f76cffb, 67fa5611, 8ceae7f1 and 1 more | 2026-12-16 | 0 to 6, 8 to 19, 21 to 29, 31 to 47 | traits made up on public 1000 Genomes haplotypes | 39.8 h in 350 fits |  |
| [prior_starts](results/prior_starts) | `prior_study/strong_ld.py` | a4c61bcf, 85f23eea, e6a85863 | 2026-12-16 | 9 to 10, 13, 15 | traits made up on public 1000 Genomes haplotypes | 0.371 h in 16 fits |  |
| [prior_sv_class](results/prior_sv_class) |  |  |  |  |  |  | names no script; names no commit; doesn't say what the data are; doesn't say how long it takes |
| [prior_sweeps](results/prior_sweeps) | `prior_study/cohort.py`, `prior_study/traits.py`, `sweeps_after_fit/after_fit.py` at 77ccc7f5, `sweeps_after_fit/ladder.py` at 77ccc7f5, `sweeps_after_fit/dense_fit.py` at 930eabbb | 3a8b2712, 930eabbb | 2026-12-16 | 0 to 4, 9 to 11, 13 to 15 | traits made up on public 1000 Genomes haplotypes | 15 h in 810 fits |  |
| [prior_unlinked](results/prior_unlinked) | `prior_study/unlinked.py` | ed5f4199, 627546ed | 2026-12-16 | 500 to 515 | traits made up on public 1000 Genomes haplotypes | 1.67 h in 576 fits |  |
| [prior_untried](results/prior_untried) | `prior_study/strong_ld.py` | ed5f4199, 627546ed, 4333d6f7 and 1 more | 2026-12-16 | 8 to 11, 13 to 15, 32 to 47 | traits made up on public 1000 Genomes haplotypes | 2.64 h in 147 fits |  |
| [published_law](results/published_law) | `averages/yes_no.py`, `prior_study/known_law.py`, `law_test.py` | ddc6839d | 2026-12-17 | 0 to 3 | traits made up on public 1000 Genomes haplotypes |  | doesn't say how long it takes |
| [quiet_pieces](results/quiet_pieces) | `quiet_ceiling.py` at 602fb0c7, `quiet_pieces.py` at 602fb0c7 | 602fb0c7, e02d5109, f614e62c and 1 more | 2026-12-16 |  | made up | the page says 11 minutes |  |
| [read_widths](results/read_widths) | `read_widths.py` at 5961fcb5 | 5961fcb5 | 2026-12-16 |  | made up | 0.165 h in 150 fits |  |
| [rehearsal](results/rehearsal) |  |  |  |  | traits made up on public 1000 Genomes haplotypes | the page says 200 to 6,000 seconds | names no script; names no commit |
| [related_diseases](results/related_diseases) | `prior_study/related_diseases.py` | ce4e83f8 | 2026-12-17 | 0 to 59 | traits made up on public 1000 Genomes haplotypes | the page says 22 minutes |  |
| [related_traits](results/related_traits) | `related_traits.py` | 5ef85e73, 2b6e0da2, c9738320 | 2026-12-17 |  | made up |  | no answer yet; doesn't say how long it takes |
| [reported_relations](results/reported_relations) | `prior_study/reported_relations.py` | f95e3299 | 2026-12-17 |  | traits made up on public 1000 Genomes haplotypes |  | no answer yet; doesn't say how long it takes |
| [search_orders](results/search_orders) | `many_traits.py`, `search_orders.py` at 32aaeb7b | 32aaeb7b | 2026-12-16 |  |  | 2.07 h in 12 fits | doesn't say what the data are |
| [shared_effects](results/shared_effects) | `prior_study/chains_together.py`, `prior_study/shared_effects.py` | ce4e83f8 | 2026-12-17 | 0 to 29 | traits made up on public 1000 Genomes haplotypes | the page says 4 to 10 minutes |  |
| [shared_places](results/shared_places) | `prior_study/shared_places.py` | caf583d7, 94a2b321, fe86a9f5 | 2026-12-16 | 0 to 9 | traits made up on public 1000 Genomes haplotypes | the page says 20 minutes |  |
| [silent](results/silent) | `prior_study/cohort.py`, `prior_study/traits.py`, `contest.py`, `silent.py` | 0c139f4c, d4a9190a | 2026-12-17 | 330 to 341 | traits made up on public 1000 Genomes haplotypes | 2.47 h in 81 fits | no answer yet |
| [simulated_ld](results/simulated_ld) | `ld_reach.py` |  |  |  | traits made up on public 1000 Genomes haplotypes | the page says 2 minutes | names no commit |
| [solution_weights](results/solution_weights) | `correctness.py`, `solution_weights_shapes.py` at 66a5776c, `solution_weights_candidate.py` at 66a5776c, `solution_weights.py` at 66a5776c, `solution_weights_ridge.py` at 66a5776c, `solution_weights_table.py` at 66a5776c | 66a5776c | 2026-12-17 | 410 from 1 to 599 | made up | 23.6 h in 2605 fits |  |
| [speed_100k](results/speed_100k) | `ld_reach.py`, `speed.py`, `scale_fit.py` at 5b0175a8 | c515a51f, f1440f0c, a13cee44 and 37 more | 2026-12-17 | 0 to 1 | traits made up on public 1000 Genomes haplotypes | the page says two minutes | 5ab2e913: a measured trait's learned law had too much variance where covariates explain a record; c5a4da47: the penalty weights were judged by another evidence, so compare these fits only with each other |
| [sv_copies](results/sv_copies) | `prior_study/ceiling.py`, `prior_study/ceiling_tables.py` | da5fcc69 | 2026-12-16 | 100 to 163 | traits made up on public 1000 Genomes haplotypes | 0.596 h in 54 fits |  |
| [sv_gain](results/sv_gain) | `prior_study/sv_gain.py`, `prior_study/cohort.py`, `prior_study/traits.py`, `prior_study/arms.py`, `prior_study/tagging.py` | 13864218 | 2026-12-16 | 0 to 17 | traits made up on public 1000 Genomes haplotypes | 113 h in 1008 fits |  |
| [sv_gain_all_records](results/sv_gain_all_records) | `theory_score.py` | c38a9884, 7d82a104, a941fb4e and 1 more | 2026-12-16 | 200 to 215 |  | 146 h in 1536 fits | has no command; doesn't say what the data are |
| [sv_grid](results/sv_grid) | `sv_grid_theory.py` | c22111b7 | 2026-12-17 |  | traits made up on public 1000 Genomes haplotypes | 46 h in 116 fits |  |
| [sv_pays](results/sv_pays) | `prior_study/altered.py`, `sv_study_by_trait.py`, `prior_study/traits.py`, `sv_pays.py`, `prior_study/arms.py` | b69653a6, a6be28f8, 1a2e3978 and 1 more | 2026-12-16 | 0 to 17 | traits made up on public 1000 Genomes haplotypes | 60.4 h in 2010 fits |  |
| [sv_tagging](results/sv_tagging) |  |  |  |  | traits made up on public 1000 Genomes haplotypes |  | names no script; names no commit; doesn't say how long it takes |
| [theory](results/theory) | `theory_score.py`, `sv_study_by_trait.py`, `prior_study/tagging.py` | 0ef3d85e, 773abc8b, f5e6ccee and 3 more | 2026-12-16 | 0 to 13, 200 to 215 | traits made up on public 1000 Genomes haplotypes | the page says 19 minutes | `sv_study_prediction.py` is in no commit that the page names |
| [time_law](results/time_law) | `time_law.py` at 2831ead6, `factor_spread.py` at b833ed38 | 8eabc60f, 9a2e9299, b833ed38 and 3 more | 2026-12-16 | 0 to 2 | made up | 4.66 h in 928 fits |  |
| [trial_budget](results/trial_budget) | `rare_disease.py`, `contest.py` | caf32d97, 1b18cd89 | 2026-12-17 | 0 to 9 | made up | 3.53 h in 22 fits |  |
| [variant_effects](results/variant_effects) | `drivers.py`, `variant_effects.py`, `panel_people.py`, `evolve.py`, `evolved_traits.py`, `sv_links.py` at 6e511b4a | b2fd9e43, d74448e6, 6e511b4a | 2026-12-17 |  | made up | the page says 4 minutes |  |
| [weak_signal](results/weak_signal) | `prior_study/convergence.py` | bf1e0094 | 2026-12-16 | 0 to 4 | traits made up on public 1000 Genomes haplotypes | 31.3 h in 54 fits |  |
| [weight_functions](results/weight_functions) | `many_traits.py`, `weight_functions.py` at 6d8c265a | 6d8c265a, 2f1c674c | 2026-12-16 |  | made up |  | doesn't say how long it takes |
| [wide_blocks](results/wide_blocks) | `wide_blocks.py` at e7f6aada | e7f6aada | 2026-12-16 |  | made up | 9.63 h in 414 fits |  |
| [window_rounds](results/window_rounds) | `speed.py` | 6baa66a7, 9de5a357, d6df38c4 and 9 more | 2026-12-17 | 1 | made up | 14.5 h in 12 fits |  |
| [without_tables](results/without_tables) |  | b28a991e, a7bd5467 | 2026-12-16 | 0 to 2 | made up | 3.08 h in 26 fits | names no script |
| [wrong_priors](results/wrong_priors) | `wrong_priors.py` | afa72066, 438e008b, 4a2078f9 and 1 more | 2026-12-17 | 20 from 0 to 76 |  | 1.81 h in 120 fits | doesn't say what the data are |
| [yardstick](results/yardstick) | `yardstick.py` | 3103129b, b94947e4, b43345b9 | 2026-12-17 | 1000200 to 1000211 | made up | 41.1 h in 954 fits | b43345b9: the penalty weights were judged by another evidence, so compare these fits only with each other |
| [yeast_crosses](results/yeast_crosses) | `yeast_crosses.py`, `methods.py`, `contest.py` |  |  |  | public yeast crosses or strains | the page says five minutes | names no commit |
| [yeast_strains](results/yeast_strains) | `yeast_strains.py` |  |  |  | public yeast crosses or strains |  | has no command; names no commit; doesn't say how long it takes |

## Numbers on other pages

One row for each section with measured numbers: the results it links to, and how many problems each has above.

| Page | Section | With numbers | Rests on |
| --- | --- | --- | --- |
| [README.md](../README.md) | Install | 1 | no source: “To use only some of the cards, name them, …” |
| [README.md](../README.md) | Try it | 1 | no source: “On four processor cores all of it took two …” |
| [docs/what_drives_accuracy.md](../docs/what_drives_accuracy.md) | What drives accuracy | 2 | no source: “Accuracy is r2, the squared correlation of the score …”; no source: “All of it comes from simulated traits, most of …” |
| [docs/what_drives_accuracy.md](../docs/what_drives_accuracy.md) | 1. It matters most whom the score was trained on | 1 | sv_gain |
| [docs/what_drives_accuracy.md](../docs/what_drives_accuracy.md) | 2. A variant counts once it is strong enough to be found | 3 | ceilings |
| [docs/what_drives_accuracy.md](../docs/what_drives_accuracy.md) | 3. SVs help if their effects are larger than other variants', and then with every method | 4 | expression; sv_gain_all_records: 2 open; sv_gain; contest; ceilings; sv_copies; called_svs |
| [docs/what_drives_accuracy.md](../docs/what_drives_accuracy.md) | 4. Inside the fit, the learned prior loses the most | 5 | medium_svs: 3 open; prior_slope; prior_untried; prior_sv_class: 4 open; error_profile: 1 open; ceilings; prior_unlinked; prior_parts: 1 open |
| [docs/what_drives_accuracy.md](../docs/what_drives_accuracy.md) | 5. The approximate posterior costs 0.02 in strong LD, and little elsewhere | 2 | mode_search: 3 open; prior_sweeps |
| [docs/what_drives_accuracy.md](../docs/what_drives_accuracy.md) | 6. Where every variant has a small effect, the fit learns too little variance, and ridge regression wins | 2 | contest; binary |
| [docs/what_drives_accuracy.md](../docs/what_drives_accuracy.md) | What made little or no difference | 1 | prior_starts; prior_sweeps; binary; prior_loops; sv_gain |
| [docs/what_drives_accuracy.md](../docs/what_drives_accuracy.md) | What drives the time | 1 | speed_100k: 2 open; prior_range |
| [docs/what_drives_accuracy.md](../docs/what_drives_accuracy.md) | What we had expected, wrongly | 2 | no source: “- On yes/no traits the prior would lose by …”; no source: “- SVs guessed from their neighbours would bring less …” |
| [docs/when_svs_help.md](../docs/when_svs_help.md) | The rule | 2 | no source: “A structural variant (SV) adds to a score once …”; no source: “With 100,000 people, 30 means an SV that explains …” |
| [docs/when_svs_help.md](../docs/when_svs_help.md) | What was simulated | 2 | no source: “- Traits: 1% of the other records have an …”; no source: “- Measure: $r^2$ between the score and the true …” |
| [docs/when_svs_help.md](../docs/when_svs_help.md) | Results | 8 | sv_pays |
| [docs/when_svs_help.md](../docs/when_svs_help.md) | How well SNPs predict SVs in real people | 2 | no source: “SNPs predict the SV with $R^2$ under 1% 1 …”; no source: “The table counts 1,401 SVs of 50 bp or …” |
| [docs/when_svs_help.md](../docs/when_svs_help.md) | What this can't show | 1 | no source: “- The set keeps every SV but only one …” |
| [docs/model.md](../docs/model.md) | A yes/no trait's prior by empirical Bayes | 1 | no source: “The learned variance is no estimate of heritability. The …” |
| [docs/formats.md](../docs/formats.md) | What each variant does: `sv-pgs annotate` | 2 | no source: “writes annotations into a store, from which the prior …”; no source: “--- --- gene_change what happens to a gene, the …” |
| [docs/formats.md](../docs/formats.md) | What a model says about types of variants: `sv-pgs effects` | 3 | evolved_traits: 2 open |
| [docs/formats.md](../docs/formats.md) | The scores | 2 | correctness: 1 open |
| [benchmarks/README.md](../benchmarks/README.md) | Benchmarks | 1 | no source: “Question Where Data --- --- --- Is a version …” |
| [benchmarks/CONTEST.md](../benchmarks/CONTEST.md) | Methods | 1 | no source: “Name Method Reads Lowest allele frequency --- --- --- …” |
| [benchmarks/CONTEST.md](../benchmarks/CONTEST.md) | Data | 1 | no source: “- People are mosaics of the public 1000 Genomes …” |
| [benchmarks/CONTEST.md](../benchmarks/CONTEST.md) | Measured outcomes | 1 | no source: “- The genetic value is unknown. The main measure …” |
| [benchmarks/CONTEST.md](../benchmarks/CONTEST.md) | Seeds | 3 | no source: “- 5 and 6 settle open options of the …”; no source: “- megaprs with more than 10,000 people, whose correlations …”; no source: “- sbayesrc_plain , the same: its default, 0.383, with …” |
| [benchmarks/CONTEST.md](../benchmarks/CONTEST.md) | Fresh traits | 2 | no source: “- What: 24 traits for each of the ten …”; no source: “- A scenario's verdict: each method's genetic_r2 less SV-PGS's …” |
| [benchmarks/CONTEST.md](../benchmarks/CONTEST.md) | Few cases and weak power | 5 | no source: “- Traits: the effects of sparse and of infinitesimal …”; no source: “- Measures: r2 with the true genetic value, and …”; no source: “- No score: beside each verdict the table counts, …”; no source: “- Verdict: for each of the two kinds of …”; no source: “- Cost: the other methods need about 17 minutes …” |
| [benchmarks/CONTEST.md](../benchmarks/CONTEST.md) | Many acting variants and few cases, against ridge regression | 3 | no source: “- Traits: infinitesimal with 0.5, 1, 2 and 5% …”; no source: “- Verdict: by the rules above, for each heritability …”; no source: “- Expected: in r2 over the four case shares …” |
| [benchmarks/CONTEST.md](../benchmarks/CONTEST.md) | Rare diseases in 100,000 people | 7 | no source: “- Diseases: 48 made-up ones in one new cohort …”; no source: “- Methods: logistic_ridge with the genes' share of the …”; no source: “- Limits of the other tools: written on 17 …”; no source: “- gblup was taken out the same day at …”; no source: “- Measures: those of the few cases above: r2 …”; no source: “- Verdict: failed , passed and open as for …”; no source: “- Expected , in r2 over the best logistic …” |
| [benchmarks/CONTEST.md](../benchmarks/CONTEST.md) | Sizes | 2 | no source: “1. 10,000 training people at heritability 5%, where every …”; no source: “2. 100,000 training people at heritability 0.7% and 5%. …” |
| [benchmarks/CONTEST.md](../benchmarks/CONTEST.md) | Measures | 4 | no source: “- Main: genetic_r2 , the squared correlation of the …”; no source: “- Main comparison: for each other method, records all …”; no source: “- Also reported: the outcome's R2 or AUC beyond …”; no source: “The time limit is two hours for one fit …” |
| [benchmarks/CONTEST.md](../benchmarks/CONTEST.md) | The final comparison | 4 | no source: “- What: seeds 10 to 14, all ten scenarios, …”; no source: “- Limits: two hours and 8 cores for a …”; no source: “- Ahead of a method in one comparison: SV-PGS …”; no source: “- Ran properly: in at least 80% of the …” |
| [benchmarks/CONTEST.md](../benchmarks/CONTEST.md) | What the numbers do and do not say | 1 | no source: “- SV-PGS compiles its kernels in its first fit. …” |
