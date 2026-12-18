# How far is SV-PGS behind the best other method where it is weakest?

<!-- version -->
*Made with a5827f0d (2026-12-18), the newest of 4 versions here.*
<!-- /version -->

**Answer.** None of the twelve hard settings here is like a real trait studied in 100,000 people. In five settings that are, SV-PGS is ahead of each of the four other methods on average. In the hard ones it is ahead of each on average too since measured traits learn their law from samples (`a5827f0da5`); before that it was behind two of them.
**It is still behind in one of the twelve: with 20 annotations that say nothing,** by .036 (.013) to LDpred2, .026 (.010) to the elastic net and .023 (.009) to ridge regression.
With the numbers of real traits `b43345b930` leads LDpred2 by .015 of r2 (standard error .005), the elastic net by .018 (.005), ridge regression by .043 (.009) and ridge regression per standard deviation by .067 (.011). For the most polygenic traits LDpred2 leads, by .014 (.007).
It is told where genes are, which the others can't use, but it doesn't use it either.
With 2 % cases a gain of its predicted risks over those from the covariates alone isn't shown.
All of the lead comes from half of the fits. In the other half the package never tried any of the 17 weights of its prior's finer parts, and there it is level with LDpred2 and the elastic net or slightly behind.

The hard settings were chosen because the package looked weak in them. Before the repair of V it was behind the elastic net by .033 (.006) and LDpred2 by .021 (.006), level with ridge regression (.007 ahead, .006), and ahead of ridge regression per standard deviation by .040 (.007).
The .021 looks better than most settings do: in one of them, where effects jump in size at a frequency of 2 %, SV-PGS is far ahead of LDpred2, and over the other eleven it is behind by .035. With a learned slope of effect
size over allele frequency none of the four is ahead on average. Behind the best of the four, picked for each setting after seeing the scores, main is by .050 (.006) and the version with the slope by .017 (.003).

*V is the evidence by which the package chooses its prior. In `3103129bd3` and `b94947e44d` it can be far too high; `b43345b930`, from later that day, has the repair.
The old rows stay.*

## Since measured traits learn their law from samples

The twelve hard settings and the three of measured traits like real ones, fitted with `a5827f0da5` on the same people and traits, against the same stored scores. The loss is the other method's r2 less the package's, with its
standard error; below 0 the package leads. `Change` is against `3103129bd3`, over the traits that both ended. No fit was stopped or failed. The two diseases weren't fitted again.

| Setting | r2 | Change | Loss to LDpred2 | to the elastic net | to ridge, per allele | to ridge, per SD | Settled |
|---|---|---|---|---|---|---|---|
| `strong_ld_rare_large` | .483 | .168 (.011) | -.131 (.008) | -.049 (.011) | -.132 (.008) | -.019 (.002) | 1 |
| `strong_ld_rare_larger` | .582 | .123 (.011) | -.048 (.004) | -.051 (.009) | -.050 (.004) | -.046 (.005) | 1 |
| `strong_ld_usual` | .670 | .089 (.013) | -.016 (.003) | -.026 (.005) | -.014 (.003) | -.087 (.007) | 1 |
| `strong_ld_flat` | .734 | .057 (.013) | -.011 (.003) | -.035 (.010) | -.001 (.002) | -.124 (.008) | 1 |
| `all_causal` | .549 | .067 (.007) | -.051 (.004) | -.027 (.005) | -.019 (.003) | -.099 (.004) | 1 |
| `all_causal_weak` | .251 | .013 (.007) | -.010 (.012) | -.023 (.007) | .007 (.010) | -.052 (.007) | .96 |
| `one_size` | .583 | .068 (.008) | -.023 (.006) | -.021 (.005) | -.021 (.004) | -.110 (.005) | 1 |
| `step_at_frequency` | .551 | .084 (.010) | -.226 (.016) | -.036 (.006) | -.416 (.017) | -.219 (.011) | .96 |
| `ancestries_apart` | .450 | .053 (.006) | -.008 (.007) | -.026 (.006) | -.071 (.007) | -.111 (.011) | .96 |
| `middle` | .613 | .052 (.005) | -.030 (.010) | -.034 (.008) | -.059 (.006) | -.141 (.009) | .92 |
| `useless_annotations` | .532 | -.012 (.009) | .036 (.013) | .026 (.010) | .023 (.009) | -.060 (.008) | .12 |
| `sv_copies` | .794 | .029 (.016) | -.048 (.008) | -.079 (.016) | -.122 (.014) | -.221 (.011) | 1 |
| all twelve | .566 | .066 (.005) | -.047 (.003) | -.032 (.002) | -.073 (.003) | -.107 (.003) | .91 |
| `real_measured` | .221 | .011 (.008) | -.019 (.009) | -.020 (.012) | -.074 (.015) | -.108 (.018) | .96 |
| `real_most_polygenic` | .317 | .035 (.005) | -.013 (.006) | -.040 (.009) | -.047 (.009) | -.096 (.012) | .96 |
| `real_strong_ld` | .150 | .015 (.016) | -.036 (.018) | -.030 (.016) | -.040 (.020) | -.061 (.022) | 1 |
| the three like real traits | .229 | .020 (.007) | -.023 (.008) | -.030 (.010) | -.054 (.011) | -.088 (.012) | .97 |

**Made again with another version.** `667d2a80` fitted the same 432 traits from the command in `run.toml`, in an hour on 16 cores. Its r2 is .0004 higher on average, and in every setting but one within .002.
In `useless_annotations` it is .007 (.006) higher, which leaves it .029 (.012) behind LDpred2. 406 of the 432 fits settled, and 6 of the 24 there. For the three like real traits it leads LDpred2 by .022 (.008) and ridge regression by .053 (.010).
Its rows aren't kept here, as they say the same. At 667d2a80 no yes/no trait is fitted.

- **Behind** counts where another method is ahead by more than two standard errors and by at least .005. That was fixed before the run, and holds in `useless_annotations` alone, against three of the four.
  Of 60 comparisons about one would come out so by chance, not three in one setting. These twelve seeds have been read many times, so it is being repeated on fresh ones.
- **What useless annotations cost:** `middle` has the same numbers but one annotation of noise in place of 20, and the distance to a gene matters there. The package has .613 there and .532 here; LDpred2, which sees no annotation, .584 and .568.
- **Hardly any fit settles there,** 3 of 24, against 9 in 10 or more everywhere else.

## In settings like real traits

*Fitted with `b43345b930`, before measured traits learned their law from samples.*

Five settings with as many acting records for each independent piece, and as much signal for each, as published for real traits with 100,000 people (the disease with few cases: 500,000).
They were chosen by these two numbers alone, before any fit, and stay as they are. Four traits a study, twelve studies a setting. The loss is the other method's r2 less the
package's, with its standard error; below 0 the package leads. The package is `b43345b930`, main with the repair of V; `Change` is what its r2 gained over `3103129bd3`, main before it, on the same traits. A region has 8,000 people and 5,000 records.

| Setting | Like | Acting records per piece | Signal per acting record | r2 of main | Change | Loss to the elastic net | to LDpred2 | to ridge, per allele | to ridge, per SD | Studies | Traits without an end |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `real_disease` | Disease, 10 % cases | .05 | 1.2 | .122 | .006 (.011) | -.029 (.016) | -.031 (.009) | -.059 (.017) | -.078 (.018) | 12 | 0 of 48 |
| `real_measured` | Measured trait | .12 | 1.5 | .210 | .003 (.003) | -.012 (.011) | -.009 (.006) | -.064 (.014) | -.097 (.016) | 12 | 1 of 48 |
| `real_most_polygenic` | The most polygenic | .5 | .98 | .288 | .007 (.002) | -.014 (.009) | .014 (.007) | -.020 (.010) | -.066 (.012) | 12 | 4 of 48 |
| `real_few_cases` | Disease with few cases | .013 | 2.6 | .070 | -.001 (.003) | -.018 (.012) | -.029 (.017) | -.048 (.020) | -.052 (.022) | 12 | 0 of 48 |
| `real_strong_ld` | Measured trait, in dense LD | .12 | 1.5 | .131 | .006 (.004) | -.017 (.007) | -.021 (.008) | -.024 (.010) | -.042 (.010) | 12 | 1 of 48 |
| all like real traits | | | | .164 | .004 (.002) | -.018 (.005) | -.015 (.005) | -.043 (.009) | -.067 (.011) | 60 | 6 of 240 |

- **Who leads:** the package in every setting against both ridge regressions and the elastic net. LDpred2 leads for the most polygenic traits, in 9 of 12 studies; in the other four the package does.
- **Where the lead comes from:** a fit begins with one density of effects for all records, and with the weights for annotations, for allele frequency and for the classes of variants switched off. In 119 of the 234 fits that ended none of the 17 was ever tried.
  There the package is behind LDpred2 by .005 (.003) and level with the elastic net (.001 behind, .004); in the other 115 it leads both by about .035 (.010). (Mean over all such traits of a seed, then over the twelve seeds. With each setting counted equally it is .009 (.004) and .002 (.004) behind, and leads by .040 (.012) and .034 (.011).) Traits with more signal try more, so this doesn't show yet that trying them all would bring the other half forward.
- **The lead doesn't come from knowing where genes are.** The simulated effects are larger near the start of a gene (1.6 times the variance for each standard deviation of the distance's logarithm), and only the package is told where genes start.
  But it doesn't use it: fitted without any annotations, r2 differs by at most .0001 in the 118 traits that ended both ways, and it leads LDpred2 by .016 (.008) without them and .013 (.009) with them (the two traits that ended only without them make the difference).
  In 112 of the 118 the weights for the gene distance were never tried. (A later main, `5599dd32ed`, six of the twelve seeds; [`without_annotations.tsv`](without_annotations.tsv).) What the package loses by not using it is being measured.
- **The repair of V** raised r2 by .004 (.002) on average. Fits with an r2 below .02 where another method had one above .05 fell from 9 to 3.
- **Certificates:** none of the 234 is certified. Since a change that morning a fit that never tried one of its weights doesn't count as converged; by the older rule 158 of 232 were certified before the repair.
- **No gain shown with few cases:** with 2 % cases the predicted risks save .000032 (.000053) of log loss against those from age, sex and ancestry alone (`log_loss_saved`, against the true risks); with 10 % cases .000147 (.000041).
  On the same traits the repair of V changed this by -.000029 (.000012) with 2 % cases and by -.000004 (.000008) with 10 %. Only the mean says something here: a trait's heritability isn't known to a method, so even one with the right prior loses on the weakest traits and gains on the others.
- **The size of the scores with 2 % cases,** by true heritability: the median slope of the truth on the score, where 1 is right, is .05 below .005 (18 traits, which lose .000085 (.000028) of log loss), .18 up to .015 (16) and .96 above (14).
  So the scores of the weakest traits are too large. With 10 % cases the median over all is .97. For measured traits it is 1.4 to 1.8, so those scores are too narrow.
- One region can't show what a whole genome gives. [`contest_realistic`](../contest_realistic) does this with larger studies.

The disease with few cases
is the mean of the logarithms of 13 published diseases, five of which were counted by a method that sees mainly large effects.

## Against the best other method of each setting, before the repair of V

`loss` is the rival's r2 less the package's, with its standard error over studies; below 0 the package leads. Studies with one seed share their people
in every setting, so the row for all settings has the error of independent seeds. r2 is against the true genetic value of
3,000 people who weren't in training, and below 0 for a score that points the wrong way (36 of the 3,015 stored ones). `3103129bd3` is main on the morning of 17 December. `b94947e44d` is a version with the slope; a later form of it is in main since that day.

| Setting | What is special | Acting records per piece | Signal per acting record | Signal per piece | Best other method | Its r2 | Main | Loss | Studies lost | Loss with the slope |
|---|---|---|---|---|---|---|---|---|---|---|
| `strong_ld_rare_large` | 2,000 records a megabase, half of them causal; effect variance falls with frequency at a power of -1 | 12 | .40 | 4.7 | ridge, per SD | .466 | .316 | .150 (.012) | 12 of 12 | .022 (.005) |
| `strong_ld_rare_larger` | the same at -.7 | 12 | .61 | 7 | ridge, per SD | .538 | .462 | .076 (.013) | 12 of 12 | -.005 (.010) |
| `strong_ld_usual` | the same at -.4 | 12 | .73 | 8 | ridge, per allele | .662 | .588 | .074 (.012) | 12 of 12 | .040 (.010) |
| `strong_ld_flat` | the same at 0 | 12 | .79 | 9 | ridge, per allele | .731 | .675 | .057 (.014) | 11 of 12 | .051 (.015) |
| `all_causal` | every record causal | 7 | .37 | 2.6 | ridge, per allele | .526 | .481 | .045 (.006) | 10 of 10 | .028 (.005) |
| `all_causal_weak` | the same at heritability .02 | 7 | .07 | .53 | ridge, per allele | .261 | .242 | .020 (.013) | 12 of 12 | .001 (.001) |
| `one_size` | all causal effects have one size | .72 | 3.7 | 2.6 | ridge, per allele | .555 | .508 | .047 (.009) | 12 of 12 | .036 (.013) |
| `step_at_frequency` | effect variance 100 times larger below a frequency of 2% | .72 | 1.7 | 1.2 | elastic net | .497 | .455 | .043 (.008) | 12 of 12 | .004 (.007) |
| `ancestries_apart` | effects differ between populations | .54 | 3.6 | 2.0 | LDpred2 | .426 | .384 | .042 (.007) | 11 of 12 | .023 (.011) |
| `middle` | the setting that the others change | .72 | 3.7 | 2.6 | LDpred2 | .581 | .548 | .033 (.008) | 10 of 12 | .025 (.007) |
| `useless_annotations` | 20 annotations that say nothing | .72 | 3.7 | 2.6 | LDpred2 | .578 | .543 | .035 (.008) | 12 of 12 | .025 (.007) |
| `sv_copies` | every SV is a near copy of a neighbour | 2.4 | 3.8 | 9 | LDpred2 | .746 | .764 | -.018 (.013) | 3 of 12 | -.039 (.015) |
| all | | | | | | | .497 | **.050** (.006) | 129 of 142 | **.017** (.003) |

Everything is in [`summary.tsv`](summary.tsv), each fit in [`fits.tsv`](fits.tsv), the other methods' scores in [`rivals.tsv`](rivals.tsv).

**Traits without an end.** A fit is stopped after 900 seconds on two processors. That happened to 29 of 288 traits on main and to 8 of 186 with the slope.
They have no r2 and are in no mean, so each version's loss covers only the traits that it ended, and `change` only those that both ended. Left out, main / slope: `strong_ld_rare_large` 1 / 0, `strong_ld_rare_larger` 2 / 2, `strong_ld_usual` 2 / 0, `strong_ld_flat` 3 / 1, `all_causal` 6 / 0, `all_causal_weak` 1 / 0, `one_size` 2 / 2, `step_at_frequency` 3 / 0, `ancestries_apart` 2 / 1, `middle` 2 / 0, `useless_annotations` 4 / 2, `sv_copies` 1 / 0.
No fit FAILED here; one that does counts with an r2 of 0.

**Studies without a fit.** Main has all 144 studies, and in two of them, with every record causal, no trait ended. The version with the slope has only the 93 that were fitted first. Main's loss is the same in those
and in the 51 later ones (.050 and .052). Over the traits that both versions ended the slope gains .032 (.004): `change` in [`summary.tsv`](summary.tsv).

## Which settings are like real traits

Two numbers say how a trait looks to a method, whatever the records: how many of them act for each independent piece of the genome, and how much signal (people x heritability) each acting one has. Both are counted
among the records from 1 % on. The genome of Europeans has 102,000 pieces ([`independent_pieces`](../independent_pieces)).

| Published, with 100,000 people | Acting records per piece | Signal per acting record | Signal per piece |
|---|---|---|---|
| Disease, 10 % cases | .05 | 1.2 | .06 |
| Measured trait | .12 | 1.5 | .18 |
| The most polygenic | .3 to .55 | 1 | up to .5 |
| Disease with few cases, as in 500,000 people with 1 % cases | .013 | 2.6 | .03 |

The numbers of acting variants come from SBayesS (44 traits) and from two papers on 26 diseases; the last row is the mean of the logarithms of 13 diseases. Their median is higher, .02, because five immune diseases pull the mean down, and
those were counted by a method that sees mainly large effects. A setting counts as like a real trait with .01 to .55 acting records and at most .5 of signal for each piece.

- **Too many acting records:** dense LD (12 a piece), every record causal (7), SV copies (2.4), and by a little `middle`, `one_size`, `step_at_frequency` and `useless_annotations` (.72).
- **Too much signal:** all twelve have more than .5 for each piece. `middle` has as much as 540,000 people would give for a heritability of .5, dense LD at 0 as much as 1.9 million. `all_causal_weak` is nearly right (.53), but far too polygenic.
- **Nearest:** `ancestries_apart` has .54 acting records for each piece, but four times too much signal. Main loses .042 (.007) to LDpred2 there.
- [`pieces.tsv`](pieces.tsv) has these numbers for every study.

## Against each other method by itself, before the repair of V

The same loss, against one method in all twelve settings ([`gaps.tsv`](gaps.tsv) has every setting). Nothing is chosen here after seeing the scores but the settings.

| Other method | Loss, main | Settings behind | Studies behind | Loss with the slope | Settings behind | Studies behind |
|---|---|---|---|---|---|---|
| elastic net | .033 (.006) | 10 of 12 | 111 of 142 | -.003 (.005) | 7 of 12 | 51 of 93 |
| LDpred2 | .021 (.006) | 10 of 12 | 104 of 142 | -.013 (.004) | 7 of 12 | 47 of 93 |
| ridge, per allele | -.007 (.006) | 8 of 12 | 101 of 142 | -.042 (.005) | 6 of 12 | 43 of 93 |
| ridge, per SD | -.040 (.007) | 3 of 12 | 36 of 142 | -.076 (.004) | 1 of 12 | 16 of 93 |

So one existing tool does beat main in these settings, LDpred2 or the elastic net, by .02 to .03 of the .050. The rest is that a different one wins each time.
One setting makes main look better than it is in the others: at the step it is ahead of LDpred2 by .138 and of ridge regression by .335. Over the other eleven settings main is behind LDpred2
by .035, the elastic net by .032 and ridge regression by .023. The version with the slope is level there with LDpred2 (.005 behind), the elastic net (.003 ahead) and ridge regression (.009 ahead).

## Which other method wins

Studies in which each is the best of the four ([`best.tsv`](best.tsv)):

| Settings | Studies | Ridge, per allele | Ridge, per SD | LDpred2 | Elastic net |
|---|---|---|---|---|---|
| dense LD (4) | 48 | 16 | 14 | 9 | 9 |
| every record causal (2) | 24 | 18 | 0 | 2 | 4 |
| step at a frequency | 12 | 0 | 0 | 0 | 12 |
| the other five | 60 | 5 | 0 | 37 | 18 |

That looks like at least three causes, not one:

- **How effect size depends on allele frequency.** Ridge regression per standard deviation assumes that rare alleles have larger effects, and wins where that
  is true. The elastic net wins all studies with a step. The slope repairs most of both.
- **Many small effects in dense LD.** Ridge regression per allele still leads by .03 to .05 with the slope, in dense LD at -.4 and 0 and where every record is causal.
- **Ordinary LD, a tenth of the records causal.** LDpred2 leads by .02 to .05, with the slope too, and where all effects have one size ridge regression and the elastic net do as well. Where SVs are near copies the package leads.

## What it can't show

- **These settings were chosen because the package looked weak in them**, in earlier rounds on other seeds. No mean over them says anything about real traits, and
  another choice of settings would order the four methods differently.
- One region can hardly teach a method its prior, and a real study has thousands of them.
- They are regions with 5,000 people and 2,500 records, simulated, with two measured traits each. Yes/no traits are not in it.
- The studies are always the same. Whoever tunes a version on them has to show the gain on new seeds as well.

## Run it again

    uv run --with msprime==1.3.4 --with numpy==1.26.4 python -m benchmarks.yardstick fit FOLDER NAME=COMMIT --workers 8

makes the 204 studies (seeds 1000200 to 1000211), fits each trait by itself with that commit, and adds its rows and its lines in the tables. It takes
about four hours on 16 processors, a third of them for the settings like real traits; `--settings` takes only some and `--seeds 1000200 1000206` and `--seeds 1000206 1000212` split it. The other methods aren't fitted again, and a study that
differs from the stored one is refused. Several versions can be given at once, and a run that was cut off goes on where it stopped. The settings are in [`yardstick.py`](../../yardstick.py), and
[`hunt.py`](../../hunt.py) says what their names mean.
