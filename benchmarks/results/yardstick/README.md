# How far is SV-PGS behind the best other method where it is weakest?

**Answer.** None of the twelve hard settings here is like a real trait studied in 100,000 people; in five settings that are, SV-PGS is ahead of the four other methods on average, and in the hard ones it is behind two of them. Both hold for main before the repair of V.
With the numbers of real traits it leads LDpred2 by .013 of r2 (standard error .007), the elastic net by .016 (.008), ridge regression by .042 (.011) and ridge regression per standard deviation by .067 (.012).
The first two leads are only about two standard errors, and part of them may come from the distance to a gene, which only SV-PGS uses. For the most polygenic traits LDpred2 leads, by .021 (.007).

In the hard settings, which were chosen because the package looked weak in them, it is behind the elastic net by .033 (.006) and LDpred2 by .021 (.006), level with ridge regression (.007 ahead, .006), and ahead of ridge regression per standard deviation by .040 (.007).
The .021 looks better than most settings do: in one of them, where effects jump in size at a frequency of 2 %, SV-PGS is far ahead of LDpred2, and over the other eleven it is behind by .035. With a learned slope of effect
size over allele frequency none of the four is ahead on average. Behind the best of the four, picked for each setting after seeing the scores, main is by .050 (.006) and the version with the slope by .017 (.003).

*V is the evidence by which the package chooses its prior. In these versions it can be far too high, so both versions below may do
otherwise with the repair, which came later that day. Main is being fitted again with it, and these rows stay.*

## In settings like real traits

Five settings with as many acting records for each independent piece, and as much signal for each, as published for real traits with 100,000 people (the disease with few cases: 500,000).
They were chosen by these two numbers alone, before any fit, and stay as they are. Four traits a study, twelve studies a setting. The loss is the other method's r2 less the
package's, with its standard error; below 0 the package leads. A region has 8,000 people and 5,000 records.

| Setting | Like | Acting records per piece | Signal per acting record | r2 of main | Loss to the elastic net | to LDpred2 | to ridge, per allele | to ridge, per SD | Studies | Traits without an end |
|---|---|---|---|---|---|---|---|---|---|---|
| `real_disease` | Disease, 10 % cases | .05 | 1.2 | .116 | -.023 (.022) | -.025 (.015) | -.053 (.021) | -.072 (.022) | 12 | 0 of 48 |
| `real_measured` | Measured trait | .12 | 1.5 | .211 | -.010 (.013) | -.009 (.009) | -.064 (.016) | -.099 (.018) | 12 | 1 of 48 |
| `real_most_polygenic` | The most polygenic | .5 | .98 | .285 | -.006 (.009) | .021 (.007) | -.014 (.009) | -.062 (.012) | 12 | 3 of 48 |
| `real_few_cases` | Disease with few cases | .013 | 2.6 | .077 | -.024 (.014) | -.031 (.017) | -.054 (.022) | -.058 (.024) | 12 | 4 of 48 |
| `real_strong_ld` | Measured trait, in dense LD | .12 | 1.5 | .135 | -.015 (.008) | -.021 (.011) | -.025 (.012) | -.046 (.014) | 12 | 0 of 48 |
| all like real traits | | | | .165 | -.016 (.008) | -.013 (.007) | -.042 (.011) | -.067 (.012) | 60 | 8 of 240 |

- **Who leads:** the package in every setting against both ridge regressions, and against the elastic net. LDpred2 leads for the most polygenic traits, in 11 of 12 studies; in the other four the package does, on average by about one to two standard errors.
- **Not fair in one point:** the simulated effects are larger near the start of a gene (1.6 times the variance for each standard deviation of the distance's logarithm), and the package is told where genes start. The other four methods can't use that. How much of the lead comes from it isn't measured yet.
- **Nothing found where another method finds something:** in 9 of the 232 traits that ended main has an r2 below .02 and the best other method one above .05, six of them in `real_disease`. The largest loss of all is one of these, .35.
- **Scores of the wrong size:** for the disease with few cases main's scores are spread too far (median slope of the truth on the score .18, LDpred2 .65), and only 16 % of those fits are certified. In the other settings they are too narrow (1.1 to 1.8).
- One region can't show what a whole genome gives. [`contest_realistic`](../contest_realistic) does this with larger studies.

The disease with few cases
is the mean of the logarithms of 13 published diseases, five of which were counted by a method that sees mainly large effects.

## Against the best other method of each setting

`loss` is the rival's r2 less the package's, with its standard error over studies; below 0 the package leads. Studies with one seed share their people
in every setting, so the row for all settings has the error of independent seeds. r2 is against the true genetic value of
3,000 people who weren't in training. `3103129bd3` is main on the morning of 17 December. `b94947e44d` is a version with the slope; a later form of it is in main since that day.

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

## Against each other method by itself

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
six to eight hours on 16 processors, about half of it for the settings like real traits; `--settings` takes only some and `--seeds 1000200 1000206` and `--seeds 1000206 1000212` split it. The other methods aren't fitted again, and a study that
differs from the stored one is refused. Several versions can be given at once, and a run that was cut off goes on where it stopped. The settings are in [`yardstick.py`](../../yardstick.py), and
[`hunt.py`](../../hunt.py) says what their names mean.
