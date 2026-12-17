# How far is SV-PGS behind the best other method where it is weakest?

**Answer.** None of these twelve settings is like a real trait studied in 100,000 people: they were chosen because they are hard for SV-PGS, and all of them have more acting records or more signal for each
independent piece of the genome than published traits. In them it is, before the repair of V, behind the elastic net by .027 of r2 on average (standard error .007) and behind LDpred2 by .020 (.005). It is ahead of ridge regression by .010 (.005), and of ridge regression per standard deviation by .043 (.007). The .020 looks better than most settings do:
in one of them, where effects jump in size at a frequency of 2 %, SV-PGS is far ahead of LDpred2, and over the other eleven it is behind by .036. With a learned slope of effect
size over allele frequency none of the four is ahead on average. Behind the best of the four, picked for each setting after seeing the scores, main is by .050 (.005) and the version with the slope by .018 (.004).

So these losses show where SV-PGS has a limit. They don't show what it loses on real traits, nor that it loses nothing there: with little signal, many weak effects and few strong ones look alike.
Five settings with published numbers are being fitted.

*V is the evidence by which the package chooses its prior. In every version so far it can be far too high, so both versions below may change
once it is repaired. They will be fitted again then, and these rows stay.*

## Against the best other method of each setting

`loss` is the rival's r2 less the package's, with its standard error over studies; below 0 the package leads. Studies with one seed share their people
in every setting, so the row for all settings has the error of independent seeds. r2 is against the true genetic value of
3,000 people who weren't in training. `3103129bd3` is main on the morning of 17 December. `b94947e44d` is a version with the slope, which isn't in main.

| Setting | What is special | Acting records per piece | Signal per acting record | Signal per piece | Best other method | Its r2 | Main | Loss | Studies lost | Loss with the slope |
|---|---|---|---|---|---|---|---|---|---|---|
| `strong_ld_rare_large` | 2,000 records a megabase, half of them causal; effect variance falls with frequency at a power of -1 | 12 | .40 | 4.7 | ridge, per SD | .467 | .323 | .144 (.009) | 10 of 10 | .022 (.005) |
| `strong_ld_rare_larger` | the same at -.7 | 12 | .61 | 7 | LDpred2 | .537 | .469 | .068 (.010) | 9 of 9 | -.001 (.006) |
| `strong_ld_usual` | the same at -.4 | 12 | .73 | 8 | ridge, per allele | .670 | .597 | .073 (.014) | 10 of 10 | .040 (.010) |
| `strong_ld_flat` | the same at 0 | 12 | .79 | 9 | ridge, per allele | .722 | .651 | .071 (.020) | 7 of 7 | .051 (.015) |
| `all_causal` | every record causal | 7 | .37 | 2.6 | ridge, per allele | .523 | .474 | .049 (.008) | 7 of 7 | .028 (.005) |
| `all_causal_weak` | the same at heritability .02 | 7 | .07 | .53 | ridge, per allele | .248 | .241 | .008 (.002) | 9 of 9 | .001 (.001) |
| `one_size` | all causal effects have one size | .72 | 3.7 | 2.6 | LDpred2 | .577 | .530 | .046 (.017) | 5 of 6 | .044 (.017) |
| `step_at_frequency` | effect variance 100 times larger below a frequency of 2% | .72 | 1.7 | 1.2 | elastic net | .515 | .472 | .043 (.011) | 7 of 7 | .004 (.007) |
| `ancestries_apart` | effects differ between populations | .54 | 3.6 | 2.0 | LDpred2 | .447 | .409 | .038 (.008) | 6 of 7 | .023 (.011) |
| `middle` | the setting that the others change | .72 | 3.7 | 2.6 | LDpred2 | .589 | .552 | .037 (.009) | 6 of 7 | .025 (.007) |
| `useless_annotations` | 20 annotations that say nothing | .72 | 3.7 | 2.6 | LDpred2 | .602 | .571 | .030 (.007) | 6 of 6 | .025 (.007) |
| `sv_copies` | every SV is a near copy of a neighbour | 2.4 | 3.8 | 9 | LDpred2 | .746 | .757 | -.011 (.019) | 2 of 7 | -.039 (.015) |
| all | | | | | | | .504 | **.050** (.005) | 84 of 92 | **.018** (.004) |

Everything is in [`summary.tsv`](summary.tsv), each fit in [`fits.tsv`](fits.tsv), the other methods' scores in [`rivals.tsv`](rivals.tsv).

**Traits without an end.** A fit is stopped after 900 seconds on two processors. That happened to 14 of 186 traits on main and to 8 with the slope.
They have no r2 and are in no mean, so each version's loss covers only the traits that it ended, and `change` only those that both ended. Left out, main / slope: `strong_ld_rare_large` 1 / 0, `strong_ld_rare_larger` 1 / 2, `strong_ld_usual` 2 / 0, `strong_ld_flat` 1 / 1, `all_causal` 4 / 0, `one_size` 0 / 2, `step_at_frequency` 2 / 0, `ancestries_apart` 0 / 1, `middle` 1 / 0, `useless_annotations` 1 / 2, `sv_copies` 1 / 0.
No fit FAILED here; one that does counts with an r2 of 0.

**Studies without a fit.** Of the 144 studies 93 were fitted before the time ran out. Slow ones are therefore under-represented.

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
- **Nearest:** `ancestries_apart` has .54 acting records for each piece, but four times too much signal. It loses .038 (.008) to LDpred2.
- [`pieces.tsv`](pieces.tsv) has these numbers for every study.

## Against each other method by itself

The same loss, against one method in all twelve settings ([`gaps.tsv`](gaps.tsv) has every setting). Nothing is chosen here after seeing the scores but the settings.

| Other method | Loss, main | Settings behind | Studies behind | Loss with the slope | Settings behind | Studies behind |
|---|---|---|---|---|---|---|
| elastic net | .027 (.007) | 9 of 12 | 69 of 92 | -.003 (.005) | 7 of 12 | 51 of 93 |
| LDpred2 | .020 (.005) | 9 of 12 | 68 of 92 | -.013 (.004) | 7 of 12 | 47 of 93 |
| ridge, per allele | -.010 (.005) | 9 of 12 | 68 of 92 | -.042 (.005) | 6 of 12 | 43 of 93 |
| ridge, per SD | -.043 (.007) | 2 of 12 | 27 of 92 | -.076 (.004) | 1 of 12 | 16 of 93 |

So one existing tool does beat main in these settings, LDpred2 or the elastic net, by about half of the .050. The other half is that a different one wins each time.
One setting makes main look better than it is in the others: at the step it is ahead of LDpred2 by .161 and of ridge regression by .362. Over the other eleven settings main is behind LDpred2
by .036, the elastic net by .025 and ridge regression by .022. The version with the slope is level there with LDpred2 (.005 behind), the elastic net (.003 ahead) and ridge regression (.009 ahead).

## Which other method wins

Studies in which each is the best of the four ([`best.tsv`](best.tsv)):

| Settings | Studies | Ridge, per allele | Ridge, per SD | LDpred2 | Elastic net |
|---|---|---|---|---|---|
| dense LD (4) | 36 | 12 | 11 | 5 | 8 |
| every record causal (2) | 17 | 13 | 0 | 1 | 3 |
| step at a frequency | 7 | 0 | 0 | 0 | 7 |
| the other five | 33 | 2 | 0 | 24 | 7 |

That looks like at least three causes, not one:

- **How effect size depends on allele frequency.** Ridge regression per standard deviation assumes that rare alleles have larger effects, and wins where that
  is true. The elastic net wins all studies with a step. The slope repairs most of both.
- **Many small effects in dense LD.** Ridge regression per allele still leads by .03 to .05 with the slope, in dense LD at -.4 and 0 and where every record is causal.
- **Ordinary LD, a tenth of the records causal.** LDpred2 leads by .02 to .05, with the slope too, except where SVs are near copies: there the package leads.

## What it can't show

- **These settings were chosen because the package looked weak in them**, in earlier rounds on other seeds. No mean over them says anything about real traits, and
  another choice of settings would order the four methods differently.
- One region can hardly teach a method its prior, and a real study has thousands of them.
- They are regions with 5,000 people and 2,500 records, simulated, with two measured traits each. Yes/no traits are not in it.
- The studies are always the same. Whoever tunes a version on them has to show the gain on new seeds as well.

## Run it again

    uv run --with msprime==1.3.4 --with numpy==1.26.4 python -m benchmarks.yardstick fit FOLDER NAME=COMMIT --workers 8

makes the 144 studies (seeds 1000200 to 1000211), fits each trait by itself with that commit, and adds its rows and its lines in the tables. It takes
about three hours on 16 processors; `--seeds 1000200 1000206` and `--seeds 1000206 1000212` split it. The other methods aren't fitted again, and a study that
differs from the stored one is refused. Several versions can be given at once, and a run that was cut off goes on where it stopped. The settings are in [`yardstick.py`](../../yardstick.py), and
[`hunt.py`](../../hunt.py) says what their names mean.
