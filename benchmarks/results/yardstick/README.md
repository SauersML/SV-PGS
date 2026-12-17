# How far is SV-PGS behind the best other method where it is weakest?

**Answer.** By .05 of r2 on average (standard error .004), and in eleven of twelve settings, before the repair of V: the best of four other
methods wins 84 of the 92 studies in which a fit ended. It isn't always the same one. Ridge regression wins in dense LD and where every record is causal, LDpred2 where a
tenth of the records is causal in ordinary LD. A learned slope of effect size over allele frequency brings the loss down to .02.

*V is the evidence by which the package chooses its prior. In every version so far it can be far too high, so both versions below may change
once it is repaired. They will be fitted again then, and these rows stay.*

## The table

`loss` is the rival's r2 less the package's, with its standard error over studies; below 0 the package leads. r2 is against the true genetic value of
3,000 people who weren't in training. `3103129bd3` is main on the morning of 17 December. `b94947e44d` is a version with the slope, which isn't in main.

| Setting | What is special | Best other method | Its r2 | Main | Loss | Studies lost | Loss with the slope |
|---|---|---|---|---|---|---|---|
| `strong_ld_rare_large` | 2,000 records a megabase, half of them causal; the variance of an effect is the genotype's to the power of -1 | ridge, per SD | .467 | .323 | .144 (.009) | 10 of 10 | .022 (.005) |
| `strong_ld_rare_larger` | the same at -.7 | LDpred2 | .537 | .469 | .068 (.010) | 9 of 9 | -.001 (.006) |
| `strong_ld_usual` | the same at -.4 | ridge, per allele | .670 | .597 | .073 (.014) | 10 of 10 | .040 (.010) |
| `strong_ld_flat` | the same at 0 | ridge, per allele | .722 | .651 | .071 (.020) | 7 of 7 | .051 (.015) |
| `all_causal` | every record causal | ridge, per allele | .523 | .474 | .049 (.008) | 7 of 7 | .028 (.005) |
| `all_causal_weak` | the same at heritability .02 | ridge, per allele | .248 | .241 | .008 (.002) | 9 of 9 | .001 (.001) |
| `one_size` | all causal effects have one size | LDpred2 | .577 | .530 | .046 (.017) | 5 of 6 | .044 (.017) |
| `step_at_frequency` | effect variance 100 times larger below a frequency of 2% | elastic net | .515 | .472 | .043 (.011) | 7 of 7 | .004 (.007) |
| `ancestries_apart` | effects differ between populations | LDpred2 | .447 | .409 | .038 (.008) | 6 of 7 | .023 (.011) |
| `middle` | the setting that the others change | LDpred2 | .589 | .552 | .037 (.009) | 6 of 7 | .025 (.007) |
| `useless_annotations` | 20 annotations that say nothing | LDpred2 | .602 | .571 | .030 (.007) | 6 of 6 | .025 (.007) |
| `sv_copies` | every SV is a near copy of a neighbour | LDpred2 | .746 | .757 | -.011 (.019) | 2 of 7 | -.039 (.015) |
| all | | | | .504 | **.050** (.004) | 84 of 92 | **.018** (.003) |

Everything is in [`summary.tsv`](summary.tsv), each fit in [`fits.tsv`](fits.tsv), the other methods' scores in [`rivals.tsv`](rivals.tsv).

**Traits without an end.** A fit is stopped after 900 seconds on two processors. That happened to 14 of 186 traits on main and to 8 with the slope.
They have no r2 and are in no mean, so each version's loss covers only the traits that it ended, and `change` only those that both ended. Left out, main / slope: `strong_ld_rare_large` 1 / 0, `strong_ld_rare_larger` 1 / 2, `strong_ld_usual` 2 / 0, `strong_ld_flat` 1 / 1, `all_causal` 4 / 0, `one_size` 0 / 2, `step_at_frequency` 2 / 0, `ancestries_apart` 0 / 1, `middle` 1 / 0, `useless_annotations` 1 / 2, `sv_copies` 1 / 0.
No fit FAILED here; one that does counts with an r2 of 0.

**Studies without a fit.** Of the 144 studies 93 were fitted before the time ran out. Slow ones are therefore under-represented.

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

- **These settings were chosen because the package looked weak in them**, in earlier rounds on other seeds. The mean over them says nothing about real traits.
- They are regions with 5,000 people and 2,500 records, simulated, with two measured traits each. Yes/no traits are not in it.
- The rival of a setting is the one with the highest mean in these same studies, which favours it slightly.
- The studies are always the same. Whoever tunes a version on them has to show the gain on new seeds as well.

## Run it again

    uv run --with msprime==1.3.4 --with numpy==1.26.4 python -m benchmarks.yardstick fit FOLDER NAME=COMMIT --workers 8

makes the 144 studies (seeds 1000200 to 1000211), fits each trait by itself with that commit, and adds its rows and its lines in the tables. It takes
about three hours on 16 processors; `--seeds 1000200 1000206` and `--seeds 1000206 1000212` split it. The other methods aren't fitted again, and a study that
differs from the stored one is refused. Several versions can be given at once, and a run that was cut off goes on where it stopped. The settings are in [`yardstick.py`](../../yardstick.py), and
[`hunt.py`](../../hunt.py) says what their names mean.
