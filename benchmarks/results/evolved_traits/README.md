# Does the score hold for traits that evolved?

<!-- version -->
*Made with 6e4ae5e7 (2026-12-17), the newest of 6 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

*Written before any fit of this folder. The regions and the calibration come first; the calibration looks at the true effects and at no score. The
program was tried on regions that aren't part of this study. The guesses below were written before those trials and stay as they were, though the
trials spoke against the first one: in three of four traits SV-PGS didn't converge and stayed near ridge regression. Two of the three were fitted
again with a newer version of SV-PGS; both converged, with an r2 of .32 instead of .11 and .30 instead of .08. The study uses the newer one.*

**Question.** In our other simulations we set the effects: which share of the variants acts, how large an effect is, and how it depends on
the frequency. Here nobody sets that. Mutations arise, damage genes and regulatory elements, and selection decides which of them become
common. Does the prior learn the relation of size and frequency that comes out, for each type of variant, and what are structural variants
(SVs) worth then?

## The regions

`benchmarks/evolve.slim` runs forward in time with SLiM 5.1.

| Part | What it is | Source |
|---|---|---|
| People | Africans, Europeans, East Asians and an admixed group, with growth in the last 205 generations. East Asians grow as Europeans do, which is our assumption. | Browning et al. 2018, Tennessen et al. 2012 |
| Time | The history was estimated for 2.36e-8 mutations a base and generation, and people have about 1.25e-8. One simulated generation therefore stands for 1.89 real ones, with so much more mutation, recombination and selection. | Gravel et al. 2011 |
| Region | 2 Mb with about 14 genes of nine exons and 540 regulatory elements, 8% of the sequence | Rands et al. 2014 |
| Small variants | 1.4e-8 a base and generation, a ninth of them indels | |
| SVs | .29 a birth in the whole genome; deletions and duplications with a heavy tail up to 500 kb, insertions of 300, 1,500 and 6,000 bases | Collins et al. 2020 |
| Harm | A mutation takes away a share of a unit's work, and pays that share of what losing the unit costs. An SV hits every unit it removes, so its harm grows with what it removes. A second copy of a whole unit does a quarter of the opposite. | |
| Traits | Three in each region, which depend on .3%, 1% and 4% of the sequence (`few`, `some`, `many`). A unit's squared effect on a trait is proportional to the cost of losing it, and a mutation's effect is the share it takes away times that. | targets: Zeng et al. 2021, Simons et al. 2025 |
| Selection | Direct, through the harm, and stabilizing on each trait around the group's own mean | |
| Strength | The cost of losing a unit is multiplied by .05 (`weak`), .2 (`middle`), 1 (`strong`) or 5 (`harsh`) | |
| Recombination | That of random stretches of the human genome, without its gaps | Beagle's maps for GRCh38 |

**What decides the strengths.** Not a score. Effects per allele grow with rarity as (2p(1 - p))^alpha. Published: alpha -.38, with a standard
deviation of .08 between 25 traits, and 8.9% of the variance of common and rare small variants below a frequency of 1% (Schoech et al. 2019); a
median of -.58 over 44 traits, and -.74 in coding sequence (Zeng et al. 2021). A first set of regions had -.36 at a strength of .2, -.67 at 1 and
-.96 at 5, so .05, .2 and 1 were taken. With larger effects, which bring the variance to that of a real trait, they came out closer together (next
section), and `harsh` was added for the upper end, after the first fits of the other strengths. For SVs: 7,439 in a genome, half of all seen
only once among 14,891 people, 92% rarer than 1% (Collins et al. 2020). `python -m benchmarks.evolve census` compares these with what evolved.

## How large effects are at each frequency

True effects, 24 regions at each strength, the three traits together, standard errors from leaving out one region at a time (`shape.tsv`).

| | `weak` | `middle` | `strong` |
|---|---|---|---|
| Power of h = 2p(1 - p), small variants | -.36 (.04) | -.34 (.05) | -.48 (.04) |
| The same for SVs | -.29 (.26) | -.72 (.10) | -.95 (.20) |
| Curvature, small variants; 0 is a straight line | -.04 (.03) | -.09 (.03) | -.10 (.03) |
| The h where it turns from flat to steep | .063 (.017) | .063 (.018) | .029 (.007) |

So one power is too simple for small variants at `middle` and `strong`: up to a frequency of about 3% the variance per allele falls slowly, and
beyond it fast. SVs fall more steeply than small variants at `middle` (by .38, error .10) and at `strong` (by .47, error .21). That rests on 72 to
187 causal SVs a strength; about their curvature it says nothing.

**Much of this is built in, and it is steeper than in people.** A new letter takes away a share of a place's work. Its harm is that share times what losing
the place costs, but its squared effect on a trait goes with the square of the share and only in proportion to the cost. The share varies far more than the
cost, so across new letters the squared effect goes with the harm to the power 1.9 (calculated from the settings, not fitted). In the notation of Schoech et al. (2019)
that is a tau of .94, and by their rule the power of h for common variants is then about -.94. By the classes of `shape.tsv` it is -.9 to -1.2 above a frequency of
5% in the first three sets, and fitted to single variants above 3% it is -.87 (.20) in `weak`, -.96 (.17) in `middle`, -.94 (.32) in `strong` and -1.84 (.48) in `harsh`. In people it is -.35 (.02). So common variants have too small effects in all four sets. An SV that takes out an exon or a whole place has a share of 1, so its squared effect goes with its harm
to the power 1. A difference between SVs and small variants in these sets therefore comes in part from this choice and is no evidence about people.

In a fifth set, `tempered`, the squared effect goes with the harm to the power .8 for every kind of variant (tau .4, as in Schoech's own simulations), the costs
are those of `strong`, whose mean harm of .0009 is close to their .001, and nothing else differs from `strong`. Expected, written before any of
its regions existed: a power of -.3 to -.4 above 5%, against -1.1 in `strong`, and over all frequencies close to (h + t)^-a with a near .5 and t near .012. If it is again
near -1, the reason given here is wrong.

### Predicted before it was measured

`benchmarks/evolved_law.py`, at the tag `experiment/evolved_traits/9bb1103e`, calculates these numbers without the simulation, from the history, the
selection on the traits and the direct harm. The h where the curve turns and the power, both for small variants:

| Strength | Predicted, 17 December | Turn, predicted | Turn, measured | Power, predicted | Power, measured |
|---|---|---|---|---|---|
| `weak` | 01:27 | .10 (.07 to .13) | .063 (.017) | -.29 | -.36 (.04) |
| `middle` | 01:27 | .047 | .063 (.018) | -.41 | -.34 (.05) |
| `strong` | 01:27 | .013 (.008 to .022) | .029 (.007) | -.63 | -.48 (.04) |
| `harsh`, first | 02:58 | .0035 (.002 to .008) | .0018 (.0012) | -.85 (-.95 to -.73) | -.91 (.07) |
| `harsh`, second, which counts | 03:36 | .0024 (.0016 to .0047) | .0018 (.0012) | -.90 (-1.0 to -.82) | -.91 (.07) |

The second prediction for `harsh` uses the genes and elements of the regions themselves, seeds 0 to 23. It also gives the curvature, -.15 (-.23 to
-.10), and the variance per allele in eight classes of frequency, from the rarest: 2.0, 1.5, .7, .5, .23, .06, .04 and .01; the first had 1.9, 1.3,
.9, .6, .24, .12, .03 and .015. The regions of `harsh` were counted at 04:45, after both. **The second prediction holds for the
curve as a whole:** turn, power and curvature, measured -.12 (.04), lie in its ranges. By class of frequency it holds only in part:

| Frequency | Variance per allele, predicted (16% to 84%) | Measured (error) | |
|---|---|---|---|
| .07% to .2% | 1.97 (1.77 to 2.04) | 2.03 (.09) | inside |
| .2% to .5% | 1.46 (1.17 to 1.60) | 1.03 (.14) | below |
| .5% to 1% | .72 (.59 to .94) | .86 (.23) | inside |
| 1% to 2% | .49 (.37 to .83) | .20 (.06) | far below |
| 2% to 5% | .23 (.16 to .38) | .20 (.05) | inside |
| 5% to 10% | .06 (.05 to .10) | .14 (.10) | above |
| 10% to 20% | .04 (.03 to .09) | .023 (.016) | below |
| 20% to 50% | .01 (.01 to .02) | .012 (.004) | inside |

Four of eight are inside, where five or six would be expected. The ranges come from 15 imitated counts, too few to say how rare the .20 at 1% to 2%
is.

If only the selection on the traits acted, the turn would be at .28, .20 and .13 for the first three and at .08 for `harsh`. The measured turns are far
below that, so the direct harm of the variants makes most of the relation. The range for `strong` was wrong: it came from too few variants and left
out how much a count of 24 regions scatters. Calculated again with the regions' own genes, after the measured values were known, 16% to 84% of the
imitated counts have the turn at .074 to .161 for `weak`, .038 to .080 for `middle` and .015 to .027 for `strong`. So the standard error of .017 for
`weak` is probably too small; the imitated counts give about .04. Between `weak` and `strong` the measured difference is smaller than the calculated
one by 1.7 standard deviations, which neither shows nor rules out that something is missing.

## The heritability

A trait with a heritability of .5 spread over 2,900 Mb has .00034 in 2 Mb. Nobody finds anything there with 10,000 people. What counts for a
variant is people times explained variance, so the region gets more: .0034 makes 10,000 people worth 100,000 in the whole genome, and .0172
makes them worth 500,000. All effects of a trait are multiplied by one number, so their relation to frequency and type stays as it evolved.
The genetic value counts every variant, also those too rare to be given to a method.

## The comparison

- **The traits:** as they evolved; `shuffled`, the same effects dealt out again among the records of the same type, which breaks only the
  relation to frequency; and `drawn`, as our other simulations set them (1% of the variants and 10% of the SVs act, an SV with ten times the
  variance).
- **The scores:** SV-PGS; the same without SVs; SV-PGS with the true relation given; ridge regression; LDpred2, as usual on variants with a frequency of 1% or more and once more on all; MegaPRS twice on those from .5% on (see the correction below); and the best possible
  score, the exact posterior mean under the true relation, once with and once without its dependence on frequency. The true relation comes from
  the other regions, never from the one scored.
- **Trained on** 10,000 Europeans, and for the middle strength also on 5,000, on 30,000, and on 2,500 of each group. Scored in people held
  out, in each group by itself.
- **Yes/no traits:** the 200, 1,000 or 5,000 people with the highest liability among 10,000 are the cases.

## Guesses

r2 is with the true genetic value in held-out Europeans, for the middle strength, the trait `some` and 10,000 people worth 500,000, unless it
says otherwise.

1. **Size against frequency.** SV-PGS .54, with the true relation given .56, the best possible score .57. Without the dependence on frequency
   the best possible score loses .01, for `strong` .02, for `weak` less than .005. The prior learns the slope of small letters and not that of
   SVs: one region has too few of them, so they stay near the shared curve.
2. **What SVs add.** In evolved traits .01, in `drawn` ones .03. SVs that do much are rare here because they are harmful; the gain comes from a
   few regions with one common SV in a regulatory element.
3. **Yes/no.** .12 with 200 cases, .32 with 1,000, .45 with 5,000. With 200 cases ridge regression is within .02 of SV-PGS, and LDpred2 and
   MegaPRS are too.
4. **Other groups.** r2 as a share of that in Europeans: East Asians .8, admixed .8, Africans .5. The SVs' part of the score loses more than the
   small variants' part, because harmful variants are young and stay in one group; for `strong` more than for `weak`.
5. **Learned effect sizes.** The variance per allele that the prior gives to small letters, averaged over the records, is within 20% of the true
   one, for indels within a factor of two. For SVs it is wrong by a factor of three or more, and mostly too small.
6. **Against the others.** SV-PGS beats ridge regression by .06 and LDpred2 and MegaPRS by .015 each. The largest risk of a loss is `few` with
   `weak` selection: one or two common variants carry nearly everything there, and MegaPRS and LDpred2 are good at that.

**The bar**, set after the trials and before the study's first fit. A loss is an r2 more than .03 below MegaPRS, in the better of its two runs for
that trait, which is a choice that nobody could make in practice. SV-PGS passes if it loses in at most 1 of 10 traits at each strength, 24 regions
with three traits each, and isn't behind on average. A fit that ends without a result or without having converged counts as it is; none is left
out. Every loss is listed with its seed.

**The bar was missed.** The first 42 traits with all scores, 25 at `middle` and 17 at `strong`, had 12 losses where 4 were allowed: 8 at `middle`,
4 at `strong`. On average SV-PGS was ahead (r2 .466 against .415), and behind where many small effects act (`many` at `middle`: .350 against .383, 5 of
7 lost). The other traits of the plan wait, and there will be no second bar.

**Where it loses.** In 13 of the 42 the learned prior ended at "every variant has a small effect", close to ridge regression: the sum of the expected
squared effects before the data was less than 1.5 times that after them, a line drawn after seeing the numbers. Nine of the 12 losses are there.

| r2, means | Traits | Losses | SV-PGS | True relation given | MegaPRS, better run | Ridge |
|---|---|---|---|---|---|---|
| Prior ended near ridge | 13 | 9 | .284 | .362 | .317 | .265 |
| All others | 29 | 3 | .547 | .543 | .459 | .210 |

Ten of the 13 said that they had converged. Those at `middle` were fitted at commit 64ce801d and those at `strong` at 78ae7313.

**The test set** for repairs is these 13 and 6 of the other 29, drawn at random (`random.Random(17).sample` from the list sorted by strength, seed and
trait) before any result of a repair was seen: `middle` 13, 16 and 20 `few`, `middle` 21 `some`, `strong` 12 `some` and `strong` 13 `few`.

**A correction to MegaPRS, 17 December.** This page said that MegaPRS had run once on variants from 1% on and once on all. Both runs had the variants
from .5% on: the first by our choice of its default, the second because LDAK leaves out the rarer ones by itself unless told otherwise. So the two
are nearly the same calculation done twice, and still they differ by more than .03 in 13 of the 42 traits, by up to .55 (`strong` 6 `few`). "The better of
its two runs" therefore picks the luckier one. The bar was written with that choice and stays missed. SV-PGS was given variants down to
.1%, which MegaPRS never saw here; how much it gains from them is being measured.

## `harsh`, fixed before its first fit

Written on 17 December, before any fit of a `harsh` trait. The 24 regions are new, seeds 24 to 47, so that no version was tuned on their genes; the
true relation comes from the 47 other `harsh` regions. Three traits each, 72 in all, plan `main`.

- **Versions of SV-PGS:** main at 6e4ae5e7, 781b3d2c (the search that tries every weight) and 9258a8a8 (the same, climbing until its objective has a
  value). None is exchanged for a newer one afterwards. The last two have red tests and are not on main.
- **Beside them:** the true relation given, the best possible score with and without frequency, SV-PGS without SVs, ridge regression, LDpred2 and
  MegaPRS. MegaPRS appears as two rows: on variants from .5% on, its default, and on all, with its own frequency filter switched off. Each is run three
  times for each trait, and the mean of the three counts.
- **What is compared:** the mean difference in r2 from the MegaPRS row that is better on average over all 72 traits, with an error from leaving out
  one region at a time, and the number of traits more than .03 behind it. A fit that ends without a result, unconverged or out of time counts as it is, out of time as r2 0.
- **No bar**, because the study's bar was missed and gets no successor.

Guesses for the mean r2: main .33, 781b3d2c .37, 9258a8a8 .37, the true relation given .39, the best possible .40, MegaPRS .20 from .5% on and .27 on all.

### What came out

**All three versions were fitted before the repair of V**, the prior's evidence, which can be far too high in each of them. 71 of the 72 traits have every score; five scores of the last one are still to come
(`scores.tsv`).

| Score | few | some | many | all |
|---|---|---|---|---|
| main 6e4ae5e7 | .314 | .165 | .164 | .215 |
| 781b3d2c | .302 | .173 | .169 | .215 |
| 9258a8a8 | .297 | .177 | .170 | .215 |
| main without SVs | .303 | .179 | .169 | .218 |
| True relation given | .322 | .196 | .184 | .235 |
| Best possible | .332 | .201 | .182 | .239 |
| Best possible without frequency | .337 | .199 | .173 | .237 |
| MegaPRS, variants from .5% on | .235 | .133 | .177 | .182 |
| MegaPRS, all variants | .299 | .168 | .171 | .213 |
| LDpred2, from 1% on | .073 | .074 | .079 | .075 |
| LDpred2, all variants | .167 | .092 | .098 | .120 |
| Ridge | .030 | .054 | .055 | .046 |

- **The better MegaPRS row, on all variants, is level with SV-PGS:** main is ahead by .002 (error .006) and more than .03 behind in 13 of the 71 traits. The
  other two versions are ahead by .002 as well and that far behind in 16. With the true relation given the lead is .021 (.004), with 3 such traits.
- **Trying every weight gained nothing:** 781b3d2c less main is .000 (.004), 9258a8a8 less main .000 (.005). On the 19 traits below they had gained .04,
  but 13 of those had been taken because main's prior had ended near ridge there. The gain came with that choice.
- **The guesses were too high,** by .12 for main and .16 for the two others, and MegaPRS on all variants was guessed too high by .06.
- Structural variants add nothing that can be seen: -.003 (.004).

## What the learned prior loses

All 283 evolved traits of plan `main` that are finished, 24 regions at each strength, fitted at one commit of main (6e4ae5e7), again before the repair of V. "True" is SV-PGS with the
relation of the other regions given. Errors from leaving out one region at a time.

| Traits | | Learned | True | Loss | Median loss | Lose more than .05 |
|---|---|---|---|---|---|---|
| all | 283 | .429 | .452 | .023 (.004) | .009 | 15% |
| `few` | 95 | .514 | .526 | .012 (.008) | .001 | 11% |
| `some` | 94 | .426 | .451 | .025 (.007) | .009 | 13% |
| `many` | 94 | .345 | .377 | .032 (.005) | .023 | 22% |
| `weak` | 70 | .608 | .624 | .016 (.005) | .005 | 14% |
| `middle` | 72 | .508 | .539 | .031 (.006) | .014 | 19% |
| `strong` | 69 | .389 | .414 | .025 (.011) | .011 | 14% |
| `harsh` | 72 | .212 | .233 | .021 (.005) | .008 | 12% |

There are two faults. Where many variants act, most traits lose a little. And a tenth of all traits carries 71% of the whole loss, up to .36 each. The six
worst, learned and true: `strong` 7 `few` .003 and .368, `strong` 1 `some` .020 and .309, `strong` 18 `few` .010 and .292, `weak` 14 `many` .307 and .578, `middle` 14 `few`
.000 and .264, `middle` 9 `some` .046 and .293. In five of the six the score found next to nothing.

**Fits that find next to nothing** make 40% of the loss: in 14 of the 261 traits where the true relation reaches an r2 above .05, the learned prior stays below a quarter of
that. In three of them the same fit succeeds as soon as the structural variants, 1% of the records, are left out: `strong` 1 `some` .020 with them and .291
without, `harsh` 43 `some` .002 and .164, `harsh` 27 `some` .000 and .163. A fit without them is the same model with their effects at zero, so a good
place is there. Whether the search misses it or the evidence rates it lower isn't known yet. Those 14 aside, the mean loss is .015: .000 for `few`, .013 for `some` and
.030 for `many`.

A workflow, `evolved-traits.yml`, used to fit 29 of these traits with any two commits and print them side by side. It has left, with the command `compare`; 06b46262 is the last commit that has them.
`python -m benchmarks.evolved_traits law_cohort` writes a region as a cohort of `benchmarks/law_test.py`, with the people and the trait values of these fits.

**What was learned** (285 traits, two more than above; learned and true prior as above).

*The shape is the loss.* In 77 fits the law expects before the data what it finds after them, to within a factor of 1.5: one width for all effects, or nothing at all. They lose .068 (.009) each
and carry 78% of the loss; the other 208 lose .007 (.003). All six of the worst are among the 77. The groups are made from the fits' own outcome, so this says where the loss is and not what causes it.

*Frequency and type were not learned.* In 264 of the 285 fits the factors for frequency and for structural variants are exactly 0, where the true relation has a power of -.56 and gives
an SV about 19 times the squared effect of a small variant. In 252 fits the search ended with 8 or 15 penalty weights never tried. Among the 38 with 15 untried, 35 are in the group
of the 77; but `strong` 18 `few` and `middle` 9 `some` had tried every weight and are in it too.

*For prediction, frequency is worth nothing here.* The exact posterior mean under the true relation is not better than under the same relation without frequency: -.0022 (.0016), in `harsh` +.0019 (.0021).

*What the prior expects can't be read as effect sizes.* The learned law expects 82 times the true variance in the median fit, and more than 50,000 times in a quarter, because a tiny share of it
lies at huge effects; the true relation gives 1.8. After the data the sums over all traits are too small but usable:

| Share of the true variance | Learned | True relation |
|---|---|---|
| Single letters | .70 | .92 |
| Indels | .66 | .85 |
| Deletions | .57 | .67 |

For insertions and duplications the errors are as large as the numbers.

## The test set on five versions

The 13 traits near ridge and the 6 others (`versions.tsv`).

| Version | r2 | `few` (7) | `many` (7) | Converged | Evaluations of the evidence |
|---|---|---|---|---|---|
| 97f42688 | .346 | .391 | .220 | 14 | 19 |
| 7d0cd317 | .354 | .397 | .233 | 19 | 19 |
| 781b3d2c | .390 | .486 | .226 | 5 | 77 |
| b430d377 | .377 | .493 | .183 | 5 | 70 |
| 9258a8a8 | .383 | .484 | .220 | 6 | 89 |
| True relation given | .408 | .476 | .263 | | |

## Exons: a published ratio, and what the other two gene columns cost

Made on 18 December with f948bbdf, whose law of effects is learned from samples; the regions and people are those above. Errors are over regions, and each comparison has the same people, traits and
random numbers in both arms. `fits` of this program don't show it: their column is called `in_exon`, and the published ratio belongs to `gene_change`.

**A law that starts from the published ratio of coding variants scores better on traits that evolved.** One region says too little for a law to find the exons by itself. Coding variants have 7.8 times
the heritability of variants outside exons in nine traits of people (`sv_pgs.effect_law.CODING`), and a law can start from that. The rule before the runs: better on the evolved traits by two
errors, and elsewhere no loss of .002 within two errors.

| Traits | | r2, published ratio less none |
|---|---|---|
| Evolved, 1% of the variants act, four seeds | 72 | +.0031 (.0012) |
| of them without an acting variant in an exon | 16 | -.0018 (.0017) |
| Drawn, exons at 7.5 times the average, many act | 72 regions, two traits each | +.0002 (.0010) |
| Drawn, exons at 7.5 times the average, few act | 72 regions, two traits each | -.0001 (.0007) |
| Drawn, exons nothing special, few and many act | 72 regions, four traits each | -.0001 (.0008) |

It passes. The 16 traits whose exons do nothing are the open case: a loss of up to .005 isn't excluded there. An earlier run on drawn traits with nothing special in exons gave -.0005 (.0014). The
evolved traits have their exons' harm from the simulation, not from people.

**The distance to the nearest gene and "in a gene" cost accuracy where they say nothing.** In the drawn traits only exons matter. With all three columns the score is .0021 (.0007) lower than without
any at 7.5 times the average, with exons alone it is +.0001 (.0006). Two draws of the traits agree (-.0020 and -.0022). In people the distance to a gene does say something, so this is no reason to
leave the columns out. It shows what the learner pays for a column that is of no use, and that should be nothing. In three traits over 24 regions at once no cost was seen, with errors up to .0033.
