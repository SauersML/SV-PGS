# A hundred yes/no traits that share part of their effects: what do the rare ones gain?

<!-- version -->
*Made with ce4e83f8 (2026-12-17). Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

*The question, the design, the guesses and the bar were written down before the first fit (0c139f4c).*

**Answer.** They gain a lot, and unrelated traits lose nothing. A trait with 0.1 % cases has an r2 of .003 by itself. If it shares a quarter of its effects with nine other traits, adding up their
finished scores makes that .026; with half shared it is .110, and with nine tenths .291. That is 20, 43 and 63 % of what could be gained. The bar is **missed in two places**: half of the possible
gain is not reached where half is shared, and where all hundred traits are related the scores of the rarest are too small. [Repaired weights](#repair) bring a little more, .030, .114 and .298, and make the
size of the scores right over the whole genome. These are made-up traits and exact posteriors, not yet the package's own fits.

**Question.** A hundred yes/no traits are measured on the same 100,000 people, some with 20 % cases and some with 0.1 %. Relatives share a part of
their effects. How much better do the scores of the rare traits get if all traits are learned together, compared with one fit per trait? And
what does it cost where nothing is shared?

[`related_diseases`](../related_diseases) asks about one relative and about effects that are alike but not equal. Here the shared *part* is what
varies, and the traits have fewer cases step by step.

## Design

- **People and records:** 99,999 people in training and 20,001 held out, real mosaics with all structural variants. A part is ten copies of 10,000 records with the
  people shuffled within their ancestry group, a sixtieth of a genome with a heritability of .008 on the liability scale. Thirty parts: half a genome, 3 million records.
- **Traits:** ten families of ten. The traits of a family have 20, 11, 6.2, 3.4, 1.9, 1.1, .58, .32, .18 and .1 % cases.
- **Effects:** about 20 records per copy and trait, SVs three times as often and with twice the variance. A part of them is the family's: the same records, with the
  same size and direction on the liability scale. The others are the trait's own, at other records. The part is also the genetic correlation.
- **The rest of the liability** has .3 in common within a family. Traits therefore occur together more often than their genes explain.

| Scenario | Shared part | Who shares |
|---|---|---|
| `share_0` | 0 | nobody |
| `share_25`, `share_50`, `share_90` | 25, 50, 90 % | each family of ten |
| `all_50` | 50 % | all hundred |

- **Scores:**
  - `nothing`: one fit per trait, the exact posterior mean from its own data.
  - `relatives`: the finished effects of all traits added up with weights, as in `related_diseases`. Who is related is learned from the training people.
  - `pooled`: the same with a second round of fits before the adding. Each trait with relatives gets a new trait beside it: the sum of all its relatives' scores, weighted by how
    much their data say about it. That is one more ordinary fit. So relatives' data are added up before anything is shrunk.
  - `told` (**the ceiling**): the exact posterior mean from the data of all traits, the family and the shared part being known.
- **Measure:** r2 with the true genetic value within the ancestry groups, in the held-out people; the slope of that value on the score.
- `pooled` came in after `related_diseases` had shown that adding up finished effects leaves half of the gain. Before it stood another second round, with traits turned so that their
  effects and errors are independent. One part of `related_diseases` was enough to drop it: a turned trait has the effects of ten traits and is no longer sparse, and
  unrelated common diseases fell from .28 to .19.
- The exact posterior stands in for the package's fit. It knows the law of the effects, which a fit has to learn.

## Results

*These are the first weights, and the verdict is theirs. The tables in this folder hold the repaired ones; the first are in 5ec5956d.*

Thirty parts. r2 of the four rarest kinds of traits, .58 / .32 / .18 / .1 % cases; the last column is the part of the ceiling's gain that was learned.

| Scenario | `nothing` | `relatives` | `told` (ceiling) | learned |
|---|---|---|---|---|
| `share_0` | .011 / .007 / .004 / .003 | .011 / .007 / .004 / .003 | .012 / .007 / .004 / .003 |  |
| `share_25` | .012 / .006 / .004 / .003 | .042 / .037 / .031 / .026 | .120 / .118 / .116 / .116 | 28 / 27 / 24 / 20 % |
| `share_50` | .012 / .007 / .004 / .003 | .131 / .120 / .117 / .110 | .257 / .253 / .253 / .253 | 49 / 46 / 45 / 43 % |
| `share_90` | .012 / .007 / .004 / .003 | .304 / .303 / .296 / .291 | .461 / .464 / .462 / .463 | 65 / 65 / 64 / 63 % |
| `all_50` | .013 / .006 / .003 / .002 | .228 / .227 / .225 / .222 | .456 / .456 / .454 / .454 | 49 / 49 / 49 / 49 % |

And of three more frequent kinds, 20 / 6.2 / 1.9 % cases:

| Scenario | `nothing` | `relatives` | `told` (ceiling) | learned |
|---|---|---|---|---|
| `share_0` | .322 / .161 / .053 | .322 / .161 / .053 | .335 / .170 / .055 |  |
| `share_25` | .324 / .168 / .056 | .325 / .179 / .078 | .364 / .239 / .147 | 3 / 15 / 25 % |
| `share_50` | .325 / .165 / .052 | .334 / .216 / .147 | .411 / .327 / .268 | 11 / 31 / 44 % |
| `share_90` | .319 / .164 / .052 | .354 / .321 / .307 | .489 / .472 / .460 | 21 / 51 / 63 % |
| `all_50` | .321 / .173 / .051 | .372 / .292 / .242 | .603 / .521 / .464 | 18 / 34 / 46 % |

**By the bar, for `relatives`:**

1. *No harm:* **passed.** Where nothing is shared, r2 falls by at most .0001 and the slope moves by at most .01.
2. *Gain:* **passed.** In `share_25` the four rarest kinds have 3.5 to 9.7 times the r2 of `nothing`, in `share_50` 11 to 37 times, in `share_90` 25 to 100 times.
3. *Of what is possible:* **passed in `share_90`** (63 to 65 %), **missed in `share_50`** (43 to 49 %, where half was asked for).
4. *Honest scores:* passed in all families of ten (.92 to 1.06). **Missed in `all_50`:** 1.16 at .18 % cases and 1.24 at .1 %. These scores are too small, not too large.

`pooled` was never run. [`data_first`](../reported_relations#the-data-first), which also adds up the data before anything is shrunk, took its place.

### Repair

Why were the scores too small where all hundred are related? Each relative's weight was shrunk to 0 by itself. A hundred relatives that all say the same are then all taken for weak, and their sum comes out too
small. Now the weights are shrunk to a middle that is learned from all traits. A second mistake showed in a test with people: a relatives' part that was shrunk to almost nothing still took away from the
trait's own score. Its overlap is now scaled down with it. The first was found on the thirty parts here, so they are no test of it; [`reported_relations`](../reported_relations) is one.

r2 at .58 / .32 / .18 / .1 % cases, and the slope at .1 %, as the mean of the parts' own slopes and over the whole score:

| Scenario | first weights | repaired | slope, first (parts) | repaired (parts) | repaired (whole) |
|---|---|---|---|---|---|
| `share_0` | .0115 / .0074 / .0042 / .0026 | .0115 / .0074 / .0042 / .0025 | .99 | .99 | .99 |
| `share_25` | .042 / .037 / .031 / .026 | .044 / .039 / .035 / .030 | .96 | 1.08 | 1.07 |
| `share_50` | .131 / .120 / .117 / .110 | .131 / .121 / .120 / .114 | 1.02 | 1.09 | 1.09 |
| `share_90` | .304 / .303 / .296 / .291 | .305 / .304 / .298 / .298 | .94 | .97 | .97 |
| `all_50` | .228 / .227 / .225 / .222 | .238 / .237 / .235 / .234 | 1.24 | 1.19 | 1.01 |

- **The two counts of the slope disagree in `all_50`, and the bar was read with the first.** By the mean of the parts' own slopes it is still missed, now by eight kinds of traits (1.10 to 1.19). A person's score is
  the sum over the genome, and for that sum the slope is .98 to 1.01 for every kind. In parts where the relatives' scores are weak the sum is too small, and where they are strong too large: at .1 % cases the slope is
  1.47 in the ten weakest parts and .89 in the ten strongest. Weights that are the same everywhere cannot know that. From here on the slope of the whole score counts.
- **`share_50` stays missed:** 44 to 49 % of what is possible.

What else the runs say:

- **The more frequent traits gain too**, but less: .322 to .354 at 20 % cases in `share_90`, next to nothing in `share_25`.
- **One part of the genome says too little about who is related.** Weights from a single part (`relatives_part`) bring less than half of the gain at .1 % cases in `share_25` and `share_50`, and cost the
  most frequent traits .003 where nothing is shared.
- **Time:** the weights take 2 to 9 s. The products with the LD before them were measured in [`related_diseases`](../related_diseases): 234 s once for a hundred traits and 10 million records on 16
  processors, on top of the fits.
- `told` gains .013 at 20 % cases even in `share_0`. It knows that the traits occur together, and so it knows a part of each one's chance errors from the others.

### Chance likenesses

In a small group a few pairs look alike by chance. The step above learned one number of relatives and one size of their weights, and such pairs were enough to raise both, so traits without any relative took from
strangers. Since 18 December 2026 both are drawn along with the weights, and beforehand it is most likely (.9) that nobody in the group has a relative.

Judged at `a50cfaa2`: 80 new groups of 20 traits with 2,000 people and 400 records, half with 4 % cases and half with 40 %; 40 groups share nothing, and in the others one pair shares half (.5) or nearly all (.9) of its effects. Change of r2 against
each trait's own fit:

| Version | Traits in groups that share nothing | Of these 800, more than .002 below | Worst one, of its own r2 | Rare trait with a relative, .5 | .9 | All 20 traits together |
|---|---|---|---|---|---|---|
| one learned number | -.0005 (.0001) | 62 (7.8 %) | -.040 of .304 | +.032 | +.240 | +.0569 (.0032) |
| averaged, nobody .5 | -.0002 (.0001) | 25 (3.1 %) | -.016 of .304 | +.027 | +.240 | +.0610 (.0031) |
| **averaged, nobody .9** | -.0001 (.0001) | 16 (2.0 %) | -.008 of .573 | +.025 | +.240 | +.0618 (.0031) |
| averaged, one weight for both directions | -.0006 (.0002) | 106 (13.2 %) | -.035 of .304 | +.032 | +.236 | +.0476 (.0043) |

- **The rule, set before these numbers:** traits in groups that share nothing lose at most .0003 on average, at most 3 % of them lose more than .002, and among the versions that keep both the largest sum wins. The last column is
  that sum: groups that share nothing count twice, the two others once.
- **It costs a weak relative something:** a rare trait that shares half with a frequent one gains .007 less.
- **In a group that has a pair the other traits aren't as safe:** 32 of 360 are more than .002 below their own fit at .5, and 17 of 360 at .9. Before it was 57 and 28.
- One weight for both directions looked best on paper, where the heritabilities are known. Here it is the worst: it finds 9 to 19 pairs in groups that have none.
- The tables above are from the step before this.

### A published way on the same people

MTAG ([Turley and others 2018](https://doi.org/10.1038/s41588-017-0009-4)) adds up the traits' associations record by record, and each sum is then fitted like one trait. **It beats `relatives` for eight of the
ten kinds and falls behind at .18 and .1 % cases.** `share_50`, the thirteen parts on which both have run; the last column is the mean difference between them part by part, with its standard error.

| Cases | own fit | `relatives` | MTAG | MTAG, strict | MTAG, told | `told` (ceiling) | MTAG less `relatives` |
|---|---|---|---|---|---|---|---|
| 20 % | .318 | .329 | .339 | .335 | .348 | .405 | +.010 (.003) |
| 11 % | .241 | .268 | .285 | .280 | .298 | .364 | +.017 (.002) |
| 6.2 % | .162 | .217 | .239 | .233 | .267 | .329 | +.022 (.005) |
| 3.4 % | .094 | .175 | .217 | .197 | .250 | .295 | +.042 (.004) |
| 1.9 % | .050 | .151 | .193 | .126 | .243 | .272 | +.042 (.003) |
| 1.1 % | .027 | .136 | .157 | .081 | .234 | .256 | +.021 (.004) |
| .58 % | .012 | .134 | .164 | .055 | .243 | .261 | +.029 (.003) |
| .32 % | .007 | .125 | .140 | .015 | .241 | .258 | +.016 (.003) |
| .18 % | .004 | .122 | .062 | .004 | .239 | .254 | -.060 (.006) |
| .1 % | .003 | .114 | .055 | .006 | .239 | .253 | -.060 (.003) |

- **Written from the published formulas, not run with the authors' program.** It gets more than it would have in practice: the true heritability and the exact tagging of every record.
- The genetic correlations come from LD score regression in the training people, those above two standard errors, or above four (*strict*). *Told* has the true ones, which nobody has.
- **Its scores are too large,** the more so the rarer the trait: slopes .95 at 20 % cases, .72 at 1.1 % and .56 at .1 %. `relatives` has 1.00, 1.03 and 1.1 there. The sum counts the relatives' own effects as noise, but they lie in the LD like effects.
- **What it says:** adding up the data before anything is shrunk is the better road, as soon as it is known who is related. Told that, it comes close to the ceiling at .1 % cases. The chains below take this road too; with
  private effects they have .410 at 20 % and .251 at .1 % cases in this scenario, over all thirty parts.

## Chains side by side

*Question, model, bar and guesses were written before the first run.*

**So far** (thirty parts each; the tables follow when private effects have run in all three scenarios):

- **Without private effects** nobody loses in `share_0`, and rare traits gain more than with `relatives`: at .1 / 1.1 % cases r2 is .236 / .240 in `share_50` (.114 / .136) and .039 / .064 in `share_25` (.030 / .058).
  Points 4 and 5 are missed: the most frequent traits lose .018 in `share_50` and .013 in `share_25`, and in `share_25` the slopes at .1 and .18 % cases are .88 and .85. In `share_0` one slope, .943, is just outside
  the limit of point 1. The standard error for point 3 isn't calculated yet.
- **With private effects** in `share_50` every kind of trait is within .003 of the ceiling, which knows what is shared: .251 at .1 % cases (.253) and .410 at 20 % (.411), where the fit alone has .325. This scenario suits
  them: half of the effects are private in truth, as the odds say, and what relatives share is equal in all.
- **In `share_25`,** where three quarters are private and the even odds are wrong, every kind of trait still gains: +.023 at 20 % cases, +.089 at .1 %. Learning the odds is worse than setting them (table below). `share_0` is still to come.

**Question.** `relatives` adds up effects that each trait has already shrunk by itself. How much more is there if nothing is finished first: all traits' chains run together, and at every record each trait
is told what its relatives' effects are at that moment (`chains`, `benchmarks/prior_study/chains_together.py`)?

**Why it could help.** At .1 % cases in `share_50` the finished effects would give about .17 if the best weights were known (calculated from each trait's own r2), and `relatives` has .114. So .06 is missing
because the relations aren't known well enough, and .08 more, up to the ceiling of .253, because everything is shrunk before it is added. The chains can win the second part. The first they win only as far as
better effects of the relatives also show the relations better.

**The model.** With the traits in order, the one with the most cases first, each trait's effects are a weighted sum of those before it plus effects of its own. The own ones are sparse and become rarer as the
relatives explain more, so a trait's expected variance stays what it was. Weights are 0 or not, and how often, their middle and their spread are drawn. It isn't the law that these traits were made from: there a
family shares its own part, and no trait's effects are a sum of another's.

**Bar,** on the same thirty parts as above, compared part by part:

1. *Nothing lost:* in `share_0` no kind of trait loses more than .0005 of r2 against `nothing`, or more than two standard errors where that is larger; slopes .95 to 1.05.
2. *Gain:* in `share_50` at least half of what `relatives` leaves: .18 at .1 % cases (now .114, ceiling .253) and .20 at 1.1 % (.136, .257).
3. *Weak relations:* in `share_25` more than `relatives` at .1 and at 1.1 % cases (.030, .058), by more than two standard errors.
4. *Honest scores:* slopes .9 to 1.1 in all of them. The two halves of the sweeps say how much r2 the finite number of sweeps costs.
5. *The most frequent trait of each family* (20 % cases) isn't below its own fit by more than the standard error, in any scenario. (Added after the first results of `share_50`, where the chains miss it:
   -.018 with a standard error of .005.)

**Guesses** for .1 / 1.1 % cases: `share_50` .16 / .19, so the bar would be missed; `share_25` .045 / .08; `share_0` unchanged, and .01 more for the most frequent traits, because the chains also use that the
traits occur together.

If the gain is there but short of the bar, the missing part is the relations, and they get a law of their own: a trait that is related to one member of a family is probably related to the others.

### Private effects

*Written before their first run, after the first results of `share_50` without them.*

**Why.** In `share_50` the chains reach .236 at .1 % cases, but the most frequent trait of each family (20 % cases) loses .018 against its own fit, with a standard error of .005, where the ceiling gains .087.
It is the first in the order. Everything it has is expected in the nine others, what it has for itself as well; they don't show it, and it is pulled down.

**Change.** What no relative explains of a trait is of two kinds, with even odds beforehand: effects that others may have too, and private ones. The two arms are `chains` (none private) and `chains_private`.

**Bar,** on all thirty parts of `share_0`, `share_25` and `share_50`, compared part by part:

1. In `share_50` the traits with 20 % cases gain at least .04 against their own fits, about half of what the ceiling gains, with slopes .95 to 1.05. *Met: +.085 (standard error .002), slope 1.00.*
2. No other kind has less than without private effects by more than .005 or two standard errors, whichever is larger.
3. In all three points 1 to 5 above hold.

**Guess:** +.06 for the traits with 20 % cases, the others within .003. *Wrong for the others: they gain .015 to .017.*

**Attempt 1, stopped before its run on these data.** In the small test (eight traits in two families, .7 shared) private effects made the two most frequent traits worse, r2 .222 against .232, although with
known relations both versions give the exact result. I took the reason to be that a clear effect that sits in the inherited part can't become private, for in between it would have to be missing. Attempt 2 lets it
change place in one step. Bar and guess stay.

**That wasn't the main reason.** Attempt 2 brought the small test from .222 to .225 only. On twenty such data sets, for the two most frequent traits, private effects reach the ceiling when the relations are given (.263, ceiling .263, own fit .199), and with
learned relations there is no difference between the versions (-.0015, standard error .0017), with seven times the sweeps neither. The relations come out too small there, .65 and .08 where 1 is true.
**So little data doesn't show them; the chains don't stick.** Started at the true relations instead of at none, they come back to the same ones on these twenty data sets: after 1,000 + 2,000 sweeps .68 from both starts for the second trait and .08 for the
rarest, and r2 differs by .0014 (standard error .0014) at most with even odds and by .0011 (.0014) with learned ones. After 100 + 300 sweeps the rarest traits still have .011 (.005) less from the start at none, so a rare trait needs the longer run. With the thirty parts of `share_50` together they are found: 91 relations with a middle of .98, where 90 with the value 1 are true.

If 1 is missed, my explanation is wrong or incomplete, and private effects don't stay in just because they do no harm.

### When the odds are wrong, and when only one trait has a clear signal

*Written before the first run of these arms.*

**Why.** Even odds are the truth in `share_50`. In `share_25` three quarters are private, in `share_0` everything. And in every scenario so far a family's second and third trait have a clear signal too.

**Arms,** all with 200 + 200 sweeps, `chains_private` too (`share_50` above had 200 + 400), so they are compared with each other at the same cost of few sweeps:

- `chains_learned`: each trait's private part is drawn, from how many of its effects the others' data speak against. Before the data every part is equally likely. All thirty parts of `share_0` and `share_25`, and ten of `share_50`.
- `chains_one_clear`: four traits a family, one with 20 % cases and three with .32 to .1 %, in `share_25`. There 25 % is shared and the three have r2 of .003 to .007 by themselves.
- In all of them, for a hundred held-out people of each part: how often the true genetic value lies in the 90 % interval from forty draws.

**Bar.**

1. *Odds:* with learned ones no kind of trait has less than with even ones by more than .002 or two standard errors, whichever is larger, in `share_0` and `share_25`. The most frequent traits' private part is found within .1 of the truth, .75 in
   `share_25` and .5 in `share_50`. In `share_0` nobody follows anybody, so it can't be known and doesn't matter. If this holds, the set odds go out.
2. *One clear signal:* the three rare kinds gain more than two standard errors against their own fits, and the one with 20 % cases isn't below its own by more than the standard error.
3. *Honest:* the 90 % intervals hold the truth for 88 to 92 % of the people, for every kind of trait in every arm.
4. *Switched on* is the arm that passes 1, if in `share_0` and `share_25` no kind of trait is below its own fit by more than two standard errors.

**Guesses:** even odds cost the traits with 20 % cases .003 in `share_25` and nothing in `share_0`; learned .70 to .80. In `share_25` .09 at .1 % cases with all ten kinds (ceiling .116) and .07 with one clear signal. Intervals .89 to .91.

**A quarter shared: even odds stay, learned ones miss point 1.** r2, and in brackets the standard error of its gain over the trait's own fit, all over thirty parts; 058afbc8. *Inside* is how often the 90 % interval holds the truth.

| Cases | own fit | even odds | gain | slope | inside | learned odds | less even ones | slope | inside | ceiling |
|---|---|---|---|---|---|---|---|---|---|---|
| 20 % | .324 | .347 | +.023 (.002) | .98 | .894 | .343 | -.003 (.001) | .99 | .899 | .364 |
| 11 % | .248 | .285 | +.037 (.002) | 1.01 | .890 | .280 | -.005 (.001) | 1.00 | .894 | .305 |
| 6.2 % | .168 | .220 | +.051 (.003) | 1.01 | .893 | .213 | -.007 (.001) | .99 | .901 | .239 |
| 3.4 % | .098 | .160 | +.062 (.003) | .99 | .889 | .153 | -.008 (.001) | .98 | .901 | .182 |
| 1.9 % | .056 | .125 | +.069 (.003) | 1.00 | .883 | .117 | -.008 (.002) | .98 | .893 | .147 |
| 1.1 % | .026 | .108 | +.082 (.004) | .97 | .885 | .099 | -.009 (.002) | .98 | .899 | .131 |
| .58 % | .012 | .097 | +.085 (.003) | .95 | .883 | .087 | -.011 (.001) | .96 | .899 | .120 |
| .32 % | .006 | .094 | +.088 (.004) | .91 | .880 | .084 | -.010 (.001) | .94 | .897 | .118 |
| .18 % | .004 | .094 | +.089 (.003) | .95 | .882 | .083 | -.010 (.001) | .94 | .896 | .116 |
| .1 % | .003 | .092 | +.089 (.003) | .98 | .886 | .081 | -.011 (.001) | .97 | .898 | .116 |

- The private part of the most frequent traits is found, .72 where .75 is true. What learned odds lose are relations: 69 are left at the end and some join strangers, against 74 with even odds, where 90 are true.
- r2 is the square of a correlation and has no sign. For a trait that knows next to nothing by itself, as at .1 % cases, it doesn't say whether the own score points the right way.
- My guess that even odds cost the most frequent traits .003 was wrong: they are .003 better.

**Changed before its run:** `chains_one_clear` has even odds now, for it tests the version that stays. Its bar is the same.

**One clear signal, a quarter shared: the rare kinds gain, the frequent trait misses its line.** Even odds, thirty parts; 058afbc8.

| Cases | own fit | together | gain | slope | inside | ceiling |
|---|---|---|---|---|---|---|
| 20 % | .3236 | .3225 | -.0011 (.0005) | .99 | .905 | .364 |
| .32 % | .0064 | .0446 | +.0382 (.0021) | .94 | .900 | .118 |
| .18 % | .0043 | .0422 | +.0379 (.0018) | .91 | .896 | .116 |
| .1 % | .0026 | .0331 | +.0305 (.0018) | .87 | .897 | .116 |

- The three rare kinds pass point 2. The trait with 20 % cases is below its own fit by 2.4 standard errors, where one was allowed: **that part of point 2 is missed.**
- The intervals pass point 3. The slope of .87 at .1 % cases says that those scores are spread too far.
- My guess of .07 at .1 % cases was twice too high.

**Whole families are missed.** With all ten kinds and a quarter shared, 2 of the 10 families get nothing with even odds: inside each of them one relation of .5 is all there is. With learned odds it is 3 of 10, without any relation inside. The
others get .95 to .99 of the possible gain. Without private effects all ten have relations, with weights of .2 to .5 where 1 is true. Perhaps two traits with clear signals have each found the common effects as new ones, and then no relation can
begin. That isn't tested yet; the test of the start above had weak traits only.

**What the standard errors leave out.** The thirty parts of a scenario have one set of relations together, so all errors here are for these relations. Which families are found is chance too, and with ten families in one run that chance isn't in them.

**Nothing shared: no trait loses, with either odds.** Thirty parts; 058afbc8.

| Cases | own fit | even odds | gain | slope | inside | learned odds, gain | ceiling |
|---|---|---|---|---|---|---|---|
| 20 % | .3218 | .3341 | +.0123 (.0010) | 1.00 | .900 | +.0119 (.0010) | .3352 |
| 11 % | .2389 | .2518 | +.0129 (.0009) | .99 | .898 | +.0124 (.0009) | .2521 |
| 6.2 % | .1614 | .1701 | +.0087 (.0008) | .99 | .898 | +.0085 (.0008) | .1703 |
| 3.4 % | .0996 | .1035 | +.0039 (.0007) | .98 | .899 | +.0037 (.0007) | .1035 |
| 1.9 % | .0528 | .0553 | +.0025 (.0007) | .98 | .900 | +.0026 (.0007) | .0555 |
| 1.1 % | .0253 | .0260 | +.0008 (.0003) | 1.02 | .899 | +.0008 (.0003) | .0261 |
| .58 % | .0115 | .0115 | +.0001 (.0001) | .94 | .900 | +.0001 (.0001) | .0116 |
| .32 % | .0074 | .0073 | .0000 (.0001) | .97 | .900 | .0000 (.0001) | .0073 |
| .18 % | .0042 | .0043 | +.0001 (.0000) | .99 | .900 | +.0001 (.0000) | .0043 |
| .1 % | .0026 | .0026 | .0000 (.0000) | 1.00 | .902 | +.0001 (.0001) | .0026 |

- **The gain here isn't from shared effects, for there are none.** The ten traits of a family have three tenths of the rest of their liability in common, so their chance errors go together, and the chains are told how much. Knowing one trait's
  error says something about the other's. A part of the frequent traits' gain in `share_25` and `share_50` must be of this kind too. What the chains do without being told is the next question; until then none of this says that a program
  that doesn't know it loses nothing.
- By point 4, *switched on* would be even odds: in `share_0` and `share_25` no kind is below its own fit. Against it stand the missed families, the missed line in point 2, and the question above.

### An open beginning

*Written before its first run.*

`chains_opened`: for the first 100 of the 200 settling sweeps every new effect is passed on, and only then can effects be private. All else is as in `chains_private`, in `share_25`.

**Bar.** At least 9 of the 10 families are found, which means at least half of the possible gain, and no kind of trait is below `chains_private` by more than .002 or two standard errors, whichever is larger. Then it becomes the only beginning, if in `share_0` no kind falls below its own
fit by more than two standard errors.

**Guess:** all ten; +.028 over the own fit at 20 % cases and +.107 at .1 %.

## Guesses

r2 for the four rarest kinds of traits (.58 to .1 %, 100 to 600 cases) on average; `nothing` about .006.

| Scenario | `told` | `relatives` | `pooled` |
|---|---|---|---|
| `share_0` | as `nothing` | at most .0005 less | the same |
| `share_25` | .11 | .04 | .07 |
| `share_50` | .24 | .14 | .19 |
| `share_90` | .45 | .36 | .41 |
| `all_50` | .35 | .25 | .30 |

The column `pooled` was guessed for the turned traits that stood there before, and kept.

## Bar

For each kind of trait by itself, over the thirty parts, and for `pooled` as for `relatives`:

1. **No harm:** in `share_0`, `relatives` loses at most .001 of r2, and for traits with over 1 % cases at most 1 % of it. The slope moves by at most .05, at 0.1 % by at most .1.
2. **Gain:** for the four rarest kinds, `relatives` has at least 1.5 times the r2 of `nothing` in `share_25` and at least twice in `share_50` and `share_90`.
3. **Of what is possible:** `relatives` brings at least half of the ceiling's gain for the four rarest kinds in `share_50` and `share_90`.
4. **Honest scores:** its slope is between .9 and 1.1 wherever something is shared.

The extra time is already known from `related_diseases cost`: 234 s for a hundred traits and 10 million records on 16 processors, on top of the fits.

## Again

    python -m benchmarks.prior_study.shared_effects part --cohort COHORT --parts PARTS --seeds 0 1 2
    python -m benchmarks.prior_study.shared_effects join --parts PARTS --out fits.tsv

COHORT is the folder `wide/chr22` that `benchmarks.prior_study.cohort` makes. d04ea9ec made the parts, seeds 0 to 29, but for seeds 26 and 29 of `share_50` and `share_90`, which 72d213c6 made after their first job had
ended at its time limit. The older ones were renamed to what today's code reads. The tables here were joined by ce4e83f8. A scenario of one part takes 4 to 10 minutes on 16 processors.
