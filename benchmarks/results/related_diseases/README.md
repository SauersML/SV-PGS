# What does a rare disease gain from a common relative?

<!-- version -->
*Made with ce4e83f8 (2026-12-17). Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

*The question, the design, the guesses and the rule were written down before the first fit (1a98eca1).*

**Answer.** With one common relative whose effects have a correlation of .5, a disease with 200 cases gets an r2 of .044 in place of .005 (gain .040, standard error .003), and one with 500 cases
.051 in place of .010, just by adding up finished scores. With 50 cases there is as much to gain, but half a genome is too little to find out who the relative
is: .007 in place of .002. A whole genome is enough: .031. Diseases without relatives lose nothing. These are made-up diseases and exact posteriors, not yet the package's own fits.

**Question.** Many diseases are measured on the same people. Some of them are related: the same records have effects on both, mostly in the same
direction. A disease with 50, 200 or 500 cases may have a relative with thousands. How much better could its score be, how much of that can be
had without fitting anything a second time, and does it hurt a disease that has no relative?

Knowing only the *place* of the effects was not worth it (`shared_places` at 7b27ce2f). Here size and sign are shared as well.

## Two traps

- **The same people.** Diseases can occur together without sharing a gene. The chance errors of their scores are then correlated, and a plain regression of
  one disease on the other's score takes that for a relation. The errors' correlation is known: it is that of the diseases among the people.
- **Few cases cannot say who the relatives are.** One region of 5 Mb says next to nothing about it. The whole genome does, so the relation has to be learned
  from all regions at once, while the effects are learned region by region.

## Design

- **People, records, strength:** as in `shared_places` at 7b27ce2f: 99,999 people in training, 20,001 held out, ten copies of 10,000 records, together a sixtieth
  of a genome, heritability .008 on the liability scale. Thirty such parts, with the same diseases and relations, stand for half a genome.
- **Diseases:** 100, ten each with 50, 200, 500 and 2,000 cases, sixty with 1,000 to 30,000, evenly spread on the log scale.
- **Effects:** about 20 records per copy, SVs three times as often and with twice the variance. Relatives have theirs at the same records, with a correlation.

| Scenario | Who is related | Correlation of effects | Share of the rest of the liability in common |
|---|---|---|---|
| `apart` | nobody | 0 | .3 in groups of ten |
| `apart_together` | nobody | 0 | .8 in groups of ten |
| `pair` | each disease with 50 to 2,000 cases has one relative with 1,000 to 30,000 | .5 | .3 in the pair |
| `pair_weak` | the same | .25 | .3 in the pair |
| `group` | ten groups of ten | .5 | .3 in the group |
| `group_together` | ten groups of ten | .5 | .8 in the group |

- **Scores:**
  - `nothing`: the exact posterior mean from the disease's own data.
  - `told` (**the ceiling**): the exact posterior mean from the data of all its relatives, who they are and how strongly they are related being known.
  - `relatives`: the finished effects of all diseases, added up with weights. The weights solve the normal equations of the finished scores. How well
    another disease's score predicts this one is taken from the training people, less what the shared chance errors explain, and shrunk by the prior that
    the package has for variants: most diseases are no relatives, a few are. Learned from the thirty parts together.
  - `relatives_part`: the same, learned from the one part alone.
- **Measure:** r2 with the true genetic value within the ancestry groups, in the held-out people; the slope of that value on the score.

## Results

*These are the first weights and half a genome. The tables in this folder hold the [repaired weights](../shared_effects#repair), and sixty parts of `pair`; the first are in ef3789f6.*

Thirty parts; r2 at 50 / 200 / 500 cases. The last column is the part of the ceiling's gain that was learned.

| Scenario | `nothing` | `told` (ceiling) | `relatives` | learned |
|---|---|---|---|---|
| `pair` | .002 / .005 / .010 | .049 / .056 / .069 | .007 / .044 / .051 | 10 / 76 / 70 % |
| `pair_weak` | .002 / .005 / .010 | .018 / .030 / .041 | .002 / .011 / .018 | 0 / 26 / 25 % |
| `group` | .002 / .005 / .011 | .210 / .232 / .234 | .104 / .137 / .143 | 49 / 58 / 60 % |
| `group_together` | .002 / .004 / .009 | .176 / .189 / .213 | .100 / .125 / .137 | 56 / 65 / 63 % |
| `apart` | .002 / .004 / .012 | | the same | |
| `apart_together` | .002 / .005 / .011 | | the same | |

**By the rule:**

1. *Ceiling:* passed for all three numbers of cases, by far.
2. *Learned:* **passed at 200 and 500 cases, missed at 50** (10 % of the gain in `pair` and 49 % in `group`, where half was asked for).
3. *No harm:* passed. The largest change of r2 is -.0001, that of a slope .01.
4. *Cost:* **missed at ten million records, passed at two.** On 16 processors 58 s for 2 million and 234 s for 10 million, nearly all of it for products with the LD. The peak was 0.5 GB, with the
   effects read block by block; all effects of a hundred diseases at ten million records are 4 GB. That comes once for all diseases, on top of their fits.
   After this result the minute was dropped as a bar: 234 s come to about 2 s for each disease, whose fit takes minutes.

What else the runs say:

- **It takes the whole genome to find a relative.** Learned from one part alone, `pair` gains next to nothing (.0045 to .0052 at 200 cases). Thirty parts found 44 of the 80 relations in `pair` and 18 in
  `pair_weak`. A whole genome has twice the evidence.
- **Common diseases gain as well** if they have several relatives: .255 to .295 above 5,000 cases in `group`.
- **Half of the gain is still missing in `group`.** Each disease's effects are shrunk before they are added up, and what is too weak in every single disease stays lost. `told` adds up the data first.
- **At 50 cases the slopes are too steep** (1.44 in `pair`, 1.15 and 1.30 in the groups): the relatives' part is shrunk too much there. In `pair_weak`, where none was found, it is .74.

**A mistake on the way.** The first version solved the normal equations of all hundred finished scores. Finished scores overlap by chance, and the
equations took that for a shared error: unrelated diseases lost 4 % of their r2. It showed in a trial with two parts that are not among the thirty. Now the other diseases' part is
found first, and only two scores are added: a disease's own and what the others say. This was settled before the thirty parts were looked at.

**What this does not show.** The relatives here have all their effects at the same records, and all diseases have the same heritability of .5 for a whole genome. The posteriors know the law of the effects, which a
fit has to learn. Adding up scores of related traits is not new: [Maier and others 2018](https://www.nature.com/articles/s41467-017-02769-6) take the weights from LD score regression, and
[Albiñana and others 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10404269/) from people set aside for it. Neither was run here.

## A whole genome: the forecast

Written down before any more parts were made. `forecast` takes how far the finished effects of the thirty parts really go with every disease's true ones, and draws what a genome of more parts would
measure of it, twenty times. r2 of `relatives` at 50 / 200 / 500 cases:

| Scenario | measured, 30 parts | forecast, 30 parts | forecast, 60 parts (a whole genome) |
|---|---|---|---|
| `pair` | .007 / .044 / .051 | .023 / .042 / .050 | **.037 / .046 / .052** |
| `pair_weak` | .002 / .011 / .018 | .003 / .011 / .020 | .005 / .015 / .021 |
| `group` | .104 / .137 / .143 | .107 / .138 / .141 | .125 / .147 / .147 |
| `group_together` | .100 / .125 / .137 | .107 / .124 / .134 | .121 / .131 / .138 |

So a whole genome should bring about two thirds of the gain to a disease with 50 cases and one relative, where half a genome brought a tenth. That number is the least certain: with ten such diseases it
hangs on a few relations found or not, and the measured .007 is far below the .023 that the forecast gives on average for the same thirty parts. Thirty more parts of `pair` test it.

**The test.** All sixty parts of `pair`, with the weights the forecast was made for, gave .029 / .045 / .052. At 200 and 500 cases the forecast was right. At 50 it promised too much: 56 % of the possible gain and not
two thirds. With the [repaired weights](../shared_effects#repair) it is .031 / .046 / .052, or 62 / 81 / 71 %.

## Guesses

r2 at 50 / 200 / 500 cases. `nothing` is known from `shared_places`: .002 / .005 / .010.

| Scenario | `told` | `relatives` |
|---|---|---|
| `pair` | .045 / .050 / .055 | .040 / .043 / .047 |
| `pair_weak` | .013 / .016 / .021 | .010 / .012 / .017 |
| `group` | .15 / .15 / .16 | .10 / .10 / .11 |
| `group_together` | .12 / .12 / .13 | .08 / .08 / .09 |
| `apart`, `apart_together` | as `nothing` | at most .0005 less |

A relative's score has an r2 of about .18 on average here, and a correlation of .5 passes a quarter of it on. `relatives_part`: a fifth of the gain at best.

## Rule

50, 200 and 500 cases are three questions, each with its own answer.

1. **Ceiling:** in `pair`, `told` has at least twice the r2 of `nothing` and at least .01 more. Where this fails, nothing is built for that number of cases.
2. **Learned:** `relatives` brings at least half of that gain in `pair` and in `group`.
3. **No harm:** in `apart` and `apart_together`, r2 falls by at most .001 for every number of cases, also for the common diseases, and the slope by at most .05, at 50 cases by at most .1.
4. **Cost:** for 100 traits, 100,000 people and millions of records less than a minute and less than 2 GB on top of the separate fits.

If 1 fails for all three, the page says so and the work stops.

## Again

    python -m benchmarks.prior_study.related_diseases part --cohort COHORT --parts PARTS --seeds 0 1 2 3
    python -m benchmarks.prior_study.related_diseases join --parts PARTS --out fits.tsv
    python -m benchmarks.prior_study.related_diseases cost

COHORT is the folder `wide/chr22` that `benchmarks.prior_study.cohort` makes. 60462162 made the parts, seeds 0 to 29, and 9854e1f0 joined them first. 72d213c6 made seeds 30 to 59 of `pair`, and the tables here are from ce4e83f8. A part with all scenarios takes about 22 minutes on 16 processors and
12 GB. Part 15 of `group_together` is missing: its job ended at the time limit.
