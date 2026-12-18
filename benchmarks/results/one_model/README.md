# What does one model of many traits bring over each of its parts alone?

**Answer.** On made-up traits drawn from the model's own family, it beats relations between traits, on average the best single part, by .016 of r2 (standard error .003) at weak traits and by .001 to .011 at stronger and still weaker ones, averaged over the scenarios. At worst it is .005 (.006) below the best part, with useless annotations. Real traits were not tested. **With a crowd the chain does not forget its start in the sweeps used here,** so its r2 is that of the program as run, not of the exact posterior, and its intervals for the laws can't be trusted.

The model draws four things together, in one chain: effects that a trait passes on to others, the law of each trait's effects, what the other traits' laws say about it, and what the records' annotations change. Each part alone is the same chain with the rest left out.

- `alone`: each trait by itself.
- `columns`: with four annotations. `crowd`: with the other traits' laws.
- `errors`: with chance errors that go together, because the people are the same.
- `relations`: `errors`, and effects passed on.
- `told`: knows everything but the effects, so nothing can be better on average.

Eight traits in two families of four, 1,000 records in blocks of 20, 30 data sets a scenario. The strength is people x heritability for each independent piece of the genome; a data set has two traits each at 4, 1, .25 and .06, but in `all weak` all eight are at .2.

## What each part adds

r2 of the one model less the model without that part, averaged over the scenarios (six, at 1 five; at .2 the one scenario with only such traits), with the standard error over the 30 seeds:

| Less | 4 | 1 | .25 | .2 | .06 |
|---|---|---|---|---|---|
| `alone` | +.0215 (.0020) | +.0659 (.0043) | +.1536 (.0082) | +.0494 (.0059) | +.1725 (.0094) |
| `errors` | +.0048 (.0007) | +.0383 (.0039) | +.0811 (.0075) | +.0038 (.0034) | +.1348 (.0092) |
| `relations` | +.0013 (.0003) | +.0055 (.0007) | +.0162 (.0028) | +.0042 (.0028) | +.0113 (.0034) |
| without annotations | +.0016 (.0002) | +.0054 (.0006) | +.0085 (.0019) | -.0028 (.0029) | +.0095 (.0027) |
| without the crowd | +.0002 (.0001) | +.0039 (.0008) | +.0123 (.0021) | +.0093 (.0021) | +.0058 (.0027) |
| without the joint step | +.0001 (.0001) | +.0004 (.0004) | +.0007 (.0011) | -.0019 (.0016) | +.0017 (.0017) |

The joint step moves a relation together with the effects that it explains. It is a way to draw, not a part of the model, and it brings nothing that shows.

## By scenario

| Scenario | Strength | `alone` | `errors` | `relations` | one model | `told` | one model less `relations` |
|---|---|---|---|---|---|---|---|
| half of the effects shared | .25 | .424 | .473 | .649 | .668 | .687 | +.019 (.007) |
| | .06 | .136 | .149 | .467 | .468 | .515 | +.001 (.005) |
| a quarter shared | .25 | .430 | .483 | .539 | .558 | .587 | +.019 (.005) |
| | .06 | .167 | .180 | .301 | .300 | .357 | -.001 (.008) |
| nothing shared | .25 | .451 | .502 | .500 | .523 | .534 | +.023 (.005) |
| | .06 | .121 | .152 | .147 | .186 | .191 | +.039 (.007) |
| half shared, useless annotations | .25 | .424 | .473 | .649 | .658 | .687 | +.009 (.004) |
| | .06 | .136 | .149 | .467 | .462 | .515 | -.005 (.006) |
| every trait different | .25 | .324 | .353 | .341 | .353 | .382 | +.012 (.005) |
| | .06 | .159 | .171 | .168 | .172 | .191 | +.003 (.004) |
| half of the traits without signal | .25 | .434 | .635 | .632 | .646 | .656 | +.015 (.004) |
| | .06 | .147 | .289 | .281 | .312 | .319 | +.031 (.011) |
| all weak, one strong annotation | .2 | .385 | .430 | .430 | .434 | .451 | +.004 (.003) |

- **At the weakest related traits nothing comes on top of relations.** There is still .05 to .06 to win up to `told`.
- **Useless annotations cost .002 at most** against the model without annotations. There the one model is also .001 (.0005) below `relations` at 4 and 1.
- **Traits that differ in everything** gain nothing over `errors` at .25 and .06.
- **The crowd makes an annotation's factor about twice as exact, but its interval too narrow.** In the four scenarios where all traits have the same true annotations, the 95 % interval of the common one is 1.1 to 1.8 wide on average instead of 2.3 to 2.8. It holds the truth in 82 to 92 % of the traits (without the crowd 85 to 91 %), for the rare one in only 61 to 83 % (86 to 89 %).
- **Scores have the right size:** over all traits of a cell the slope is .98 to 1.03 at .2 and stronger and .94 to 1.05 at .06.
- **A person's 90 % interval** holds the genetic value in 90 to 93 % at 1 and 4, 85 to 90 % at .2 and .25, and 79 to 92 % at .06.
- **The two starts of a fit** end .012 to .029 of r2 apart at .25 and weaker; the score is the mean of both. Chains six times as long change r2 by -.002 to +.006 (.006) in 12 data sets with half and with nothing shared, and leave the starts about as far apart. So even six times the sweeps are far too few; the next section says where the chain is slow.
- **Time:** 46 s a data set on one core, against 18 s for `alone` and 38 s for `relations`, in this small program.

`table.tsv` has every scenario, strength and arm: r2, the one model's r2 less it with its standard error over data sets, slope with its standard error, `inside`, `apart` and seconds.

## Is the chain right?

Checked on traits drawn from the chain's own prior: eight traits, 500 records, two annotations, 1,000 sweeps. There a right chain that has forgotten its start must hold the truth in 95 % of its 95 % intervals.

- **Begun at the truth, nothing drifts.** Over 200 data sets the largest of 78 mean drifts is 2.4 standard errors with a crowd, and 2.3 of 72 for each trait alone. So no step is visibly wrong.
- **Begun as in the tables, the laws are off** (300 data sets). With a crowd the interval of an annotation's factor holds the truth in 83 % (standard error 1), that of the log odds of acting in 63 %, and these odds are 1.11 (.06) too high. For each trait alone it is 91 to 92 %, 88 % and .16 (.03).
- **The slow part is the crowd's middle for the odds of acting.** It stays near where it began for most of the 1,000 sweeps. Few acting records with effects alike and many with very unequal ones describe nearly the same trait, so r2 depends little on it.

The programs of these two checks are not in the repository.

## What it doesn't show

- The traits are drawn from the family that the model assumes: relations go from one trait to the others, effects are log-normal, the four annotations act as the model thinks. Real traits will gain less.
- Traits differ less here than real ones do, but for `every trait different`. The crowd brings most where traits are alike.
- The errors of two traits go together by .3 within a group, by .6 in `half of the traits without signal`. What `errors` brings depends on that number. With yes/no traits it is another question.
- `ridge` in the table gets the true heritability and the true correlations.
- Four annotations, eight traits, no real correlations between records, no structural variants.
- Bars were written down before the run. Missed: a gain over `relations` at .06 where effects are shared; starts within .01 of each other; 87 to 93 % of the values inside the interval; and a slope of .95 to 1.05 as the mean of the traits' own slopes. That mean is 1.03 to 1.37 at .25 and .2, because nearly empty scores dominate it. The slope over all traits was chosen afterwards.

## Again

At d91acc39, on 16 cores about 80 minutes (48 GB asked for, use not measured):

    python -m benchmarks.prior_study.one_model run OUT.tsv --seeds 30 --records 1000 --sweeps 1000

The long chains, about 15 minutes for each of the two scenarios on four cores:

    python -m benchmarks.prior_study.one_model run LONG.tsv --seeds 12 --records 1000 --sweeps 6000 --arms "one model" --scenarios "half shared" "nothing shared"

`alone`, `columns`, `crowd`, `errors` and the long chains were made at that commit, the other arms with 7f6acc3a's computation. Between the two a rounding fault was repaired that made single fits without relations end with scores of any size; arms with relations never had such a fit. `tests/test_one_model.py` checks each step of the chain against the exact posterior. It sees errors of about .01, not smaller ones.
