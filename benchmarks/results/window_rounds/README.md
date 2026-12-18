# Is a fit faster when it sweeps inside windows and reads the genotypes only in between?

<!-- version -->
*Made with aa711fe8 (2026-12-17), the newest of 12 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** Not as a whole, so main doesn't have it. With a million records the effects' means took 194 seconds where exact pieces of 1,024 records took 580, but the search for other solutions
took 1,430 where they took 105. The whole fit took 37 minutes against 21, and its r2 was .0012 lower, where the rule allowed .001. None of these fits converged.

## The question

A sweep goes through all records and updates each effect given the others, and for that it has to read everybody's genotypes. Records interact mostly with their neighbours. So a fit could sweep
many times inside windows of the genome, from a small summary of the LD there, and read the genotypes once in between to put right what the summary left out. That is a round.

## The rule, written down before the last fit

Rounds come in place of exact pieces only if all three hold on the same people and records:

| | Needed | Rounds | Pieces | |
|---|---|---|---|---|
| Seconds for the means | at most half of the pieces' | 194 | 580 | met |
| Converged | yes | no | no | missed |
| r2 with the genetic value | at most .001 lower | .1571 | .1583 | missed |

## What was compared

| `method` | What it is |
|---|---|
| `panels` | main's sweeps at that time; `panels_before` is an older version |
| `pieces` | sweeps over pieces of 1,024 records, each read there and back before the next; `pieces_before` is an older version |
| `rounds_first` | windows, then one exact read and one step length for all of them |
| `rounds_direction` | also builds each step on the last one's direction |
| `rounds_visits` | also keeps visiting windows while there is still something to gain |
| `rounds_series` | also spares most of the calculations for single records |
| `rounds_anchored` | also begins again from the best state after a round that gained nothing, and has main's faster prior |
| `rounds_shared` | also holds windows back only along what they share |
| `rounds_seen` | also leaves out of that the records that none of the sampled people carries |

`called` is 12,000 people and a million records without imputation errors, `imputed` is 100,000 people and 100,000 records with them. Both have one quantitative trait and are simulated. r2 is with the
genetic value, in 2,000 and 10,000 other people. `reads` counts sweeps over all records for panels and pieces, and rounds for the rest. The four columns `seconds_…` don't add up to `seconds`:
reading, closing and what has no name of its own are missing.

## What came out

- **Rounds solve one problem in few reads.** In 3,000 small problems they took 11,556 rounds where plain sweeps took 12,315. The gain is in LD that reaches across the whole region: 2 or 3 rounds
  where sweeps needed up to 150. A few hard cases, made for the purpose, hadn't ended after 400 rounds.
- **They are slow where 64 orders are solved side by side.** Every order has steps and windows of its own, while pieces share each read between all orders.
- **The first versions stood still.** One step length for all windows is as short as the worst window needs. It took several repairs.
- **One of those had a fault.** The windows' summary comes from at most 8,192 people. Records that none of them carries looked like copies of each other, so they held back all windows. Without
  the fault the means took 194 seconds in place of 263, on another processor, and r2 was the same.
- **At 100,000 people the solver no longer decides.** In the two longest fits the prior took 4,001 and more than 5,004 seconds, the means 242 and 231.

## What this doesn't show

- Equal work. The pieces' fit left 14 of 16 penalty weights untried and the rounds' fits 8, so the difference in r2 may come from there and not from the solver.
- Whether the r2 of .439 with 100,000 people, the highest of its group, comes from the rounds. It is also the only one there known to have tried all weights.
- Exact ratios. Every row is one fit of one trait, other programs ran on the same machines, and processors differ. Only `rounds_seen` and `pieces` had the same type at a million records.
- Yes/no traits.

## The command

The rounds are in `4354c436`, with all versions but the last before it, and the last is `d6df38c4`. The pieces are `aa711fe8`. None of these is in main:

    git fetch origin tag experiment/window_rounds/4354c436 tag experiment/window-rounds-unseen-records tag experiment/window_rounds/aa711fe8
    uv run --with msprime==1.4.5 python -m benchmarks.speed fit 100k WORK --people 100000 --commit COMMIT --minutes 105

This makes the people of `imputed` and fits them, on 16 cores with 96 GB. The rows here come from another script that called the same `fit` and `score`, so the command hasn't been checked against them. The
program that put the million records of `called` together, ten chromosomes with the same LD pattern, isn't in the repo.
