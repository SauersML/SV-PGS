# Does the fit miss a better prior because of where its search starts?

*The fits are running. Everything on this page was written before any of their results was seen.*

**Question.** In strong LD the prior that a fit learns predicts clearly worse than the best one. Is that because the search starts in the wrong place
and stops at a poorer maximum of its own criterion, or because the criterion itself prefers the poorer prior?

**Compared.** Four traits (seeds 9, 10, 13, 15): 3,000 people, 1,800 records in strong LD, 10% of them causal, heritability 0.2. Each is fitted twice
with one version of SV-PGS: from its own start, and from the density where a simpler search on the same data ended. That simpler search learns the
density alone and is known to end at a better prior. Everything is done for two versions: the one where the loss was first measured, and a recent
state of main. V is the whole criterion that a fit maximizes: the bound on the evidence, the smoothness penalty and its determinants.

**Answer.** Not known yet.

## How it will be judged

For each trait, V at the end of the fit from the better start, less V at the end of the fit from its own:

1. Higher by more than 0.5 nats and by more than both numerical errors: the search missed a better place. The start or the search has to be repaired.
2. Lower by as much: the criterion prefers its own end. Then the penalty or the smooth curves are what to look at.
3. In between: both starts reach the same place.
4. If a fit could still gain more than 0.5 nats by its own estimate, that trait stays open.

The search counts as the cause if case 1 holds for seeds 9, 10 and 15 and their mean r2 rises by at least half of the way to the simpler search's.
On main, seed 13 must also gain at least 10 nats and reach an r2 above .50. If it doesn't, a better start alone is no repair.

## What was known before, and what was expected

These traits were chosen because they lose most. The r2 of the fit from its own start was known for both versions, and so was the simpler search's
end: its bound is higher in all four traits, by only 0.3 nats in seed 13. Seed 13 had been seen to end in two places 19.6 nats apart. The
expectations are in `predicted.tsv`.

## What this can't show

- How much a better start gains on an average trait. A repair will be judged on seeds that nobody has used (32 to 47).
- Anything about weak LD, yes/no traits or larger numbers of people.

The command and the scripts come with the results.
