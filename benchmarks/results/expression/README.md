# Do structural variants help to predict gene expression?

<!-- version -->
*Made with 975db33a (2026-12-16), the newest of 2 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

*The question, the rules and the first expectations were written before anyone had looked at a score, and the section on the first 192 genes before anyone had looked at the other 177.
The answer and "What came out" came last.*

**Question.** In real people and with a real outcome: does SV-PGS predict better when it also gets the structural variants (SVs, 50 bp or more)?
For which genes, and is it where the other records predict the SV badly?

**Compared.** The expression of genes of chromosome 22 in the 730 people of MAGE, all of them in the public 1000 Genomes panel. A gene's records
are those within 1 Mb of its transcription start. Each gene is held out in about 145 people and trained on the other 585, families whole, with
MAGE's 66 covariates (`benchmarks/expression.py`). Each gene is fitted twice with one commit of SV-PGS: with all records, and without the SVs.
Repeats and small indels are in both.

**Which genes.** 369 of the 419 in `expression.py`. The other fifty are kept for the final comparison of `CONTEST.md` and stay
out. The 369 are fitted in an order fixed by a hash of their names, so whatever is finished is a fair sample. For half an hour this page
said that only the first 192 would be fitted, because an older version of SV-PGS was slower. Nobody had looked at a score when either was written.

**In two steps.** The first 192 genes of that order are read first. What they lead to expect of the other 177 is then added to `predicted.tsv`, before anyone
looks at those. The answer is the one on all 369, by the rules below. This too was written before anyone had looked at a score.

**Answer.** Not on average, as far as 730 people can show: over 319 genes the mean gain from SVs is -0.0001 of the expression's variance (95% interval -0.008 to 0.003), where the
fits explain 10.6% with SVs and without. No gene surely gains or loses. The mean hangs on one gene whose score fails for a single family; without it, a choice made afterwards, it is 0.0011.

## How it will be judged

The measure is the share of the expression's variance beyond the covariates that is explained in the held-out people: 1 less the squared error
over that of the covariates alone. The contest's r2 is given beside it.

1. SVs help on average if the 95% interval of the mean gain over the genes lies above 0, and harm if it lies below. Otherwise nothing is shown.
   The interval draws families and stretches of 2 Mb again, because neighbouring genes share SVs and genes share held-out people.
2. A gene gains or loses if its own test passes a false discovery rate of 10%. The test swaps the two fits at random within families.
   Genes beyond ±0.01 are counted too, beside the number that chance alone gives.
3. In the training people the fitted part of the SVs is split into what the other records predict of it and what they don't. The gain is
   regressed on both. The theory says a slope near 1 on the second and near 0 on the first.
4. Kinds of SV are described, not tested.
5. A fit that fails or takes more than 40 minutes is named, and its gene is left out of the means. A fit that ends without having converged counts
   with the scores it gave, and the table says so.

## What came out

`summary.tsv` has every number, `gains.tsv` every gene. Both fits of 319 genes ended. Fifty genes are left out by rule 5, all because a fit took more than 40 minutes with this version of
SV-PGS; the last paragraphs of this section say how 33 of them came out with newer code. Of the 638 fits, 101 ended without having converged. Over the genes whose fits both converged the mean gain is -0.0008 (-0.009 to 0.003).

1. **On average nothing is shown.** The median gain is 0, and in the contest's r2 the mean gain is 0.0003.
2. **No gene is sure.** Eleven genes gain more than 0.01 and eight lose more. If the SVs did nothing, it would be 5 to 15 on each side.
3. **The slopes show nothing.** The SVs' own part, which the other records don't predict, passes 0.01 in five genes only, and one of them decides the slope.

**Those five genes** are where SVs could help. Four of them gain: 0.16 (ENSG00000189306.11), 0.07 (ENSG00000179750.16), 0.03 (ENSG00000211679.2) and 0.02 (ENSG00000183741.12). The largest
fitted SVs there are a duplication of 56 kb and deletions of 30 and 535 kb. None of the four is sure, and picking them out was not planned.

**The fifth, ENSG00000093010.15, loses 0.37.** Its score is bad without the SVs too: its squared error is 1.32 times that of the covariates alone, and 1.69 times with the SVs. All of the loss
comes from one of 134 families in the test. Without this family the gene would gain 0.11. Two more genes have scores clearly worse than none:
ENSG00000099949.21 with 1.54 times and ENSG00000184470.21 with 1.10 times the error of the covariates alone. All three stay in every mean on this page.

**Why these scores are so bad.** In the first two genes the error was followed back to single people. A variant with only one carrier among the 585 people in training gets an effect of 2 to 3 standard
deviations of the outcome, up to 8 of what the covariates leave. Its few carriers in the test don't follow it. In the third gene the largest such effect is 3.4 of what the covariates leave. All these fits
converged. Newer code that keeps the prior from learning senselessly large variances (a7d79ec7) hardly changes these effects, and the errors stay at 1.60, 1.52 and 1.11 times. So this is a fault that
is still open.

**What was expected and what happened.** Before the first fit: a mean gain of 0.001 (0 to 0.002), wrong, it is just below 0; 5% of the genes gain more than 0.01 (3 to 7%), right with 3.4%.
For the other 177 genes, of which 151 could be compared:

| | Expected | Came out |
|---|---|---|
| Variance explained without SVs | 0.11 (0.09 to 0.13) | 0.099, right |
| Mean gain | 0.0015 (0 to 0.004) | -0.0023, wrong because of the one gene |
| Median gain | 0 | 0, right |
| Sure gains and losses | none (up to 2 and 1) | 0 and 1, right |
| Genes that gain or lose more than 0.01 | 4% and 2% | 2.6% and 3.3%, right |
| Genes whose SVs' own part passes 0.01 | 2 (0 to 5) | 3, right |
| Slope on that part | 0.8 (0.4 to 1.1) | -3.6, wrong because of the one gene |

The one sure loss is sure only among these 151 genes and not among all 319.

**The slow genes, with newer code.** For 48 of the fifty genes left out, both fits were asked for again with 975db33a, under the same limit of 40 minutes. For 33 genes both ended, mostly within two
minutes (`slow.tsv`). The other 17 stay out: a fit took too long again, or was never run.

- **The answer stays.** With these 33 genes the mean gain over 352 is 0.0002 (-0.007 to 0.003), and still no gene is sure. This mixes two versions of SV-PGS and was not planned, so the
  answer above keeps to the 319.
- **They aren't like the others.** Without SVs their scores explain 3.9% on average instead of 10.6%, and less than 1% in 25 of the 33 (127 of the 319 before). So the older code took longest mostly where there
  was little to find. Expected was 10% (6 to 15%), which was wrong.
- **Their mean gain is 0.003.** One gene gains 0.08 (ENSG00000272977.1), and none loses more than 0.02. Of the 33 genes, 17 have two fits that converged.

## Do other tools gain and lose in the same genes?

Mostly not. BayesR and LDpred2 were fitted to forty of the 319 genes, with the SVs and without: the twenty where SV-PGS gains most and the twenty where it loses most. ENSG00000099949.21 isn't among
them, because its score is equally bad with and without the SVs. The measure is the same as above, and a gain of at most 0.001 either way counts as none (`other_tools.tsv`, `other_tools_summary.tsv`).

| Tool | Genes, by SV-PGS | Same direction | None | Opposite | Its mean gain | SV-PGS's |
|---|---|---|---|---|---|---|
| BayesR | 20 that gain | 10 | 2 | 8 | 0.014 | 0.025 |
| BayesR | 20 that lose | 8 | 2 | 10 | 0.010 | -0.028 |
| LDpred2 | 20 that gain | 8 | 7 | 5 | 0.018 | 0.025 |
| LDpred2 | 20 that lose | 6 | 12 | 2 | -0.002 | -0.028 |

- **Two genes gain in all three tools:** ENSG00000189306.11 by 0.16 to 0.26, and ENSG00000179750.16 by 0.05 to 0.13. Here the SVs most likely do carry something that the other records don't.
- **The losses are mostly not shared.** Where SV-PGS loses, the others lose nothing on average. Over all forty genes the gains have a rank correlation with SV-PGS's of -0.03 (BayesR) and 0.32 (LDpred2).
- **Expected was the same direction in about 28 of 40.** It is 18 for BayesR and 14 for LDpred2, so this was wrong.
- **Without the two worst scores** (ENSG00000093010.15 and ENSG00000184470.21) SV-PGS's mean loss in the second group is 0.011 instead of 0.028. BayesR's score of the first is as bad as SV-PGS's; LDpred2's isn't. LDpred2 leaves
  out records below 1% frequency, which would explain it, but this wasn't tested.
- **What this can't show:** the genes were picked by SV-PGS's gain in these same people, so part of both groups is luck and would shrink with other people. For the same reason the tools' accuracy can't be
  compared here.

## What was expected

`predicted.tsv`. For most genes nothing should change, and more than half of the whole gain of all 369 should come
from fewer than twenty genes.

## The first 192 genes, and what they lead to expect of the other 177

Written after reading the first 192 genes and before anyone looked at a score of the others.

Both fits of 168 genes ended; 24 genes are left out by rule 5. The mean gain is 0.0019, with a 95% interval from -0.0002 to 0.0052, so by rule 1
nothing is shown yet. No gene gains or loses surely. Seven gain more than 0.01 and three lose more. Half of the summed gain comes from one
gene, ENSG00000189306.11, which goes from 0.60 to 0.76, and its fit with SVs ended without having converged. Without that gene the mean is 0.0009.

The slopes of rule 3 are 0.99 and -0.05, as the theory says, but they rest on two genes: only in two does the SVs' own part pass 0.01. Draws that miss
both give senseless slopes, so the intervals are thousands wide, and the slopes show nothing.

For the other 177, the rows of `predicted.tsv` that name them say what is expected: again a small mean gain made by a few genes, and hardly a gene that is sure.
The interval for all 369 will lie above 0 with a chance of about one in three. The rules stay as they are. Two numbers are added beside them, because of what the
first genes showed: the mean gain over the genes whose fits both converged, and the number of genes whose SVs' own part passes 0.01.

## What so few people can't show

- Whether one single gene gains 0.02: with 145 held-out people the standard error is about that large.
- Anything about SVs under 1% frequency, with fewer than 12 copies to learn from. An average gain of 0.001 may stay inside the interval too.
- Other tissues, imputed SVs, or traits made of thousands of small effects.

## How to repeat it

```
PANEL=DATA/1kGP_high_coverage_Illumina.chr22.filtered.SNV_INDEL_SV_phased_panel.vcf.gz
PED=DATA/20130606_g1k_3202_samples_ped_population.txt
alias run='uv run --with msprime python -m'
run benchmarks.fetch DATA
run benchmarks.bench_real.fetch_mage MAGE
run benchmarks.expression --mage MAGE --vcf $PANEL --ped $PED --repeats DATA/simpleRepeat.txt.gz --refseq DATA/ncbiRefSeqCurated.txt.gz --chrom chr22 --out COHORTS
run benchmarks.expression_tagging --svs benchmarks/results/expression/svs.tsv --cohorts COHORTS --mage MAGE --vcf $PANEL --ped $PED
```

The first two fetch the public files and check them against the ones used here. The last writes `svs.tsv`: every SV near one of the 419 genes, with
its kind, length, frequency and how well the other records predict it.

```
run benchmarks.contest fit --cohort $(run benchmarks.expression_gain genes COHORTS) --methods svpgs --commit COMMIT --traits 'expression_s*' --limit 2400 --workers 4 --out FITS
run benchmarks.expression_gain read COHORTS FITS --mage MAGE --vcf $PANEL --ped $PED
```

The first makes the two fits of every gene, with the commit that `fits.tsv` names; it can be stopped and started again. The second writes `fits.tsv`
(one row for each fit), `genes.tsv` (the SVs' fitted part in the training people) and `errors.tsv` (squared errors in the held-out people, by family).

The other tools come from the first command with `--methods bayesr ldpred2 --workers 4 --limit 2400` on 16 cores, so 4 for
each fit, on the forty genes of `other_tools.tsv`. A first run at 9a89e2ec was cut off after two hours, and a second at 7c62ecaa fitted the rest; neither tool changed between them.
`benchmarks/rivals_environment.sh` installs them.
