# What do structural variants add for other methods when every variant of the region is there?

*No fit has been made. The question and what is expected were written down first.*

In [`contest`](../contest) three other methods gain .11 to .17 in r2 from structural variants (SVs) when a tenth of them are causal. There the records
were a sample of the region's, so an SV had few neighbours that could stand in for it. Here every record is there.

**What is compared.** BayesR, LDpred2, MegaPRS and LDAK's elastic net, each with the SVs and without them, on the traits of
[`sv_gain_all_records`](../sv_gain_all_records), which has SV-PGS's own fits: all 72,508 records in 5 Mb of chromosome 22, 176 of them SVs;
`sv_10_often`, seeds 200 to 215, heritability 0.05 and 0.008; 10,000 people train and 20,001 are held out. The gain is the difference in r2 with the
true genetic value, paired by trait, and counts as shown when its 95% t interval lies above 0. The programs, settings and limits are those of
[`CONTEST.md`](../../CONTEST.md).

**What is expected** is in `predicted.tsv`, each value between a low and a high end: at 0.05 about a tenth of the gain in `contest`, .020 for BayesR and
.010 to .012 for the others, and at 0.008 nothing that can be shown.
