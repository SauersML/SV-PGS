# On 24 fresh traits per scenario, where is SV-PGS more accurate than other methods, and where less?

*None of these traits had been drawn when this page was written. State on 17 December 2026: every other method has been fitted to all 240 traits, and nobody has read a result. SV-PGS has not run on them. It will once,
on a commit named beforehand.*

The working table (`../contest`) has five traits in each of its ten scenarios, too few to tell SV-PGS from the best other method in eight of them, and
SV-PGS's prior was developed on those traits. Here every scenario gets 24 traits that nobody has used, seeds 40 to 63, and every method is fitted to
all of them. One commit of SV-PGS is named in `../../CONTEST.md` before its first fit; what it gives is the result. The same page says how the verdict
falls. Every fit of SV-PGS also gets its row's `converged`, seconds, memory, and the genetic variance it learned beside the true one.

**Expected**, written before the first fit: `predicted.tsv` has the difference from SV-PGS in r2 for each scenario and the method expected to come
closest, with a range from `low` to `high`. SV-PGS loses `infinitesimal` to ridge regression again (.020), and the yes/no traits stay level. Over all
ten scenarios LDAK's elastic net is expected .030 behind SV-PGS (.015 to .045), LDpred2 .040 (.020 to .060) and BayesR .040 (.025 to .055).
