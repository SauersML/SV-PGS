# Where is SV-PGS more accurate than other polygenic score methods, and where less?

**Answer.** SV-PGS loses to ridge regression where every variant has a small effect (.020 in r2, 95% interval .005 to .035), and on yes/no traits
LDpred2 and MegaPRS have the higher means, within the error. Over all ten scenarios together it is ahead of every method that ran properly, by .031
(.020 to .042) for the closest, LDAK's elastic net. This is no evidence of a win: its prior was developed on these same traits, and in eight of the
ten scenarios five traits are too few to tell it from the best other method.

## What was compared

- Ten scenarios, five simulated traits in each (seeds 0 to 4), heritability 5%. 10,000 people train and 5,000 are held out; they are mosaics of public
  haplotypes. All methods get the same 10,000 records of a stretch of chromosome 22, SVs included, and run as their authors recommend.
- `r2` is the squared correlation of the score with the true genetic value in the held-out people, both beyond the covariates.
- `summary.tsv` has every scenario, `pooled.tsv` the ten together, `fits.tsv` every fit. `verdicts.tsv` holds SV-PGS against all methods at once (`svpgs_is`; the verdict beside it is for the part on few cases). Behind the common columns of `fits.tsv` stand the
  number of held-out people, the outcome's own r2 or AUC, and for SV-PGS the genetic variance it expects in them beside the true one. `../../CONTEST.md` is the plan, with the methods and rules.

| Scenario | SV-PGS | Best other method | Its r2 less SV-PGS's (95% interval) |
|---|---|---|---|
| every variant has an effect (`infinitesimal`) | .401 | ridge regression | **+.020 (+.005 to +.035)** |
| yes/no trait, 5% are cases (`binary_5`) | .073 | LDpred2 | +.017 (-.099 to +.133) |
| yes/no trait, 20% are cases (`binary_20`) | .251 | MegaPRS | +.004 (-.032 to +.039) |
| SVs with more variance each (`sv_per_record`) | .515 | MegaPRS, annotated | +.004 (-.028 to +.035) |
| effects follow annotations (`annotated`) | .567 | BayesR | -.015 (-.037 to +.007) |
| few causal variants (`sparse`) | .775 | LDpred2 | -.022 (-.069 to +.025) |
| the same, and ancestry shifts the trait (`structured`) | .591 | LDpred2 | -.025 (-.078 to +.029) |
| effects grow with a variant's length (`sv_per_base`) | .579 | BayesR | -.026 (-.054 to +.003) |
| classes of variants differ (`classes`) | .639 | BayesR | **-.030 (-.059 to -.001)** |
| heavy-tailed effects that jump with annotations (`wrong`) | .686 | BayesR | -.036 (-.105 to +.033) |

**What SVs add.** With 10% of the SVs causal and ten times another record's variance each (`sv_10_often`, ten traits), every tool tried gains from them:
BayesR .169 (.105 to .233), MegaPRS .132 (.041 to .223), LDpred2 .113 (.057 to .169). With 1% causal (`sv_10`) no gain is clear: BayesR +.040 (-.011
to +.090), LDpred2 +.019 (-.017 to +.056), MegaPRS -.012 (-.079 to +.055). SV-PGS has not been fitted to these two in this contest yet. In
`sv_per_base` it gains .091 (-.076 to +.257) and in `sv_per_record` .018 (-.014 to +.049): neither is clear.

## What it doesn't show

- An interval says what other traits would give in the same people. The effects come from mixtures of Gaussians, the family of SV-PGS's own prior.
- SBayesRC stopped in 42 of its 100 fits, with or without annotations, and LDpred2 in one of 50: such a fit has no value, and is not a win for SV-PGS.
  BOLT-LMM, REGENIE, Quickdraws and SBayesR were not run.
- One of SV-PGS's 50 fits did not converge. The other 49 are from before this was stored, so `converged` is empty there; all of them ended.
- SV-PGS is slow: 9 minutes in the median on 8 cores and up to 100, where LDpred2, MegaPRS and the elastic net take 5 to 45 seconds. It needs about
  5 GB, the others 0.6 to 5. The fits ran on at least three types of processor (empty where it was not stored), and times on different ones don't compare.
- Two of SV-PGS's fits, `annotated` and `infinitesimal` with seed 0, were repeated from a fresh clone and came out .001 lower in r2. They had 24 GB; the
  fits in the table ran eight side by side in 80 GB. Whether the memory is the cause is not known yet. Ridge regression repeated exactly.
- Seeds 20 to 29 of `binary_5` and `binary_20` exist too. Nobody has read a score of them. They stay closed until the repair of SV-PGS's yes/no fits is
  finished, and then decide those two scenarios. Fresh traits for all ten scenarios are next (`../contest_fresh`).

## Make it again

On Linux with x86-64, from a clean checkout. The first line installs the other methods' programs, which takes about 40 minutes.

    bash benchmarks/r_environment.sh $PWD/tools/r && bash benchmarks/rivals_environment.sh $PWD/tools/rivals
    export UV_PYTHON=3.12 PATH=$PATH:$PWD/tools/rivals/bin:$PWD/tools/r/bin && uv sync --locked
    uv run python -m benchmarks.fetch DATA
    uv run --with cyvcf2 python -m benchmarks.prior_study.cohort --vcf DATA/1kGP*.vcf.gz --ped DATA/*_ped_population.txt --repeats DATA/simpleRepeat.txt.gz \
        --refseq DATA/ncbiRefSeqCurated.txt.gz --chrom chr22 --size 15000 --test-fraction 0.33333 --region 25000000 30000000 --records 10000 --out COHORT/chr22
    uv run --with cyvcf2 --with pandas --with threadpoolctl python -m benchmarks.prior_study.traits --cohort COHORT/chr22 --seeds 5 --heritabilities 0.05
    uv run python -m benchmarks.contest prepare --source COHORT/chr22 --training 10000 --out n10000

One scenario, here the lost one, takes about 5 hours on 8 cores, half of it SV-PGS:

    uv run --with h5py --with msprime python -m benchmarks.contest fit --cohort n10000 --out OUT --traits 'infinitesimal_h0.05_s[0-4]' --limit 7200 --commit 9616e254060575d2b9029305c19f3a8c6d0d0417
    uv run --with h5py --with msprime python -m benchmarks.contest table --cohort n10000 --out OUT --traits 'infinitesimal_h0.05_s[0-4]'

A fit that fails is a result too, so `contest fit` goes on, ends with exit code 0 and names the failed ones in its last line. To repeat one, delete
its file in `OUT` first. `contest rows` with the same options prints the rows of `fits.tsv`. All ten scenarios took about 43 hours on 8 cores. `sv_10` and `sv_10_often` come from
a larger cohort, `--size 120000 --test-fraction 0.1666` with `--scenarios sv_10 sv_10_often --seeds 10`, prepared with the same 10,000 training people. The
cohort `n10000.no_svs`, which `prepare` writes too, is the one without SVs. `codes.npy` has SHA-256
`9b0b4928a617ee0901e08507e5f60180d2a6ced30085394594706a84af7d0f34`, that of the larger cohort
`420eccbdae13a8f4592f1bb1060ea789962e35b233cea6c272996c284f92d4d2`. `tuning.csv` has the fits that chose the other methods' settings (`../../CONTEST.md`).
