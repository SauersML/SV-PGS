# The study's jobs on Google Batch

These scripts run the pipeline of `all_of_us/` as Batch jobs, from a Workbench app inside the workspace. **Jobs cost money: a
person decides whether to stage, submit or follow anything, never an agent.**

| File | What it does |
| --- | --- |
| `stage.sh` | uploads the source, the locked environment and a run's config, made from `run_config.template.json` |
| `submit.py` | submits one job: `store` (up to the direct SV rows, on CPUs) or `fit` (the rest, on GPUs or on CPUs alone), after it has looked for every file that the run config names and has shown which steps the job will keep and which it will run; without arguments it lists its settings |
| `round.py` | plans, starts and follows a round: one run for each trait, with a fit job for each arm |
| `follow.sh` | keeps `round.py --follow` running on the app |
| `budget_guard.py` | the study's ledger: no job starts that could take the study over its cap |
| `spend.py` | what each job has cost, estimated from list prices |
| `mirror_sizes.py` | the runs in the ops bucket and their sizes |
| `cloud.py` | what these scripts read of the runs and the jobs, and which finished steps a commit keeps |
| `run_step.sh` | the task that a job runs |
| `runtime_pack.py`, `sample_resources.py` | used by the task: a built environment for later jobs, and a line of the machine's use each minute |

## Only the steps before the fit

    RUN_ID=<run> BUDGET_SLOT=prepare THROUGH=direct_sv python3 launcher/workspace/submit.py store

with a machine, its disk and its hours from the settings that `submit.py` lists, after `stage.sh` has staged the run. It needs no GPU.
The log ends with the memory that the fits take on processors, however many diseases there are. For 100,000 people that count is still too
low, by about a quarter in the one case measured (100,000 records), so don't choose the fits' machine by it alone yet.
With `BASE_RUN` it takes the steps that another run has finished, such as its store. A later commit makes none of these steps again
because its fit has changed, so they can be run before the commit for the fits is chosen. A round then names this run as its traits' `base_run`.

Some settings have to be right before these steps start. None of them makes a finished store again.

| A later change of | makes again, before the fit |
| --- | --- |
| `disease_likelihood`, `annotated_prior`, `fit_memory_gb`, `fit_minimum_minor_allele_frequency`, `fit_minimum_r2` and the same two for SVs | nothing |
| `calibration_fraction`, `cross_fit` | `cohort`, `measurement`, `direct_sv` |
| `fold_count`, `seed` | `samples`, `cohort`, `measurement`, `direct_sv` |
| `diseases`, `traits` | `phenotypes`, `cohort`, `measurement`, `direct_sv` |

## Called genotypes in place of imputed ones

    "imputed_halves": [], "truth_calls": null, "strata_directory": null, "bubble_split": null,
    "called_genotypes": {"batches": ["b01", "b02"], "batch_path": "/mnt/disks/.../{chromosome}/{batch}.bcf"},
    "genetic_map": "/mnt/disks/.../plink.{chromosome}.GRCh38.map"

Each batch is a group of people, named by research ID, and has one VCF or BCF for each chromosome with `FORMAT/GT`. Every batch lists the
same records in the same order, each with one ALT allele and an ID of its own or `.`; an ALT `*` is refused. Leave out rare records when
the files are made, for example those with fewer than 20 copies in everybody together: the store holds every record it is given.
`genetic_map` is needed unless every record has `INFO/CM`. A missing call takes the mean of the person's ancestry group, and a record's
r^2 is the share of the people called at it. More batches make the store sooner on a machine with more processors.

## A fit without GPUs

    MACHINE_TYPE=c3d-highmem-60 GPU_TYPE= RUN_DISK_TYPE=pd-balanced RUN_DISK_GB=2000 python3 launcher/workspace/submit.py fit

with the other settings of a fit job. It installs no GPU packages and asks for no GPU. A C3D machine takes no local SSD, an N2D one does.
`submit.py` refuses a `GPU_TYPE` on a machine that has no GPUs, and a machine with GPUs without one: the fit would run on its CPUs at the
GPUs' price. `fit_memory_gb` still needs a `card`, which such a fit doesn't use, though a change of it makes the fit again. Both of a run's
arms belong on the same type of machine.

A fit holds its genotypes in memory, up to a quarter of a byte for each person and record, and writes them to the run disk once, beside its
work. A fit that is taken up again reads them from there and not the store. One whose disk has no room for them goes on without that copy.

## On Spot machines

A Spot machine costs about a quarter of the normal price on C3D, and Google may take it away at any moment. A run loses little by that.

**What to type.** The command of a fit, with `PROVISIONING_MODEL=SPOT` and the most that you want to pay, and then the follower:

    MACHINE_TYPE=c3d-highmem-60 GPU_TYPE= RUN_DISK_TYPE=pd-balanced RUN_DISK_GB=2000 PROVISIONING_MODEL=SPOT SPEND_CAP_USD=40 python3 launcher/workspace/submit.py fit
    launcher/workspace/follow.sh start FILE

`submit.py` names `FILE` at its end. Without the follower Batch replaces a lost machine once (`MAX_RETRIES`), and after that the same `submit.py` command goes on
where the run was. A round's own follower does the same for all of its jobs.

**What happens when a machine goes.** The next one starts with an empty disk and fetches what it needs from the run's mirror: the finished steps, the finished
models, and the last save of each model that was being fitted. A fit saves every five minutes, and what is saved is sent within about a minute. So a lost machine costs
the work since its last save, ten minutes at most by calculation, and the time until the next one is at work. That time isn't measured at full size yet. A machine that is told
in time uses its last 25 seconds to save and send once more, but nothing depends on that.

The result stays the same. In a test with 2,000 made-up people and one measured trait, `sv-pgs import`, `fit` and `score` were killed ten times in all and went on, also with another number of
processors: every result file was the same byte for byte, except `summary.txt`, which also differs between two undisturbed runs.

**How many lost machines a fit of 10 hours stands.** As many as the money allows, as long as each job saves something new. Only `max_resubmissions` jobs in a row that save nothing end it.
Calculated from the list prices in `spend.py`, with a run disk of 2,000 GB:

| | c3d-highmem-30 | c3d-highmem-60 |
| --- | --- | --- |
| 10 hours without a loss, Spot | $7.40 | $12.00 |
| the same at the normal price | $21.10 | $39.50 |
| each lost machine, if it costs 10 minutes | $.12 | $.20 |
| each lost machine, if it costs 30 minutes | $.37 | $.60 |

Twenty lost machines at 30 minutes each would turn 10 hours into 20, and $12 into $24 on c3d-highmem-60. That is still less than the normal price.

**Keep the same `MACHINE_TYPE` until a fit of yes/no traits has finished.** On another type of processor such a fit stops at its start and says so. All C3D machines have
the same processor, by Google's page "CPU platforms", so a new C3D machine always fits. A fit of measured traits also continues on another processor. Going on from a machine with
GPUs to one without, or back, isn't tested. A machine with less free memory than `fit_memory_gb` is refused before the fit begins.

## One disease first

    RUN_ID=<run> BUDGET_SLOT=first FIT_FIRST=type2_diabetes THROUGH=export python3 launcher/workspace/submit.py fit

with the other settings of a fit job. It fits that disease's models in both arms, saves them in the run and ends, before any score. The log
then says `the with_sv fit of type2_diabetes took 5.20 h in this run; the others are left`, and the same for `snv_indel`. An attempt after a
preemption counts only its own hours; `spend.py` counts all of them. The same command without `FIT_FIRST`, and with another
`BUDGET_SLOT`, keeps these models and fits the other diseases. Before it starts it says what they would take if each cost as much as
the first, a rough guess until more diseases have been measured, and with which `disease_likelihood` that was. Without a first
disease of the same likelihood it says that no hours are measured at this size yet. Don't stage another commit in between: a finished model is kept only by
the code that made it, and other code fits it again.

## Many diseases on several machines

Give each machine's job its own diseases, with `FIT_FIRST="asthma gout ..."` and its own `BUDGET_SLOT`. Such jobs can run at the same time as long as
no two name the same disease in the same arm. Once all of them have ended, the same command without `FIT_FIRST` brings their models together, fits
whatever is still missing, lets the diseases learn from each other and makes the scores and the tables.

- Every job knows all of the run's diseases, so on machines of one type a disease gets the same model whichever job fits it.
- Each job reads the genotypes itself. That is what dividing costs, so use no more jobs than you need.
- Keep diseases with exactly the same people and covariates in one job, since they share their first statistics. Deal the others out one by one from the
  rarest up, so that every job gets rare and common ones.
- If a job dies, start it again with the same `FIT_FIRST`: it goes on from its own finished models, and the others notice nothing.
- Start the last job only when the others have ended. It would fit again what they are still at.

## A small first run

A run of one measured trait on one chromosome takes its values from a table of your own (`docs/biobank.md` says what is in it). Check the table, which is free,
and put it into the ops bucket:

    uv run all-of-us table my_ldl.tsv
    gcloud storage cp my_ldl.tsv gs://<ops bucket>/svpgs/tables/my_ldl.tsv

It needs only these lines changed in the filled template; the panel of 15 diseases can stay, and isn't tested:

    "chromosomes": ["chr19"], "diseases": [], "traits": [{"name": "my_ldl", "table": "/mnt/disks/ops/svpgs/tables/my_ldl.tsv"}]

`REFERENCE_ROOT` in the template is a folder in one of the buckets that the jobs see (`mounts` in `submit.py`). Put the three public downloads there that
`docs/biobank.md` names, the genetic map's zip unzipped. `export` is empty in the template: name the tables that you want to take out.

Such a run can have a cap of its own, at most $50, beside the study's. You type it once, and give each of the run's jobs `OWN_CAP=1`:

    python3 launcher/workspace/budget_guard.py cap --run <run>
    OWN_CAP=1 RUN_ID=<run> BUDGET_SLOT=prepare THROUGH=direct_sv MACHINE_TYPE=c3d-highmem-60 RUN_DISK_GB=2000 PROVISIONING_MODEL=SPOT MAX_RUN_HOURS=8 python3 launcher/workspace/submit.py store
    OWN_CAP=1 RUN_ID=<run> BUDGET_SLOT=fit THROUGH=export MACHINE_TYPE=c3d-highmem-60 GPU_TYPE= RUN_DISK_GB=2000 PROVISIONING_MODEL=SPOT MAX_RUN_HOURS=8 python3 launcher/workspace/submit.py fit

Each of the two can cost at most $21.62: two attempts of 8 hours and an hour's start each, calculated from the list prices in `spend.py`. So both have room
under $50. **How long they really take at a biobank's size isn't measured.** An attempt that reaches its 8 hours ends the job. The same command with another
`BUDGET_SLOT` then goes on from what is finished, and the ended job counts at what it cost. `"fit_memory_gb": {"host": 240, "card": 1}` is half of this
machine's memory, chosen by hand; such a fit doesn't use the `card`.

No job starts that could take the run's jobs over that cap together, and the study's needs no room for them, nor does it have to exist. The cap is for
machines and their disks. **Storage and database queries come on top**, because nothing is kept back for them as in the study's.
`budget_guard.py show --run <run>` says what is left. The study's own ledger counts these jobs too, as it does every job that Batch lists.

## What the database queries cost

A run with diseases, or with measured traits that the package names, asks the database for their people; a trait with a table of your own asks nothing. The queries have a limit of their own, `QUERY_CAP_USD`
($10 if you name none). This says in dollars what they cost, runs none and is free:

    uv run all-of-us queries --config my_run_config.json

It asks as you, not as the job's service account, so it doesn't show whether that account may run queries too.

**Do this before you submit a job**, or you pay for a machine that then stops at the limit. If the queries cost more, the run stops before the first
one and nothing is charged. With row-level security BigQuery doesn't say what they cost. Then they run, each with its share of the limit, and one
that needs more is refused, uncharged. The limit is for one attempt: when a machine is lost during these queries, the next one asks again for
the tables that weren't finished.

## A round

    python3 launcher/workspace/round.py ROUND.json [--offline]
    python3 launcher/workspace/round.py ROUND.json --execute
    python3 launcher/workspace/round.py ROUND.json --follow [--execute] [--watch MINUTES]

The first prints the plan: the runs, the steps that each takes from its base run and those that its job makes, the jobs and the
most they can cost, what is left of the study's money, and every check. Only `--execute` stages, writes or submits anything,
and a check marked FAIL stops it before it does. `--offline` does not read the bucket either.

    {"round": "r7", "source_commit": "<sha>", "spend_cap_usd": 100,
     "traits": [{"name": "ldl_cholesterol", "code": "l", "base_run": "aou-wl5"}]}

| Key | Meaning | Default |
| --- | --- | --- |
| `spend_cap_usd` | the most in dollars that all of the round's jobs can cost together | required |
| `traits` | each trait's name, its code in the runs' names, and the run whose steps before the fit it takes; a trait may set a job shape of its own | required |
| `arms` | `snv_indel` (without SVs), `with_sv` | both |
| `canaries` | the arms, as `TRAIT:ARM`, that try the round's job shape first; every other arm then takes two GPUs | none |
| `machine_type`, `gpu_type`, `gpu_count`, `run_disk_type`, `run_disk_gb` | a fit job's shape; a machine without GPUs, such as `c3d-highmem-60`, needs only its name | one A100, four local SSDs; 2 TB of pd-balanced on C3D |
| `provisioning_model`, `max_retries` | `SPOT` or `STANDARD`; how often Batch starts a job again whose VM went away | `SPOT`; 1 on Spot, else 0 |
| `max_run_hours` | the cap of each attempt | 8 |
| `max_resubmissions` | how many jobs in a row `--follow` submits for a planned one without any having saved something new | 4 |
| `through` | the last step, `report` or `export`: a round fits | `report` |
| `config` | run config keys for every run, only those that no step before the fit reads (`CONFIG_OVERRIDES`) | none |
| `run_prefix` | the start of the runs' names | `aou-<round>` |
| `env_from` | the run whose environment is copied; its `uv.lock` and `pyproject.toml` must be the commit's | the first trait's base run |

The workspace's own settings come from the environment (`WORKSPACE` in `submit.py`).

**One source.** A round is staged once, under `svpgs/_rounds/<round>/` in the ops bucket, with the digest of every file. Each job
checks its copy against them before it runs anything.

**Base runs.** A job takes the steps before the fit from the base run's mirror, where they were made by the commit's versions
and from the same inputs. Nothing is copied, so a base has to be kept as long as the runs that name it. A finished step that a run
makes again, from other inputs or in a new version, stays in its mirror as `<step>.superseded-<key>` until a person deletes it.
A store whose runs log that its missing calls were filled by the older rule stays in use; only with about 1,000 called people and
nobody else is it worth converting again, because a fifth to a third of its missing calls would then get another value, the
furthest by a whole copy.

**What a newer commit does with a run that has begun.** `submit.py` shows it step by step before it starts a job, and `round.py` in its
plan.

| In the run or its base | What a job does |
| --- | --- |
| a finished step of the same version and from the same inputs; `samples` and `store` keep their version | keeps it |
| a fit, finished or only begun, that would start again | **stops**: `submit.py` names the commit that can finish a begun one, and only a person's `yes` starts it again |
| a finished store that would be converted again | **stops**, always |
| any other step | makes it again |

Where only the job can see that a step would be made again, because an input, the config or the fit's own version has changed, it stops
on its machine before it changes anything; `REFIT=1` then asks the same question. The unfinished fit of a base stops nothing, since a
run fits for itself, but it is named.

**Two arms, one run.** A trait's run, `<run_prefix>-<code>`, has a job for each arm, and both work in the same mirror. A job makes its
arm's models, scores and effects, sends them, and then looks: where the other arm's are there too, it finishes the run, and otherwise
it ends and names the arm it leaves the rest to (the marker `fit_left-to-<arm>`). It never waits. If that arm's job has died, start
it again with the same `FIT_ARMS`: it goes on from the mirror, even where only the finish is missing. A fit job without `FIT_ARMS`
makes whatever the run still lacks. `submit.py` refuses a job while another of the same run goes on, unless they are its two arms. A trait is finished once its run holds the round's last step, whatever its jobs' states say, and
`--follow` ends by naming every trait that is not. It also names each trait whose report found no genetic signal in one of
the arms, since the difference of such a pair is no test of SVs. Each job's markers are in `markers/<arm>/`.

**Lost machines and failures.** Google may take a Spot machine away at any moment. Batch then starts the job again on a new one
(`max_retries`), and when that is used up `--follow` submits another job, which goes on from the mirror. As long as each job saved
something new, this has no limit but money (below); the same holds for a job that reached
`max_run_hours`, so a model may take longer than that. Where a job saved nothing new, `--follow` tries again up to
`max_resubmissions` times in a row after preemptions, once each after a VM that stopped answering, a GPU that could not be reached, or a
download from the mirror or a push that failed, and not at all after the time cap (`RESUBMITTED`). An error of the code itself, running
out of memory among them, is never tried again. The mirror holds a fit's Stage 0, its finished models and what the models under way go on
from (`sv_pgs/fit_journal.py`). A machine that is told it will be taken away uses its last seconds to save and send what it can.
A single job, such as the store's, is looked after in the same way once `follow.sh start` has been given the file that `submit.py`
names at its end. It and the jobs that go on from it can cost together what the first alone could have (`SPEND_CAP_USD` sets another amount).

**What it can cost at most.** A round never costs more than `spend_cap_usd` for its machines and their disks, at the list prices in
`spend.py`. A job starts only if everything spent so far, the most that each running job can still cost, and the most this one can cost fit
into it together. Every attempt counts, a lost machine's too. Where only fewer attempts fit, the job gets those. Where not even one does, it
waits until a running job has ended and its real cost is known, and only `--follow` starts it then. If nothing runs any more and it still
doesn't fit, `--follow` ends it and says how many dollars are missing: raise `spend_cap_usd` in `ROUND.json` and start `follow.sh` again. The plan
says in one line whether the cap is enough for all jobs side by side. The cap of the whole study holds in the same way above all rounds
(`budget_guard.py`).

**Stopping.** `follow.sh stop ROUND`, or an object `follow/STOP` under the round's staging. Every action is in `follow/follow.log`
there. Two followers of one round never submit a job for the same failure.

**The number for all traits.** Each run's report has its own trait alone. Once the runs are finished, this puts them together:

    all-of-us main-number gs://<ops bucket>/svpgs/<run> gs://<ops bucket>/svpgs/<run> ... --out FOLDER

It starts no fit and writes nothing to the bucket. The tables in `FOLDER` are the ones that a single run of all these traits would
have (`across_traits.tsv`, `trait_covariance.tsv`, `heterogeneity.tsv`). The first row's `relative_gain` is the main number, and its `own_gains` names the traits whose own gain is seen. A trait
whose run isn't finished is named there and counted among those left out. Runs that don't belong together are refused with the
reason. If the config's `left_out_people` is a path that this machine doesn't have, `--left-out-people` says where the list lies here.

**The form before.** Up to commit `d12f664a6dd2` each arm had a run of its own, and `submit.sh` submitted the jobs. A run that has begun
is finished with the commit it was begun with. The `samples` and `store` of such a run serve a new one as its base.
