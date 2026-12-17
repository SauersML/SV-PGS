# The study's jobs on Google Batch

These scripts run the pipeline of `all_of_us/` as Batch jobs, from a Workbench app inside the workspace. **Jobs cost money: a
person decides whether to stage, submit or follow anything, never an agent.**

| File | What it does |
| --- | --- |
| `stage.sh` | uploads the source, the locked environment and a run's config, made from `run_config.template.json` |
| `submit.sh` | submits one job: `store` (up to the direct SV rows, on CPUs), `fit` (the rest, on GPUs) or `merge` (finishes a run from its two arms' parts); its settings are explained where it reads them |
| `round.py` | plans, starts and follows a round: one fit job for each trait and arm |
| `follow.sh` | keeps `round.py --follow` running on the app |
| `budget_guard.py` | the study's ledger: no job starts that could take the study over its cap |
| `spend.py` | what each job has cost, estimated from list prices |
| `mirror_sizes.py` | the runs in the ops bucket and their sizes |
| `run_steps.py` | which steps a job will keep and which it will run, shown before it is submitted |
| `run_step.sh.template`, `job_*.json.template` | the task that a job runs, and the jobs' settings |
| `runtime_pack.py`, `sample_resources.py` | used by the task: a built environment for later jobs, and a line of the machine's use each minute |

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
| `spend_cap_usd` | the round's cost in dollars at which `--follow` stops submitting jobs | required |
| `traits` | each trait's name, its code in the runs' names, and the run whose steps before the fit it takes; a trait may set a job shape of its own | required |
| `arms` | `snv_indel` (without SVs), `with_sv` | both |
| `canaries` | the arms, as `TRAIT:ARM`, that try the round's job shape first; every other arm then takes two GPUs | none |
| `machine_type`, `gpu_type`, `gpu_count`, `run_disk_type`, `run_disk_gb` | a fit job's shape | one A100, four local SSDs |
| `provisioning_model`, `max_retries` | `SPOT` or `STANDARD`; how often Batch starts a job again whose VM went away | `SPOT`; 1 on Spot, else 0 |
| `max_run_hours` | the cap of each attempt | 8 |
| `max_resubmissions` | how many more jobs `--follow` may submit for a planned one | 4 |
| `through` | the last step, `report` or `export` | `report` |
| `config` | run config keys for every run, only those that no step before the fit reads (`CONFIG_OVERRIDES`) | none |
| `run_prefix` | the start of the runs' names | `aou-<round>` |
| `env_from` | the run whose environment is copied; its `uv.lock` and `pyproject.toml` must be the commit's | the first trait's base run |

The workspace's own settings come from the environment (`WORKSPACE_ENVIRONMENT`).

**One source.** A round is staged once, under `svpgs/_rounds/<round>/` in the ops bucket, with the digest of every file. Each job
checks its copy against them before it runs anything.

**Base runs.** A job restores the steps before the fit from the base run's mirror, where they were made by the commit's versions
and from the same inputs. Nothing is copied, so a base has to be kept as long as the runs that name it. A store whose runs log that
its missing calls were filled by the older rule stays in use; only with about 1,000 called people and nobody else is it worth
converting again, because a fifth to a third of its missing calls would then get another value, the furthest by a whole copy.

**Two arms, one run.** Each arm has a job. The later one finishes the trait's run, with the other arm's parts. `--follow` submits
a merge job only where both have ended and neither could.

**Failures.** `--follow` submits a failed job again only where the next one can go on from the mirror: after preemptions, after an
attempt's time cap if the attempt saved something new, and once each after a VM that stopped answering, a GPU that could not be
reached, or a restore or push that failed (`RESUBMITTED`). An error of the code itself, running out of memory among them, is never
tried again. The mirror holds a fit's Stage 0 and its finished models, not a model under way, so a model that needs more than
`max_run_hours` never finishes.

**Stopping.** `follow.sh stop ROUND`, or an object `follow/STOP` under the round's staging. Every action is in `follow/follow.log`
there. Two followers of one round never submit a job for the same failure.
