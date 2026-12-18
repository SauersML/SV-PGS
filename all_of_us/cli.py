"""The study's commands, which its jobs start (launcher/workspace/run_step.sh)."""

from __future__ import annotations

import argparse
from pathlib import Path
import signal
import sys

from all_of_us import mirror
from all_of_us.across_runs import RunsApart, main_number
from all_of_us.config import ARMS, workspace_bindings
from all_of_us.phenotypes import read_own_table
from all_of_us.pipeline import PART, memory_report, run_pipeline
from all_of_us.query_cost import LimitedClient, cost_lines, sizes_of
from all_of_us.run import STEP_NAMES, read_config
from all_of_us.small_counts import reportable_count
from all_of_us.traits import definitions_of
from sv_pgs import cli
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.fit_journal import save_soon


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="all-of-us")
    subparsers = parser.add_subparsers(dest="command", required=True)

    workspace_parser = subparsers.add_parser(
        "workspace-run",
        help=(
            "Run the in-workspace pipeline from its JSON config, resuming "
            "from what its run directory holds. Nothing is sent anywhere; outputs stay in the run directory."
        ),
    )
    workspace_parser.add_argument("--config", required=True, help="The run config JSON supplied inside the workspace.")
    workspace_parser.add_argument("--through", choices=STEP_NAMES, default=None, help="Stop after this step.")
    workspace_parser.add_argument(
        "--mirror", default=None,
        help="This run's mirror, gs://<workspace bucket>/<prefix>: what is finished there is not made again, and is brought here once it is read.",
    )
    workspace_parser.add_argument(
        "--base", action="append", default=None,
        help=(
            "The mirror of a run this one is based on, whose finished steps before the fit serve this run (repeatable; the first that holds a "
            "step serves it, then the runs that this run's mirror and each base name). It is only read."
        ),
    )
    workspace_parser.add_argument(
        "--store-shard", type=int, default=None,
        help="Convert only the config's chromosome at this index in the store step, one task of a fan-out (run_pipeline).",
    )
    workspace_parser.add_argument(
        "--fit-arm", action="append", choices=ARMS, default=None,
        help=(
            "Make only this arm's models, scores and effects (repeatable), and finish the run if the other arm's are then all in the mirror. "
            f"Exit status {PART}: this job made its part, and the rest is another's."
        ),
    )
    workspace_parser.add_argument(
        "--fit-first", action="append", default=None,
        help=(
            "Fit only this disease's or trait's models (repeatable) and end there, before the scores. A later run of the same code without it keeps them "
            f"and fits the others. Exit status {PART}."
        ),
    )
    workspace_parser.add_argument(
        "--refit", action="store_true",
        help="Set aside a finished fit that these inputs, this config or this code would not give, and fit again. Without it the run stops there.",
    )

    memory_parser = subparsers.add_parser("memory", help="Say how much memory the run's fits take, from its finished steps before the fit. Nothing is made.")
    memory_parser.add_argument("--config", required=True, help="The run config JSON.")

    queries_parser = subparsers.add_parser(
        "queries", help="Say what the run's database queries cost, each disease's and trait's in dollars. None is run, and asking is free.",
    )
    queries_parser.add_argument("--config", required=True, help="The run config JSON.")

    table_parser = subparsers.add_parser("table", help="Check a table of your own of a measured trait, before a run reads it (docs/biobank.md).")
    table_parser.add_argument("table", type=Path, help="The table.")

    push_parser = subparsers.add_parser(
        "push",
        help="Copy a workspace run's durable state to its mirror, which carries the run from one Batch job to the next (all_of_us/mirror.py).",
    )
    push_parser.add_argument("--config", required=True, help="The run config JSON, whose run_directory is copied.")
    push_parser.add_argument("--mirror", required=True, help="The mirror, gs://<workspace bucket>/<prefix>.")
    push_parser.add_argument(
        "--base", action="append", default=None, help="The mirror of a run this one is based on, whose steps are not copied (repeatable; see workspace-run --base).",
    )
    push_parser.add_argument(
        "--fit-arm", action="append", choices=ARMS, default=None,
        help="The arms whose restart units are copied (repeatable; every arm's when omitted), so that no job touches those of an arm that another fits.",
    )
    push_parser.add_argument("--ending", action="store_true", help="The machine goes in seconds: while a fit is under way, copy only what it has finished and saved.")

    main_parser = subparsers.add_parser(
        "main-number",
        help=(
            "The gain over all traits of several finished runs together, such as a round's, which has one run for each trait: the same tables that one run "
            "of all these traits has. No fit is started, and nothing is written to the bucket."
        ),
    )
    main_parser.add_argument("runs", nargs="+", metavar="RUN", help="A run's folder, gs://<ops bucket>/svpgs/<run>, which holds its run_config.json.")
    main_parser.add_argument("--out", required=True, type=Path, help="The folder that the tables are written to.")
    main_parser.add_argument(
        "--left-out-people", type=Path, default=None,
        help="Where the list that the runs' config names as left_out_people lies on this machine, if it is elsewhere.",
    )
    return parser


def _main_impl(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "workspace-run":
        if args.base and args.mirror is None:
            raise SystemExit("workspace-run --base needs --mirror, which names the runs this one is based on.")
        signal.signal(signal.SIGUSR2, lambda _number, _frame: save_soon())  # the machine is about to be taken away (launcher/workspace/run_step.sh)
        remote, bases = (None, []) if args.mirror is None else mirror.mirrors(args.mirror, args.base or ())
        summaries = run_pipeline(
            read_config(args.config, remote), workspace_bindings(), detect_compute_budget(), through=args.through, store_shard=args.store_shard,
            fit_arms=args.fit_arm, fit_first=args.fit_first or (), refit=args.refit, mirror=remote, bases=bases,
        )
        for step in summaries:
            print(f"{step}\tcomplete")
        return 0 if (args.through or STEP_NAMES[-1]) in {name.rpartition("/")[2] for name in summaries} else PART

    if args.command == "main-number":
        try:
            made = main_number(args.runs, args.out, args.left_out_people)
        except RunsApart as error:
            raise SystemExit(f"main-number: {error}") from None
        row = made["main_number"]
        if row["relative_gain"]:
            print(f"relative gain {row['relative_gain']} ({row['relative_ci_low']} to {row['relative_ci_high']}) on fold {row['fold']}")
        if row["own_gains"]:
            print(f"with a gain of their own: {row['own_gains']}")
        print(f"{row['counted']}\n{made['main_number_people']}\n{args.out}: {', '.join(made['files'])}")
        return 0

    if args.command == "memory":
        print(memory_report(read_config(args.config), workspace_bindings(), detect_compute_budget()))
        return 0

    if args.command == "table":
        try:
            print(f"{args.table} is right: {reportable_count(len(read_own_table(args.table)))} people")
        except ValueError as error:
            raise SystemExit(f"table: {error}") from None
        return 0

    if args.command == "queries":
        if not (definitions := definitions_of(read_config(args.config))):
            print("no database queries: every trait of the run has a table of your own")
            return 0
        client = workspace_bindings().bigquery_client()
        sizes = sizes_of(client, definitions)
        print("\n".join(cost_lines(sizes)), flush=True)
        try:
            LimitedClient(client, sizes)
        except ValueError as error:
            raise SystemExit(f"queries: {error}") from None
        return 0

    remote, bases = mirror.mirrors(args.mirror, args.base or ())
    mirror.push(read_config(args.config, remote).run_directory, remote, bases=bases, arms=args.fit_arm, ending=args.ending)
    return 0


def main(argv: list[str] | None = None) -> int:
    return cli.run(_main_impl, argv, ("sv_pgs", "all_of_us"))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
