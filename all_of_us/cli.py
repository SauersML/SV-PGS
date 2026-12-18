"""The study's commands, which its jobs start (launcher/workspace/run_step.sh)."""

from __future__ import annotations

import argparse
import signal
import sys

from all_of_us import mirror
from all_of_us.config import ARMS, workspace_bindings
from all_of_us.pipeline import PART, memory_report, run_pipeline
from all_of_us.run import STEP_NAMES, read_config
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

    if args.command == "memory":
        print(memory_report(read_config(args.config), workspace_bindings(), detect_compute_budget()))
        return 0

    remote, bases = mirror.mirrors(args.mirror, args.base or ())
    mirror.push(read_config(args.config, remote).run_directory, remote, bases=bases, arms=args.fit_arm, ending=args.ending)
    return 0


def main(argv: list[str] | None = None) -> int:
    return cli.run(_main_impl, argv, ("sv_pgs", "all_of_us"))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
