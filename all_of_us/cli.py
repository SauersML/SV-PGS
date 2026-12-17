"""The study's commands, which its jobs start (launcher/workspace/run_step.sh.template)."""

from __future__ import annotations

import argparse
import os
import sys

from all_of_us import bucket, mirror
from all_of_us.config import ARMS, WorkspaceConfig, workspace_bindings
from all_of_us.pipeline import run_pipeline
from all_of_us.run import STEP_NAMES
from sv_pgs import cli
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.content_identity import mounted
from sv_pgs.progress import QUIET_STACK_SECONDS, sample_quiet_stacks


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
        help="The mirror of a run this one is based on, whose finished steps before the fit serve this run (repeatable; see run-mirror --base).",
    )
    workspace_parser.add_argument(
        "--store-shard", type=int, default=None,
        help="Convert only the config's chromosome at this index in the store step, one task of a fan-out (run_pipeline).",
    )
    workspace_parser.add_argument(
        "--fit-arm", action="append", choices=ARMS, default=None,
        help=(
            "Fit only this arm in the fit step (repeatable), one machine's part of the arms, then score and summarize "
            "it while the store is on this disk (run_pipeline)."
        ),
    )
    workspace_parser.add_argument(
        "--finish", action="store_true",
        help=(
            "Finish the steps from the fit on from the arms' parts in the run directory (run-mirror adopt brings the other "
            "arm's), making no step before the fit, fitting nothing and reading no store (run_pipeline)."
        ),
    )
    workspace_parser.add_argument(
        "--refit", action="store_true",
        help="Set aside a finished fit that these inputs, this config or this code would not give, and fit again. Without it the run stops there.",
    )

    mirror_parser = subparsers.add_parser(
        "run-mirror",
        help=(
            "Copy a workspace run's durable state to its gs:// mirror (push) or from it into a new run directory "
            "(restore), which carries the run from one Batch job to the next (all_of_us/mirror.py)."
        ),
    )
    mirror_parser.add_argument("action", choices=("push", "restore", "adopt"))
    mirror_parser.add_argument("--config", required=True, help="The run config JSON, whose run_directory is mirrored.")
    mirror_parser.add_argument("--mirror", required=True, help="The mirror, gs://<workspace bucket>/<prefix>.")
    mirror_parser.add_argument(
        "--base", action="append", default=None,
        help=(
            "Another run's mirror, gs://<bucket>/<prefix>, that carries this run's completed steps before the fit: "
            "restored from where this run's mirror holds none of a step, and not pushed again where it holds one whole "
            "(repeatable; the first that holds a step serves it, then the bases this run's mirror and each base name). "
            "It is only read."
        ),
    )
    mirror_parser.add_argument(
        "--fit-arm", action="append", choices=ARMS, default=None,
        help="The arms whose restart units this job restores and pushes (repeatable; every arm's when omitted): a fit job "
             "given --fit-arm, so jobs fitting other arms of the run at once never touch each other's units.",
    )
    mirror_parser.add_argument(
        "--finishing", action="store_true",
        help="restore: only what a finishing run reads (workspace-run --finish): no store and nothing of a stopped fit.",
    )
    mirror_parser.add_argument(
        "--partner", default=None,
        help=(
            "adopt: the mirror of the run that fitted the other arm, gs://<bucket>/<prefix>, whose arm's parts are copied "
            "into this run's partials; prints 'partner<TAB>adopted' when every arm's parts are then here, else "
            "'partner<TAB>waiting' (the partner's job has not done its parts, or it finished the run)."
        ),
    )
    return parser


def _mirrors(args: argparse.Namespace) -> tuple[bucket.Remote, list[mirror.Base]]:
    """The run's mirror, and those of the runs it is based on."""
    remote = bucket.GcsRemote(args.mirror)
    return remote, mirror.bases_of(args.mirror, remote, args.base or (), lambda url: mirror.Base(bucket.GcsRemote(url), url, mounted(url)))


def _main_impl(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "workspace-run":
        if os.environ.get(QUIET_STACK_SECONDS):
            sample_quiet_stacks(float(os.environ[QUIET_STACK_SECONDS]))
        if args.base and args.mirror is None:
            raise SystemExit("workspace-run --base needs --mirror, which names the runs this one is based on.")
        remote, bases = (None, []) if args.mirror is None else _mirrors(args)
        summaries = run_pipeline(
            WorkspaceConfig.read(args.config), workspace_bindings(), detect_compute_budget(), through=args.through, store_shard=args.store_shard,
            fit_arms=args.fit_arm, finish=args.finish, refit=args.refit, mirror=remote, bases=[base.remote for base in bases],
        )
        for step in summaries:
            print(f"{step}\tcomplete")
        return 0

    run_directory = WorkspaceConfig.read(args.config).run_directory
    remote, bases = _mirrors(args)
    if args.action == "adopt":
        if args.partner is None or args.partner.rstrip("/") == args.mirror.rstrip("/"):
            raise SystemExit("run-mirror adopt needs --partner, the other arm's run mirror.")
        print("partner\t" + ("adopted" if mirror.adopt(run_directory, bucket.GcsRemote(args.partner)) else "waiting"))
        return 0
    if args.action == "push":
        mirror.push(run_directory, remote, bases=bases, arms=args.fit_arm)
    else:
        mirror.restore(run_directory, remote, mounted(args.mirror), bases=bases, arms=args.fit_arm, finishing=args.finishing)
    return 0


def main(argv: list[str] | None = None) -> int:
    return cli.run(_main_impl, argv, ("sv_pgs", "all_of_us"))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
