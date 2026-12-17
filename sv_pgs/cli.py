from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import traceback
from collections.abc import Callable, Sequence
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path

from sv_pgs.artifact import write_effects, write_predictions
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.data import InputError
from sv_pgs.fit_model import cohort_request, memory_report, write_model
from sv_pgs.function_annotations import TABLES, annotate_store
from sv_pgs.gpu_guard import is_cuda_error


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sv-pgs")
    subparsers = parser.add_subparsers(dest="command", required=True)

    fit_parser = subparsers.add_parser(
        "fit",
        help="Fit every (trait, training set) model of a cohort file on a dosage store and save the fitted model.",
    )
    fit_parser.add_argument("store", help="Dosage store directory.")
    fit_parser.add_argument("cohort", help="NPZ of the people, their covariates and targets, and the models (docs/formats.md).")
    fit_parser.add_argument("model", help="New fitted model directory; never overwritten.")

    memory_parser = subparsers.add_parser(
        "memory",
        help="Say how much memory the fit of a cohort file takes, without fitting anything.",
    )
    memory_parser.add_argument("store", help="Dosage store directory.")
    memory_parser.add_argument("cohort", help="NPZ of the people, their covariates and targets, and the models (docs/formats.md).")

    score_parser = subparsers.add_parser(
        "score",
        help="Score store samples with a fitted model and write their genetic scores and posterior predictive.",
    )
    score_parser.add_argument("model", help="Fitted model directory.")
    score_parser.add_argument("store", help="Dosage store directory with the model's variant layout.")
    score_parser.add_argument("people", help="NPZ of the people to score and their covariates (docs/formats.md).")
    score_parser.add_argument("output", help="New NPZ of the scores; never overwritten.")

    effects_parser = subparsers.add_parser(
        "effects",
        help="Experimental: say how much of the genetic variance each type of variant holds, and how large its effects are.",
    )
    effects_parser.add_argument("model", help="Fitted model directory.")
    effects_parser.add_argument("store", help="Dosage store directory with the model's variant layout.")
    effects_parser.add_argument("people", help="NPZ with sample_indices [n], the people the variance is taken over, and for yes/no traits their prevalence [models].")
    effects_parser.add_argument("output", help="Output table; never overwritten.")

    annotate_parser = subparsers.add_parser(
        "annotate",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        help="Add to a store what each variant does to genes, conserved sequence and regulatory elements.",
        description=(
            "Add to a store what each variant does to genes, conserved sequence and regulatory elements, for the prior to learn from.\n"
            "The folder TABLES must hold these files, as they are at their addresses (genome build hg38):\n\n"
            + "\n".join(f"  {table.address}\n      {table.version}; {table.terms}" for table in TABLES.values())
        ),
    )
    annotate_parser.add_argument("store", type=Path, help="Dosage store directory; the annotations are written into it.")
    annotate_parser.add_argument("sites", type=Path, help="VCF with the store's records in the store's order, one ALT allele each; genotypes aren't read.")
    annotate_parser.add_argument("tables", type=Path, help="Folder with the public tables listed above.")
    annotate_parser.add_argument("genes", type=Path, help="Output, a gzipped table with a line for each record and gene whose coding sequence it changes.")

    subparsers.add_parser("version", help="Print sv-pgs package version and git commit sha.")
    return parser


def _resolve_version_info() -> tuple[str, str]:
    """The installed package version and the source checkout's commit, each "unknown" where there is none: a source
    tree never installed has no package metadata, and an installed wheel no git checkout (or no git on PATH) beside it."""
    try:
        pkg_ver = package_version("sv-pgs")
    except PackageNotFoundError:
        pkg_ver = "unknown"
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).parent.parent,
            capture_output=True,
            text=True,
        )
    except OSError:
        return pkg_ver, "unknown"
    git_sha = result.stdout.strip() if result.returncode == 0 and result.stdout.strip() else "unknown"
    return pkg_ver, git_sha


FAILED_FITS = 3
"""``sv-pgs fit``'s exit status where the model is saved but some of its traits have no fit."""


def _main_impl(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "version":
        pkg_ver, git_sha = _resolve_version_info()
        print(f"sv-pgs {pkg_ver} commit {git_sha}")
        return 0

    if args.command in ("fit", "memory", "score", "annotate", "effects"):
        try:
            if args.command == "annotate":
                annotate_store(args.store, args.sites, args.tables, args.genes)
                print("genes\t" + str(args.genes))
            elif args.command == "memory":
                budget = detect_compute_budget(argv is None)
                print(memory_report(cohort_request(args.store, args.cohort, Path(), budget)))
            elif args.command == "fit":
                failed = write_model(args.store, args.cohort, args.model, detect_compute_budget(argv is None))
                print("model\t" + str(args.model))
                for name, reason in failed.items():
                    sys.stderr.write(f"sv-pgs fit: {name} FAILED, its model has no effects: {reason}\n")
                return FAILED_FITS if failed else 0
            elif args.command == "effects":
                write_effects(args.model, args.store, args.people, args.output, detect_compute_budget(argv is None))
                print("effects\t" + str(args.output))
            else:
                write_predictions(args.model, args.store, args.people, args.output, detect_compute_budget(argv is None))
                print("predictions\t" + str(args.output))
                sys.stderr.write(
                    "sv-pgs score: genetic_variance is usually too small. In simulations the score plus or minus 1.64 standard deviations held the "
                    "true genetic value of 66 to 85% of the people, not of 90% (docs/formats.md).\n"
                )
        except (InputError, OSError, MemoryError) as error:
            sys.stderr.write(f"sv-pgs {args.command}: {error}\n")
            return 1
        except RuntimeError as error:
            if not is_cuda_error(error):
                raise
            traceback.print_exc()
            sys.stderr.write(
                f"sv-pgs {args.command}: the graphics card failed. Run the same command again: a fit keeps its finished models. If the card "
                "fails again, set CUDA_VISIBLE_DEVICES to nothing, and the command runs on the processors.\n"
            )
            # At Python's own end every array on the card would be freed, and hundreds of lines on how that failed would follow the sentence.
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        return 0

    raise AssertionError(f"unhandled command {args.command!r}")


def run(command: Callable[[list[str] | None], int], argv: list[str] | None, packages: Sequence[str] = ("sv_pgs",)) -> int:
    """``command``'s exit status, 130 where it is interrupted. The progress records of ``packages`` (fit times, store reads,
    restarts) go to stderr from INFO, other libraries' only from WARNING."""
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(levelname)s %(message)s", stream=sys.stderr)
    for package in packages:
        logging.getLogger(package).setLevel(logging.INFO)
    try:
        return command(argv)
    except KeyboardInterrupt as exc:
        detail = str(exc).strip()
        sys.stderr.write(f"[sv-pgs] interrupted{': ' + detail if detail else ''}\n")
        sys.stderr.flush()
        return 130


def main(argv: list[str] | None = None) -> int:
    return run(_main_impl, argv)


if __name__ == "__main__":
    raise SystemExit(main())
