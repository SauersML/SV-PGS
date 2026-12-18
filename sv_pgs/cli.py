"""The command line: ``sv-pgs import``, ``fit``, ``score``, ``share``, ``annotate`` and ``example``."""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import subprocess
import sys
import traceback
from collections.abc import Callable, Sequence
from errno import EDQUOT, ENOSPC
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.config import InputError
from sv_pgs.function_annotations import TABLES, annotate_store
from sv_pgs.genotype_files import BUILDS, SITES_FILE, import_genotypes
from sv_pgs.gpu_guard import is_cuda_error
from sv_pgs.progress import kept_in, log, tell

# The first exit status that is free: 0 is success, 1 an uncaught error, 2 a usage error (argparse).
FAILED_FITS = 3
"""The exit status of a command that wrote its output, but without some traits, which have no fit."""
GENES_FILE = "genes.tsv.gz"
"""Beside a store's records: which genes each of them changes."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sv-pgs", formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Polygenic scores from all kinds of variants, structural ones too.\n\n"
            "  sv-pgs import genotypes.vcf.gz store\n"
            "  sv-pgs fit store people.tsv result --traits height --covariates age,sex\n"
            "  sv-pgs score result store people.tsv scores.tsv\n\n"
            "`sv-pgs example demo` writes made-up data to try them on."
        ),
    )
    parser.add_argument("--version", action=_Version, nargs=0, help="print the version and the commit, and stop")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    reads = commands.add_parser("import", help="Read genotypes from VCF, BCF, PLINK or BGEN files into a store.", description="Read genotypes into a store, which `fit` and `score` read. Imputed dosages (DS) are used where a record has them, else its calls (GT). Several files are put together by their variants, for the people whom all of them have.")
    reads.add_argument("files", nargs="+", type=Path, metavar="FILE", help=".vcf, .vcf.gz, .bcf, .bed (PLINK 1, with its .bim and .fam) or .bgen")
    reads.add_argument("store", type=Path, metavar="STORE", help="the new store, a folder")
    reads.add_argument("--svs", type=Path, metavar="TABLE", help="which records are structural variants, for files that don't say it: a table with the columns id, type (DEL, DUP, INS, INV, ...) and length")
    reads.add_argument("--build", choices=BUILDS, help="the genome build of the positions, for files with too few common variants to tell it; a fit knows the genes of GRCh38 (hg38)")

    fits = commands.add_parser("fit", help="Fit a score for each trait, and measure it on people held out.", description="Fit a score for each trait, measure it on people held out, and say what each type of variant contributes. A run that stopped goes on with the same command.")
    fits.add_argument("store", type=Path, metavar="STORE", help="what `sv-pgs import` wrote")
    fits.add_argument("people", type=Path, metavar="PEOPLE", help="a table with a line for each person: a column id, the traits and the covariates; NA where a value isn't known")
    fits.add_argument("result", type=Path, metavar="RESULT", help="the new folder for the result")
    fits.add_argument("--traits", required=True, type=_names, metavar="A,B", help="the columns to predict: numbers, or 0 and 1 for no and yes")
    fits.add_argument("--covariates", default=[], type=_names, metavar="X,Y", help="the columns to adjust for, such as age, sex and principal components")
    fits.add_argument("--hold-out", default="0.2", metavar="SHARE", help="the share of people held out from a first fit, which measures the score, or a column that marks them with 1. The model itself then learns from everybody (default: 0.2; with 0 nothing is measured, in half the time)")
    fits.add_argument(
        "--prevalence", action="append", default=[], metavar="TRAIT=SHARE",
        help="how common a yes/no trait is in the population, such as 0.1 for one in ten; once for each trait. Only the table of what each type of variant contributes needs it; a finished result takes it too, without a new fit",
    )
    fits.add_argument(
        "--published-score", action="append", default=[], type=Path, metavar="FILE",
        help="a published score to build on, of one of the traits or of a related one: a file of the PGS Catalog, for genotypes on GRCh38 the one that ends with _hmPOS_GRCh38.txt.gz; once for each score. "
        "The fit learns how much it counts for each trait. Nobody in PEOPLE may have been in the study behind it, or the accuracy comes out too high",
    )
    fits.add_argument("--cards", action="store_true", help="fit measured traits on this machine's graphics cards, and not on the processors; it does nothing for yes/no traits, and for 15 measured ones it was no faster than 16 processors so far")
    fits.add_argument("--check", action="store_true", help="only read the files, say who would be used and how much memory the fit needs, and stop")

    scores = commands.add_parser("score", help="Score people with a fitted result.", description="Score the people of a table. Where the table has the trait too, the accuracy among those who didn't train the model is measured.")
    scores.add_argument("result", type=Path, metavar="RESULT", help="what `sv-pgs fit` wrote")
    scores.add_argument("store", type=Path, metavar="STORE", help="the store with their genotypes: the one of the fit, or one that `sv-pgs import` made of other people's files")
    scores.add_argument("people", type=Path, metavar="PEOPLE", help="a table of the people to score, with a column id and the fit's covariates")
    scores.add_argument("output", type=Path, metavar="SCORES", help="the new table of scores")
    scores.add_argument("--new", action="store_true", help="nobody in PEOPLE was in the fit. A version from `sv-pgs share` doesn't say who was, so it measures the accuracy only with this")

    shares = commands.add_parser(
        "share", help="Write a second version of a model, to give away, without the variants that few people carry.",
        description="A fitted model lists every variant of the people it was trained on, also those that only one of them carries. This writes a second version without the variants that few people carry, and says what they cost in the people held out. The full model stays as it is.",
    )
    shares.add_argument("result", type=Path, metavar="RESULT", help="what `sv-pgs fit` wrote")
    shares.add_argument("store", type=Path, metavar="STORE", help="the store of the fit")
    shares.add_argument("people", type=Path, metavar="PEOPLE", help="the table of people of the fit")
    shares.add_argument("output", type=Path, metavar="OUTPUT", help="the new folder for the version to give away")
    shares.add_argument("--carriers", required=True, type=int, metavar="N", help="keep a variant if at least so many of the people who trained the model carry it; the rules of your data say how many")

    adds = commands.add_parser(
        "annotate", formatter_class=argparse.RawDescriptionHelpFormatter, help="Add to a store what each variant does to genes and regulatory elements (hg38 only).",
        description=(
            "Add to a store what each variant does to genes, conserved sequence and regulatory elements, for the fit to learn from.\n"
            "The folder TABLES must hold these files, as they are at their addresses (genome build hg38):\n\n"
            + "\n".join(f"  {table.address}\n      {table.version}; {table.terms}" for table in TABLES.values())
        ),
    )
    adds.add_argument("store", type=Path, metavar="STORE", help="what `sv-pgs import` wrote; the annotations are written into it, before a fit")
    adds.add_argument("tables", type=Path, metavar="TABLES", help="the folder with the public tables listed above")

    makes = commands.add_parser("example", help="Write small made-up data to try the commands on.")
    makes.add_argument("folder", type=Path, metavar="FOLDER", help="the new folder for it")
    return parser


class _Version(argparse.Action):
    def __call__(self, parser: argparse.ArgumentParser, *_given: object) -> None:
        print("sv-pgs {} commit {}".format(*_resolve_version_info()))
        parser.exit()


def _names(given: str) -> list[str]:
    return [name.strip() for name in given.split(",") if name.strip()]


def _resolve_version_info() -> tuple[str, str]:
    """The installed package's version and its commit, each "unknown" where nothing tells it. Of a package that pip took from git, pip keeps the commit; a checkout asks git."""
    try:
        package = distribution("sv-pgs")
        pkg_ver, origin = package.version, json.loads(package.read_text("direct_url.json") or "{}")
    except PackageNotFoundError:
        pkg_ver, origin = "unknown", {}
    if commit := origin.get("vcs_info", {}).get("commit_id"):
        return pkg_ver, commit
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent.parent,
            capture_output=True,
            text=True,
        )
    except OSError:
        return pkg_ver, "unknown"
    git_sha = result.stdout.strip() if result.returncode == 0 and result.stdout.strip() else "unknown"
    return pkg_ver, git_sha


def _do(args: argparse.Namespace, command: bool) -> dict[str, str]:
    """Do what is asked. Returns the traits without a fit, each with the reason. ``command``: this process does nothing else (``detect_compute_budget``)."""
    if args.command == "example":
        from sv_pgs.example import write_example

        write_example(args.folder)
        return {}
    if args.command == "annotate":
        if not (args.store / SITES_FILE).exists():
            raise InputError(f"{args.store} is not a store that `sv-pgs import` wrote")
        annotate_store(args.store, args.store / SITES_FILE, args.tables, args.store / GENES_FILE)
        tell(f"{args.store} has its annotations; {args.store / GENES_FILE} lists the genes that each record changes")
        return {}
    if args.command != "import" and not (args.store / "variants").is_dir():
        raise InputError(f"{args.store} is not a store. `sv-pgs import FILE STORE` makes one from a VCF, BCF, PLINK or BGEN file")
    budget = detect_compute_budget(command)
    if args.command == "import":
        import_genotypes(args.files, args.store, args.svs, budget.cpu_threads, budget.host_bytes, args.build)
        return {}
    from sv_pgs.results import check_fit, fit_people, score_people

    if args.command == "share":
        from sv_pgs.share import share_model

        return share_model(args.result, args.store, args.people, args.output, args.carriers, budget)
    if args.command == "score":
        return score_people(args.result, args.store, args.people, args.output, budget, args.new)
    if not args.traits:
        raise InputError("--traits names no column")
    if args.cards:
        if not budget.device_ids:
            raise InputError("--cards asks for a graphics card, and none can be used here. Without --cards the fit runs on the processors")
        budget = dataclasses.replace(budget, measured_on_cards=True)
    asked = args.store, args.people, args.result, args.traits, args.covariates, args.hold_out, args.prevalence, budget, args.published_score
    if args.check:
        check_fit(*asked)
        return {}
    return fit_people(*asked)


def _main_impl(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not sys.platform.startswith("linux"):
        sys.stderr.write("sv-pgs runs on Linux only: it takes the memory and the processors it may use from there\n")
        return 1
    try:
        # The screen shows what is told. What is only logged has no file until a result has one of its own.
        with kept_in(Path(os.devnull)):
            failed = _do(args, argv is None)
    except (InputError, OSError, MemoryError) as error:
        full = isinstance(error, OSError) and error.errno in (ENOSPC, EDQUOT)
        sys.stderr.write(f"sv-pgs {args.command}: {error}\n" + "The disk is full. Make room and run the same command again; it goes on from there.\n" * full)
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
    for name, reason in failed.items():
        sys.stderr.write(f"sv-pgs {args.command}: {name} {'is left out' if args.command == 'share' else 'FAILED, it has no scores'}: {reason}\n")
    return FAILED_FITS if failed else 0


class _ToProgress(logging.Handler):
    """Python's log records among the lines of the log."""

    def emit(self, record: logging.LogRecord) -> None:
        log(self.format(record))


def run(command: Callable[[list[str] | None], int], argv: list[str] | None, packages: Sequence[str] = ("sv_pgs",)) -> int:
    """``command``'s exit status, 130 where it is interrupted. The records of ``packages`` (fit times, store reads,
    restarts) are kept from INFO, other libraries' only from WARNING."""
    logging.basicConfig(level=logging.WARNING, format="%(name)s %(levelname)s %(message)s", handlers=[_ToProgress()])
    for package in packages:
        logging.getLogger(package).setLevel(logging.INFO)
    try:
        return command(argv)
    except KeyboardInterrupt as exc:
        detail = str(exc).strip()
        sys.stderr.write(f"[sv-pgs] interrupted{': ' + detail if detail else ''}\n")
        sys.stderr.flush()
        # POSIX exit status 128 + SIGINT.
        return 130


def main(argv: list[str] | None = None) -> int:
    return run(_main_impl, argv)


if __name__ == "__main__":
    raise SystemExit(main())
