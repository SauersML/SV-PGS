"""Which pipeline steps' code differs between two source trees: the "code" part of each step's key
(``sv_pgs.workspace_pipeline._run_step``), as this tree's ``sv_pgs.step_code`` reads it: what each step's roots reach, from
both trees' text. It imports neither tree and writes nothing, so the Workbench app's python3 (3.8 or later, no sv-pgs
environment) runs it.

  python3 launcher/workspace/step_codes.py [--before-fit] [--config run_config.json] <earlier source tree> <new source tree>

It prints each step, "same" or "differs", and the two code digests' first 16 hex digits.

Every job start of a run, a Batch retry of a preempted task included, copies the run's staged source ($OPS/source,
run_step.sh.template) and keys its steps by that copy. So a source restaged into a run whose fit is still running
gives its next retry another fit key where the code of the fit, or of a step before it, moved: the retry starts its fit
again, and its models no longer merge with the other arm's (``run_mirror`` and ``workspace_pipeline._check_fit_records``
refuse a model record of another fit key). It exits 1 there, else 0.

With --before-fit it compares and judges the steps before the fit alone: round.py uses it to tell whether a new source
keeps an earlier run's steps before the fit (accept_steps_from; the driver decides from the run's inputs too,
``workspace_pipeline._accepted``). --config names a run config, whose lists of diseases and traits leave out the
phenotype queries the run never runs (``step_code.left_out``); without it both are compared.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

_SHOWN = 16
"""Hex digits of a digest shown: 64 bits, enough to tell two trees' digests apart by eye."""


def _step_code():
    """This tree's sv_pgs/step_code.py, loaded from its file alone (it imports only the standard library). The load
    writes no bytecode, so the tree is left as it was: round.py stages a commit's tree after reading it with this."""
    path = Path(__file__).resolve().parents[2] / "sv_pgs" / "step_code.py"
    spec = importlib.util.spec_from_file_location("_step_code", path)
    module = importlib.util.module_from_spec(spec)
    writes, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = writes
    return module


def compare(earlier: Path, candidate: Path, config: dict | None = None) -> dict[str, tuple[str, str]]:
    """Each step's code digest in the two trees (``step_code.code_digests``); a tree that lacks a step's root differs
    there."""
    step_code = _step_code()
    unreached = step_code.left_out(config) if config is not None else None
    found = {}
    for name, roots in step_code.STEP_ROOTS.items():
        digests = []
        for tree in (earlier, candidate):
            try:
                digests.append(step_code.code_digests(tree, {name: roots}, unreached)[name])
            except (LookupError, OSError, SyntaxError) as error:
                digests.append(f"missing ({tree}: {error})")
        found[name] = (digests[0], digests[1])
    return found


def main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--before-fit", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("earlier", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args(arguments)
    config = None if args.config is None else json.loads(args.config.read_text(encoding="utf-8"))
    found = compare(args.earlier.resolve(), args.candidate.resolve(), config)
    judged = _step_code().BEFORE_FIT if args.before_fit else (*_step_code().BEFORE_FIT, "fit")
    for name, (first, second) in found.items():
        if name in judged or not args.before_fit:
            print(f"{name}\t{'same' if first == second else 'differs'}\t{first[:_SHOWN]}\t{second[:_SHOWN]}")
    return int(any(found[name][0] != found[name][1] for name in judged))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
