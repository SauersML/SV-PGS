"""Is the second-order likelihood of ``shared_class --cases`` good enough? The same traits under the whole true prior, once with it and once
with the yes/no likelihood itself, by the chains of ``benchmarks.yes_no_judge``: they accept every step by all people's answers.

Those chains know one variance for each kind of record. Here it falls with the frequency, so records of nearly the same variance
(``BINS`` steps over the whole range) are a kind.

    python -m benchmarks.prior_study.shared_class_likelihood --cohort COHORT --people 99999 --cases 0.01 --heritability 0.005 --out likelihood.tsv
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from benchmarks.judge import accuracy_beyond
from benchmarks.prior_study.arms import Cohort
from benchmarks.prior_study.ceiling import ALL_GIVEN, linked, posterior_mean
from benchmarks.prior_study.shared_class import TRAITS, WORLDS, Setting, drawn, kinds_of, seen
from benchmarks.prior_study.tagging import SV, all_counts, products
from benchmarks.summarize import table_text
from benchmarks.yes_no_judge import Ceiling

BINS = 24
COLUMNS = ("people", "cases", "heritability", "size", "world", "cohort", "trait", "second_order", "likelihood", "second_order_chains", "likelihood_chains", "seconds")
"""The r2 of both, how far the two halves of each one's chains are apart in r2, and the seconds of the likelihood's chains."""


def law_of(causal: np.ndarray, variance: np.ndarray, group: np.ndarray) -> SimpleNamespace:
    """The trait's prior as ``Ceiling`` takes one: a kind is a class and a bin of the variance, whose effects are 0 or have its mean variance."""
    place = np.log(variance)
    step = np.minimum(((place - place.min()) / max(np.ptp(place), 1e-9) * BINS).astype(np.int64), BINS - 1)
    kinds, kind = np.unique(2 * step + group, return_inverse=True)
    each = np.array([np.exp(place[kind == number].mean()) for number in range(kinds.size)])
    acts = np.array([causal[kind == number].mean() for number in range(kinds.size)])
    share = np.column_stack([1.0 - acts, np.diag(acts)])
    return SimpleNamespace(share=share, kind=kind, variance=np.concatenate([[0.0], each]), scale=np.ones(kind.size))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--heritability", type=float, required=True)
    parser.add_argument("--cases", type=float, required=True)
    parser.add_argument("--people", type=int, default=10_000)
    parser.add_argument("--number", type=int, default=0, help="of the draw")
    parser.add_argument("--size", type=int, default=176)
    parser.add_argument("--world", choices=WORLDS, default="same")
    parser.add_argument("--traits", type=int, default=12, help=f"so many of the {TRAITS}")
    parser.add_argument("--chains", type=int, default=8)
    parser.add_argument("--sweeps", type=int, default=1_000)
    args = parser.parse_args()
    cohort, setting = Cohort.open(args.cohort, "truth", args.people), Setting(args.heritability, args.number, args.size, args.world, args.cases)
    counts, frequency = all_counts(cohort), cohort.table["frequency"]
    trained, held, outside = np.ascontiguousarray(counts[:, cohort.training]), counts[:, cohort.test].astype(np.float32), cohort.covariates[cohort.test]
    drawing = drawn(kinds_of(args.world), args.size, args.number, cohort.variants["cls"] == SV, trained.var(axis=1), frequency, args.heritability)
    dosages, effects = trained.astype(np.float32), drawing["effects"].astype(np.float32)
    values = seen(setting, effects @ dosages)
    gram, scores = products(trained, values * setting.noise, cohort.covariates[cohort.training])
    single, places, true = gram.astype(np.float32), linked(gram), (effects @ held).astype(np.float64)

    def judged(trait: int, chains: np.ndarray) -> tuple[float, float]:
        """The r2 of the chains' mean, and by how much the halves differ, those that began without effects and the others."""
        shown = (chains.astype(np.float32) @ held).astype(np.float64)
        first, second, whole = (accuracy_beyond(outside, true[trait], part.mean(axis=0))[0] for part in (shown[0::2], shown[1::2], shown))
        return whole, second - first

    codes, rows = (trained * 127).astype(np.uint8), []
    for trait in range(args.traits):
        causal, variance = drawing["causal"][trait], drawing["variance"][trait]
        near = np.array([posterior_mean(single, scores[:, trait], setting.noise, causal, variance * setting.unit**2, *places, args.sweeps // 5, args.sweeps, seed, ALL_GIVEN)[0] for seed in range(4)])
        began = time.perf_counter()
        exact = Ceiling(codes, dosages, cohort.covariates[cohort.training][:, 1:], values[trait], law_of(causal, variance, drawing["group"]), 1.0 / np.sqrt(1.0 - args.heritability), args.chains)
        chains = exact.posterior(args.chains, 200, 200, args.sweeps, trait, lambda means: float(np.corrcoef(means[0::2].mean(axis=0) @ held, means[1::2].mean(axis=0) @ held)[0, 1]) ** 2)[0]
        ours, full = judged(trait, near), judged(trait, chains)
        rows.append({**setting._asdict(), "people": args.people, "trait": trait, "second_order": ours[0], "likelihood": full[0], "second_order_chains": ours[1], "likelihood_chains": full[1],
                     "seconds": time.perf_counter() - began})
        args.out.write_text(table_text(COLUMNS, [{name: float(value) if isinstance(value, np.floating) else value for name, value in row.items()} for row in rows]))
        print(rows[-1], flush=True)


if __name__ == "__main__":
    main()
