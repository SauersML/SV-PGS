"""Does a search find the same solutions if its random orders stay inside runs of 1,024 records?

    uv run python -m benchmarks.search_orders WORK FOLDER TRAIT

WORK is a cohort of ``benchmarks.many_traits``. TRAIT is fitted once. From that one fitted prior the search for other solutions
is made four times: 64 orders inside whole blocks, 64 others of the same kind, and both again inside runs of 1,024 records. The
second search says how far two searches of today's kind are apart. A row for each search and one for each pair, all in new people.
"""
from __future__ import annotations

import sys
import time
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np

from benchmarks import many_traits
from sv_pgs import artifact, full_data_fit

SEARCHES = {"blocks": (1 << 30, 0), "blocks again": (1 << 30, 1_000), "runs": (1_024, 0), "runs again": (1_024, 1_000)}
"""The records an order may move a record among, and what is added to the seed."""


def main() -> None:
    work, folder, trait = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    many_traits.ORDERS, search, predict = None, full_data_fit._mode_mixture, artifact.predict_models
    found, scores = {}, {}

    def searches(fitted, gaussian, statistics, prior, draw_count, working_bytes, seed, *others, **named):
        mixtures = []
        for name, (run, further) in SEARCHES.items():
            full_data_fit.ORDER_RUN, started = run, time.perf_counter()
            mixture = search(fitted, gaussian, statistics, prior, draw_count, working_bytes, seed + further, *others, **named)
            found[name] = mixture.mean[:, 0], mixture.weights[:, 0], time.perf_counter() - started
            mixtures.append(mixture)
        return mixtures[0]

    def predictions(models, *asked):
        (model,) = models
        (scoring,) = model.scoring
        if not np.array_equal(scoring.coefficients, found["blocks"][0]):
            raise AssertionError("the model's effects are not those of the first search")
        for name, (effects, _weights, _seconds) in found.items():
            scores[name] = predict([replace(model, scoring=(replace(scoring, coefficients=effects),))], *asked).genetic[:, 0]
        return predict(models, *asked)

    full_data_fit._mode_mixture, artifact.predict_models = searches, predictions
    folder.mkdir()
    many_traits.one(work, folder, trait, 1, (0.0,))
    np.savez(folder / "searches.npz", **{f"{name}/{part}": value for name in found for part, value in (("scores", scores[name]), ("weights", found[name][1]))})
    cases = np.load(work / "many.npz")["cases"][trait]
    print("trait\tcases\tsearch\tsolutions\tworth\tevidence\tseconds\tr2\tslope")
    for name, (_effects, weights, seconds) in found.items():
        good = many_traits.accuracy(work, trait, scores[name], None)
        print(trait, cases, name, np.count_nonzero(weights), f"{1.0 / np.sum(weights**2):.2f}", f"{-np.log(weights[0]):.3f}", f"{seconds:.1f}", f"{good['r2']:.5f}", f"{good['slope']:.4f}", sep="\t")
    print("trait\tcases\tone\tother\tapart")
    for one, other in combinations(found, 2):
        print(trait, cases, one, other, f"{many_traits.accuracy(work, trait, scores[one], scores[other])['apart']:.4f}", sep="\t")


if __name__ == "__main__":
    main()
