"""Time matched synthetic fits through the public API. Run with python -m trial.yes_no_fit.

Use two Numba threads (NUMBA_NUM_THREADS=2) to match the CPU budget of the tests.
Each fit has its own empty workspace. This small test does not predict large-study cost.
"""
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from sv_pgs.artifact import predict
from sv_pgs.config import TraitType
from sv_pgs.fit_model import fit
from tests.stores import TRAINING, trait_request, trait_store
from tests.test_binary_streamed import _labels


def run(root: Path) -> None:
    store, covariate, measured, genetic = trait_store(root / "store", 7)
    labels = _labels(genetic, covariate, 7)
    training = np.arange(store.n_samples) < TRAINING
    print(f"{TRAINING} training rows, {store.n_variants} records, {int(labels[training].sum())} cases")
    kinds = [(TraitType.QUANTITATIVE, measured), (TraitType.BINARY, labels)]
    times = {kind: [] for kind, _ in kinds}
    for turn in range(5):
        for kind, target in (reversed(kinds) if turn % 2 else kinds):
            work = root / str(turn) / kind.value
            request = trait_request(store, covariate, target, training, work, trait_types=(kind,))
            start = perf_counter()
            model = fit(request)
            elapsed = perf_counter() - start
            if model is None or model.failed:
                raise RuntimeError(f"{kind.value} fit failed")
            prediction = predict(model, store, np.arange(store.n_samples), covariate[:, None], request.budget)
            values = prediction.predictive_mean[:, 0]
            if not np.isfinite(values).all() or (kind == TraitType.BINARY and not ((values > 0) & (values < 1)).all()):
                raise RuntimeError(f"invalid {kind.value} predictions")
            if turn:  # First pair warms up both paths.
                times[kind].append(elapsed)
                print(f"{turn} {kind.value} {elapsed:.3f} s", flush=True)
    binary, quantitative = median(times[TraitType.BINARY]), median(times[TraitType.QUANTITATIVE])
    print(f"Median fit times: binary {binary:.3f} s, quantitative {quantitative:.3f} s, ratio {binary / quantitative:.2f}x")


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        run(Path(folder))
