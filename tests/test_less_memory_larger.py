"""A measurement that ends as a failure on purpose, so that its result is printed: a larger problem with less and less memory."""
import contextlib, io, sys, time
from pathlib import Path
import numpy as np
from sv_pgs.config import TraitType
from sv_pgs.dosage_store import DosageStore
from tests.budgets import cpu_budget
from tests.stage0_support import mosaic_codes
from tests.stores import made_up_trait, write_store
from tests.test_stage2_wiring import _fit
import pytest


def test_larger(tmp_path):
    root, out = tmp_path, []
    def row(*cells): out.append("\t".join(map(str, cells)))
    people, records = 2000, 12000
    generator = np.random.default_rng(5); codes = mosaic_codes(generator, people, records)
    write_store(root / "store", [{"chr21": np.rint(codes / 127.0 * 1000.0).astype(np.int64)}])
    store = DosageStore.open(root / "store"); dosage = store.read_codes(0, records).astype(np.float32).T / 127.0
    covariate, trait, _genetic = made_up_trait(generator, dosage); del dosage, codes
    training = np.arange(people) < 1600
    out.append("trait\tMB\tsame bits\tfirst array that differs: largest difference over its largest value\ts\tended")
    for kind in (TraitType.QUANTITATIVE, TraitType.BINARY):
        target = trait if kind == TraitType.QUANTITATIVE else (trait > np.quantile(trait, 0.7)).astype(float); first = None
        for megabytes in (4096, 64, 512, 4096, 128, 256):
            log, started, found, ended = io.StringIO(), time.time(), None, "fitted"
            try:
                with contextlib.redirect_stderr(log):
                    fit = _fit(store, covariate, target[:, None], training[:, None], root / f"{kind.value}{megabytes}{time.time_ns()}", 3, trait_types=(kind,), budget=cpu_budget(megabytes << 20, 4))
                score = fit.scoring[0]
                found = {"noise": fit.noise_variance, "alpha": score.alpha, "coefficients": score.coefficients, "draws": score.posterior_draws.shift}
                found = {name: np.asarray(values, dtype=float) for name, values in found.items()}
                reasons = [line.split("] ", 1)[-1] for line in log.getvalue().splitlines() if "FAILED" in line or "fit failed" in line]
                ended = "; ".join(reasons)[:300] or ended
            except Exception as error:
                ended = f"{type(error).__name__}: {error}"[:300]
            if found and not found["coefficients"].size: found, ended = None, "no result: " + ended
            if found and first is None: first = found
            apart = [f"{name}: {np.abs(values - first[name]).max() / np.abs(first[name]).max():.1e}" for name, values in found.items() if not np.array_equal(values, first[name])] if found else []
            row(kind.value, megabytes, "" if not found else "no" if apart else "yes", "; ".join(apart), f"{time.time() - started:.0f}", ended)
    pytest.fail("\n".join(out), pytrace=False)
