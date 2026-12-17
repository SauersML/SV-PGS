"""draw_passes.py SEED SECONDS: one draw of strong_ld_1_causal_h0.2 fitted with the package of the working directory. Prints one line of JSON: the passes over the
records each plan took, how often each plan's search was done, and how the fit ended. The engine's own log goes to standard error."""
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = [os.getcwd(), str(Path(__file__).resolve().parents[1])]

import sv_pgs.scale_mixture_ep as engine  # noqa: E402

if not Path(engine.__file__).resolve().is_relative_to(Path.cwd().resolve()):
    raise SystemExit(f"the package came from {engine.__file__}")

from benchmarks import correctness  # noqa: E402
from benchmarks.prior_study import arms  # noqa: E402


class Counted:
    """The allowance of passes, with every plan's list kept."""

    def __init__(self, inner):
        self.inner, self.plans = inner, []

    def get(self):
        return self.inner.get()

    def set(self, left):
        self.plans.append((left[0], left))
        return self.inner.set(left)

    def reset(self, token):
        self.inner.reset(token)


def too_long(_signal, _frame):
    raise TimeoutError("the time of this run was over")


told, inner_arm = {}, arms.fit_arm


def fit_arm(*given, **named):
    results = inner_arm(*given, **named)
    told.update({name: results[0]["meta"].get(name) for name in ("untried", "unresolved", "stages", "weights")})
    return results


arms.fit_arm = fit_arm
ends, last = [], {}


def decrement(gradient, hessian):
    """1/2 g'(-H)^-1 g; infinite where -H isn't positive definite."""
    if not (np.all(np.isfinite(gradient)) and np.all(np.isfinite(hessian))):
        return np.nan
    values, vectors = np.linalg.eigh(-hessian)
    return 0.5 * float(np.sum(np.square(vectors.T @ gradient) / values)) if values[0] > 0.0 else np.inf


if hasattr(engine, "_left_out"):
    inner_climb, inner_learn, inner_penalized = engine._maximize_coefficients, engine._left_out, engine._penalized

    def learn(*given):
        last["learned"] = inner_learn(*given)
        return last["learned"]

    def penalized(*given):
        found = inner_penalized(*given)
        last["gradient"], last["hessian"] = found[1], found[2]
        return found

    def climb(prior, log_smoothing, start, cavity, working_bytes, tolerance, *rest):
        last.clear()
        found = inner_climb(prior, log_smoothing, start, cavity, working_bytes, tolerance, *rest)
        if "learned" in last and tolerance > 0.0:
            ends.append([decrement(last["gradient"], last["hessian"] - part) / tolerance for part in (0.0, last["learned"])])
        return found

    engine._maximize_coefficients, engine._left_out, engine._penalized = climb, learn, penalized
seed, seconds = int(sys.argv[1]), int(sys.argv[2])
counted = engine._PASSES_LEFT = Counted(engine._PASSES_LEFT)
draw = correctness.drawn(correctness.SETTINGS["strong_ld_1_causal_h0.2"], seed)
signal.signal(signal.SIGALRM, too_long)
signal.alarm(seconds)
began = time.time()
try:
    found = correctness.by_the_package(draw, "full")
except Exception as error:  # noqa: BLE001 - whatever ends the fit is what this line says
    found = {"note": f"no score: {type(error).__name__}: {error}"[:300]}
signal.alarm(0)
plain = np.array(ends).reshape(-1, 2)
told["climbs"] = {
    "learned": len(ends), "plain above what was asked": int(np.sum(plain[:, 0] > 1.0)), "of these with the learned one below": int(np.sum((plain[:, 0] > 1.0) & (plain[:, 1] <= 1.0))),
    "the largest plain ones, over what was asked": [float(f"{value:.3g}") for value in np.sort(plain[:, 0])[-8:]],
}
passes = [asked - max(left[0], 0) for asked, left in counted.plans]
print(json.dumps({
    "seed": seed, "seconds": round(time.time() - began), "plans": len(passes), "passes": sum(passes), "most": sorted(passes)[-6:],
    **{name: found.get(name) for name in ("r2", "slope", "converged", "open_gain", "learned_variance", "note")}, **told,
}))
