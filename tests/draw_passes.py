"""draw_passes.py SEED SECONDS: one draw of strong_ld_1_causal_h0.2 fitted with the package of the working directory. Prints one line of JSON: the passes over the
records each plan took, how often each plan's search was done, and how the fit ended. The engine's own log goes to standard error."""
import json
import os
import signal
import sys
import time
from pathlib import Path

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
passes = [asked - max(left[0], 0) for asked, left in counted.plans]
print(json.dumps({
    "seed": seed, "seconds": round(time.time() - began), "plans": len(passes), "passes": sum(passes), "most": sorted(passes)[-6:],
    **{name: found.get(name) for name in ("r2", "slope", "converged", "open_gain", "learned_variance", "note")}, **told,
}))
