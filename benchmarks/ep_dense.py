"""EP for a Gaussian likelihood exp(-b'Lb/2 + l'b) and a scale-mixture prior held fixed, in exact dense algebra.

    from ep_dense import solve
    end = solve(gram, score, noise, log_density, class_index, log_variance)

gram = X'X and score = X'y (y on the scale of `noise`, the residual variance); log_density: classes x nodes; log_variance: the nodes' log
variances, (nodes,) or (records, nodes). The end holds mean, variance, log_evidence (against no effects, the prior's constants included),
settled, reason, gap (largest error of a marginal: |mean| in deviations plus |log variance|), outer, newton.

The free energy as a function of the marginals' natural parameters s = (sh, sP) is F(s) = log Z_s(s) - phi(s), with
phi(s) = min over the cavities (h, P) of log Z_q(h, P) + log Z_r(s - (h, P)), a convex problem solved by Newton. -F is EP's log evidence at a
stationary point. The double loop takes s to the moments r has at the inner minimum: F falls at every such step, but it can creep. Between
them, Newton's step on F itself is taken wherever F's second derivative is positive definite and F falls by it."""
import numpy as np
from scipy import linalg


def _tilted(h, P, v, logp):
    """log Z_j, the means of (b, b^2), and the covariances of (b, -b^2/2) under p_j(b) exp(h b - P b^2 / 2); None where improper."""
    d = 1.0 + v * P[:, None]
    if not np.all(d > 0.0):
        return None
    s = v / d
    e = logp - 0.5 * np.log(d) + 0.5 * h[:, None] ** 2 * s
    top = e.max(1)
    w = np.exp(e - top[:, None])
    z = w.sum(1)
    w /= z[:, None]
    m = h[:, None] * s
    m1, m2 = (w * m).sum(1), (w * (s + m * m)).sum(1)
    m3, m4 = (w * (3 * m * s + m**3)).sum(1), (w * (3 * s * s + 6 * s * m * m + m**4)).sum(1)
    return top + np.log(z), m1, m2, m2 - m1 * m1, -0.5 * (m3 - m1 * m2), 0.25 * (m4 - m2 * m2)


def _gaussian(shift, tau, L, l):
    """log Z_r, the means of (b, b^2) and the covariance of b under exp(-b'(L + diag tau) b / 2 + (l + shift)'b); None where improper."""
    try:
        c = linalg.cholesky(L + np.diag(tau), lower=True)
    except (linalg.LinAlgError, ValueError):
        return None
    inverse = linalg.cho_solve((c, True), np.eye(l.size))
    inverse = 0.5 * (inverse + inverse.T)
    m = inverse @ (l + shift)
    return 0.5 * float((l + shift) @ m) - float(np.log(np.diag(c)).sum()), m, np.diag(inverse) + m * m, inverse


def _blocks(first, cross, second):
    return np.block([[np.diag(first), np.diag(cross)], [np.diag(cross), np.diag(second)]])


def _fisher(m, S):
    """The covariance of (b, -b^2/2) under N(m, S)."""
    return np.block([[S, -(S * m[None, :])], [-(S * m[:, None]), 0.5 * S * S + S * np.outer(m, m)]])


def _solve_scaled(H, right):
    """H^-1 right for a positive definite H, scaled to a unit diagonal; None where H is not positive definite."""
    diagonal = np.diag(H)
    if not np.all(diagonal > 0.0):
        return None
    k = 1.0 / np.sqrt(diagonal)
    try:
        factor = linalg.cho_factor(H * np.outer(k, k), lower=True)
    except (linalg.LinAlgError, ValueError):
        return None
    return (k if right.ndim == 1 else k[:, None]) * linalg.cho_solve(factor, (k if right.ndim == 1 else k[:, None]) * right)


class _Inner:
    """phi(s): the cavities at its minimum, both laws' moments there and the Newton steps it took."""

    def __init__(self, s, start, L, l, v, logp, tolerance=1e-12):
        n = l.size
        sh, sP = s[:n], s[n:]
        self.s, self.newton = s, 0

        def at(x):
            q = _tilted(x[:n], x[n:], v, logp)
            r = None if q is None else _gaussian(sh - x[:n], sP - x[n:], L, l)
            return (np.inf, None, None) if r is None else (float(q[0].sum()) + r[0], q, r)
        x = start.copy()
        value, q, r = at(x)
        while r is None:  # (0, 0) lies inside the convex domain at every s: the prior itself, and sites of precision sP > 0
            x = 0.9 * x if np.max(np.abs(x)) > 1e-12 else np.zeros_like(x)
            value, q, r = at(x)
        while True:
            g = np.concatenate([q[1] - r[1], -0.5 * (q[2] - r[2])])
            step = _solve_scaled(_blocks(*q[3:]) + _fisher(r[1], r[3]), g)
            left = 0.0 if step is None else float(g @ step)
            t, new = 1.0, None
            if left > tolerance:
                while t > 1e-12:
                    new = at(x - t * step)
                    if new[0] <= value - 0.25 * t * left:
                        break
                    t, new = 0.5 * t, None
            if new is None:
                break
            x, (value, q, r) = x - t * step, new
            self.newton += 1
        self.x, self.q, self.r = x, q, r
        self.free = float(np.sum(0.5 * sh * sh / sP - 0.5 * np.log(sP))) - value


def solve(gram, score, noise, log_density, class_index, log_variance, tolerance=1e-8, most=5000, second_order=True, trail=None):
    """EP's fixed point, from the prior's own variances. Settled: F's Newton decrement at most `tolerance` nats and every marginal's own
    error at most 1e-4. `most` outer steps end the search unsettled. `trail`: a list that gets (F, gap, kind of step) per outer step."""
    L, l = np.asarray(gram, dtype=np.float64) / float(noise), np.asarray(score, dtype=np.float64) / float(noise)
    n = l.size
    v = np.exp(np.asarray(log_variance, dtype=np.float64))
    v = np.broadcast_to(v if v.ndim == 2 else v[None, :], (n, v.shape[-1]))
    logp = np.asarray(log_density, dtype=np.float64)[np.asarray(class_index)]
    logp = logp - np.log(np.sum(np.exp(logp - logp.max(1, keepdims=True)), axis=1, keepdims=True)) - logp.max(1, keepdims=True)
    prior = np.sum(np.exp(logp) * v, axis=1)
    _z, m, second, _S = _gaussian(np.zeros(n), 1.0 / prior, L, l)
    V = second - m * m
    here = _Inner(np.concatenate([m / V, 1.0 / V]), np.concatenate([m / V, 1.0 / V - 1.0 / prior]), L, l, v, logp)
    newton, outer, reason = here.newton, 0, ""
    while True:
        sh, sP = here.s[:n], here.s[n:]
        m, V = here.r[1], here.r[2] - here.r[1] ** 2
        # EP's own check: the tilted laws at the cavities that r's marginals and the sites s - x imply.
        q = _tilted(m / V - (sh - here.x[:n]), 1.0 / V - (sP - here.x[n:]), v, logp)
        gap = np.inf if q is None else float(np.max(np.abs(q[1] - m) / np.sqrt(V) + np.abs(np.log(np.maximum(q[3], 1e-300) / V))))
        g = np.concatenate([sh / sP - m, -0.5 * (1.0 / sP + (sh / sP) ** 2 - here.r[2])])
        Iq = _blocks(*here.q[3:])
        Is = _blocks(1.0 / sP, -sh / sP**2, 0.5 / sP**2 + sh**2 / sP**3)
        # F'' = I_s - (I_q^-1 + I_r^-1)^-1, the second term being I_q - I_q (I_q + I_r)^-1 I_q.
        through = _solve_scaled(Iq + _fisher(here.r[1], here.r[3]), Iq)
        curve = None if through is None else Is - Iq + Iq @ through
        step = None if curve is None else _solve_scaled(0.5 * (curve + curve.T), g)
        left = np.inf if step is None else 0.5 * float(g @ step)
        if trail is not None:
            trail.append((here.free, gap, left))
        if left <= tolerance and gap <= 1e-4:
            break
        if outer == most:
            reason = f"{most} outer steps"
            break
        outer += 1
        new = None
        if second_order and step is not None:
            t = 1.0
            for _ in range(6):
                s = here.s - t * step
                if np.all(s[n:] > 0.0):
                    new = _Inner(s, here.x, L, l, v, logp)
                    newton += new.newton
                    if new.free <= here.free - 0.5 * t * left:
                        break
                t, new = 0.5 * t, None
        if new is None:
            new = _Inner(np.concatenate([m / V, 1.0 / V]), here.x, L, l, v, logp)
            newton += new.newton
            if new.free > here.free + 1e-9 * (1.0 + abs(here.free)):
                reason = f"the free energy rose by {new.free - here.free:.3g}"
                break
        here = new
    return {"mean": m, "variance": V, "log_evidence": -here.free, "settled": not reason, "reason": reason, "gap": gap,
            "decrement": left, "outer": outer, "newton": newton, "negative_sites": int(np.sum(sP - here.x[n:] < 0.0))}


if __name__ == "__main__":
    import sys
    import time
    known = {"sparse_block0": 0.90195, "lognormal_block2": 64.80114, "lognormal_block3": 330.14618}
    for name in sys.argv[2:]:
        d = np.load(f"{sys.argv[1]}/{name}.npz")
        for second_order in (True, False):
            began, trail = time.time(), []
            end = solve(d["gram"], d["score"], float(d["noise"]), d["log_density"], d["class_index"], d["log_variance"], most=600, second_order=second_order, trail=trail)
            free = np.array([f for f, *_ in trail])
            print(f"{name} {'with Newton steps on F' if second_order else 'double loop alone'}: settled {end['settled']} {end['reason']}, log Z {end['log_evidence']:.5f} (known {known.get(name)}), "
                  f"gap {end['gap']:.2g}, {end['outer']} outer and {end['newton']} inner steps, {time.time() - began:.1f} s, {end['negative_sites']} negative sites, largest rise of F {np.max(np.diff(free), initial=-np.inf):.2g}", flush=True)
            shown = [k for k in (0, 1, 2, 3, 5, 10, 20, 50, 100, 200, 400, 600) if k < len(trail)]
            print("   outer step: log Z, gap: " + "; ".join(f"{k}: {-trail[k][0]:.4f}, {trail[k][1]:.2g}" for k in shown), flush=True)
