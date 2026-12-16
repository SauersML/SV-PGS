"""Gibbs sweeps that start from the package's own fit. Used by after_fit.py (the prior study's cohort) and dense_fit.py (exact answer known).

A effects only: the learned prior and the noise are held.   N effects and noise.   V effects, noise and one overall variance, the learned shape held.
B effects, noise and the prior (densities, annotations, weights).   For a binary trait the noise is 1 and every person's weight is held, so N is left out.
"""
import json, time
import numpy as np
import sampler
from sv_pgs.scale_mixture_ep import class_log_density, log_scale
MARKS = (10, 25, 50, 100, 200, 400, 800, 1600)


def watched(stage2_wiring, held):
    """A stand-in for the package's ``scoring_models`` that keeps each finished fit with its prior, rows and column scales."""
    production = stage2_wiring.scoring_models
    def watch(fit, prior, statistics, *a, **k):
        held.append((fit, prior, np.array(statistics.active_rows, np.int64), np.array(statistics.scales, float)))
        return production(fit, prior, statistics, *a, **k)
    return watch


def learned_prior_moving(prior, coefficients):
    """The sampler's prior, placed at the package's learned coefficients; a weight starts at the size of its block's coefficients."""
    P = sampler.Prior(prior); d0 = P.T.shape[1]; P.x[:d0] = np.linalg.lstsq(P.T, coefficients, rcond=None)[0]; P.x[d0:] = 0.0
    for b in P.blocks: b[2] = max(float(np.mean(np.square(P.x[b[1]]))), 1e-4); b[3] = 1/b[4]**2+1/b[2]
    return P


LADDER = np.linspace(-np.log(100.0), np.log(100.0), 4001)          # one overall log variance beside the learned one, flat over this range


def scaled(grams, s, yy, n, logpi, lu, grid, cls, noise, sweeps, key, start, fixed, keep=64):
    """Arm V. Posterior mean, draws, and a trace of (noise, overall log variance)."""
    p = s.size; blocks = grams.off.size-1; rng = np.random.default_rng(key); state = rng.integers(1, 2**63, (blocks, 4)).astype(np.uint64); base, cv = np.empty((p, grid.size)), np.empty((p, grid.size)); order = np.arange(p)
    resp, rb, var, kl = np.zeros((blocks, *logpi.shape)), np.zeros(p), np.zeros(p), np.zeros(blocks); b = start.copy(); c = grams.field(s, b); l, burn = 0.0, sweeps//5; total, draws, trace = np.zeros(p), [], []
    pick = lambda w: int(np.searchsorted(np.cumsum(w := np.exp(w-w.max())), rng.random()*w.sum()))
    for t in range(sweeps):
        sampler.tables(lu+l, grid, grams.diag, noise, base, cv); sampler.sweep(grams.G, grams.off, order, c, b, logpi, cls, base, cv, noise, state, True, resp, rb, var, kl)
        if t >= burn: total += rb
        if not fixed: noise = (yy-b @ (s+c))/rng.chisquare(n)
        _, e = sampler.draw_nodes(b, cls, logpi, lu+l, grid, rng.random(p)); q = float(e @ np.exp(-lu)); l = LADDER[pick(-.5*p*LADDER-.5*q*np.exp(-LADDER))]          # given the effects and their nodes
        lin, quad = b @ s, b @ (s-c); m = np.exp(.5*(LADDER-l)); k = pick((m*lin-.5*m*m*quad)/noise); b *= m[k]; c = s-m[k]*(s-c); l = LADDER[k]          # together with the effects' common size
        if t % 50 == 0: c = grams.field(s, b)
        trace.append((noise, l))
        if t >= burn and (t-burn) % max(1, (sweeps-burn)//keep) == 0: draws.append(b.astype(np.float32))
    return total/(sweeps-burn), draws, np.array(trace)


def continued(held, G, s, yy, n, judge, say, long, true_noise=None, every=5, binary=False):
    """``G`` = X'X (records x records, float32), ``s`` = X'y, ``yy`` = y'y in the fit's own column scales, covariates projected out, ``n`` degrees
    of freedom. ``judge(mean, draws)`` gives a dict. Every entry of the result carries the seconds its own sweeps took."""
    fit, prior, rows, _ = held; coefficients = fit.hyperparameters[0].coefficients; noise = float(fit.noise_variance[0]); start = np.asarray(fit.member_mean)[:, 0]
    logpi, lu, grid, cls = class_log_density(prior, coefficients), log_scale(prior, coefficients), np.asarray(prior.log_variance_grid), np.asarray(prior.class_index, np.int64)
    assert start.size == rows.size == lu.size == s.size, f"members {start.size}, rows {rows.size}, prior {lu.size}, data {s.size}"
    grams = sampler.Grams(G[None], np.array([0, s.size])); order = np.arange(s.size); done = {"noise the package kept": noise}
    def held_prior(b, sweeps, burn, key, level, marks=()):
        base, cv = np.empty((s.size, grid.size)), np.empty((s.size, grid.size)); sampler.tables(lu, grid, grams.diag, level, base, cv); b = b.copy(); c = grams.field(s, b)
        state = np.random.default_rng(key).integers(1, 2**63, (1, 4)).astype(np.uint64); resp, rb, var, kl = np.zeros((1, *logpi.shape)), np.zeros(s.size), np.zeros(s.size), np.zeros(1); total = np.zeros(s.size); at, draws = {}, []
        for t in range(1, sweeps+1):
            sampler.sweep(grams.G, grams.off, order, c, b, logpi, cls, base, cv, level, state, True, resp, rb, var, kl); total += rb
            if t in marks or t in (burn, sweeps): at[t] = total.copy()
            if t > burn and (t-burn) % max(1, (sweeps-burn)//64) == 0: draws.append(b.astype(np.float32))
            if t % 50 == 0: c = grams.field(s, b)
        return at, draws
    def put(label, mean, draws, t0, **more): t1 = time.time(); done[label] = {**judge(mean, draws), "seconds": round(t1-t0, 1), **({"squares": float(np.mean([np.dot(d.astype(float), d) for d in draws]))} if len(draws) else {}), **more}; say(label, json.dumps(done[label], default=float))
    t0 = time.time(); at, _ = held_prior(start, max(MARKS), max(MARKS), [1], noise, {q for t in MARKS for q in (t//5, t)}); each = (time.time()-t0)/max(MARKS)
    for t in MARKS: done[f"A effects only, {t} sweeps"] = {**judge((at[t]-at[t//5])/(t-t//5), []), "seconds": round(each*t, 1)}
    t0 = time.time(); at, draws = held_prior(start, 400, 80, [1], noise); put("A effects only, 400 sweeps, with intervals", (at[400]-at[80])/320, draws, t0)
    first = np.asarray(fit.component_means[0])[:, 0] if getattr(fit, "component_means", ()) else None          # the first solution alone, without the search for other modes
    if first is not None:
        put("the first solution alone", first, [], time.time())
        for sweeps in (100, 400): t0 = time.time(); at, draws = held_prior(first, sweeps, sweeps//5, [6, sweeps], noise); put(f"A from the first solution, {sweeps} sweeps", (at[sweeps]-at[sweeps//5])/(sweeps-sweeps//5), draws, t0)
    if long: t0 = time.time(); at, draws = held_prior(np.zeros(s.size), long, long//5, [2], noise); put("A long chain from zero", (at[long]-at[long//5])/(long-long//5), draws, t0)
    if true_noise: t0 = time.time(); at, draws = held_prior(start, 1600, 320, [3], true_noise); put("A with the true noise, 1600 sweeps", (at[1600]-at[320])/1280, draws, t0)
    for sweeps in (100, 400, 1600):
        t0 = time.time(); mean, draws, trace = scaled(grams, s, yy, n, logpi, lu, grid, cls, noise, sweeps, [5, sweeps], start, binary); late = trace[sweeps//5:]
        put(f"V effects, noise, one variance, {sweeps} sweeps", mean, draws, t0, noise=float(late[:, 0].mean()), overall_factor=float(np.exp(late[:, 1]).mean()))
    for letter, words in (("N", "effects and noise"), ("B", "effects, noise and prior"))[binary:]:
        for sweeps in (400, 1600):
            t0 = time.time(); P = sampler.Given(logpi, lu, grid, cls) if letter == "N" else learned_prior_moving(prior, coefficients)
            if letter == "B" and sweeps == 400:
                p1, l1 = P.parts(); seen = np.exp(logpi) > 1e-6; say(f"the moving prior starts within {np.abs(p1-logpi)[seen].max():.2g} of the learned log densities and {np.abs(l1-lu).max():.2g} of the log scales")
            mean, _, trace, draws, _ = sampler.run(grams, s, yy, n, P, noise, sweeps, sweeps//5, [4, sweeps], every=every, rescale=every, b0=start, fixed=binary)
            put(f"{letter} {words}, {sweeps} sweeps", mean, list(draws), t0, noise=float(trace[sweeps//5:, 0].mean()), genetic_variance=float(trace[sweeps//5:, 1].mean()/n))
    return done
