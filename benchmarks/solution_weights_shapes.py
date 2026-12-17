"""One fit per data set, all its solutions kept, and every way to weigh them judged on the same solutions.

shapes.py PROCESSES FIRST_SEED END_SEED SETTING...: the fitted prior and one variance for all, as the package averages them, and five fixed shares of
records with an effect. A fixed share keeps the mean variance that the fit gave each class and each record's own scale, and changes only its shape."""
import json, multiprocessing, os, signal, sys, time, traceback
from unittest.mock import patch
import numpy as np
from scipy.special import logsumexp
sys.path.insert(0, os.getcwd())
from benchmarks import correctness as bench

SHARES, WIDTHS = np.array([3, 10, 25, 60, 192]) / 192, (2, 4, 32, 600)

def shaped(ep, prior, fitted, share, by_class):
    lattice = np.asarray(prior.log_variance_grid, float); step = lattice[1] - lattice[0]; counts = np.bincount(prior.class_index, minlength=prior.class_count)
    middle = logsumexp(ep.class_log_density(prior, fitted.coefficients) + lattice, axis=1)
    if not by_class: middle = np.full(middle.size, logsumexp(middle, b=counts / counts.sum()))
    centre = middle - np.log(share) - 0.5 * step ** 2
    # classes move together where the highest would leave the lattice: the factor on all variances is averaged over anyway
    centre = np.maximum(centre - max(centre[counts > 0].max() - (lattice[-1] - 4 * step), 0.0), lattice[0] + 4 * step); centre = np.minimum(centre, lattice[-1] - 4 * step)
    normal = lambda at: (lambda q: q - logsumexp(q, axis=-1, keepdims=True))(-0.5 * np.square((lattice - np.asarray(at)[..., None]) / step))
    wide = normal(centre); eta = wide if share == 1.0 else np.logaddexp(np.log1p(-share) + normal(lattice[0]), np.log(share) + wide)
    scale = (prior.coefficient_map @ fitted.coefficients)[prior.density_size:]
    wanted = np.concatenate([(eta - eta.mean(axis=1, keepdims=True)).ravel(), scale]); found = np.linalg.lstsq(prior.coefficient_map, wanted, rcond=None)[0]
    got = np.exp(ep.class_log_density(prior, found)); off = np.abs(got - np.exp(eta)).max(); moved = np.abs(ep.log_scale(prior, found) - ep.log_scale(prior, fitted.coefficients)).max()
    assert off < 1e-6 and moved < 1e-6, f"the prior can't be held in its basis: {off:.2g} {moved:.2g}"
    return ep.MixtureHyperparameters(coefficients=found, log_smoothing=np.full(len(prior.smoothing_blocks), np.inf))

def solutions(draw):
    from benchmarks.prior_study import arms
    from sv_pgs import full_data_fit as full, scale_mixture_ep as ep
    component, over, average, fit_arm, variances, kept = full._component, full._over_variances, full._average_priors, arms.fit_arm, {}, {"rows": [], "notes": []}
    def watched_component(oracle, model):
        point = component(oracle, model); variances[id(point.mean)] = point, oracle.variance[:, model].copy(); return point
    def watched_average(main, statistics, seed, mixture, models, peaks):
        assert list(models) == [0], models
        fitted, peaks, found = peaks[0].given[0], list(peaks), {}
        kept["classes"] = [round(float(v), 3) for v in logsumexp(ep.class_log_density(main.prior, fitted.coefficients) + np.asarray(main.prior.log_variance_grid, float), axis=1)], np.bincount(main.prior.class_index).tolist()
        for by_class in (True, False):
            for share in SHARES:
                name = f"{'typed' if by_class else 'plain'} {share:.3f}"
                try:
                    given, held = shaped(ep, main.prior, fitted, share, by_class), []
                    for start in (peaks[0].held[0][0].mean, None):
                        begin = None if start is None else np.asarray(start)[:, None].copy()
                        oracle = type(main)(main.gaussian, statistics, main.prior, main.draw_count, main.working_bytes, seed, main.noise.copy(), **main._siblings, start_mean=begin, sites=list(peaks[0].sites))
                        if oracle._solved([given], [0]):
                            point = full._component(oracle, 0)
                            if all(main._move_square(point.mean - one.mean, point.residual - one.residual, 0) > 4.0 / main.draw_count for one in held): held.append(point)
                        oracle._panel_grams.clear()
                    if held: peaks.append(full._Peak(name, [given], [held], peaks[0].sites))
                    else: kept["notes"].append(name + " has no fixed point")
                except (ArithmeticError, ValueError, AssertionError, np.linalg.LinAlgError) as error: kept["notes"].append(f"{name}: {error!r}"[:200])
        for peak in peaks:
            parts, refused = found[id(peak.held[0])] = over(main, statistics, seed, 0, peak.given[0], peak.held[0], peak.sites); kept["notes"] += [note[:120] for note in refused]
            kept["rows"] += [(peak.name, at, float(mass), float(point.elbo[0]), float(point.noise), point.mean, variances[id(point.mean)][1], point.parts[1]) for mass, at, point in parts]
        full._over_variances = lambda _main, _statistics, _seed, _model, _given, held, _sites: found[id(held)]
        try: return average(main, statistics, seed, mixture, models, peaks[:sum(not p.name.startswith(("typed", "plain")) for p in peaks)])
        finally: full._over_variances = over
    def watched_fit(cohort, *arguments, **named):
        inner = arms.engine_scores
        def both(scoring, people): kept["scoring"] = scoring; return inner(scoring, people)
        with patch.object(arms, "engine_scores", both): return fit_arm(cohort, *arguments, **named)
    with patch.object(full, "_component", watched_component), patch.object(full, "_average_priors", watched_average), patch.object(arms, "fit_arm", watched_fit):
        kept["package"] = bench.by_the_package(draw, "full")
    return kept

def forms(kinds, at, mass, gains):
    """Weights over the solutions, by name."""
    every, old, typed, plain, fit = np.ones(mass.size, bool), np.isin(kinds, ("fitted", "one variance")), np.char.startswith(kinds, "typed"), np.char.startswith(kinds, "plain"), kinds == "fitted"
    def by(values, inside): return np.exp(np.where(inside, values, -np.inf) - logsumexp(values[inside]))
    def even(values, inside):
        names = np.unique(kinds[inside]); return sum(by(values, inside & (kinds == name)) for name in names) / names.size
    out = {"fitted": by(mass, fit & (at == 0.0)), "fitted_over": by(mass, fit), "two_bound": by(mass, old), "two_equal": even(mass, old), "typed_equal": even(mass, typed), "plain_equal": even(mass, plain),
           "typed_bound": by(mass, typed), "six_equal": even(mass, typed | fit)}
    for width, gain in zip(WIDTHS, gains):
        out |= {f"two_panel{width}": by(mass + gain, old), f"typed_panel{width}": by(mass + gain, typed), f"six_panel{width}": by(mass + gain, typed | fit)}
    out[f"typed_equal_panel{WIDTHS[-1]}"] = even(mass + gains[-1], typed); return out

def one(work):
    name, seed = work; began = time.time(); draw = bench.drawn(bench.SETTINGS[name], seed)
    def late(_signal, _frame): raise TimeoutError("no end after 2,400 s")
    signal.signal(signal.SIGALRM, late); signal.alarm(2400)
    try:
        kept = solutions(draw); signal.alarm(0); package, scoring = kept["package"], kept.get("scoring")
        if scoring is None or not kept["rows"]: return {"setting": name, "seed": seed, "note": f"no solutions: {package.get('note')}", "seconds": round(time.time() - began)}
        kinds, at, mass, elbo, noise, means, variance, precision = (np.array(values) for values in zip(*kept["rows"]))
        per_allele, rows = bench_codes() / np.asarray(scoring.signed_scales, float), np.asarray(scoring.store_rows); assert means.shape[1] == rows.size
        columns = bench.beyond_covariates(draw, draw.dosage[rows][:, :bench.TRAINED]) * np.sign(per_allele)[:, None]; columns /= np.linalg.norm(columns, axis=1)[:, None]; related = columns @ columns.T
        determined, gains = np.sqrt(np.minimum(variance * precision, 1.0)), np.zeros((len(WIDTHS), mass.size))
        for place, width in enumerate(WIDTHS):
            mask = (rows[:, None] // width) == (rows[None, :] // width)
            for index, a in enumerate(determined):
                joint = np.where(mask, related, 0.0) * a[:, None] * a; np.fill_diagonal(joint, 1.0 + 1e-10); gains[place, index] = -0.5 * np.linalg.slogdet(joint)[1]
        centred = (draw.dosage[:, bench.TRAINED:] - draw.dosage[:, :bench.TRAINED].mean(axis=1)[:, None]); true = draw.effects @ centred; x = centred[rows] * per_allele[:, None]
        scores, spreads = means @ x, variance @ x ** 2; is_sv = draw.is_sv[rows]; sv_true = draw.effects[draw.is_sv] @ centred[draw.is_sv]; sv_scores, sv_spreads = means[:, is_sv] @ x[is_sv], variance[:, is_sv] @ x[is_sv] ** 2
        r2 = lambda a, b: float(np.corrcoef(a, b)[0, 1] ** 2) if a.std() > 0 and b.std() > 0 else 0.0; judged = {}
        for form, weight in forms(kinds, at, mass, gains).items():
            score = weight @ scores; sd = np.sqrt(np.maximum(weight @ (spreads + scores ** 2) - score ** 2, 0.0)); part = weight @ sv_scores; part_sd = np.sqrt(np.maximum(weight @ (sv_spreads + sv_scores ** 2) - part ** 2, 0.0))
            judged[form] = [round(v, 4) for v in (r2(true, score), float(np.cov(true, score)[0, 1] / score.var(ddof=1)) if score.std() > 0 else 0.0, bench.stated(true, score, sd)[0], r2(sv_true, part), bench.stated(sv_true, part, part_sd)[0])]
        by_kind = {}
        for kind in dict.fromkeys(kinds.tolist()):
            mine = kinds == kind; w = np.exp(mass[mine] - logsumexp(mass[mine])); by_kind[kind] = [round(float(v), 3) for v in (logsumexp(mass[mine]), logsumexp(mass[mine] + gains[-1][mine]), elbo[mine].max(), at[mine] @ w, mine.sum(), r2(true, w @ scores[mine]))]
        return {"setting": name, "seed": seed, "certified": bool(package["converged"]), "package": [package.get("r2"), package.get("slope"), package.get("people_variance"), package.get("learned_variance")], "forms": judged, "kinds": by_kind, "classes": kept["classes"],
                "notes": kept["notes"][:6], "seconds": round(time.time() - began)}
    except Exception as error: signal.alarm(0); return {"setting": name, "seed": seed, "note": (repr(error) + traceback.format_exc()[-500:])[:800], "seconds": round(time.time() - began)}

def bench_codes():
    from sv_pgs.dosage_store import CODES_PER_DOSAGE
    return CODES_PER_DOSAGE

if __name__ == "__main__":
    work = [(name, seed) for seed in range(int(sys.argv[2]), int(sys.argv[3])) for name in sys.argv[4:]]; rows = []
    with multiprocessing.get_context("spawn").Pool(int(sys.argv[1]), maxtasksperchild=8) as pool:
        for row in pool.imap_unordered(one, work): rows.append(row); print("ROW", json.dumps(row), flush=True)
    print("without a result:", [(r["setting"], r["seed"], r["note"][:200]) for r in rows if "forms" not in r][:4])
    for name in sys.argv[4:]:
        mine = [r for r in rows if r["setting"] == name and "forms" in r]
        if len(mine) < 2: continue
        print(f"== {name}: {len(mine)} data sets, {sum(r['certified'] for r in mine)} certified, median {np.median([r['seconds'] for r in mine]):.0f} s; form | r2 | less the fitted prior alone (SE), worst | slope | coverage (difference, SE) | the SVs' part: r2 less (SE), coverage")
        base = np.array([r["forms"]["fitted"] for r in mine])
        for form in mine[0]["forms"]:
            v = np.array([r["forms"][form] for r in mine]); d = v - base; se = d.std(0, ddof=1) / len(mine) ** .5
            print(f"SUM {name} {form:20s} {v[:, 0].mean():.4f} | {d[:, 0].mean():+.4f} ({se[0]:.4f}) {d[:, 0].min():+.3f} | {np.median(v[:, 1]):.2f} | {v[:, 2].mean():.3f} ({d[:, 2].mean():+.3f}, {se[2]:.3f}) | {d[:, 3].mean():+.4f} ({se[3]:.4f}) {v[:, 4].mean():.3f}")
