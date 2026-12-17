"""The candidate against the fitted prior alone: the fitted prior and five fixed shapes, each averaged over a factor on all its variances, where every
finished solution is weighed by its bound plus the whole determinant of the linked effects.

candidate.py PROCESSES FIRST_SEED END_SEED SETTING...: ``by_term`` weighs so in the walk over the factor, among the modes and in the average; ``by_bound``
walks by the bound and adds the determinant only to the last weights. Reads and seconds are counted for the fit, and for the average of each."""
import json, multiprocessing, os, signal, sys, time, traceback
from unittest.mock import patch
import numpy as np
from scipy.special import logsumexp
sys.path.insert(0, os.getcwd())
from benchmarks import correctness as bench

SHARES = np.array([3, 10, 25, 60, 192]) / 192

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

WIDTH = 600  # every record: the whole determinant

def solutions(draw):
    from benchmarks.prior_study import arms
    from sv_pgs import full_data_fit as full, scale_mixture_ep as ep
    component, over, fit_arm, solve = full._component, full._over_variances, arms.fit_arm, full._FullDataMeanField._solve_models
    held_terms, state, kept = {}, {"by_term": False, "reads": 0, "unit": None}, {"rows": [], "notes": [], "cost": {}}
    def counted(self, *arguments):
        before = self.passes
        try: return solve(self, *arguments)
        finally: state["reads"] += self.passes - before
    def term(oracle, model):
        """-1/2 log|I + A (R - I) A| over panels of the members, a_j^2 = min(v_j x_j'x_j / noise, 1), covariates projected out."""
        if state["unit"] is None:
            columns = full._transposed_times(oracle.gaussian.source, np.eye(oracle.sample_count)); basis = np.linalg.qr(np.asarray(oracle.gaussian.covariates, float))[0]; columns -= (columns @ basis) @ basis.T
            squares = np.einsum("ij,ij->i", columns, columns); assert np.abs(squares / np.asarray(oracle.group_squares[:, model]) - 1.0).max() < 1e-6
            unit = (columns / np.sqrt(squares)[:, None])[oracle.ties.group] * oracle.sign[:, None]; related = unit @ unit.T; place = np.arange(unit.shape[0]) // WIDTH
            state["unit"] = np.where(place[:, None] == place[None, :], related, 0.0)
        a = np.sqrt(np.minimum(oracle.variance[:, model] * oracle.member_squares[:, model] / oracle.noise[model], 1.0)); joint = state["unit"] * a[:, None] * a; joint[np.diag_indices_from(joint)] = 1.0 + 1e-10
        return float(-np.log(np.diag(np.linalg.cholesky(joint))).sum())
    def watched_component(oracle, model):
        point = component(oracle, model); more = term(oracle, model); held_terms[id(point.mean)] = point, more, oracle.variance[:, model].copy()
        return point._replace(elbo=point.elbo + more) if state["by_term"] else point
    def watched_average(main, statistics, seed, mixture, models, peaks):
        assert list(models) == [0], models
        fitted, peaks = peaks[0].given[0], [peaks[0]]; kept["cost"]["fit"] = state["reads"], round(time.time() - state["began"], 2)
        kept["classes"] = [round(float(v), 3) for v in logsumexp(ep.class_log_density(main.prior, fitted.coefficients) + np.asarray(main.prior.log_variance_grid, float), axis=1)], np.bincount(main.prior.class_index).tolist()
        before = state["reads"], time.time()
        for share in SHARES:
            name = f"typed {share:.3f}"
            try:
                given, held = shaped(ep, main.prior, fitted, share, True), []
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
        kept["cost"]["shapes"] = state["reads"] - before[0], round(time.time() - before[1], 2)
        for by_term in (False, True):
            before, state["by_term"] = (state["reads"], time.time()), by_term
            for peak in peaks:
                held = [point._replace(elbo=point.elbo + held_terms[id(point.mean)][1]) for point in peak.held[0]] if by_term else peak.held[0]
                try: parts, refused = over(main, statistics, seed, 0, peak.given[0], held, peak.sites)
                except (ArithmeticError, ValueError, np.linalg.LinAlgError) as error: kept["notes"].append(f"{peak.name}, walk {by_term}: {error!r}"[:200]); parts, refused = [(float(p.elbo[0]) - full._penalty(main.prior, peak.given[0]), 0.0, p) for p in held], []
                kept["notes"] += [note[:120] for note in refused]
                kept["rows"] += [(by_term, peak.name, at, float(mass), held_terms[id(point.mean)][1], point.mean, held_terms[id(point.mean)][2]) for mass, at, point in parts]
            state["by_term"] = False; kept["cost"]["by_term" if by_term else "by_bound"] = state["reads"] - before[0], round(time.time() - before[1], 2)
        kept["related"] = state["unit"]; return mixture
    def watched_fit(cohort, *arguments, **named):
        inner = arms.engine_scores
        def both(scoring, people): kept["scoring"] = scoring; return inner(scoring, people)
        with patch.object(arms, "engine_scores", both): return fit_arm(cohort, *arguments, **named)
    with patch.object(full, "_component", watched_component), patch.object(full, "_average_priors", watched_average), patch.object(arms, "fit_arm", watched_fit), patch.object(full._FullDataMeanField, "_solve_models", counted):
        state["began"] = time.time(); kept["package"] = bench.by_the_package(draw, "full")
    return kept

def forms(by_term, kinds, at, mass, terms):
    """Weights over the solutions, by name."""
    fit, bound = kinds == "fitted", ~by_term
    def by(values, inside): return np.exp(np.where(inside, values, -np.inf) - logsumexp(values[inside]))
    return {"fitted": by(mass, bound & fit & (at == 0.0)), "by_term": by(mass, by_term), "by_bound": by(mass + terms, bound), "no_term": by(mass, bound), "fitted_term": by(mass, by_term & fit)}

def one(work):
    name, seed = work; began = time.time(); draw = bench.drawn(bench.SETTINGS[name], seed)
    def late(_signal, _frame): raise TimeoutError("no end after 2,400 s")
    signal.signal(signal.SIGALRM, late); signal.alarm(2400)
    try:
        kept = solutions(draw); signal.alarm(0); package, scoring = kept["package"], kept.get("scoring")
        if scoring is None or not kept["rows"]: return {"setting": name, "seed": seed, "note": f"no solutions: {package.get('note')}", "seconds": round(time.time() - began)}
        by_term, kinds, at, mass, terms, means, variance = (np.array(values) for values in zip(*kept["rows"])); per_allele, rows = bench_codes() / np.asarray(scoring.signed_scales, float), np.asarray(scoring.store_rows); assert means.shape[1] == rows.size
        columns = bench.beyond_covariates(draw, draw.dosage[rows][:, :bench.TRAINED]) * np.sign(per_allele)[:, None]; columns /= np.linalg.norm(columns, axis=1)[:, None]; place = np.arange(rows.size) // WIDTH
        off = float(np.abs(np.where(place[:, None] == place[None, :], columns @ columns.T, 0.0) - kept["related"]).max())
        centred = (draw.dosage[:, bench.TRAINED:] - draw.dosage[:, :bench.TRAINED].mean(axis=1)[:, None]); true = draw.effects @ centred; x = centred[rows] * per_allele[:, None]
        scores, spreads = means @ x, variance @ x ** 2; is_sv = draw.is_sv[rows]; sv_true = draw.effects[draw.is_sv] @ centred[draw.is_sv]; sv_scores, sv_spreads = means[:, is_sv] @ x[is_sv], variance[:, is_sv] @ x[is_sv] ** 2
        r2 = lambda a, b: float(np.corrcoef(a, b)[0, 1] ** 2) if a.std() > 0 and b.std() > 0 else 0.0; judged = {}
        for form, weight in forms(by_term, kinds, at, mass, terms).items():
            score = weight @ scores; sd = np.sqrt(np.maximum(weight @ (spreads + scores ** 2) - score ** 2, 0.0)); part = weight @ sv_scores; part_sd = np.sqrt(np.maximum(weight @ (sv_spreads + sv_scores ** 2) - part ** 2, 0.0))
            judged[form] = [round(v, 4) for v in (r2(true, score), float(np.cov(true, score)[0, 1] / score.var(ddof=1)) if score.std() > 0 else 0.0, bench.stated(true, score, sd)[0], r2(sv_true, part), bench.stated(sv_true, part, part_sd)[0])]
        by_kind = {}
        for kind in dict.fromkeys(kinds.tolist()):
            mine = by_term & (kinds == kind); w = np.exp(mass[mine] - logsumexp(mass[mine])); by_kind[kind] = [round(float(v), 3) for v in (logsumexp(mass[mine]), terms[mine] @ w, at[mine] @ w, mine.sum(), r2(true, w @ scores[mine]))]
        return {"setting": name, "seed": seed, "certified": bool(package["converged"]), "package": [package.get("r2"), package.get("slope"), package.get("people_variance"), package.get("learned_variance")], "forms": judged, "kinds": by_kind, "classes": kept["classes"], "cost": kept["cost"],
                "related_off": off, "notes": kept["notes"][:6], "seconds": round(time.time() - began)}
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
