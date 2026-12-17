"""How much each solution of a fit should count: by its bound at the fitted prior, or by its bound plus the determinant of the linked effects
with the prior averaged over a factor on all its variances; each with one weight per solution or one per solution and LD block.

python benchmarks/solution_weights.py PROCESSES SEEDS SETTING...   (SEEDS: 200-400, the last left out, or 1,4,15)

One fit per data set, whose solutions every form then weighs:
  fitted       the fitted prior, solutions weighed by their bound: what the package does
  level        the fitted prior over the factor, solutions and factors weighed by the bound
  fitted_term  the same with the determinant term added to the bound in the walk over the factor, among the solutions and in the average
  places       the fitted prior, a weight for each solution at each LD block, by the bound
  places_term  the prior over the factor as in fitted_term, and at each factor a weight for each solution at each LD block, by bound and term
The term is -1/2 log|I + A (R - I) A|, a_j^2 = min(v_j x_j'W x_j / noise, 1), R the columns' correlations in the metric W, covariates projected out."""
import json, multiprocessing, os, signal, sys, time, traceback
from unittest.mock import patch
import numpy as np
from scipy.special import logsumexp
sys.path.insert(0, os.getcwd())
from benchmarks import correctness as bench

FEW = bench.Setting("strong", 0.05, 0.2, 0.02)  # about 40 cases among 2,000 people
WEAK = [bench.Setting(ld, 1.0, h2) for ld, h2 in (("strong", 0.02), ("strong", 0.008), ("none", 0.02))]
SETTINGS = {**bench.SETTINGS, str(FEW): FEW, **{str(weak): weak for weak in WEAK}}
SECONDS = 3000

def half_log(joint):
    joint[np.diag_indices_from(joint)] = 1.0 + 1e-10
    return float(-np.log(np.diag(np.linalg.cholesky(joint))).sum())

def solutions(draw):
    from benchmarks.prior_study import arms
    from sv_pgs import full_data_fit as full, scale_mixture_ep as ep
    component, over, fit_arm, solve = full._component, full._over_variances, arms.fit_arm, full._FullDataMeanField._solve_models
    known, state, kept = {}, {"by_term": False, "reads": 0, "raw": None, "plain": None}, {"notes": [], "cost": {}, "off": {"columns": 0.0, "means": 0.0, "bound": 0.0}}

    def counted(self, *arguments):
        before = self.passes
        try: return solve(self, *arguments)
        finally: state["reads"] += self.passes - before

    def columns(oracle):
        """The members' columns in the metric of the trait, covariates projected out, and their squared lengths."""
        if oracle.sites[0] is None and state["plain"] is not None: return state["plain"]
        if state["raw"] is None: state["raw"] = np.asarray(full._transposed_times(oracle.gaussian.source, np.eye(oracle.sample_count)), float)
        sites = oracle.sites[0]; root = np.ones(oracle.sample_count) if sites is None else np.sqrt(np.asarray(sites.weights, float)); held = state["raw"] * root
        basis = np.linalg.svd(root[:, None] * np.asarray(oracle.gaussian.covariates, float), full_matrices=False); basis = basis[0][:, basis[1] > 1e-10 * basis[1][0]]
        held -= (held @ basis) @ basis.T; squares = np.einsum("ij,ij->i", held, held)
        off = float(np.abs(squares / np.asarray(oracle.group_squares[:, 0], float) - 1.0).max()); kept["off"]["columns"] = max(kept["off"]["columns"], off); assert off < 1e-6, f"other columns than the fit's: {off:.2g}"
        found = held[oracle.ties.group] * oracle.sign[:, None], squares[oracle.ties.group]
        if sites is None: state["plain"] = found
        return found

    def watched_component(oracle, model):
        point = component(oracle, model); held, squares = columns(oracle); variance = np.asarray(oracle.variance[:, model], float).copy()
        a = np.sqrt(np.minimum(variance * squares / oracle.noise[model], 1.0)) / np.sqrt(squares); unit = held * a[:, None]
        known[id(point.mean)] = {"point": point, "term": half_log(unit @ unit.T), "variance": variance, "shift": float(oracle.log_shift[model]), "a": a}
        return point._replace(elbo=point.elbo + known[id(point.mean)]["term"]) if state["by_term"] else point

    def divergences(main, given, one):
        """Of each effect's law in one solution from its prior."""
        prior, point = main.prior, one["point"]; shift, omega = (np.asarray(values, float)[:, None] for values in point.parts)
        nodes = np.exp((ep.log_scale(prior, given.coefficients) + one["shift"])[:, None] + np.asarray(prior.log_variance_grid, float)); within = nodes / (1.0 + nodes * omega)
        terms = ep.class_log_density(prior, given.coefficients)[prior.class_index] - 0.5 * np.log1p(nodes * omega) + 0.5 * shift ** 2 * within; total = logsumexp(terms, axis=1); share = np.exp(terms - total[:, None])
        mean = (share * shift * within).sum(axis=1); variance = (share * (within + (shift * within) ** 2)).sum(axis=1) - mean ** 2
        kept["off"]["means"] = max(kept["off"]["means"], float(np.abs(mean - point.mean).max() / max(np.abs(point.mean).max(), 1e-12)))
        return shift[:, 0] * mean - 0.5 * omega[:, 0] * (mean ** 2 + variance) - total

    def by_place(main, given, ones, place, with_term):
        """Weights [solutions, places] among solutions with the same prior, and the evidence of all of them over the highest one's."""
        values = [float(one["point"].elbo[0]) + (one["term"] if with_term else 0.0) for one in ones]; best = ones[int(np.argmax(values))]; noise, (held, squares) = best["point"].noise, state["plain"]
        losses = [divergences(main, given, one) for one in ones]; reference = losses[int(np.argmax(values))]; residual = np.asarray(best["point"].residual, float); weights, gain = np.zeros((len(ones), place.max() + 1)), 0.0
        far = np.zeros((len(ones), residual.size)); sums = np.zeros(len(ones))
        for b in range(place.max() + 1):
            mine = np.flatnonzero(place == b)
            if not mine.size: continue
            image = np.array([(one["point"].mean[mine] - best["point"].mean[mine]) @ held[mine] for one in ones])
            value = image @ residual / noise - 0.5 * np.einsum("ij,ij->i", image, image) / noise - np.array([(one["variance"][mine] - best["variance"][mine]) @ squares[mine] / (2.0 * noise) + (loss[mine] - reference[mine]).sum() for one, loss in zip(ones, losses)])
            far += image; sums += value + 0.5 * np.einsum("ij,ij->i", image, image) / noise
            if with_term: own = np.array([half_log((held[mine] @ held[mine].T) * one["a"][mine, None] * one["a"][mine]) for one in ones]); value = value + own - own[int(np.argmax(values))]
            apart = np.square(image[:, None] - image[None]).sum(axis=2) / noise; chosen = []
            for one in np.argsort(-value, kind="stable"):
                if all(apart[one, other] > 4.0 / main.draw_count for other in chosen): chosen.append(one)
            weights[chosen, b] = np.exp(value[chosen] - logsumexp(value[chosen])); gain += float(logsumexp(value[chosen]))
        # The places' evidence with their couplings is the bound of the whole solution, at the best one's noise.
        whole = sums - 0.5 * np.einsum("ij,ij->i", far, far) / noise; elbos = np.array([float(one["point"].elbo[0]) for one in ones]); kept["off"]["bound"] = max(kept["off"]["bound"], float(np.abs(whole - (elbos - elbos[int(np.argmax(values))])).max()))
        return weights, gain

    def everywhere(main, statistics, seed, given, sites, held, at, there):
        """The solutions at one factor, also those too far below the best as a whole to have been solved there."""
        found = list(there)
        for one in held:
            oracle = type(main)(main.gaussian, statistics, main.prior, main.draw_count, main.working_bytes, seed, main.noise.copy(), **main._siblings, start_mean=np.asarray(one["point"].mean)[:, None].copy(), sites=list(sites))
            oracle._cold_state(0); oracle.log_shift[0] = at
            if oracle._solved([given], [0]):
                point = full._component(oracle, 0)
                if all(main._move_square(point.mean - other["point"].mean, point.residual - other["point"].residual, 0) > 4.0 / main.draw_count for other in found): found.append(known[id(point.mean)])
            oracle._panel_grams.clear()
        return found

    def spent(name, before): kept["cost"][name] = state["reads"] - before[0], round(time.time() - before[1], 2)

    def watched_average(main, statistics, seed, mixture, models, peaks):
        assert list(models) == [0], models
        given, held, sites = peaks[0].given[0], list(peaks[0].held[0]), peaks[0].sites; spent("fit", (0, state["began"])); kept["forms"] = {}
        record = lambda name, rows: kept["forms"].__setitem__(name, rows)
        mass = np.array([float(point.elbo[0]) for point in held]); record("fitted", [(weight, 0.0, known[id(point.mean)]) for weight, point in zip(np.exp(mass - logsumexp(mass)), held)])
        for name, by_term in (("level", False), ("fitted_term", True)):
            before, state["by_term"] = (state["reads"], time.time()), by_term
            try: parts, refused = over(main, statistics, seed, 0, given, [point._replace(elbo=point.elbo + known[id(point.mean)]["term"]) if by_term else point for point in held], sites)
            finally: state["by_term"] = False
            kept["notes"] += [note[:120] for note in refused]; mass = np.array([part[0] for part in parts]); weight = np.exp(mass - logsumexp(mass)); spent(name, before)
            record(name, [(w, at, known[id(point.mean)]) for w, (_mass, at, point) in zip(weight, parts)])
        if main.sites[0] is None:
            place = kept["place"]; before = state["reads"], time.time(); ones = [known[id(point.mean)] for point in held]
            weights, _gain = by_place(main, given, ones, place, False); kept["placed"] = {"places": [(1.0, ones, weights)]}; spent("places", before); before = state["reads"], time.time(); levels = []
            for at in dict.fromkeys(part[1] for part in parts):
                mine = [(part[0], known[id(part[2].mean)]) for part in parts if part[1] == at]; top = max(value for value, _one in mine); there = [one for _value, one in mine]
                near = {id(one["point"].mean) for one in there}
                if at != 0.0: there = everywhere(main, statistics, seed, given, sites, [one for one in ones if id(one["point"].mean) not in near], at, there)
                best = max(float(one["point"].elbo[0]) + one["term"] for one in there); had = max(float(one["point"].elbo[0]) + one["term"] for _value, one in mine)
                weights, gain = by_place(main, given, there, place, True); levels.append((top + best - had + gain, there, weights))
            mass = np.array([level[0] for level in levels]); kept["placed"]["places_term"] = [(w, there, weights) for w, (_mass, there, weights) in zip(np.exp(mass - logsumexp(mass)), levels)]; spent("places_term", before); kept["modes"] = len(ones), len(levels)
        return mixture

    def watched_fit(cohort, *arguments, **named):
        inner = arms.engine_scores
        def both(scoring, people): kept["scoring"] = scoring; return inner(scoring, people)
        with patch.object(arms, "engine_scores", both): return fit_arm(cohort, *arguments, **named)

    members = np.flatnonzero(draw.dosage[:, :bench.TRAINED].std(axis=1) > 0.0); kept["place"] = members // bench.BLOCK
    with patch.object(full, "_component", watched_component), patch.object(full, "_average_priors", watched_average), patch.object(arms, "fit_arm", watched_fit), patch.object(full._FullDataMeanField, "_solve_models", counted):
        state["began"] = time.time(); kept["package"] = bench.by_the_package(draw, "full")
    return kept

def judged(draw, kept):
    from sv_pgs.dosage_store import CODES_PER_DOSAGE
    scoring = kept["scoring"]; per_allele, rows = CODES_PER_DOSAGE / np.asarray(scoring.signed_scales, float), np.asarray(scoring.store_rows); assert np.array_equal(rows // bench.BLOCK, kept["place"]), "the places are other records'"
    centred = draw.dosage[:, bench.TRAINED:] - draw.dosage[:, :bench.TRAINED].mean(axis=1)[:, None]; true = draw.effects @ centred; x = centred[rows] * per_allele[:, None]; is_sv = draw.is_sv[rows]; sv_true = draw.effects[draw.is_sv] @ centred[draw.is_sv]
    r2 = lambda a, b: float(np.corrcoef(a, b)[0, 1] ** 2) if a.std() > 0 and b.std() > 0 else 0.0; out = {}
    def told(score, square, sv_score):
        deviation = np.sqrt(np.maximum(square - score ** 2, 0.0)); slope = float(np.cov(true, score)[0, 1] / score.var(ddof=1)) if score.std() > 0 else 0.0
        return [round(float(value), 5) for value in (r2(true, score), slope, bench.stated(true, score, deviation)[0], r2(sv_true, sv_score))]
    for name, parts in kept["forms"].items():
        weight = np.array([part[0] for part in parts]); means = np.array([part[2]["point"].mean for part in parts]); variance = np.array([part[2]["variance"] for part in parts]); scores = means @ x
        out[name] = told(weight @ scores, weight @ (variance @ x ** 2 + scores ** 2), weight @ (means[:, is_sv] @ x[is_sv]))
    for name, levels in kept.get("placed", {}).items():
        score, square, sv_score = 0.0, 0.0, 0.0
        for share, ones, weights in levels:
            means = np.array([one["point"].mean for one in ones]); variance = np.array([one["variance"] for one in ones]); each = weights[:, kept["place"]]; here, spread = (each * means).sum(axis=0) @ x, (each * variance).sum(axis=0) @ x ** 2
            for b in range(weights.shape[1]):
                mine = kept["place"] == b; parts = means[:, mine] @ x[mine]; spread = spread + weights[:, b] @ parts ** 2 - (weights[:, b] @ parts) ** 2
            score, square, sv_score = score + share * here, square + share * (spread + here ** 2), sv_score + share * ((each * means).sum(axis=0)[is_sv] @ x[is_sv])
        out[name] = told(score, square, sv_score)
    return out

def one(work):
    name, seed = work; began = time.time(); setting = SETTINGS[name]; row = {"setting": name, "seed": seed}
    if name == str(FEW): bench.TRAINED, bench.SCORED = 2000, 2000
    def late(_signal, _frame): raise TimeoutError(f"no end after {SECONDS} s")
    signal.signal(signal.SIGALRM, late); signal.alarm(SECONDS)
    try:
        draw = bench.drawn(setting, seed); kept = solutions(draw); package = kept["package"]; row |= {"certified": bool(package["converged"]), "package": [package.get("r2"), package.get("people_variance"), package.get("learned_variance")]}
        if setting.cases: row["cases"] = int(draw.trait[:bench.TRAINED].sum())
        if kept.get("scoring") is None or "forms" not in kept: return row | {"note": f"no solutions: {package.get('note')}", "seconds": round(time.time() - began)}
        averaged = {form: [round(float(sum(w * at for w, at, _one in parts)), 3), len(parts), round(float(sum(w * one["term"] for w, _at, one in parts)), 3)] for form, parts in kept["forms"].items()}
        return row | {"forms": judged(draw, kept), "averaged": averaged, "modes": kept.get("modes"), "cost": kept["cost"], "off": kept["off"], "notes": kept["notes"][:4], "seconds": round(time.time() - began)}
    except Exception as error: return row | {"note": (repr(error) + traceback.format_exc()[-700:])[:1000], "seconds": round(time.time() - began)}
    finally: signal.alarm(0)

if __name__ == "__main__":
    seeds = range(*map(int, sys.argv[2].split("-"))) if "-" in sys.argv[2] else [int(seed) for seed in sys.argv[2].split(",")]
    with multiprocessing.get_context("spawn").Pool(int(sys.argv[1]), maxtasksperchild=8) as pool:
        for row in pool.imap_unordered(one, [(name, seed) for seed in seeds for name in sys.argv[3:]]): print("ROW", json.dumps(row), flush=True)
