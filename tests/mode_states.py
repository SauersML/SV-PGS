"""How much is missing at every state a whole fit solves, in the search and among the modes, and what the modes' share of it does to the scores.
A measurement, not a test. Its result is what it prints."""
import contextlib, io, time
import numpy as np
from sv_pgs import band_solve, fit_model, full_data_fit
from sv_pgs.artifact import predict
from sv_pgs.config import TraitType
from sv_pgs.dosage_store import DosageStore
from sv_pgs.full_data_fit import MemberSplit, _FullDataMeanField, _GramMeanField, _times
from tests.budgets import cpu_budget
from tests.stage0_support import mosaic_codes
from tests.stores import made_up_trait, trait_request, write_store

real, solved_plainly, mixture_plainly = band_solve.inverse_form, _FullDataMeanField._solved, full_data_fit._mode_mixture
seen, now = [], dict(modes=False, tight=False, inside=False, measure=True, tol=1.0)


def check(one, joint, relative=0.1):
    """(what is left of the ELBO in the means, and in the noise too where ``joint``; the step there in both; the solver's products; directions in which the ELBO curves up) after a sweep."""
    one._fetch_moments(); noise, mean, variance, third, fourth = float(one.noise[0]), one.mean[:, 0], one.variance[:, 0], one.third[:, 0], one.fourth[:, 0]
    omega, tau, live = one._sites(0); seen = []; split = MemberSplit(one.ties, tau); inverse = np.where(live, 1.0 / np.where(live, variance, 1.0), 0.0)
    assert one.ties.group_count == mean.shape[0], "tied members"
    fields = one._group_back(one._residual_of(0)[:, None], 0)[one.ties.group, 0] * one.sign / noise
    gradient = np.where(live, fields + omega * mean - one.shift[:, 0], 0.0); columns = gradient[:, None]
    if joint: columns = np.column_stack([gradient, np.where(live, fields - 0.5 * omega * third * inverse, 0.0)])
    def recorded(product, solve, right, tolerance):
        def product_too(values):
            image = product(values); seen.append((values, image)); return image
        return real(product_too, solve, right, tolerance)
    full_data_fit.inverse_form = recorded
    try: one._inverse_form(columns, split, omega, noise, 0, (one.models, one.root), relative)
    finally: full_data_fit.inverse_form = real
    grouped = one.ties.sums(split.weight, columns); basis, images = (np.hstack(part) for part in zip(*seen)); form = basis.T @ images; pull = basis.T @ grouped[:, 0]
    if joint:
        # The log noise as one more direction: its own curvature and gradient, and what couples it to the means.
        spread = float(one.residual[0] @ one.residual[0] + omega @ variance * noise) / noise; free = float(one.residual_dimension[0])
        own = 0.5 * (spread - 0.5 * float(np.sum(np.square(omega) * (fourth - np.square(variance) - np.square(third) * inverse)))); unit = np.sqrt(0.5 * free); across = basis.T @ grouped[:, 1] / unit
        form = np.block([[form, across[:, None]], [across[None, :], np.array([[own / unit**2]])]]); pull = np.append(pull, 0.5 * (spread - free) / unit)
    values, vectors = np.linalg.eigh(0.5 * (form + form.T)); parts = vectors.T @ pull; down = values <= 0.0
    # Newton's step; along a direction the ELBO curves up in, by the size of that curvature, and at least as far as promises the tolerance.
    size = np.maximum(np.abs(values), 1e-12); length = parts / size
    length = vectors @ np.where(down & (np.abs(length) < np.sqrt(2 * tol / size)), np.where(parts < 0, -1.0, 1.0) * np.sqrt(2 * tol / size), length)
    louder = float(length[-1] / unit) if joint else 0.0
    return (np.inf if down.any() else 0.5 * float(np.sum(parts**2 / size))), (split.weight * (basis @ length[:basis.shape[1]])[one.ties.group], louder), len(seen), int(down.sum()), float(values[0])


def solved(self, hyperparameters, solving):
    done = solved_plainly(self, hyperparameters, solving)
    if now["inside"] or not now["measure"]: return done
    for model in done:
        assert self.model_count == 1
        state, passes, last, draws, need, calls = self._state(model), self.model_passes.copy(), self._last_pass.copy(), self.draw_count, self._cold_need.copy(), self._cold_calls.copy()
        global tol; tol = 0.5 / draws; known = self.sites[model] is not None
        end, stated = float(self.elbo[model]), (float(self.mean_move[model]) / 2 + float(self.noise_gain[model])) / tol
        try: left, _step, products, _down, least = (np.nan, None, 0, 0, np.nan) if isinstance(self, _GramMeanField) else check(self, not known)
        except Exception as error: left, products, least = np.nan, 0, np.nan; seen.append(("note", f"{type(error).__name__}: {error}"[:150]))
        def predictor(): return np.asarray(_times(self.gaussian.source, self._group_values(self.mean[:, model])[:, None]))[:, 0]
        before = predictor(); self._last_pass[:], self.draw_count, now["inside"] = 10**9, draws * 100_000, True
        try: (refusal,) = self._solve_models([model], list(hyperparameters), [None])
        finally: now["inside"] = False
        sweeps = int(self.model_passes[model] - passes[model]); top = float(self.elbo[model]); move = predictor() - before
        self._swept = None; self._restore_state(state, model); self.model_passes[:], self._last_pass[:], self.draw_count, self._cold_need[:], self._cold_calls[:] = passes, last, draws, need, calls
        seen.append((("mode" if now["modes"] else "search") + (", gram" if isinstance(self, _GramMeanField) else ""), (top - end) / tol, stated, left / tol, products, least, sweeps, float(np.std(move) / max(np.std(before), 1e-300)), refusal is not None))
    return done


def tighter(plainly):
    def solve_models(self, models, hyperparameters, budgets):
        if not (now["modes"] and now["tight"]) or now["inside"]: return plainly(self, models, hyperparameters, budgets)
        draws, self.draw_count, now["inside"] = self.draw_count, self.draw_count * 100, True
        try: return plainly(self, models, hyperparameters, budgets)
        finally: self.draw_count, now["inside"] = draws, False
    return solve_models


def mode_mixture(*arguments, **named):
    now["modes"] = True
    try: return mixture_plainly(*arguments, **named)
    finally: now["modes"] = False


def measure(root, cohorts, minutes):
    people, records, stop, out = 2500, 3000, time.time() + 60 * minutes, []
    _FullDataMeanField._solved, full_data_fit._mode_mixture = solved, mode_mixture
    for kind in (_FullDataMeanField, _GramMeanField): kind._solve_models = tighter(kind._solve_models)
    for cohort in cohorts:
        generator = np.random.default_rng(300 + cohort); codes = mosaic_codes(generator, people, records); place = root / str(cohort)
        write_store(place / "store", [{"chr21": np.rint(codes / 127.0 * 1000.0).astype(np.int64)}])
        store = DosageStore.open(place / "store"); dosage = store.read_codes(0, records).astype(np.float32).T / 127.0
        covariate, trait, genetic = made_up_trait(generator, dosage); del dosage, codes
        training = np.arange(people) < 2000
        for kind, share in ((TraitType.BINARY, 0.7), (TraitType.QUANTITATIVE, None), (TraitType.BINARY, 0.95)):
            name, first = "quantitative" if share is None else f"yes/no {1 - share:.0%}", None; target = trait if share is None else (trait > np.quantile(trait, share)).astype(float)
            for way in ("plain", "measured", "modes tight"):
                if time.time() > stop: return out + ["STATES stopped for time"]
                now.update(measure=way == "measured", tight=way == "modes tight", modes=False); del seen[:]; started = time.time()
                try:
                    with contextlib.redirect_stderr(io.StringIO()):
                        model = fit_model.fit(trait_request(store, covariate, target, training, place / f"{kind.value}{share}{way}", budget=cpu_budget(3 << 30, 1), trait_types=(kind,)))
                    y = predict(model, store, np.arange(people), covariate[:, None], cpu_budget()).linear_predictor[:, 0][~training]
                except Exception as error: out.append(f"FIT\t{cohort}\t{name}\t{way}\t{type(error).__name__}: {error}"[:300]); continue
                first = y if first is None else first
                out.append(f"FIT\t{cohort}\t{name}\t{way}\t{np.corrcoef(y, genetic[~training])[0, 1] ** 2:.5f}\t{np.std(y - first) / np.std(first):.2e}\t{np.abs(y - first).max() / np.std(first):.2e}\t{time.time() - started:.0f}")
                out.extend("STATE\t" + "\t".join([str(cohort), name, *(f"{cell:.4g}" if isinstance(cell, float) else str(cell) for cell in row)]) for row in seen)
    return out
