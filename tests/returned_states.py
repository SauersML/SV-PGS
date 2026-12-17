"""How much is missing at the state a whole fit returns: a measurement, not a test. Its result is what it prints."""
import contextlib, io, re, time
import numpy as np
from sv_pgs import fit_model
from sv_pgs.artifact import predict
from sv_pgs.config import TraitType
from sv_pgs.dosage_store import DosageStore
from sv_pgs.full_data_fit import _FullDataMeanField, _times
from tests.budgets import cpu_budget
from tests.stage0_support import mosaic_codes
from tests.stores import made_up_trait, trait_request, write_store

seen, plain = [], _FullDataMeanField.restore_best


def matrix(one, model, image, gram):
    """(what is left by the whole matrix in nats, its least curvature, how many directions curve up, the least one's direction)."""
    noise = float(one.noise[model]); omega, _tau, live = one._sites(model); root = np.sqrt(np.where(live, one.variance[:, model], 0.0)); carried = one.residual[model]
    fields = image.T @ carried if carried.shape[0] == image.shape[0] else carried[one.ties.group] * one.sign
    gradient = np.where(live, fields / noise + omega * one.mean[:, model] - one.shift[:, model], 0.0)
    scaled = root[:, None] * (gram / noise) * root[None, :]; scaled[np.diag_indices_from(scaled)] += 1.0 - omega * root**2
    values, vectors = np.linalg.eigh(scaled); parts = vectors.T @ (root * gradient)
    return 0.5 * float(np.sum(parts**2 / np.maximum(np.abs(values), 1e-9))), float(values[0]), int((values <= 0).sum()), root * vectors[:, 0]


def restored(self, hyperparameters, tolerance):
    chosen, back = plain(self, hyperparameters, tolerance)
    for model in range(self.model_count):
        state, passes, last, draws = self._state(model), self.model_passes.copy(), self._last_pass.copy(), self.draw_count
        tol, end = 0.5 / draws, float(self.elbo[model]); stated = (float(self.mean_move[model]) / 2 + float(self.noise_gain[model])) / tol
        image = self._image(np.eye(self.mean.shape[0]), model); left, lowest, negative, _direction = matrix(self, model, image, image.T @ image)
        def predictor(): return np.asarray(_times(self.gaussian.source, self._group_values(self.mean[:, model])[:, None]))[:, 0]
        before, pushed = predictor(), 0
        self._last_pass[:], self.draw_count = 10**9, draws * 100_000
        while True:
            (refusal,) = self._solve_models([model], [chosen[model]] if len(chosen) == 1 else list(chosen), [None])
            if self.sites[model] is not None: image = self._image(np.eye(self.mean.shape[0]), model)
            _left, final, _negative, direction = matrix(self, model, image, image.T @ image)
            if refusal is not None or final > 0 or pushed == 5: break
            # The end is a saddle: on along the direction in which the ELBO curves up.
            pushed += 1; step = direction * np.sqrt(2 * tol / max(-final, 1e-9)); self.mean[:, model] += step; self.residual[model] = self._residual_of(model); self._swept = None
        sweeps = int(self.model_passes[model] - passes[model]); top = float(self.elbo[model]); move = predictor() - before
        self._swept = None; self._restore_state(state, model); self.model_passes[:], self._last_pass[:], self.draw_count = passes, last, draws
        seen.append((bool(back[model]), type(self).__name__, (top - end) / tol, stated, left / tol, lowest, negative, sweeps, pushed, final, float(np.std(move) / np.std(before)), "" if refusal is None else str(refusal)[:80]))
    return chosen, back


def measure(root, cohorts, minutes=13.0):
    people, records, stop, out = 2500, 3000, time.time() + 60 * minutes, []
    _FullDataMeanField.restore_best = restored
    for cohort in cohorts:
        generator = np.random.default_rng(300 + cohort); codes = mosaic_codes(generator, people, records); place = root / str(cohort)
        write_store(place / "store", [{"chr21": np.rint(codes / 127.0 * 1000.0).astype(np.int64)}])
        store = DosageStore.open(place / "store"); dosage = store.read_codes(0, records).astype(np.float32).T / 127.0
        covariate, trait, genetic = made_up_trait(generator, dosage); del dosage, codes
        training = np.arange(people) < 2000
        for kind, share in ((TraitType.BINARY, 0.7), (TraitType.QUANTITATIVE, None), (TraitType.BINARY, 0.95)):
            if time.time() > stop: return out + ["RETURNED stopped for time"]
            target = trait if share is None else (trait > np.quantile(trait, share)).astype(float); log, started, r2 = io.StringIO(), time.time(), ""; del seen[:]
            try:
                with contextlib.redirect_stderr(log):
                    model = fit_model.fit(trait_request(store, covariate, target, training, place / f"{kind.value}{share}", budget=cpu_budget(3 << 30, 1), trait_types=(kind,)))
                y = predict(model, store, np.arange(people), covariate[:, None], cpu_budget()).linear_predictor[:, 0]; r2 = f"{np.corrcoef(y[~training], genetic[~training])[0, 1] ** 2:.5f}"
            except Exception as error: r2 = f"{type(error).__name__}: {error}"[:200]
            solves = re.findall(r"mean-field solve: model \d+ solved after (\d+) sweeps", log.getvalue())
            for row in seen or [("no state",)]:
                out.append("RETURNED\t" + "\t".join([str(cohort), "quantitative" if share is None else f"yes/no {1 - share:.0%}", r2, str(len(solves)), str(sum(map(int, solves))), *(f"{cell:.4g}" if isinstance(cell, float) else str(cell) for cell in row), f"{time.time() - started:.0f}"]))
    return out
