"""fit_ends.py : where the package's empirical Bayes ends, and a start beside the true prior. Used by ladder.py.

``measured``    the package's outer loop; at every end it prints the bound and V, the whole criterion with the penalty and its determinants.
``near_truth``  the annotated fit begins at the package's nearest place to the true prior: each class's true density in bells of width 1 on the
                package's lattice, the records' true log scales by least squares on the package's own design, finite penalty weights."""
import json
import numpy as np
from sv_pgs import scale_mixture_ep as engine

FLOOR = 1e-15          # the study's own floor for a start's density


def measured(production, say, ends):
    def run(prior, starts, oracle, working_bytes, tolerance, *rest):
        fits = production(prior, starts, oracle, working_bytes, tolerance, *rest); place = fits[0].hyperparameters; end = {"annotated": bool(prior.annotation_groups), "certified": bool(fits[0].certified), "steps": int(fits[0].iterations)}
        end["bound"] = float(np.asarray(oracle.elbo)[0]) if getattr(oracle, "elbo", None) is not None else None
        end["noise"] = float(np.asarray(oracle.noise)[0])
        try:
            (point,) = oracle([place])
            if point is None: end["V"] = "no fixed point"
            else:
                c = engine.curvature_correction(prior, place.coefficients, point.cavity, point.posterior, working_bytes, tolerance); s = engine._outer_state(prior, place, point, c, working_bytes, tolerance)
                end |= {"V": None} if s is None else {"V": float(s.value+s.offset), "V error": float(s.error), "decrement": float(s.decrement)}
            end["bound after"] = float(np.asarray(oracle.elbo)[0])
        except (FloatingPointError, np.linalg.LinAlgError) as error: end["V"] = f"none: {error}"
        if hasattr(getattr(oracle, "_solve_starts", None), "close"): oracle._solve_starts.close()          # as the package leaves them
        end["weights at infinity"] = [b.name for b, w in zip(prior.smoothing_blocks, place.log_smoothing) if w == np.inf]
        ends.append(end); say("end of the outer loop", json.dumps(end)); return fits
    return run


def near_truth(truth, table_class, codes_per_dosage, seen, say):
    """In place of ``embed_hyperparameters``; ``seen["statistics"]`` holds the fit's records and column scales."""
    def start(base, prior, hyperparameters):
        rows, scales = np.asarray(seen["statistics"].active_rows, np.int64), np.asarray(seen["statistics"].scales, float); cls = np.asarray(prior.class_index, np.int64); assert rows.size == scales.size == cls.size, (rows.size, scales.size, cls.size)
        target = 2*np.log(scales/codes_per_dosage)+truth["log_scale"][rows]-prior.log_variance_offset; k, design = prior.class_count, np.asarray(prior.scale_design)
        fitted = np.linalg.lstsq(np.column_stack([np.eye(k)[cls], design]), target, rcond=None)[0]; level, theta = fitted[:k], fitted[k:]; left = target-level[cls]-design @ theta
        grid = np.asarray(prior.log_variance_grid); first = np.unique(cls, return_index=True)[1]; density = np.empty((k, grid.size))
        for c in range(k):
            centres = np.clip(np.asarray(truth["nodes"])+level[c]-.5, grid[0], grid[-1]); bells = np.exp(-.5*np.square(grid-centres[:, None])); density[c] = truth["weights"][table_class[rows[first[c]]]] @ (bells/bells.sum(1, keepdims=True))
        logs = np.log(np.maximum(density, FLOOR)); pooled = logs.mean(0); basis = prior.coefficient_map[:prior.grid_size, :prior.pooled_size]
        head = np.concatenate([basis.T @ pooled]+([basis.T @ (row-pooled) for row in logs] if k > 1 else [])); size = prior.coefficient_size-prior.scale_size; assert head.size == size, (head.size, size)
        x = np.concatenate([head, np.linalg.lstsq(prior.coefficient_map[prior.density_size:, size:], theta, rcond=None)[0]]); weights = []
        for block in prior.smoothing_blocks:
            r = block.factor @ x[block.coordinates]; q = float(r @ r); weights.append(np.log(np.linalg.matrix_rank(block.factor)/q) if q > 1e-12 else np.inf)
        got = np.exp(engine.class_log_density(prior, x)); true_mean, mean = (truth["weights"] @ np.exp(truth["nodes"]))[table_class[rows]]*np.exp(target), (got @ np.exp(grid))[cls]*np.exp(design @ theta)
        say("start beside the true prior", json.dumps({"scales explained": 1-float(np.var(left)/np.var(target)), "mean variance over the true one": float((mean*np.exp(prior.log_variance_offset)).sum()/(true_mean*np.exp(prior.log_variance_offset)).sum()), "log weights": {b.name: round(float(w), 2) for b, w in zip(prior.smoothing_blocks, weights)}}))
        return engine.MixtureHyperparameters(coefficients=x, log_smoothing=np.array(weights, float))
    return start
