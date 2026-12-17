"""What a census of 24 regions of benchmarks/evolve.py at strength 5 finds, imitated many times: one site at a time with the very genes and
elements of seeds 0 to 23 and of seeds 24 to 47, their costs and effects, and the history; no linkage. Class by class, with the chance of what was
measured in seeds 0 to 23.

    python -m benchmarks.evolved_law NEW CENSUS WORKERS BURN_IN TASKS EACH

TASKS runs with EACH censuses of either set; NEW neutral mutations arise in each generation, and CENSUS in each census, 1004 being as many as in
24 regions of 2 Mb.
"""
import csv, json, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from benchmarks import evolve as e
NEW, CENSUS, WORKERS, BURN_IN, TASKS, EACH = (int(v) for v in sys.argv[1:7])
SETS = {"seeds 0 to 23": range(24), "seeds 24 to 47": range(24, 48)}
e.STRENGTHS, e.PLACE_VARIANCE = {s: 5.0 for s in SETS}, {s: 4.3e-5 for s in SETS}
MEASURED = np.array([2.027, 1.025, .8603, .2004, .1973, .1362, .02301, .01152, -.913, -.1217, .001846])  # seeds 0 to 23, results/evolved_traits/shape.tsv
NAMES = [".07-.2 %", ".2-.5 %", ".5-1 %", "1-2 %", "2-5 %", "5-10 %", "10-20 %", "20-50 %", "power", "curvature", "1/a"]
N0, GENES, WORK = 7310, e.EXONS * e.EXON / e.GENE_SPACING, e.REGULATORY_SHARE + e.EXONS * e.EXON / e.GENE_SPACING
MEDIAN, SIGMA, BP = np.array([e.GENE_HARM[0], e.REGULATORY_HARM[0]]), np.array([e.GENE_HARM[1], e.REGULATORY_HARM[1]]), np.array([GENES, e.REGULATORY_SHARE])
A, B = e.DAMAGE; LETTER = A * (A + 1) / ((A + B) * (A + B + 1)); INDEL = np.array([1, 1 / 3])
UNIT = MEDIAN / e.REGULATORY_HARM[0] * np.exp(SIGMA**2 / 2)   # mean of a unit's squared effect, times PLACE_VARIANCE / target
KIND = np.stack([(1 - e.INDEL_SHARE) * LETTER * np.ones(2), e.INDEL_SHARE * INDEL])  # [letter or indel, gene or regulatory]: mean squared damage
TRAITS = list(e.TRAITS.values()); EDGES = np.array(e.SHAPE_EDGES); W = e.WIDTH / e.SPAN
LABELS = [("neutral",)] + [("all", s, j) for s in SETS for j in range(EACH)]
RATE = np.array([CENSUS if l[0] == "all" else NEW for l in LABELS])
def places(strength):
    """Every element of the regions: its length, whether it is a gene's, and its unit's cost and three effects."""
    e.stretch, found = lambda *_: SimpleNamespace(rate=np.zeros(1), position=np.array([0, e.LENGTH])), []
    with tempfile.TemporaryDirectory() as folder:
        for seed in SETS[strength]:
            e.layout(Path(folder), seed, strength, None)
            units = [[float(row[c]) for c in ("gene", "harm", *e.TRAITS)] for row in csv.DictReader(open(Path(folder) / "units.csv"))]
            found += [[int(row["end"]) - int(row["start"]) + 1, *units[int(row["unit"])]] for row in csv.DictReader(open(Path(folder) / "elements.csv"))]
    return np.array(found).T
PLACES = {s: places(s) for s in e.STRENGTHS}
def draw(label, n, rng):
    """Direct cost and stabilizing cost b^2 / 2W a generation of the simulation for n new small mutations, and b^2 for each trait; with a trait named, drawn with weight b^2."""
    if label[0] == "neutral": return np.zeros(n), np.zeros(n), np.zeros((3, n))
    length, gene, harm, *effects = PLACES[label[1]]; unit = 1 - gene.astype(int); weighted = label[0] != "all"; more = 2 if weighted else 0
    if label not in SHARES:
        kinds = KIND[:, unit] if weighted else np.array([[1 - e.INDEL_SHARE], [e.INDEL_SHARE]]) * np.ones(len(unit)); p = (length * kinds * (effects[label[2]]**2 if weighted else 1)).ravel(); SHARES[label] = np.cumsum(p / p.sum())
    at = np.minimum(np.searchsorted(SHARES[label], rng.random(n)), 2 * len(unit) - 1); indel, at = at // len(unit), at % len(unit)
    d = np.where(indel == 0, rng.beta(A + more, B, n), np.where(unit[at] == 0, 1.0, rng.beta(1 + more, 1, n))); square = np.stack([(x[at] * d)**2 for x in effects])
    return np.minimum(e.SPAN * d * harm[at], .5), square.sum(0) / (2 * W), square
SHARES = {}
def run(seed):
    rng = np.random.default_rng([7, seed]); F = np.zeros((3, 0)); h = np.zeros(0); g = np.zeros(0); w = np.zeros(0); b2 = np.zeros((3, 0)); lab = np.zeros(0, int); last = BURN_IN + 5920; early = None
    size, move = [N0, 0, 0], np.eye(3)
    for tick in range(1, last + 1):
        ago = last - tick
        if ago == 5919: early = (F[0].copy(), lab.copy())
        if ago == 5920: size[0] = 14474
        if ago == 2040: size[1] = 1861; F[1] = F[0]; move = np.array([[1 - 15e-5, 15e-5, 0], [15e-5, 1 - 15e-5, 0], [0, 0, 1]])
        if ago == 920: size[1], size[2] = 1032, 554; F[2] = F[1]; move = np.array([[0, 2.5e-5, .78e-5], [2.5e-5, 0, 3.11e-5], [.78e-5, 3.11e-5, 0]]); move += np.diag(1 - move.sum(1))
        if 205 <= ago < 920: size[1], size[2] = round(1032 * np.exp(.0038 * (920 - ago))), round(554 * np.exp(.0048 * (920 - ago)))
        if 0 < ago < 205:
            u = (205 - ago) / 205; size = [round(a * (b / a)**u) for a, b in ((14474, 424000), (1032 * np.exp(.0038 * 715), 512000), (554 * np.exp(.0048 * 715), 512000))]
        if ago == 0: size = [10000, 35000, 10000]
        P = F * (1 - h - h * F) / (1 - 2 * h * F); P -= P * (1 - P) * (1 - 2 * P) * g; P = np.clip(move @ P, 0, 1)
        F = np.stack([rng.binomial(2 * n, p) / (2 * n) if n else p for n, p in zip(size, P)])
        live = [F[i] for i in range(3) if size[i]]; keep = ~(np.all([f == 0 for f in live], 0) | np.all([f == 1 for f in live], 0))
        parts = [(F[:, keep], h[keep], g[keep], w[keep], b2[:, keep], lab[keep])]
        for i, n in enumerate(size):
            if n and ago:
                m = rng.poisson(RATE * min(n, 14474) / N0)
                for k, c in enumerate(m):
                    if c:
                        f = np.zeros((3, c)); f[i] = 1 / (2 * n); a, b, square = draw(LABELS[k], c, rng); parts.append((f, a, b, np.full(c, max(n / 14474, 1.0)), square, np.full(c, k)))
        F, h, g, w, b2, lab = (np.concatenate(x, axis=-1) for x in zip(*parts))
    bins = np.concatenate([np.geomspace(.0007, .5, 121)]); hist = np.zeros((2, len(LABELS), 120))
    for j, (x, l, ww) in enumerate(((early[0], early[1], None), (F[1], lab, w))):
        m = np.minimum(x, 1 - x); ok = m >= .0007; at = np.clip(np.digitize(m[ok], bins) - 1, 0, 119)
        np.add.at(hist[j], (l[ok], at), 1 if ww is None else ww[ok])
    found = []
    for k, l in enumerate(LABELS):
        if l[0] == "all":  # what a census of CENSUS / 1004 x 24 regions finds: the squared effects at each frequency, every trait over its mean
            m = np.minimum(F[1], 1 - F[1]); ok = (lab == k) & (m >= .0007); at = np.clip(np.digitize(m[ok], bins) - 1, 0, 119); part = [np.bincount(at, b * rng.poisson(w[ok]), 120) for b in b2[:, ok]]
            found.append(np.stack(part))
    return hist, np.array(found)
def shape(num, den, fits=True):
    """Classes over the mean; power, curvature and 1/a by the likelihood of normal effects with variants without an effect counted."""
    mid = np.sqrt(np.geomspace(.0007, .5, 121)[1:] * np.geomspace(.0007, .5, 121)[:-1]); c = np.clip(np.digitize(mid, EDGES[1:-1]), 0, len(EDGES) - 2); s = lambda v: np.bincount(c, v, len(EDGES) - 1)
    u = 2 * mid * (1 - mid); q = num / num.sum(); p = den / den.sum(); v = np.log(u) - p @ np.log(u); relative = s(q) / s(p)
    if not fits: return relative, np.nan, np.nan, np.nan
    def fit(X):
        b = np.zeros(X.shape[1])
        value = lambda c: p @ X @ c + np.log(q @ np.exp(-X @ c))
        for _ in range(200):
            r = q * np.exp(-X @ b); r = r / r.sum(); grad = X.T @ (r - p); M = X.T @ r; H = (X * r[:, None]).T @ X - np.outer(M, M)
            if not (np.isfinite(H).all() and np.linalg.cond(H) < 1e10): return np.full(len(b), np.nan)
            step = np.linalg.solve(H, grad); size = 1.0
            while value(b + size * step) > value(b) and size > 1e-9: size /= 2
            b = b + size * step
            if abs(step).max() < 1e-9: break
        else: return np.full(len(b), np.nan)
        return b
    grid = np.geomspace(1e-2, 1e5, 2000); value = [np.log(q @ (1 + a * u)) - p @ np.log(1 + a * u) for a in grid]
    two = fit(np.stack([v, v**2 - p @ v**2], 1)); return relative, fit(v[:, None])[0], two[1], 1 / grid[int(np.argmin(value))]
def two_sided(value, among):
    """The chance of a value as far out as this one, by its rank among the imitated ones; one column each."""
    n = len(among) + 1; return np.minimum(1, 2 * np.minimum(((among <= value).sum(0) + 1) / n, ((among >= value).sum(0) + 1) / n))
if __name__ == "__main__":
    t0 = time.time()
    with ProcessPoolExecutor(WORKERS) as pool: H, C = (np.array(x) for x in zip(*pool.map(run, range(TASKS))))
    total = H.sum(0)[1]; print(f"{time.time() - t0:.0f} s")
    for k, s in enumerate(SETS):
        first = 1 + k * EACH
        below = total[0] / NEW * (1 - WORK + WORK * e.SILENT) + total[first:first + EACH].sum(0) / (CENSUS * EACH) * WORK * (1 - e.SILENT)
        for name, some in [("pooled", [0, 1, 2]), *((name, [t]) for t, name in enumerate(e.TRAITS))]:
            v = np.array([np.concatenate([(o := shape(sum(c[t] / c[t].sum() for t in some), below))[0], o[1:]]) for c in C[:, k * EACH:(k + 1) * EACH].reshape(-1, 3, 120)])
            q = np.nanquantile(v, (.025, .16, .5, .84, .975), axis=0); print("CENSUS", s, name, len(v), "each", CENSUS / 1004, "x 24 regions; 2.5, 16, 50, 84, 97.5 %")
            for column, row in zip(NAMES, q.T): print("   ", column, *(f"{x:.3g}" for x in row))
            if name != "pooled": continue
            for row in v: print("ONE", s, *(f"{x:.4g}" for x in row))
            if k == 0:
                sound = v[np.isfinite(v).all(1)]; p = two_sided(MEASURED, sound); print("MEASURED", len(sound), *(f"{n}: {m:.3g} p {x:.3f};" for n, m, x in zip(NAMES, MEASURED, p)))
                own = np.array([two_sided(row, np.delete(sound, i, 0)) for i, row in enumerate(sound)])
                print(f"ALL EIGHT CLASSES: as extreme in their worst class {np.mean(own[:, :8].min(1) <= p[:8].min()):.3f}, in all together {np.mean(np.log(own[:, :8]).sum(1) <= np.log(p[:8]).sum()):.3f} of the imitated censuses")
