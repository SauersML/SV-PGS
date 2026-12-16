"""Gibbs sampling of effects, noise and the package's prior (densities per class, annotation smooths, their weights)."""
import numpy as np, numba as nb
from dataclasses import dataclass
@nb.njit(fastmath=True, inline="always")
def rotl(x, k): return (x << nb.uint64(k)) | (x >> nb.uint64(64-k))
@nb.njit(inline="always")
def rnd(s):
    r = rotl(s[1]*nb.uint64(5), 7)*nb.uint64(9); t = s[1] << nb.uint64(17); s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45)
    return ((r >> nb.uint64(11))+0.5)*(1.0/9007199254740992.0)
@nb.njit(parallel=True, fastmath={"reassoc", "contract"})
def tables(lu, grid, diag, s2, base, cv):
    for j in nb.prange(lu.shape[0]):
        u = np.exp(lu[j]); P = diag[j]/s2
        for k in range(grid.shape[0]): v = u*np.exp(grid[k]); cv[j, k] = v/(1+v*P); base[j, k] = -0.5*np.log1p(v*P)
@nb.njit(parallel=True, fastmath={"reassoc", "contract"})
def sweep(G, off, order, c, b, logpi, cls, base, cvs, s2, state, sample, resp, rb, var, kl):
    """One pass over every block; b, c = s - G b in place. sample: Gibbs draw, else the mean-field update. rb: the conditional means."""
    K = base.shape[1]; B = off.shape[0]-1
    for q in nb.prange(B):
        lw = np.empty(K); st = state[q].copy(); mine = np.zeros((logpi.shape[0], K)); total = 0.0; lo = off[q]; w = off[q+1]-lo; f = np.empty(w)
        for z in range(w): f[z] = c[lo+z]
        for place in range(lo, off[q+1]):
            j = order[place]; i = j-lo; P = G[q, i, i]/s2; h = f[i]/s2+P*b[j]; peak = -1e300; k0 = cls[j]; hh = 0.5*h*h
            for k in range(K):
                lw[k] = logpi[k0, k]+base[j, k]+hh*cvs[j, k]
                if lw[k] > peak: peak = lw[k]
            t = 0.0
            for k in range(K):
                x = lw[k]-peak; lw[k] = np.exp(x) if x > -40 else 0.0; t += lw[k]
            m = 0.0; m2 = 0.0
            for k in range(K): g = lw[k]/t; lw[k] = g; mine[k0, k] += g; e = h*cvs[j, k]; m += g*e; m2 += g*(cvs[j, k]+e*e)
            rb[j] = m; var[j] = m2-m*m
            if sample:
                x = rnd(st); k = 0; a = lw[0]
                while a < x and k < K-1: k += 1; a += lw[k]
                cv = cvs[j, k]; new = h*cv+np.sqrt(cv)*np.sqrt(-2*np.log(rnd(st)))*np.cos(2*np.pi*rnd(st)) if cv > 1e-300 else 0.0
            else: new = m; total += h*m-0.5*P*m2-(peak+np.log(t))
            d = new-b[j]; b[j] = new
            if d != 0.0:
                for z in range(w): f[z] -= d*G[q, i, z]
        for z in range(w): c[lo+z] = f[z]
        resp[q] = mine; kl[q] = total; state[q] = st
@dataclass(frozen=True)
class Grams:
    """X'X in blocks (blocks x width x width, float32, padded with zeros) with the blocks' bounds."""
    G: np.ndarray
    off: np.ndarray
    @property
    def diag(self): return np.concatenate([np.diagonal(g)[:z-a] for g, a, z in zip(self.G, self.off[:-1], self.off[1:])]).astype(np.float64)
    def field(self, s, b): return s-np.concatenate([g[:z-a, :z-a].astype(np.float64) @ b[a:z] if z-a < 3000 else np.concatenate([g[i:i+500, :z-a].astype(np.float64) @ b[a:z] for i in range(0, z-a, 500)]) for g, a, z in zip(self.G, self.off[:-1], self.off[1:])])
class Given:
    """A prior with nothing to learn: log densities (classes x nodes), log scales, nodes, classes."""
    def __init__(self, logpi, lu, grid, cls): self.logpi, self.lu, self.grid, self.cls = np.asarray(logpi, float), np.asarray(lu, float), np.asarray(grid, float), np.asarray(cls, np.int64); self.C, self.K = self.logpi.shape
    def parts(self): return self.logpi, self.lu

@nb.njit(parallel=True, fastmath={"reassoc", "contract"})
def scale_terms(D, e, a, hessian):
    """For sum_j -(a_j + e_j exp(-a_j)) / 2 with a = D x: value, gradient and negative Hessian in x."""
    P, F = D.shape; T = 64; v = np.zeros(T); g = np.zeros((T, F)); H = np.zeros((T, F, F))
    for t in nb.prange(T):
        for j in range(t*P//T, (t+1)*P//T):
            w = 0.5*e[j]*np.exp(-a[j]); v[t] -= 0.5*a[j]+w; r = w-0.5
            for x in range(F): g[t, x] += r*D[j, x]
            if hessian:
                for x in range(F):
                    q = w*D[j, x]
                    if q != 0.0:
                        for y in range(x+1): H[t, x, y] += q*D[j, y]
    A = H.sum(0)
    for x in range(F):
        for y in range(x): A[y, x] = A[x, y]
    return v.sum(), g.sum(0), A
@nb.njit(parallel=True, fastmath={"reassoc", "contract"})
def class_products(G, off, b, cls, C):
    """G b_c for each class c (records x classes)."""
    out = np.zeros((b.shape[0], C))
    for q in nb.prange(off.shape[0]-1):
        lo, hi = off[q], off[q+1]; w = hi-lo; f = np.zeros((C, w))
        for j in range(lo, hi):
            x = b[j]; k = cls[j]
            if x != 0.0:
                for z in range(w): f[k, z] += x*G[q, j-lo, z]
        for k in range(C):
            for z in range(w): out[lo+z, k] = f[k, z]
    return out
@nb.njit(parallel=True)
def draw_nodes(b, cls, logpi, lu, grid, u):
    """Each record's node given its effect (the pair was drawn together, so this redraw leaves the target alone), and b^2 e^(-node)."""
    P, K = b.shape[0], grid.shape[0]; node = np.empty(P, np.int64); e = np.empty(P)
    for j in nb.prange(P):
        lw = np.empty(K); peak = -np.inf
        for k in range(K):
            lw[k] = logpi[cls[j], k]-0.5*grid[k]-0.5*b[j]*b[j]*np.exp(-lu[j]-grid[k]); peak = max(peak, lw[k])
        t = 0.0
        for k in range(K): lw[k] = np.exp(lw[k]-peak); t += lw[k]
        x = u[j]*t; k = 0; a = lw[0]
        while a < x and k < K-1: k += 1; a += lw[k]
        node[j] = k; e[j] = b[j]*b[j]*np.exp(-grid[k])
    return node, e

class Prior:
    """The package's prior in coordinates x where each learned weight's block is N(0, tau^2 I).

    The package penalizes sum_i w_i |R_i y|^2 on its own coordinates y. On coordinates that blocks share, the R_i cover complementary
    directions, so with their rows stacked, and rows for the directions no block penalizes (the pooled density's location and width),
    y = T x is one to one. Each block's x is scaled so that tau is the standard deviation, averaged over nodes or records, of what the
    block adds to the log density or to the log scale. Directions that hold less than ``drop`` of their block's variance are left out.
    The last coordinates are one level per class. (log densities, scale coefficients) = M x."""
    def __init__(self, prior, level_sd=1.5, drop=1e-7, scale=None):
        self.cls = np.asarray(prior.class_index, np.int64); self.C, self.K = C, K = prior.class_count, prior.grid_size; self.grid = np.asarray(prior.log_variance_grid, float)
        self.offset = np.asarray(prior.log_variance_offset, float); self.F = prior.scale_size+C; self.D = np.ascontiguousarray(np.column_stack([prior.scale_design, np.eye(C)[self.cls]]))
        rows, sizes, names = [], [], []
        for b in prior.smoothing_blocks:
            _, s, v = np.linalg.svd(b.factor, full_matrices=False); r = int(np.sum(s > s[0]*max(b.factor.shape)*np.finfo(float).eps)); row = np.zeros((r, prior.coefficient_size)); row[:, b.coordinates] = v[:r]
            rows.append((row, 1/s[:r])); names.append(b.name)
        rows.append((prior.null_basis.T, np.ones(prior.null_basis.shape[1]))); stack = np.concatenate([r for r, _ in rows]); assert stack.shape[0] == stack.shape[1], "the penalties overlap or leave directions free"
        T = np.linalg.solve(stack, np.diag(np.concatenate([s for _, s in rows]))); ends = np.cumsum([0]+[len(r) for r, _ in rows]); N = C*K; keep = []; self.blocks = []
        for name, a, z in zip(names+[None], ends[:-1], ends[1:]):
            if name is None: keep.append(T[:, a:z]); break
            Z = prior.coefficient_map @ T[:, a:z]; per = np.square(Z[:N]).sum(0)/N if np.abs(Z[:N]).max() > 0 else np.square(prior.scale_design @ Z[N:]).mean(0)
            V = per.sum(); use = per >= drop*V; start = sum(k.shape[1] for k in keep); keep.append(T[:, a:z][:, use]/np.sqrt(V)); self.blocks.append([name, np.arange(start, start+use.sum()), 1.0, 1.0, scale or (0.3 if name.startswith("annotation") else 1.0)])   # name, coordinates, tau^2, auxiliary, scale of tau's half-Cauchy prior
        self.T = np.concatenate(keep, 1); d0 = self.T.shape[1]; self.d = d0+C; self.flat = np.arange(ends[-1]-ends[-2])+d0-(ends[-1]-ends[-2]); self.level_precision = level_sd**-2
        M = np.zeros((N+self.F, self.d)); M[:N+prior.scale_size, :d0] = prior.coefficient_map @ self.T; M[-C:, d0:] = np.eye(C); self.M = M; self.x = np.zeros(self.d); self.accept = []; self.cap = np.inf   # cap: truncates every tau, for the joint-distribution test only
        # The density's location m and log width have a flat prior: flat in the coefficients of a bell's quadratic is w^-4 dm dlog(w), so
        # the pooled density's own standard deviation enters to the fourth power. It falls to zero with the spacing where a density
        # shrinks onto one node. A pseudo-record of weight 1 / Var(nodes), spread evenly, keeps the wide end proper.
        self.pseudo = 1/np.var(self.grid)/C; self.pooled = np.concatenate([self.blocks[0][1], self.flat]); self.bell = self.M[:K, self.pooled]
    def width(self, x):
        """4 log(standard deviation of log variance under the pooled density) and its gradient in x."""
        eta = self.bell @ x[self.pooled]; q = np.exp(eta-eta.max()); q /= q.sum(); d = np.square(self.grid-q @ self.grid); v = max(q @ d, 1e-280); g = np.zeros(self.d); g[self.pooled] = self.bell.T @ (2*q*(d/v-1)); return 2*np.log(v), g
    def start(self, centre, width=2.5):
        eta = -0.5*((self.grid-centre)/width)**2; self.x[self.flat] = np.linalg.lstsq(self.M[:self.K, self.flat], eta-eta.mean(), rcond=None)[0]
    def precision(self):
        S = np.zeros(self.d); S[self.d-self.C:] = self.level_precision
        for b in self.blocks: S[b[1]] = 1/b[2]
        return S
    def parts(self):
        z = self.M @ self.x; eta = z[:self.C*self.K].reshape(self.C, self.K); return eta-np.logaddexp.reduce(eta, axis=1)[:, None], self.offset+self.D @ z[self.C*self.K:]
    def update(self, counts, e, rng, steps=5, size=0.3):
        """x | nodes, effects by Hamiltonian moves about the conditional's mode (log concave), then the weights | x."""
        C, K, n0 = self.C, self.K, counts.sum(1)+self.pseudo; full = counts+self.pseudo/K; S = self.precision(); e = e*np.exp(-self.offset)
        def at(x, hessian=False):
            z = self.M @ x; eta = z[:C*K].reshape(C, K); lp = eta-np.logaddexp.reduce(eta, axis=1)[:, None]; pi = np.exp(lp); th = z[C*K:]
            v, g, A = scale_terms(self.D, e, self.D @ th, hessian); gz = np.concatenate([(full-n0[:, None]*pi).ravel(), g]); value = np.sum(full*lp)+v-0.5*S @ (x*x); grad = self.M.T @ gz-S*x
            if not hessian: return value, grad
            def factor(share):
                q = (1-share)*pi+share*full/n0[:, None]
                H = np.zeros((C*K+self.F,)*2); H[C*K:, C*K:] = A
                for c in range(C): sl = slice(c*K, (c+1)*K); H[sl, sl] = n0[c]*(np.diag(q[c])-np.outer(q[c], q[c]))
                H = self.M.T @ H @ self.M+np.diag(S); h = np.diag(H)
                if not h.min() > 0: raise np.linalg.LinAlgError("a curvature lost to rounding")
                s = 1/np.sqrt(h); L = np.linalg.cholesky(H*s[:, None]*s[None])
                if not np.diag(L).min() > 1e-6: raise np.linalg.LinAlgError("singular to rounding")
                return L/s[:, None]
            return value, grad, factor
        if not (np.isfinite(self.x).all() and np.isfinite(e).all() and np.isfinite(S).all()): raise ArithmeticError(f"not finite: x {np.isfinite(self.x).all()}, effects {np.isfinite(e).all()}, weights {np.isfinite(S).all()}")
        # The density's own curvature vanishes where all mass sits on one node, and Newton's step then flies off: a share of the observed
        # counts goes into the curvature, grown until the step climbs and shrunk after each success. The metric at the end does not
        # depend on the path: the density's own curvature at the mode, or half and half where that is singular to rounding.
        m = self.x.copy(); share = 0.0
        def solve(factor, share):
            try: L = factor(share); y = np.linalg.solve(L, g); return L, np.linalg.solve(L.T, y), y @ y
            except np.linalg.LinAlgError: return None, None, np.inf
        for _ in range(300):
            f, g, factor = at(m, True); own = solve(factor, 0.0); L, _, dec = own if own[0] is not None else solve(factor, 0.5)
            if dec < 1e-5: break
            while True:
                _, step, rise = own if share == 0 else solve(factor, share); t = 1.0
                while share == 1 and step is not None and t > 1e-12 and not at(m+t*step)[0] >= f+1e-4*t*rise: t *= 0.5
                if step is not None and at(m+t*step)[0] >= f+1e-4*t*rise: m = m+t*step; share = share/8 if share > 1e-6 else 0.0; break     # false for a value that is not finite
                if share == 1: raise ArithmeticError(f"no step climbs towards the prior's conditional mode: value {f:.6g}, largest slope {np.abs(g).max():.3g}")
                share = min(1.0, max(8*share, 1e-6))
        else: raise ArithmeticError(f"the prior's conditional mode was not found: {dec:.3g} left")
        back = lambda q: m+np.linalg.solve(L.T, q); whiten = lambda g: np.linalg.solve(L, g)
        q = L.T @ (self.x-m); target = lambda x: tuple(a+b for a, b in zip(at(x), self.width(x))); v0, g0 = target(self.x); mom = rng.standard_normal(self.d); h0 = v0-0.5*mom @ mom; q1, m1 = q.copy(), mom+0.5*size*whiten(g0)
        for i in range(steps):
            q1 = q1+size*m1; v1, g1 = target(back(q1)); m1 = m1+(size if i < steps-1 else 0.5*size)*whiten(g1)
        ok = np.log(rng.random()) < v1-0.5*m1 @ m1-h0; self.accept.append(ok)
        if ok: self.x = back(q1)
        for b in self.blocks:
            quad = np.sum(np.square(self.x[b[1]])); b[2] = np.inf
            while not b[2] < self.cap**2: b[2] = (1/b[3]+0.5*quad)/rng.gamma(0.5*(len(b[1])+1))
            b[3] = (1/b[4]**2+1/b[2])/rng.gamma(1.0)

def run(grams, s, yy, n, prior, s2, sweeps, burn, key, every=1, rescale=4, data=None, fixed=False, keep=64, b0=None, noise_prior=(0.0, 0.0)):
    """Posterior mean of the effects under ``prior`` (a Prior, moved in place), two half-chain means, and a trace."""
    P = prior; learn = isinstance(P, Prior); rng = np.random.default_rng(key); C, K = P.C, P.K; G, off, diag, field = grams.G, grams.off, grams.diag, grams.field; B, p = len(G), diag.size; natural = np.arange(p); b = np.zeros(p) if b0 is None else b0.copy(); c = field(s, b); spread = np.zeros(p); logpi, lu = P.parts(); state = rng.integers(1, 2**63, (B, 4)).astype(np.uint64)
    resp = np.zeros((B, C, K)); rb = np.zeros(p); var = np.zeros(p); kl = np.zeros(B); base = np.empty((p, K)); cv = np.empty((p, K)); acc = np.zeros((2, p)); trace = []; draws = []
    level = slice(P.d-C, P.d) if learn else None
    for t in range(sweeps):
        if learn: logpi, lu = P.parts()
        tables(lu, P.grid, diag, s2, base, cv); sweep(G, off, natural, c, b, logpi, P.cls, base, cv, s2, state, True, resp, rb, var, kl)
        if t >= burn: acc[(t-burn)*2//(sweeps-burn)] += rb; spread += np.exp(lu)*(np.exp(logpi) @ np.exp(P.grid))[P.cls]
        if not fixed: s2 = (yy-b @ (s+c)+noise_prior[1])/rng.chisquare(n+noise_prior[0])      # noise_prior (a, b): b / s2 ~ chi^2 with a degrees
        if learn and t % rescale == 0:                                                                     # class levels with the standardized effects held
            Q = class_products(G, off, b, P.cls, C); lin = np.bincount(P.cls, b*s, C)/s2; quad = np.stack([np.bincount(P.cls, b*Q[:, k], C) for k in range(C)], 1)/s2; old = P.x[level].copy(); m = np.ones(C)
            def f(l): w = np.exp(0.5*(l-old)); return w @ lin-0.5*w @ quad @ w-0.5*l @ l*P.level_precision
            now = old.copy()
            for k in np.tile(np.arange(C), 3):
                y = f(now)+np.log(rng.random()); lo = now[k]-rng.random(); hi = lo+1.0
                def g(v): q = now.copy(); q[k] = v; return f(q)
                while g(lo) > y: lo -= 1.0
                while g(hi) > y: hi += 1.0
                while True:
                    v = lo+rng.random()*(hi-lo)
                    if g(v) > y: break
                    if v < now[k]: lo = v
                    else: hi = v
                now[k] = v
            m = np.exp(0.5*(now-old)); c = c-Q @ (m-1); b = b*m[P.cls]; P.x[level] = now
        if learn and t % every == 0:
            logpi, lu = P.parts(); node, e = draw_nodes(b, P.cls, logpi, lu, P.grid, rng.random(p)); counts = np.zeros((C, K)); np.add.at(counts, (P.cls, node), 1.0); P.update(counts, e, rng)
        if data is not None: s, yy = data(b, s2)
        if data is not None or t % 50 == 0: c = field(s, b)
        trace.append(np.concatenate([[s2, b @ (s-c)], P.x[level], [k[2] for k in P.blocks]]) if learn else np.array([s2, b @ (s-c)]))
        if t >= burn and (t-burn) % max(1, (sweeps-burn)//keep) == 0: draws.append(b.astype(np.float32))
    acc /= (sweeps-burn)/2; return acc.mean(0), acc, np.array(trace), np.array(draws), spread/(sweeps-burn)
