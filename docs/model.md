# The model

One page: what is assumed, what is computed, and where the computation is an approximation. Code names in
parentheses say where each formula lives.

**Notation.** $n$ training rows, $p$ variants $j$, covariates $C$ (intercept first, rank $k$), $H$ the projector on $C$'s
span, $X_P=(I-H)X$, $y_P=(I-H)y$, $s_j=\lVert x_{Pj}\rVert^2$. Columns of $X$ are standardized; $D_j$ is column $j$ before that.

## Likelihood

Quantitative: $y=C\alpha+X\beta+e$, $e\sim N(0,\sigma^2 I)$, $\alpha$ flat. Integrating $\alpha$ leaves
$y_P\sim N(X_P\beta,\sigma^2 I)$ on $n-k$ dimensions, which is where the $n-k$ in every noise formula comes from.

Binary: $y_i\sim\mathrm{Bernoulli}(\mathrm{logit}^{-1}\eta_i)$, $\eta=C\alpha+X\beta$. The objective takes $\eta_i\sim N(m_i,s_i)$ with its
mean and variance under $q$, an approximation where one non-Gaussian effect dominates $\eta$:

$$\sum_iE\log p(y_i\mid\eta_i)-\mathrm{KL}(q(\beta)\,\Vert\,p(\beta))+H(q(\alpha\mid\beta)).$$

Its gradient in $(m_i,s_i)$ is that of $b_i\eta_i-\tfrac12\omega_i\eta_i^2$ with $\omega_i=E[\mathrm{logit}^{-1}{}'(\eta_i)]$,
$b_i=y_i-E\,\mathrm{logit}^{-1}(\eta_i)+\omega_im_i$. At fixed $(\omega,b)$ this is the quantitative model for the response $b/\omega$ with
weights $\omega$ and noise 1, known; $\alpha$ adds $\tfrac k2\log2\pi-\tfrac12\log|C'WC|$. $q$ and $(\omega,b)$ are solved to their joint
fixed point (`binary_likelihood`).

## Prior

$$\beta_j\sim\int g_{c(j)}(t)\,N(0,u_je^t)\,dt,\qquad \log u_j=o_j+d_j'\theta,\qquad o_j=\log\mathrm{Var}D_j.$$

- $o_j$ puts the prior on the effect per unit of the true genotype, of which $D_j$ is taken as a calibrated mean
  (`measurement_model`). Its coefficient is exactly 1. Imputation reliability is already in $\mathrm{Var}D_j$; it enters again
  only through $\log\mathrm{Var}G_j=\log(\mathrm{Var}D_j/r_j^2)$, an annotation (`imputation_reliability`).
- Each variant class $c$ has its own density, $\log g_c=\bar\eta+\delta_c$, held on a uniform lattice of spacing $h$ whose weights sum
  to 1. Penalty: $\tfrac12\lambda h^{-5}\lVert D^3\eta\rVert^2$, one $\lambda$ for $\bar\eta$ and one per $\delta_c$. As $\lambda\to\infty$ the
  density becomes log-normal. A deviation's location and width have a Gaussian pooling prior with a learned precision.
- Each annotation is a smooth in $d_j'\theta$ (cubic spline, $\int f''^2$; factor levels: exchangeable), centred within class, with
  its own $\lambda$ and a ridge with its own weight on its linear part (`annotation_design`).
- Exactly tied columns keep one effect each, with their own class and offset (`tie_members`).

Write $x=(\bar\eta,\delta,\theta)$ and $\rho=\log\lambda$, with $S_\rho$ the total penalty matrix.

## Posterior at fixed $x,\sigma^2$

Everything uses one integral. For a precision $P$ and shift $h$, with node variances $v_{jk}=u_je^{t_k}$,

$$Z_j(P,h)=\sum_k\frac{\pi_{ck}}{\sqrt{1+v_{jk}P}}\exp\frac{h^2v_{jk}}{2(1+v_{jk}P)},\qquad
\beta_j\mid k\sim N(hc_{jk},c_{jk}),\quad c_{jk}=\frac{v_{jk}}{1+v_{jk}P}.$$

$m_j,v_j,\mu_{3j},\mu_{4j}$ are the mixture's mean and central moments.

**Mean field** (`mean_field`, `full_data_fit`). $q=\prod_jq_j$, with $q_j$ the mixture above at
$P_j=s_j/\sigma^2$, $h_j=x_{Pj}'(r+x_{Pj}m_j)/\sigma^2$, $r=y_P-X_Pm$. Each update raises

$$\mathrm{ELBO}=-\tfrac{n-k}2\log2\pi\sigma^2-\frac{\lVert r\rVert^2+\sum_js_jv_j}{2\sigma^2}-\sum_j\Big[h_jm_j-\tfrac12P_j(m_j^2+v_j)-\log Z_j\Big].$$

**Noise.** $\sigma^2=\big(\lVert r\rVert^2+\sum_js_jv_j\big)/(n-k)$. A mixture's noise is $\sum_cw_c\sigma_c^2$.

**Linear response.** Around the mean-field point the means respond through $R^{-1}$, $R=\mathrm{diag}(1/v_j-P_j)+X_P'X_P/\sigma^2$.
For a Gaussian prior $R^{-1}$ is the exact posterior covariance and
$\log p(y)=\mathrm{ELBO}+\tfrac12\big(\sum_j\log(1/v_j)-\log|R|\big)$.

**Several modes.** Near-duplicate columns make several fixed points. Distinct ones $c$ are mixed with
$w_c\propto e^{\mathrm{ELBO}_c}$, without the correction above.

## Empirical Bayes

With $q$ re-solved at each $x$, the gradient in $x$ is that of $F=\sum_j\log Z_j$ at fixed $(P_j,h_j)$ (envelope). The
curvature $B$ is not: it includes the response of $(P,h,\sigma^2)$ to $x$. $x_\rho$ maximizes $F-\tfrac12x'S_\rho x$, and $\rho$ maximizes

$$V(\rho)=F(x_\rho)-\tfrac12x_\rho'S_\rho x_\rho+\tfrac12\log|S_\rho|_+-\tfrac12\log|B+S_\rho|+\tfrac12\log|N'(B+S_\rho)N|,$$

$N$ being the directions no penalty reaches (the common density's location and width), which are profiled. $\lambda=\infty$ is an exact edge;
$\lambda=0$ is not in the model (`scale_mixture_ep`). To this Laplace value V adds, for each eigendirection $b$ of the profiled $B+S_\rho$,
scaled to $b'(B+S_\rho)b=1$, its line's exact integral over its Laplace term,

$$\log\frac1{\sqrt{2\pi}}\int e^{G(x_\rho+tb)-G(x_\rho)}\,dt,\qquad G(x)=F(x)-\tfrac12(x-x_\rho)'(B-A)(x-x_\rho)-\tfrac12x'S_\rho x,$$

with $F$ at fixed $(P_j,h_j)$ and $A$ its curvature there, so that $(P,h,\sigma^2)$ respond to second order. It is zero where $G$ is quadratic.
Mixed terms between directions are left out.

**The learned variance is no estimate of heritability.** The data fix where a class's density of log variance lies and how wide it
is. Its mean variance hangs on the far upper tail, which they hardly fix. Simulated: 2,000 variants of four classes in pairs at
correlation 0 or 0.8, a fifth of them with an effect, noise known, four data sets per setting. The summed prior variance came out 1.2
to 1.9 times the true one when learned on the exact evidence and 1.2 to 2.8 times on the ELBO, in one class up to 3.4 times; the
summed posterior $E\beta_j^2$ came out 0.97 to 1.04 times. In a real study the factor is not known. So a class's share and its
enrichment are read from the posterior.

## Score and its uncertainty

For a new person with covariates $c$ and standardized genotypes $x$: score $x'E\beta$, linear predictor
$c'\hat\alpha+x'E\beta$ with $\hat\alpha=(C'C)^+C'(y-XE\beta)$. Over draws $b_d$ from the mixture, with $\alpha_d=(C'C)^+C'(y-Xb_d)$,

$$\mathrm{Var}(\eta)=\tfrac1K\sum_d\big(c'(\alpha_d-\hat\alpha)+x'(b_d-E\beta)\big)^2+\sigma^2c'(C'C)^+c .$$

A quantitative trait's predictive variance adds $\sigma^2$. A binary trait's risk is
$E\,\mathrm{logit}^{-1}(\eta+a)$, $\eta$ Gaussian with those moments; $a$ matches the training prevalence (`fast_scoring`, `artifact`).

**Draws of all effects together** (`posterior_sweeps`, `sv-pgs draws`). The mixture $q$ is a product over the records and takes the
prior and the noise as known, so its $\mathrm{Var}(\eta)$ misses what LD and those two add. On a saved model the $b_d$ can come from the
posterior itself. The prior keeps its fitted shape, and each type $c$ of variants gets a level of its own,

$$\beta_j\mid k\sim N(0,e^{d_c}V_{jk}),\qquad d\sim N(m\mathbf 1,\,4\cdot\mathbf 1\mathbf 1'+I),\qquad p(\sigma^2)\propto1/\sigma^2,$$

with $m$ where the genetic variance is a tenth of the noise, or of $\pi^2/3$ for a binary trait. The levels' prior is wide, so that the data that learned $V$ hardly count
twice, and proper, so that a type about which they say nothing keeps the prior's width. Gibbs sampling draws, with
$P$ the projection off the covariates (weighted for a binary trait), $g_c=X_c\beta_c$, $r=y-X\beta$ and $n_c$ records of type $c$:

- each effect with its node given all others; and near copies trade effects and nodes, by Metropolis;
- $d_c$ with $\beta_ce^{-d_c/2}$ held: density $\propto p(d_c'\mid d_{-c})\exp\{(t\,g_c'P(r+g_c)-\tfrac12t^2g_c'Pg_c)/\sigma^2\}$, $t=e^{(d_c'-d_c)/2}$;
- $d_c$ with $\beta_c$ held: density $\propto p(d_c\mid d_{-c})\exp\{-\tfrac12n_cd_c-\tfrac12e^{-d_c}\sum_j\beta_j^2/V_{jk_j}\}$;
- $\sigma^2=r'Pr/\chi^2_{n-\mathrm{rank}\,C}$. A binary trait has the quadratic of its likelihood at $q$'s predictor, and $\sigma^2=1$.

The score stays $x'E\beta$ under $q$, so $\mathrm{Var}(\eta)$ also counts the distance between it and the draws' mean. The shape of the
prior stays fixed: where the truth has another shape, these intervals are too narrow too.
