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
  only through $\log\mathrm{Var}G_j=\log(\mathrm{Var}D_j/r_j^2)$, an annotation (`annotation_design.standardized_terms`).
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

**Noise.** At the fixed point $\sigma^2=\big(\lVert r\rVert^2+\sum_js_jv_j\big)/(n-k)$.

**Linear response.** Around the mean-field point the means respond through $R^{-1}$, $R=\mathrm{diag}(1/v_j-P_j)+X_P'X_P/\sigma^2$.
For a Gaussian prior $R^{-1}$ is the exact posterior covariance and
$\log p(y)=\mathrm{ELBO}+\tfrac12\big(\sum_j\log(1/v_j)-\log|R|\big)$.

**A measured trait's posterior is sampled**, on the processors also beside a card (`posterior_chains`, `piece_chains`). Between linked columns it has many far modes, and a fixed
point is one of them. The Gibbs chains go on from where the law was learned (below). Each draws one effect after another given all others, first its node with the weights above and then
$\beta_j$, and trades effects between linked columns. After every read of the genotypes a chain draws a factor $c$ on all its effects and $c^2$ on all their prior variances, with
$s=X_P\beta$ from the density

$$e^{(c\,s'y_P-\frac12c^2s's)/\sigma^2}\,\Pi(c^2),$$

$\Pi$ the prior on the heritability that these variances expect (below), and then its own $\sigma^2$ given the residual. The posterior mean is the average of $m_j$ over
the chains and their visits, which varies less than that of $\beta_j$. The $K$ draws are whole states of the chains.

**A yes/no trait has a mixture of fixed points** (`full_data_fit._mode_mixture`, `place_weights`). Distinct ones $c$ weigh $w_c\propto e^{\mathrm{ELBO}_c}$ at every
place of the genome, without the correction above.

## A measured trait's law of effects

It is learned from samples of the effects, without a fixed point (`effect_law`, `law_learning`). Record $j$ acts with chance $p_j$, and then $\beta_j\sim N(0,u_je^t)$ with $t$ from one of two
normal densities of the same width; otherwise its variance is one small number times $u_j$. Two, because a trait can have a few strong effects on top of very many weak ones, and one density wide enough for both
shrinks each of them wrongly. Six numbers say this for the trait: the odds of acting, the first density's middle and the width, the small variance, the odds of the second density among the records that act, and how
far its middle lies from the first's. And every column $d_j$ of the records (`annotation_design.LawColumns`: frequency, structural variants, repeats, short indels, annotations) adds one number times
$d_j$ to $\mathrm{logit}\,p_j$ and one to $\log u_j$. While chains sample the effects at the numbers $x$, the mean over them of each effect's own slope is that of the exact evidence,

$$\nabla_x\log p(y\mid x)=E\Big[\sum_j\nabla_x\log p(\beta_j\mid x)\,\Big|\,y,x\Big],$$

and the pieces of the genome, whose slopes scatter, give the information. A column's numbers have a prior around 0 whose width is learned, but those of coding variants one around the published ratio of
their heritability to that of variants outside exons (`effect_law.CODING`). Two starts, with few large effects and with many small ones, learn a law each from chains of their own. A measured trait has settled where the
average of their scores has stopped changing, a yes/no trait where the two agree or it can't tell their laws apart, and neither still moves (`settled`).

## What variants of one gene share

A variant that takes a working copy of a gene away, or adds one, has the gene's effect and one of its own (`gene_records`):

$$\beta_j=\sum_g w_{jg}\,c_g+\delta_j ,$$

$w_{jg}$ the copies of gene $g$ that an allele of $j$ changes. It takes no other method: $\sum_j w_{jg}G_j$, the copies lost in each person, is one more record for each gene, the copies added another, and
`gene_change` has a level for each of the two. The law learns how often such a record acts and how much, as for any other kind, so how much variants share is learned with the rest; where they share nothing the
genes' records get next to nothing. Afterwards each variant gets its genes' $c_g$ beside its own $\delta_j$, also one that nobody in the fit carries, and the model has the store's records alone.

## A yes/no trait's prior by empirical Bayes

With $q$ re-solved at each $x$, the gradient in $x$ is that of $F=\sum_j\log Z_j$ at fixed $(P_j,h_j)$ (envelope). The
curvature $B$ is not: it includes the response of $(P,h,\sigma^2)$ to $x$. $x_\rho$ maximizes $F-\tfrac12x'S_\rho x$, and $\rho$ maximizes

$$V(\rho)=F(x_\rho)-\tfrac12x_\rho'S_\rho x_\rho+\tfrac12\log|S_\rho|_+-\tfrac12\log|B+S_\rho|+\tfrac12\log|N'(B+S_\rho)N|,$$

$N$ being the directions no penalty reaches (the common density's location and width), which are profiled. $\lambda=\infty$ is an exact edge;
$\lambda=0$ is not in the model (`prior_evidence`). To this Laplace value V adds, for each eigendirection $b$ of the profiled $B+S_\rho$,
scaled to $b'(B+S_\rho)b=1$, its line's exact integral over its Laplace term,

$$\log\frac1{\sqrt{2\pi}}\int e^{G(x_\rho+tb)-G(x_\rho)}\,dt,\qquad G(x)=F(x)-\tfrac12(x-x_\rho)'(B-A)(x-x_\rho)-\tfrac12x'S_\rho x,$$

with $F$ at fixed $(P_j,h_j)$ and $A$ its curvature there, so that $(P,h,\sigma^2)$ respond to second order. It is zero where $G$ is quadratic.
Mixed terms between directions are left out.

**A yes/no trait is averaged over priors** (`prior_average`, `full_data_fit`). With few cases $V$ is nearly flat: the learned densities and one
variance for every effect are often within a nat of each other, while one of them gives a score several times as large as the other's, or none.
Both are peaks of the evidence for the same prior: one variance is its edge, a log-normal one lattice step wide with every penalty weight at infinity.
So both are kept, with equal shares beforehand, and each is solved again with every $u_j$ multiplied by a factor $a$. With its solutions $c$
there, prior $k$ at factor $a$ weighs

$$w_{ka}\propto\Pi_k(a)\sum_c e^{\mathrm{ELBO}_{kac}-\frac12x_k'S_\rho x_k}.$$

$\Pi_k(a)$ is the share of the prior on the trait's heritability that lies nearest to what prior $k$ expects at $a$, the mean of $W/(W+\sigma^2)$ over its draws of
$W=\sum_j\beta_j^2$, with $\sigma^2=\pi^2/3$ for a yes/no trait. That prior is log-normal in $h^2/(1-h^2)$ with median 0.1 and standard deviation 2 in the log, a choice made on simulated traits.
Under each prior its solutions have weights of their own at every place of the genome, and a posterior draw takes one prior for all of it.
Where the priors' scores lie further from their average than the average lies from zero, the
fit says that the data leave its scores open. Two approximations: the ELBO takes linked effects as independent, and only two shapes are averaged.

**The learned variance is no estimate of heritability.** The data fix where a class's density of log variance lies and how wide it
is. Its mean variance hangs on the far upper tail, which they hardly fix, so it can come out far too large, by a factor that nobody
knows in a real study. The posterior $E\beta_j^2$ doesn't hang on that tail. So a class's share and its enrichment are read from the
posterior.

## Related traits

Yes/no traits of the same people learn from each other once each has its fit (`related_traits`). With $b_e$ the finished effects of trait $e$ on the liability scale and $G=X'X$, trait $d$'s become
$a_{dd}b_d+\sum_ea_{de}b_e$. Its likelihood's score $s_d$ measures $b_e'G\beta_d$ for every $e$: $b_e's_d$ less the chance error that $b_e$ took from people who count for both traits, which
$b_e's_e$ and the correlation of the residuals give. The weights of $m=\sum_ea_{de}b_e$ are 0 or $N(\mu,\tau^2)$; how many are 0, $\mu$ and $\tau^2$ are learned over all pairs. $b_d$ and $m$ are added by their
normal equations, with $E\,b_d'G\beta_d=b_d'Gb_d$ and the same for $m$. The covariates follow at the fit's weights $W$, and the draws' variance falls by what the scores' variance gained.

## Score and its uncertainty

For a new person with covariates $c$ and standardized genotypes $x$: score $x'E\beta$, linear predictor
$c'\hat\alpha+x'E\beta$ with $\hat\alpha=(C'C)^+C'(y-XE\beta)$. Over posterior draws $b_d$, with $\alpha_d=(C'C)^+C'(y-Xb_d)$,

$$\mathrm{Var}(\eta)=\tfrac1K\sum_d\big(c'(\alpha_d-\hat\alpha)+x'(b_d-E\beta)\big)^2+\sigma^2c'(C'C)^+c .$$

A quantitative trait's predictive variance adds $\sigma^2$. A binary trait's risk is
$E\,\mathrm{logit}^{-1}(\eta+a)$, $\eta$ Gaussian around the linear predictor with variance $c'(C'WC)^+c+g$: the covariates' own for each
person, and for everyone the same $g$, the training people's mean of the rest of $\mathrm{Var}(\eta)$. With few cases a person's own
genetic variance is as uncertain as the effects it comes from. $a$ matches the training prevalence (`fast_scoring`, `artifact`).
