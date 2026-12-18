# The model

One page: what is assumed, what is computed, and where the computation is an approximation. Code names in
parentheses say where each formula lives.

**Notation.** $n$ training rows, $p$ variants $j$, covariates $C$ (intercept first, rank $k$), $H$ the projector on $C$'s
span, $X_P=(I-H)X$, $y_P=(I-H)y$, $s_j=\lVert x_{Pj}\rVert^2$. Columns of $X$ are standardized; $D_j$ is column $j$ before that.

## Likelihood

**A measured trait:** $y=C\alpha+X\beta+e$, $e\sim N(0,\sigma^2 I)$, $\alpha$ flat. Integrating $\alpha$ leaves
$y_P\sim N(X_P\beta,\sigma^2 I)$ on $n-k$ dimensions, which is where the $n-k$ in every noise formula comes from.

**A yes/no trait:** $y_i\sim\mathrm{Bernoulli}(\mathrm{logit}^{-1}\eta_i)$, $\eta=C\alpha+X\beta$, so effects are on the log odds. Where cases are few,
covariates can separate them by chance. So each of the $n$ people also has $-(\eta_i-\mathrm{logit}\,\bar y)^2/(2n\pi^2/3)$, one observation's worth in all,
which keeps $\alpha$ finite (`binary_likelihood`).

The likelihood is written about log odds $\eta^0$ that all of a trait's samples share (`yes_no_terms`). There person $i$ has the chance $p_i$ of being a case, the weight
$w_i=p_i(1-p_i)$ and the response $\eta^0_i+(y_i-p_i)/w_i$, to both of which the weak prior adds its small part, and the trait is like a measured one with weights $w$ and $\sigma^2=1$.
A variant that few people or few cases carry is far from this parabola. So its effect $b$, given all others, has the log likelihood

$$b\,g_j-K_j(b+B_j),\qquad g_j=\sum_ix_{ij}(y_i-p_i),\qquad K_j(u)=\min_a\sum_i\log\big(1+p_i(e^{a+ux_{ij}}-1)\big)-p_i(a+ux_{ij}),$$

$B_j$ being what the others have moved along the variant's own genotype since $\eta^0$. This is exact for variants that aren't linked, for perfect copies, and wherever $K_j$ is a
parabola; elsewhere it is an approximation. A curve in closed form stands for $K_j$. It has the derivatives of $K_j$ at 0 up to the third, and the fourth too where such a curve can have both. Far out its slope never
falls short of the score $g_j$, which goes first where they disagree. Covariates other than the intercept enter by the share of the variant's variance that they leave. $\eta^0$ begins at the covariates' and is moved to the
samples' average a few times while the law is learned.

## The law of the effects

Variant $j$ acts with chance $p_j$, and then its effect has a log-normal variance. Otherwise the variance is one small number (`effect_law`):

$$\beta_j\sim p_j\int N(0,u_je^t)\,N(t;\mu,\omega^2)\,dt+(1-p_j)\,N(0,u_je^{\nu}).$$

Four numbers say this for the trait: the log odds of acting, $\mu$, $\log\omega$ and $\nu$. Every column $d_j$ of the variants (`annotation_design.LawColumns`: frequency, structural variants and
their length, repeats, short indels, annotations) has two more. One times $d_j$ is added to $\mathrm{logit}\,p_j$, the other to $\log u_j$. A column either hardly matters or it does,
and the answer is the average over both.

Where all numbers of the columns are 0, with $D_j$ the stored column, $G_j$ the true genotype and $r_j^2$ the reliability,

$$\log u_j=\log\mathrm{Var}D_j-\tfrac12\log\mathrm{Var}G_j+\mathrm{const},\qquad\mathrm{Var}G_j=\mathrm{Var}D_j/r_j^2.$$

So an effect per allele has a variance that goes with $(\mathrm{Var}G_j)^{-1/2}$, as published for many traits, and the frequency's own numbers say how far this trait is from it. $D_j$ is
taken as a calibrated mean of $G_j$. What imputation lost is then already in $\mathrm{Var}D_j$: with $r_j^2$ as a further factor an imputed variant would be shrunk twice.

Columns that are equal in all people of the fit keep an effect each, with their own $u_j$ and $p_j$.

## Samples of the effects

Between linked variants the posterior has many far modes, so it is sampled and not maximized (`piece_chains`, `posterior_chains`). A Gibbs chain draws one effect after another given all
others. For a precision $P=s_j/\sigma^2$ and a shift $h=x_{Pj}'(r+x_{Pj}\beta_j)/\sigma^2$, $r=y_P-X_P\beta$, a node with the variance $v$ has the weight

$$\frac{\pi_v}{\sqrt{1+vP}}\exp\frac{h^2v}{2(1+vP)},\qquad\text{and there}\quad\beta_j\sim N(hc,c),\quad c=\frac v{1+vP}.$$

A chain also trades effects between linked variants. For a yes/no trait the weights come from the variant's own likelihood above.

After every read of the genotypes a chain draws a factor $c$ on all its effects and $c^2$ on all their prior variances, with $s=X_P\beta$ from the density

$$e^{(c\,s'y_P-\frac12c^2s's)/\sigma^2}\,\Pi(c^2),$$

because few people or few cases can hardly tell the overall size. $\Pi$ is the prior on the heritability $h^2$ that these variances expect: log-normal in $h^2/(1-h^2)$ with median 0.1 and standard deviation 2
in the log, a choice made on simulated traits (`prior_average`). For a yes/no trait all this is in the metric of $\eta^0$, with $\sigma^2=1$: the overall size is drawn from the parabola, also where a variant's own likelihood
isn't one, and the noise beside $h^2$ is the logistic law's, $\pi^2/3$. A measured trait's chain then draws its $\sigma^2$ given the residual.

The posterior mean is the average of the means that each effect has given the others, which varies less than that of the effects drawn. The $K$ draws are whole states of the chains.

## Learning the law

While chains sample the effects at the law's numbers $x$, the average over them of each effect's own slope is that of the exact evidence, for a yes/no trait under the likelihood as approximated above (`law_learning`),

$$\nabla_x\log p(y\mid x)=E\Big[\sum_j\nabla_x\log p(\beta_j\mid x)\,\Big|\,y,x\Big],$$

and the pieces of the genome, whose slopes scatter, give the information. Two starts, with few large effects and with many small ones, learn a law each from chains of their own. A measured trait has settled where the
average of their scores has stopped changing, a yes/no trait where the two agree or it can't tell their laws apart, and neither still moves (`settled`).

**The learned variance is no estimate of heritability.** The law's mean variance hangs on the far end of the log-normal, which grows with $e^{\omega^2/2}$ and which the data hardly fix. The
posterior $E\beta_j^2$ doesn't hang on it. So a class's share and its enrichment are read from the posterior.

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
