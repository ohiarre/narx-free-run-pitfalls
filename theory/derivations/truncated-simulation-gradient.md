# Truncated simulation loss for NARX maps and its exact gradient

Status: derived 2026-12-03 (journal phase J, experiment J3). Verification:
`theory/verification/truncated-simulation-gradient-verification.md`. Implementation:
`simulation/python/sidrepro/simnet.py` (`sim_loss`).

## 1. Model and loss

Map $g(\varphi;w)$, $\varphi\in\mathbb R^{d}$, parameters $w\in\mathbb R^{p}$. The regressor has the
output part $[y_{k-1},\ldots,y_{k-n}]$ in its first $n$ entries and an input part $\varphi^u_k$
(lags of $\mathbf u$, optionally $\mathbf u_k$) in the remaining $d-n$ entries.

A window is a start index $s$ with $s\ge n$ and $s+T\le N$ ($N$ = training length). Inside window
$s$, for $t=0,\ldots,T-1$, the simulated output is

$$
\hat y^{s}_{t}=g\big(x^{s}_{t};w\big),\qquad
x^{s}_{t}=\big[\,\hat y^{s}_{t-1},\ldots,\hat y^{s}_{t-n},\ (\varphi^u_{s+t})^\top\big]^\top,
$$

with the convention that $\hat y^{s}_{t-j}=y_{s+t-j}$ (measured) whenever $t-j<0$. The loss over a
set $\mathcal S$ of $W$ windows is

$$
L(w)=\frac{1}{WT}\sum_{s\in\mathcal S}\sum_{t=0}^{T-1}\big(\hat y^{s}_{t}-y_{s+t}\big)^2+\alpha\,\|M w\|^2 ,
$$

with $M$ the diagonal 0/1 matrix that removes biases and intercepts from the penalty.

**Special case $T=1$.** Then $t=0$ only, every output entry of $x^s_0$ is measured, and
$x^s_0=\varphi_s$. With one window at every $s=n,\ldots,N-1$,

$$
L(w)=\frac{1}{N-n}\sum_{s=n}^{N-1}\big(g(\varphi_s;w)-y_s\big)^2+\alpha\|Mw\|^2 ,
$$

the regularised one-step (OSA) criterion.

**Special case: one window, $T=N-n$, linear $g$.** With $g(\varphi;w)=w^\top[\varphi;1]$ and
$\mathcal S=\{n\}$, $\hat y^{n}_t$ is the free run of the ARX/OE predictor from the measured initial
conditions, and $L$ is (up to the factor $1/T$ and the penalty) the OE criterion of
`theory/derivations/oe-vs-arx-criterion.md`.

## 2. Gradient (back-propagation through time)

Fix one window and drop the superscript $s$. Let $e_t=\hat y_t-y_{s+t}$. The data term of the loss
for this window is $\ell=\frac{1}{WT}\sum_t e_t^2$.

Each $\hat y_t$ depends on $w$ directly (through $g$) and indirectly through the earlier simulated
outputs $\hat y_{t-1},\ldots,\hat y_{t-n}$ that appear in $x_t$. Define the total adjoint

$$
\lambda_t=\frac{\mathrm d\ell}{\mathrm d\hat y_t},
$$

the derivative of $\ell$ with respect to $\hat y_t$ including every later use of $\hat y_t$.
$\hat y_t$ enters the loss directly through $e_t$, and enters $x_{t+j}$ in position $j$ (the $j$-th
output entry) for $j=1,\ldots,n$ as long as $t+j\le T-1$. By the chain rule,

$$
\lambda_t=\frac{2e_t}{WT}+\sum_{j=1}^{\min(n,\,T-1-t)}\lambda_{t+j}\,\frac{\partial g}{\partial x_{(j)}}\big(x_{t+j};w\big),
$$

where $x_{(j)}$ denotes the $j$-th entry of the regressor. The recursion runs backwards from
$t=T-1$, where the sum is empty and $\lambda_{T-1}=2e_{T-1}/(WT)$.

The parameter gradient collects the direct dependence of every $\hat y_t$ on $w$, weighted by the
total adjoint:

$$
\frac{\mathrm d\ell}{\mathrm dw}=\sum_{t=0}^{T-1}\lambda_t\,\frac{\partial g}{\partial w}\big(x_t;w\big).
$$

*Justification.* Write the forward pass as the composition $\hat y_t=g(x_t(\hat y_{<t});w)$. The
total derivative of $\ell$ with respect to $w$ is the sum over every occurrence of $w$ of the partial
derivative at that occurrence times the total derivative of $\ell$ with respect to the quantity it
produces; $w$ occurs once per step, in $\hat y_t=g(x_t;w)$, and the total derivative of $\ell$ with
respect to $\hat y_t$ is $\lambda_t$ by definition. Measured initial conditions do not depend on
$w$, so no adjoint flows into them.

Summing over windows and adding the penalty gradient,

$$
\nabla L(w)=\sum_{s\in\mathcal S}\sum_{t=0}^{T-1}\lambda^{s}_t\,\frac{\partial g}{\partial w}\big(x^{s}_t;w\big)+2\alpha\,M^\top M\,w .
$$

## 3. The two maps

**MLP** (one hidden layer, $H$ units): $h=\tanh(W_1x+b_1)$, $g=w_2^\top h+b_2$. With
$\delta=(w_2\odot(1-h\odot h))$,

$$
\frac{\partial g}{\partial W_1}=\delta\,x^\top,\quad
\frac{\partial g}{\partial b_1}=\delta,\quad
\frac{\partial g}{\partial w_2}=h,\quad
\frac{\partial g}{\partial b_2}=1,\quad
\frac{\partial g}{\partial x}=W_1^\top\delta .
$$

These follow from $\frac{\mathrm d}{\mathrm da}\tanh a=1-\tanh^2a$ and the chain rule.

**Degree-2 polynomial**: $g=c+g_1^\top x+x^\top Qx$ with $Q$ upper triangular (one parameter per
monomial $x_ix_j$, $i\le j$, the monomial set of scikit-learn's `PolynomialFeatures(degree=2)`).
Then

$$
\frac{\partial g}{\partial c}=1,\quad
\frac{\partial g}{\partial g_1}=x,\quad
\frac{\partial g}{\partial Q_{ij}}=x_ix_j\ (i\le j),\quad
\frac{\partial g}{\partial x}=g_1+(Q+Q^\top)x .
$$

The last one: $\partial(x^\top Qx)/\partial x=(Q+Q^\top)x$ for any square $Q$.

## 4. Closed form for the polynomial OSA problem

For $T=1$ the polynomial loss is a ridge regression on the monomial features $F$ (rows
$[1,x^\top,(x_ix_j)_{i\le j}]$, $N'$ rows):

$$
L(w)=\frac1{N'}\|Fw-y\|^2+\alpha\,w^\top Dw,\qquad D=M^\top M .
$$

Setting the gradient $\frac{2}{N'}F^\top(Fw-y)+2\alpha Dw$ to zero gives the primal normal equations

$$
\Big(\tfrac1{N'}F^\top F+\alpha D\Big)w=\tfrac1{N'}F^\top y .
$$

When $F$ has more columns than rows, the equivalent dual form is used. Split $F=[\mathbf 1,G]$,
$w=[w_0;v]$; only $v$ is penalised. Minimising over $w_0$ for fixed $v$ gives
$w_0=\bar y-\bar g^\top v$ ($\bar g$ the column means of $G$). Substituting, with
$G_c=G-\mathbf 1\bar g^\top$ and $y_c=y-\bar y\mathbf 1$, the problem in $v$ is

$$
\min_v\ \tfrac1{N'}\|G_cv-y_c\|^2+\alpha\|v\|^2,
$$

whose stationarity condition $(G_c^\top G_c+N'\alpha I)v=G_c^\top y_c$ is solved by

$$
v=G_c^\top a,\qquad (G_cG_c^\top+N'\alpha I)\,a=y_c ,
$$

because $(G_c^\top G_c+N'\alpha I)G_c^\top=G_c^\top(G_cG_c^\top+N'\alpha I)$. The system for $a$ is
$N'\times N'$ instead of $p\times p$.
