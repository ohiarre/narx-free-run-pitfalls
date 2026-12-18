# What the delayed free run (D2) simulates

Status: derived 2026-12-03 (journal phase J). Verification: `theory/verification/delayed-free-run-verification.md`.
Source of the behaviour: the phase 4 report, Section 3 (D2), and `simulation/python/sidrepro/narx.py`,
`predict_fs_delayed`, which emulates the free-run routine of the authors' public code
(github.com/prj-phcp/sklearn-sid, read 2026-10-22). D2 is an undocumented behaviour of that code;
nothing here asserts how it arose.

## 1. Setting and notation

Scalar output $y_k$, input vector $\mathbf u_k\in\mathbb R^m$, lag order $n\ge 1$. The regressor at
time $k$ is

$$
\varphi_k=\big[\,y_{k-1},\ldots,y_{k-n},\ \mathbf u_{k-1}^\top,\ldots,\mathbf u_{k-n}^\top\,(,\ \mathbf u_k^\top)\big]^\top ,
$$

where the bracketed current-time block is present only in the $u_k$ configurations. A fitted
one-step model is a map $f$ with $\hat y_k=f(\varphi_k)$.

The free run of the paper (Section 3.6) feeds back simulated outputs:

$$
\hat y_k=f(\hat\varphi_k),\qquad
\hat\varphi_k=\big[\,\hat y_{k-1},\ldots,\hat y_{k-n},\ \mathbf u_{k-1}^\top,\ldots,\mathbf u_{k-n}^\top\,(,\ \mathbf u_k^\top)\big]^\top,
\qquad k\ge n,
$$

with $\hat y_j=y_j$ for $j<n$ (measured initial conditions).

The delayed free run D2 evaluates the regressor of the previous time step:

$$
\hat y_n=f(\hat\varphi_n),\qquad \hat y_k=f(\hat\varphi_{k-1}),\quad k\ge n+1 .
$$

Assumption A1: the scored samples are $k\ge n+1$; the single sample $k=n$ is the same in both
recursions and is ignored below.

## 2. General (nonlinear) $f$

Write out $\hat\varphi_{k-1}$ for $k\ge n+1$:

$$
\hat\varphi_{k-1}=\big[\,\hat y_{k-2},\ldots,\hat y_{k-1-n},\ \mathbf u_{k-2}^\top,\ldots,\mathbf u_{k-1-n}^\top\,(,\ \mathbf u_{k-1}^\top)\big]^\top .
$$

So D2 is the correct free run of a different model, namely the model whose regressor at time $k$
has every entry delayed by one more sample:

$$
\hat y_k=f\big(\hat y_{k-2},\ldots,\hat y_{k-n-1},\ \mathbf u_{k-2},\ldots,\mathbf u_{k-n-1}\,(,\ \mathbf u_{k-1})\big).
$$

Equilibria. Let $\mathbf u_k\equiv\mathbf u^\ast$ be constant. A constant sequence $\hat y_k\equiv
y^\ast$ is a solution of the correct free run if and only if

$$
y^\ast=f(y^\ast,\ldots,y^\ast,\mathbf u^\ast,\ldots,\mathbf u^\ast).
$$

Substituting the constant sequences into the D2 recursion gives exactly the same equation, because
every argument of $f$ is again $y^\ast$ or $\mathbf u^\ast$. Hence:

**Result 1.** For any map $f$, the correct free run and D2 have the same set of equilibria for every
constant input. D2 changes only the transient behaviour.

## 3. Linear $f$ (ARX with intercept)

Let

$$
f(\varphi)=\sum_{j=1}^{n}a_j\,y_{k-j}+\sum_{j=j_0}^{n}\mathbf b_j^\top\mathbf u_{k-j}+c ,
$$

with $j_0=1$ without and $j_0=0$ with the current-time input. Define the backward-shift operator
$q^{-1}x_k=x_{k-1}$ and the polynomials

$$
A(q)=1-\sum_{j=1}^{n}a_j q^{-j},\qquad
B(q)=\sum_{j=j_0}^{n}\mathbf b_j^\top q^{-j}.
$$

**Correct free run.** Moving the output terms to the left,

$$
\hat y_k-\sum_{j=1}^{n}a_j\hat y_{k-j}=\sum_{j=j_0}^{n}\mathbf b_j^\top\mathbf u_{k-j}+c ,
$$

that is

$$
A(q)\,\hat y_k=B(q)\,\mathbf u_k+c .
$$

**D2.** For $k\ge n+1$,

$$
\hat y_k=\sum_{j=1}^{n}a_j\,\hat y_{k-1-j}+\sum_{j=j_0}^{n}\mathbf b_j^\top\mathbf u_{k-1-j}+c .
$$

The first sum is $q^{-1}$ applied to $\sum_j a_j\hat y_{k-j}=(1-A(q))\hat y_k$. The second sum is
$q^{-1}$ applied to $B(q)\mathbf u_k$. Therefore

$$
\hat y_k=q^{-1}\big(1-A(q)\big)\hat y_k+q^{-1}B(q)\,\mathbf u_k+c .
$$

Collecting the $\hat y$ terms,

$$
\big(1-q^{-1}+q^{-1}A(q)\big)\hat y_k=q^{-1}B(q)\,\mathbf u_k+c .
$$

Define

$$
A_D(q)=1-q^{-1}+q^{-1}A(q).
$$

Expanding $q^{-1}A(q)=q^{-1}-\sum_j a_j q^{-j-1}$ gives

$$
A_D(q)=1-\sum_{j=1}^{n}a_j\,q^{-(j+1)} .
$$

**Result 2 (transfer functions).** The correct free run realises

$$
G(q)=\frac{B(q)}{A(q)},
$$

and D2 realises

$$
G_D(q)=\frac{q^{-1}B(q)}{A_D(q)}=\frac{q^{-1}B(q)}{1-\sum_{j=1}^{n}a_j q^{-(j+1)}} .
$$

The constant $c$ enters both through $1/A(1)$ and $1/A_D(1)$ respectively.

**Static gain.** At $q=1$,

$$
A_D(1)=1-1+A(1)=A(1),
$$

and $q^{-1}B(q)$ at $q=1$ equals $B(1)$. Hence

$$
G_D(1)=\frac{B(1)}{A(1)}=G(1),
$$

and the steady-state output for constant input, $(B(1)\mathbf u^\ast+c)/A(1)$, is the same. This
is Result 1 for the linear case.

**Poles.** Multiplying $A(z)$ by $z^{n}$ and $A_D(z)$ by $z^{n+1}$ gives the characteristic
polynomials

$$
P(z)=z^{n}-\sum_{j=1}^{n}a_j z^{n-j},\qquad
P_D(z)=z^{n+1}-\sum_{j=1}^{n}a_j z^{n-j}.
$$

Their difference is

$$
P_D(z)-P(z)=z^{n+1}-z^{n}=z^{n}(z-1),
$$

so

$$
P_D(z)=P(z)+z^{n}(z-1).
$$

**Result 3.** D2 adds one pole, moves the poles (except a root at $z=0$ when $a_n=0$ and a root at $z=1$ when
$A(1)=0$, which $P$ and $P_D$ share; correction 2026-12-07, internal review), and adds one sample of pure input delay, while
keeping the static gain. In general the poles of $P_D$ are not those of $P$; stability is not
preserved in general (Section 4, case b).

## 4. Two special cases

**(a) First order.** $n=1$, $P(z)=z-a_1$. Then

$$
P_D(z)=z^{2}-a_1 .
$$

For $0<a_1<1$ the D2 poles are $\pm\sqrt{a_1}$. Since $\sqrt{a_1}>a_1$ on $(0,1)$, the D2
transient decays more slowly, and the pole $-\sqrt{a_1}$ adds a mode that alternates in sign.
Stability is preserved in this case ($|a_1|<1\iff\sqrt{|a_1|}<1$).

**(b) Second order, stable ARX, unstable D2.** Take poles $0.8$ and $0.7$:

$$
P(z)=(z-0.8)(z-0.7)=z^{2}-1.5z+0.56,\qquad a_1=1.5,\ a_2=-0.56 .
$$

Then

$$
P_D(z)=z^{3}-1.5z+0.56 .
$$

At $z=-1$: $P_D(-1)=-1+1.5+0.56=1.06>0$. As $z\to-\infty$, $P_D(z)\to-\infty$. By continuity
$P_D$ has a real root below $-1$, so the D2 recursion of this stable ARX model is unstable.

## 5. Static soft sensor: what D2 costs a perfect model

Consider a model that is exact and static in the current input, $\hat y_k=g(\mathbf u_k)=y_k$ for
all $k$ (the limit of the $u_k$ configurations when the output lags carry no information). Under
D2 the current-time slot holds $\mathbf u_{k-1}$, so

$$
\hat y_k=g(\mathbf u_{k-1})=y_{k-1}.
$$

Let the scored samples be $k=1,\ldots,N-1$ and write $e_k=y_k-\bar y$ with $\bar y$ the mean over the
scored samples. The residual sum of squares is

$$
\sum_{k=1}^{N-1}(y_k-y_{k-1})^2=\sum_{k=1}^{N-1}(e_k-e_{k-1})^2 .
$$

Expanding the square,

$$
\sum_{k=1}^{N-1}(e_k-e_{k-1})^2=\sum_{k=1}^{N-1}e_k^2+\sum_{k=1}^{N-1}e_{k-1}^2-2\sum_{k=1}^{N-1}e_k e_{k-1}.
$$

Let $S=\sum_{k=1}^{N-1}e_k^2$ and $C=\sum_{k=1}^{N-1}e_k e_{k-1}$. The middle sum equals
$S+e_0^2-e_{N-1}^2$. Hence

$$
\sum_{k=1}^{N-1}(y_k-y_{k-1})^2=2S-2C+e_0^2-e_{N-1}^2 .
$$

With $R^2=1-\text{RSS}/S$ and the lag-one sample autocorrelation $r_1=C/S$,

$$
R^2_{D2}=1-\frac{2S-2C+e_0^2-e_{N-1}^2}{S}=2r_1-1-\frac{e_0^2-e_{N-1}^2}{S}.
$$

**Result 4.** For a perfect static model, D2 scores

$$
R^2_{D2}=2r_1-1-\frac{e_0^2-e_{N-1}^2}{S}\approx 2r_1-1 ,
$$

where the end-point term vanishes relative to $S$ as $N$ grows. A record whose output changes in
large day-to-day steps (shut-ins) has $r_1$ well below one, and D2 then caps the score of even a
perfect soft sensor well below one. The value of $r_1$ for the case-study well is a computation,
reported in run 33 (`simulation/parameters/run-20261203-33-d2-ceiling.md`).

## Conditions

Results 1–3 hold for every $n\ge1$, $m\ge1$, both configurations, and any coefficients. Result 4
assumes an exact static model and uses the plain sample mean of the scored samples.
