# A denominator parametrisation with every pole strictly inside a disc of radius r < 1

Status: derived 2026-12-03 (journal phase J, experiment J2). Verification:
`theory/verification/stable-reflection-parametrisation-verification.md`. Implementation:
`simulation/python/sidrepro/oe_stable.py`.

The step-up recursion below is the classical Schur–Cohn / Levinson recursion. Source: Söderström &
Stoica (1989), Complement C8.2 (`literature/notes/soderstrom1989sysid.md`; note added after this file
was written, update 2026-12-07); the statements and proofs are written out in full so that the
result stands on its own.

## 1. Notation

A real monic polynomial of degree $i$ is written

$$
P_i(z)=z^{i}+p_{i,1}z^{i-1}+\cdots+p_{i,i}.
$$

Its reciprocal polynomial is

$$
\tilde P_i(z)=z^{i}P_i(1/z)=p_{i,i}z^{i}+p_{i,i-1}z^{i-1}+\cdots+p_{i,1}z+1 ,
$$

that is, the coefficient vector reversed. $\mathbb D=\{z:|z|<1\}$ is the open unit disc and
$\mathbb T=\{z:|z|=1\}$ the unit circle. A polynomial is called Schur stable if all its roots are
in $\mathbb D$.

**Lemma 0.** For real coefficients and $z\in\mathbb T$, $|\tilde P_i(z)|=|P_i(z)|$.

*Proof.* On $\mathbb T$, $1/z=\bar z$. With real coefficients $P_i(\bar z)=\overline{P_i(z)}$.
Hence

$$
|\tilde P_i(z)|=|z|^{i}\,|P_i(\bar z)|=1\cdot|\overline{P_i(z)}|=|P_i(z)|. \qquad\square
$$

## 2. Step-up recursion

Given $\kappa_1,\ldots,\kappa_n\in\mathbb R$, define

$$
P_0(z)=1,\qquad P_i(z)=z\,P_{i-1}(z)+\kappa_i\,\tilde P_{i-1}(z),\quad i=1,\ldots,n .
$$

Here $\tilde P_{i-1}(z)=z^{i-1}P_{i-1}(1/z)$ has degree at most $i-1$, so $P_i$ is monic of degree
$i$. In coefficients (descending powers), with $p_{i-1,0}=1$,

$$
p_{i,j}=p_{i-1,j}+\kappa_i\,p_{i-1,i-j},\qquad j=1,\ldots,i-1,\qquad p_{i,i}=\kappa_i .
$$

**Theorem 1 (stability).** If $|\kappa_i|<1$ for $i=1,\ldots,n$, then $P_n$ is Schur stable.

*Proof by induction.* $P_0=1$ has no roots. Assume $P_{i-1}$ is Schur stable (all $i-1$ roots in
$\mathbb D$). Then $P_{i-1}$ has no root on $\mathbb T$, so $|P_{i-1}(z)|>0$ on $\mathbb T$. For
$z\in\mathbb T$, by Lemma 0,

$$
|\kappa_i\tilde P_{i-1}(z)|=|\kappa_i|\,|P_{i-1}(z)|<|P_{i-1}(z)|=|z\,P_{i-1}(z)| .
$$

Rouché's theorem applied to $g(z)=zP_{i-1}(z)$ and $h(z)=\kappa_i\tilde P_{i-1}(z)$ on the closed
unit disc (both are polynomials, hence analytic, and $|h|<|g|$ on $\mathbb T$) says that $g+h=P_i$
and $g$ have the same number of zeros in $\mathbb D$, counted with multiplicity. $g=zP_{i-1}$ has
the zero $z=0$ and the $i-1$ zeros of $P_{i-1}$, all in $\mathbb D$: $i$ zeros. $P_i$ has degree
$i$, so all its zeros are in $\mathbb D$. $\square$

**Theorem 2 (every stable polynomial is reached).** If $P_n$ is monic, real and Schur stable, there
are unique $\kappa_1,\ldots,\kappa_n$ with $|\kappa_i|<1$ that generate it.

*Proof.* Let $P_i$ be Schur stable of degree $i$. The constant coefficient is $p_{i,i}=(-1)^i\prod
z_l$ over the roots, so $|p_{i,i}|=\prod|z_l|<1$. Set $\kappa_i=p_{i,i}$. Suppose for the moment that
$P_i=zP_{i-1}+\kappa_i\tilde P_{i-1}$ for some monic $P_{i-1}$ of degree $i-1$ (this is what we
construct below). Its reciprocal is

$$
\tilde P_i(z)=z^{i}P_i(1/z)=z^{i}\Big[\tfrac1z P_{i-1}(1/z)+\kappa_i\,z^{-(i-1)}P_{i-1}(z)\Big]
=z^{i-1}P_{i-1}(1/z)+\kappa_i\,zP_{i-1}(z),
$$

that is

$$
\tilde P_i(z)=\tilde P_{i-1}(z)+\kappa_i\,z P_{i-1}(z).
$$

Multiply this by $\kappa_i$ and subtract it from $P_i=zP_{i-1}+\kappa_i\tilde P_{i-1}$:

$$
P_i(z)-\kappa_i\tilde P_i(z)=(1-\kappa_i^{2})\,zP_{i-1}(z).
$$

Since $|\kappa_i|<1$, $1-\kappa_i^2>0$ and

$$
P_{i-1}(z)=\frac{P_i(z)-\kappa_i\tilde P_i(z)}{(1-\kappa_i^{2})\,z}.
$$

The numerator vanishes at $z=0$ (its constant term is $p_{i,i}-\kappa_i\cdot1=0$), so $P_{i-1}$ is a
polynomial; its leading coefficient is $(1-\kappa_i^2)/(1-\kappa_i^2)=1$, so it is monic of degree
$i-1$. It does generate $P_i$: reversing (as degree-$i$ polynomials) both sides of
$(1-\kappa_i^2)zP_{i-1}=P_i-\kappa_i\tilde P_i$ gives $(1-\kappa_i^2)\tilde P_{i-1}=\tilde P_i-\kappa_iP_i$, hence

$$
zP_{i-1}+\kappa_i\tilde P_{i-1}=\frac{P_i-\kappa_i\tilde P_i+\kappa_i\tilde P_i-\kappa_i^2P_i}{1-\kappa_i^2}=P_i .
$$

It remains to show that $P_{i-1}$ is Schur stable. On $\mathbb T$, Lemma 0 gives
$|\kappa_i\tilde P_i|=|\kappa_i||P_i|<|P_i|$, and $P_i\ne0$ on $\mathbb T$. By Rouché,
$P_i-\kappa_i\tilde P_i$ has the same number of zeros in $\mathbb D$ as $P_i$, namely $i$. That
polynomial equals $(1-\kappa_i^2)zP_{i-1}(z)$, whose zeros are $0$ and the zeros of $P_{i-1}$; since
it has degree $i$ and all $i$ zeros lie in $\mathbb D$, every zero of $P_{i-1}$ lies in
$\mathbb D$. Iterating down to $P_0$ gives $\kappa_n,\ldots,\kappa_1$. Uniqueness: each step fixes
$\kappa_i=p_{i,i}$ and then $P_{i-1}$ uniquely. $\square$

This is the step-down recursion used in `oe_stable.step_down`.

## 3. Unconstrained coordinates

With $\kappa_i=\kappa_{\max}\tanh\eta_i$, $0<\kappa_{\max}\le1$, every $\eta\in\mathbb R^n$ gives
$|\kappa_i|<1$, and Theorem 1 applies. Since $\tanh$ is a bijection $\mathbb R\to(-1,1)$, the map
$\eta\mapsto P_n$ is onto the set of Schur-stable monic polynomials whose reflection coefficients
satisfy $|\kappa_i|<\kappa_{\max}$; with $\kappa_{\max}=1$ this is the whole stable set
(Theorem 2). The implementation uses $\kappa_{\max}=1-10^{-6}$ so that $\tanh$ rounding to $\pm1$
in floating point cannot produce $|\kappa_i|=1$.

## 4. Radius scaling

Let $0<r<1$ and $P_n$ Schur stable with roots $z_l$. Define

$$
F^\ast(z)=r^{n}P_n(z/r).
$$

Then $F^\ast(w)=0\iff P_n(w/r)=0\iff w=r z_l$, so the roots of $F^\ast$ are $rz_l$ and

$$
|rz_l|=r|z_l|<r .
$$

$F^\ast$ is monic: the leading term of $r^n(z/r)^n$ is $z^n$. Its coefficients are

$$
F^\ast(z)=\sum_{j=0}^{n}p_{n,j}\,r^{n}\,(z/r)^{n-j}=\sum_{j=0}^{n}\big(p_{n,j}r^{j}\big)z^{n-j}.
$$

The OE denominator is $F(q)=1-\sum_j f_jq^{-j}$, with characteristic polynomial
$z^n-\sum_jf_jz^{n-j}$. Matching coefficients,

$$
f_j=-r^{j}p_{n,j},\qquad j=1,\ldots,n .
$$

Conversely every monic polynomial with all roots in $|z|<r$ is $r^nP(z/r)$ for the Schur-stable
$P(z)=r^{-n}F^\ast(rz)$, so the scaled map is onto that set.

**Result.** The map $\eta\mapsto f(\eta)$ defined by $\kappa_i=\kappa_{\max}\tanh\eta_i$, the
step-up recursion and $f_j=-r^jp_{n,j}$ gives, for every finite $\eta$, an OE denominator whose
poles all have modulus less than $r$. The implementation uses $r=0.995$.

## 5. Why the margin $r<1$ is needed in floating point

Theorems 1–2 are exact statements. The simulator uses the floating-point coefficients $f_j$. For
$n$ near 20 and many $|\kappa_i|$ close to one, the roots of $P_n$ cluster near $\mathbb T$, and the
root locations are then very sensitive to coefficient perturbations (a cluster of $m$ nearby roots
moves by roughly the $m$-th root of the perturbation). Rounding of the coefficients can then put a
root of the stored polynomial outside $\mathbb D$. This was observed, not assumed (verification
note, check V3). The implementation therefore (i) scales by $r=0.995$ and (ii) tests every trial
point of the search with an exact rational-arithmetic Schur–Cohn test of the stored float
coefficients (`oe_stable.schur_stable_exact`), rejecting the rare points that fail it. The count of
such rejections is recorded for every fit.

## 6. Derivative of $f$ with respect to $\eta$

Differentiating the coefficient form of the step-up recursion with respect to $\kappa_l$:

$$
\frac{\partial p_{i,j}}{\partial\kappa_l}=\frac{\partial p_{i-1,j}}{\partial\kappa_l}+\kappa_i\frac{\partial p_{i-1,i-j}}{\partial\kappa_l}+\delta_{il}\,p_{i-1,i-j},
$$

for $j=1,\ldots,i$, with $p_{i-1,i}=0$ and $p_{i-1,0}=1$, and $\partial p_{0,\cdot}/\partial\kappa=0$.
By the chain rule,

$$
\frac{\partial f_j}{\partial\eta_l}=-r^{j}\,\frac{\partial p_{n,j}}{\partial\kappa_l}\,\kappa_{\max}\big(1-\tanh^2\eta_l\big).
$$

The search uses the OE sensitivity $\partial\hat y_k/\partial f$ of `sidrepro/oe.py` (derived in
`theory/derivations/oe-vs-arx-criterion.md`) multiplied by this matrix.
