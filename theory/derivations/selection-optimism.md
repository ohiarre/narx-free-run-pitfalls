# Optimism of selecting the best of K models on the scored data

Status: derived 2026-12-03 (journal phase J). Verification:
`theory/verification/selection-optimism-verification.md`.

## 1. Setting

$K$ candidate models (regressor and lag choices) have been fitted on a training block. Each is
scored on a test block, giving random scores $T_1,\ldots,T_K$ (randomness: noise in the test
block). Let $\mu_i=\mathbb E[T_i]$ be the expected test score of candidate $i$, the quantity a
reader takes the reported number to estimate. Let $T'_1,\ldots,T'_K$ be the scores on a fresh test
block from the same distribution, independent of $T_1,\ldots,T_K$.

**Rule O (oracle / leaky):** choose $\hat\imath=\arg\max_iT_i$ and report $T_{\hat\imath}=\max_iT_i$.

**Rule V (validation):** choose $\hat\jmath$ from validation scores $V_1,\ldots,V_K$ that are
independent of the test block, and report $T_{\hat\jmath}$.

## 2. Rule O is optimistic

For every outcome and every fixed $j$,

$$
\max_iT_i\ \ge\ T_j .
$$

Taking expectations (monotonicity of expectation),

$$
\mathbb E\big[\max_iT_i\big]\ \ge\ \mathbb E[T_j]=\mu_j\quad\text{for every }j,
$$

hence

$$
\mathbb E\big[\max_iT_i\big]\ \ge\ \max_j\mu_j .
$$

The expected score of the selected model on fresh data cannot exceed the best expected score,
because $\hat\imath$ is one of the $K$ candidates and is independent of $T'$:

$$
\mathbb E\big[T'_{\hat\imath}\big]=\mathbb E\Big[\mathbb E\big[T'_{\hat\imath}\,\big|\,\hat\imath\big]\Big]=\mathbb E\big[\mu_{\hat\imath}\big]\ \le\ \max_j\mu_j .
$$

Combining the two displays,

$$
\mathbb E\big[\text{reported under O}\big]=\mathbb E\big[\max_iT_i\big]\ \ge\ \max_j\mu_j\ \ge\ \mathbb E\big[T'_{\hat\imath}\big].
$$

The reported number overestimates the fresh-data performance of the chosen model on average.

**Strictness.** A sufficient condition for strictness of the first inequality is that, with positive
probability, the maximiser of $T$ is a candidate whose mean is below $\max_j\mu_j$. It is not
necessary: with tied means the gap is still strictly positive whenever test noise can change the
winner (Monte Carlo check by an independent check, 2026-12-07: two candidates of equal mean
0.700 give $E[\max T]=0.728$). It is an equality only if one candidate wins on every outcome.

## 3. Rule V is unbiased for its choice

$\hat\jmath$ is a function of $V$ only, and $V$ is independent of the test block. Then

$$
\mathbb E\big[T_{\hat\jmath}\,\big|\,\hat\jmath\big]=\mu_{\hat\jmath}
=\mathbb E\big[T'_{\hat\jmath}\,\big|\,\hat\jmath\big],
$$

so the reported test score is an unbiased estimate of the chosen model's fresh-data score.

## 4. What is measured

For each split and seed we compute the empirical optimism

$$
\Delta=\max_iT_i-T_{\hat\jmath}\ \ge 0 ,
$$

which is non-negative by construction (the maximum is at least any single element). It is not
itself the bias of Section 2 (that would need fresh data), but it is the amount by which a
test-selected headline exceeds the validation-selected one on the same test block. The paper's
Fig. 3 rule selects on the total record, which contains the test block, so it is a mixture of
rules O and "select on training data"; Section 2 applies to its test-block part.

## 5. Decomposition when fresh data exist (added 2026-12-13, S5; used with S1, run 50)

Let $G_i$ be the score of candidate $i$ on a fresh record from the same system (independent of the test and
validation blocks), $\hat\imath=\arg\max_iT_i$ (S-test) and $\hat\jmath$ the validation choice (S-val). With
$\Delta=T_{\hat\imath}-T_{\hat\jmath}$ and $\Delta_G=G_{\hat\imath}-G_{\hat\jmath}$, define
$b=\Delta-\Delta_G$. Rearranging,

$$
b=\big(T_{\hat\imath}-G_{\hat\imath}\big)-\big(T_{\hat\jmath}-G_{\hat\jmath}\big),
$$

an identity (no assumption). Under the assumptions of Sections 2–3 with $G$ in the role of $T'$ and the
fresh-record mean of candidate $i$ equal to $\mu_i$:
$\mathbb E[T_{\hat\imath}-G_{\hat\imath}]=\mathbb E[\max_iT_i]-\mathbb E[\mu_{\hat\imath}]\ge\max_j\mu_j-\mathbb E[\mu_{\hat\imath}]\ge0$
(Section 2), and $\mathbb E[T_{\hat\jmath}-G_{\hat\jmath}]=\mathbb E[\mu_{\hat\jmath}]-\mathbb E[\mu_{\hat\jmath}]=0$
(Section 3). Hence $\mathbb E[b]\ge0$: $b$ is the selection bias of the test choice, and $\Delta_G$ is the
genuine fresh-data difference between the two choices, of either sign. For adjacent blocks of one time series,
and in S1 where the validation and test free runs start from measured outputs of the preceding block, the
independence of $V$ and $T$ holds only approximately, so $\mathbb E[b]\ge0$ is a prediction, not a guarantee.
With a next block $N$ in place of $G$, $\beta=\Delta-\Delta_N$ has the same form; it estimates $b$ only if the
next block has the same law as the fresh record (no drift), and then $\mathbb E[\beta-b]=\mathbb E[\Delta_G-\Delta_N]=0$.

**Correction 2026-12-13 (after the identification-methods review of S5).** The condition "fresh-record mean
of candidate $i$ equal to $\mu_i$" is substantive and does not hold in level in S1: $R^2$ is a ratio to the
variance of the scored block, and a 120-sample block of the slow benchmark output has a smaller variance than a
5000-sample record. Post hoc (`s1_posthoc_checks2.py`, `s1_posthoc2.csv`), in the output-error scenarios both
chosen models score 0.06–0.11 lower on the test block than on the fresh record on average. Write
$\mathbb E[T_i]=\mu_i$ and $\mathbb E[G_i]=\mu_i-c_i$ with a candidate-dependent offset $c_i$. Then
$\mathbb E[b]=\{\mathbb E[\max_iT_i]-\mathbb E[\mu_{\hat\imath}]\}+\mathbb E[c_{\hat\imath}-c_{\hat\jmath}]$: the first
term is the selection bias ($\ge0$), the second the offset difference of the two chosen models, which vanishes
if $c_i$ is the same for all candidates. $b$ is therefore the excess of the test choice relative to the
validation choice; it equals the selection bias up to that offset difference. Likewise
$\mathbb E[\beta-b]=\mathbb E[(G-N)_{\hat\imath}-(G-N)_{\hat\jmath}]$ is zero if the mean offset between $G_i$ and $N_i$
is the same for all candidates, for example with equal block length and the same law, not merely the same law;
$\beta$ itself compares two 120-sample blocks and carries no length offset. In S1 the observed
$\mathbb E[\beta-b]\approx0$ (interval containing zero in 16/16, narrow outside L-EE K=24) is consistent with a
small offset difference between the two chosen models, but does not prove it.

**Further conditions (2026-12-13, after the independent check of §5).** (a) All expectations
are conditional on the fitted candidates (the training block), so $\mu_i$, $c_i$ and the independence
statements are given the training data. (b) $\mathbb E[G_{\hat\imath}]=\mathbb E[\mu_{\hat\imath}-c_{\hat\imath}]$
and $\mathbb E[G_{\hat\jmath}]=\mathbb E[\mu_{\hat\jmath}-c_{\hat\jmath}]$ need $G$ independent of $T$ and of $V$;
in S1 the fresh record is a separate simulated record, so this holds by construction. (c) Sign: with
$\mathbb E[G_i]=\mu_i-c_i$, the S1 finding that test-block $R^2$ lies below fresh $R^2$ means $c_i<0$. The
observed mean $T-G$ of the S-test choice is (selection bias) $+\,\mathbb E[c_{\hat\imath}]$, so only the S-val
choice measures its offset directly. (d) $\mathbb E[\beta-b]=0$ with equal offsets also needs $N$ independent
of $T$ and $V$. In S1 the next-block free run starts from the measured outputs at the end of the test block
(`run_s1_synth_selection.py`, `g_next` with `v_end=f.e_end`), so $N$ is only approximately independent of
$T$; a positive correlation would make $\mathbb E[\beta]$ understate the selection bias (independent Monte
Carlo, $\rho=0.5$: $\mathbb E[\beta]$ about half the bias). (e) The run-53 means that drop replicate-folds with a
diverged fresh score condition on an event that depends on $G$, which the expectations above do not cover;
those rows (L-EE, $K=24$) are reported with that caveat.

## Assumptions

Scores have finite expectation; the fresh block $T'$ is identically distributed with and
independent of the scored block. Chronological blocks of one well are not independent draws, so
Section 2 is a statement about the selection mechanism, not a calibrated bias estimate.
