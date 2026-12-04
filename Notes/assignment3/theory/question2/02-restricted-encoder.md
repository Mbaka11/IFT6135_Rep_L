# Assignment 3 — Question 2(b): restricted encoder (sees only $x_1$)

**Goal:** group the ELBO by $x_1$, find the optimal $\alpha_0,\alpha_1$ for each model, justify that they are maxima, and report $\mathcal L_M^*$.

- [Assignment statement](../../../../Assigments/IFT6135_A26__Student_/assignment3/en/assignment3_theory_en.tex)
- [Previous: 2(a) — Exact inference](01-exact-inference.md)
- Course material: `Slides/VAE.pdf`.

**Status:** notes only; the Question 2 LaTeX answer is blank.

## 1. Grouping by $x_1$

The encoder depends on $x$ only through $x_1$, so write $x=(a,x_2)$ with $a\in\{0,1\}$:

$$
\mathcal L_M(\alpha)=\sum_{a\in\{0,1\}}\mathcal L_M^{(a)}(\alpha_a),\qquad
\mathcal L_M^{(a)}(\alpha_a)=\sum_{x_2}r(a,x_2)\sum_z q_a(z)\log\frac{p(z)\,p_M(a,x_2\mid z)}{q_a(z)},
$$

with $q_a(1)=\alpha_a$, $q_a(0)=1-\alpha_a$. The two groups share no parameter, so each $\alpha_a$ is optimized **separately**.

Let $R_a=\sum_{x_2}r(a,x_2)$ (here $R_0=R_1=0.5$) and
$c_a(z)=\sum_{x_2}r(a,x_2)\log\big(p(z)\,p_M(a,x_2\mid z)\big)$. Then

$$
\mathcal L_M^{(a)}=\sum_z q_a(z)\,c_a(z)-R_a\sum_z q_a(z)\log q_a(z).
$$

## 2. Optimal $\alpha_a$ (derivation)

This is $R_a\cdot$(a Gibbs-type functional): it is **concave** in $q_a$ (linear term plus $R_a$ times the entropy, which is concave). Differentiating in $\alpha_a$ (with $q_a(1)=\alpha_a$, $q_a(0)=1-\alpha_a$):

$$
\frac{d\mathcal L^{(a)}}{d\alpha_a}=c_a(1)-c_a(0)-R_a\log\frac{\alpha_a}{1-\alpha_a}=0
\ \Longrightarrow\
\frac{\alpha_a}{1-\alpha_a}=\exp\!\Big(\frac{c_a(1)-c_a(0)}{R_a}\Big).
$$

Since $\mathcal L^{(a)}$ is concave and the derivative goes from $+\infty$ (at $\alpha\to0$) to $-\infty$ (at $\alpha\to1$), this stationary point is the unique maximizer. In general $q_a(z)\propto\exp\big(c_a(z)/R_a\big)$, which is the normalized geometric mean of the joint $p(z)p_M(x\mid z)$ under $r(x_2\mid x_1=a)$.

Maximum value: $\mathcal L^{(a)*}=R_a\log\sum_z\exp\big(c_a(z)/R_a\big)$.

## 3. Model B

$p_B(x\mid0)=p_B(x\mid1)$ so $c_a(0)=c_a(1)$ and

$$
\alpha_0^*=\alpha_1^*=\tfrac12 .
$$

Each group gives $-0.6096$, so $\mathcal L_B^*=-1.2193$. This equals $\ell_B$: here the optimal encoder equals the exact posterior (0.5 everywhere, 2(a)), so the gap is zero (see part (c)).

## 4. Model A

For $a=0$: $r(x_2\mid x_1=0)=(0.8,0.2)$ and the joints are $p(1)p_A(x\mid1)/p(0)p_A(x\mid0)=p_A(x\mid1)/p_A(x\mid0)$:

$$
\frac{\alpha_0}{1-\alpha_0}=\Big(\frac{0.08}{0.72}\Big)^{0.8}\Big(\frac{0.16}{0.04}\Big)^{0.2}
=\Big(\tfrac19\Big)^{0.8}4^{0.2}=0.2275
\ \Rightarrow\ \alpha_0^*=\frac{0.2275}{1.2275}=\mathbf{0.1853}.
$$

By the symmetry of the table ($x_1\leftrightarrow1-x_1$ swaps the two decoder columns), $\alpha_1^*=1-\alpha_0^*=\mathbf{0.8147}$.

Maximum ELBO: each group gives $-0.69737$, so $\mathcal L_A^*=\mathbf{-1.3947}$.

(Compare with $\ell_A=-1.1935$: the ELBO is much lower than the likelihood, because the encoder cannot see $x_2$. See (c).)

## Summary table

| | $\alpha_0^*$ | $\alpha_1^*$ | $\mathcal L_M^*$ | $\ell_M$ |
| --- | --- | --- | --- | --- |
| A | 0.1853 | 0.8147 | $-1.3947$ | $-1.1935$ |
| B | 0.5000 | 0.5000 | $-1.2193$ | $-1.2193$ |

Notice the **ranking flips**: the likelihood prefers A, the restricted ELBO prefers B ($-1.2193>-1.3947$). Part (c) explains why.

## Numerical check (not part of the answer)

A grid search over $\alpha\in(0,1)$ (200 000 points) gives the same maximizers and values: $\alpha_0=0.18535$, $\alpha_1=0.81465$, group value $-0.697365$ for A; $0.5$ and $-0.609641$ for B.

## What to retain for a concise answer

1. Group by $x_1$: the two groups are independent, optimize each $\alpha_a$ alone.
2. Each group is concave in $\alpha_a$; setting the derivative to $0$ gives $\alpha_a/(1-\alpha_a)=\exp\big((c_a(1)-c_a(0))/R_a\big)$.
3. B: $\alpha=0.5,0.5$, $\mathcal L_B^*=-1.2193$. A: $\alpha_0=0.1853$, $\alpha_1=0.8147$, $\mathcal L_A^*=-1.3947$. ELBO prefers B.
