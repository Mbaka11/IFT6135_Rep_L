# Assignment 3 — Question 1(d): the sigmoid encoder and its contractive penalty

**Goal:** compute the Jacobian of a sigmoid encoder, bound the contractive penalty by $\tfrac1{16}\|U\|_F^2$, and understand what saturation does to the penalty and why the penalty alone cannot define a useful representation.

- [Assignment statement](../../../../Assigments/IFT6135_A26__Student_/assignment3/en/assignment3_theory_en.tex)
- [Previous: 1(c) — Linear contractive autoencoder](03-linear-contractive-autoencoder.md)

**Status:** notes only; the Question 1 LaTeX answer is blank. This note covers 1(d)(i)–(iii).

## 0. Setup

$$
h(x)=s(Ux+b),\qquad U\in\mathbb{R}^{m\times d},\ b\in\mathbb{R}^m,\qquad s(t)=\frac{1}{1+e^{-t}}\ \text{applied elementwise.}
$$

Write the **pre-activation** $a_j(x)=U_{j,:}\,x+b_j$ (where $U_{j,:}$ is the $j$-th row of $U$) and the **hidden activation** $h_j(x)=s(a_j(x))\in(0,1)$. The contractive penalty is $\|J_h(x)\|_F^2=\sum_{j,k}\big(\partial h_j/\partial x_k\big)^2$.

In the linear case of (c) the Jacobian was the constant matrix $W$. Here the nonlinearity makes it **depend on $x$ through the activations**; that is what the three parts explore.

## 1. Part (i): the Jacobian

Hidden unit $j$ depends on $x$ only through $a_j$, so by the chain rule

$$
\frac{\partial h_j}{\partial x_k}=s'(a_j)\,\frac{\partial a_j}{\partial x_k}=s'(a_j)\,U_{jk}.
$$

The sigmoid derivative is $s'(t)=s(t)\big(1-s(t)\big)$ (differentiate $(1+e^{-t})^{-1}$: $e^{-t}/(1+e^{-t})^2=s(t)\cdot\frac{e^{-t}}{1+e^{-t}}=s(t)(1-s(t))$). Since $s(a_j)=h_j$:

$$
\boxed{\frac{\partial h_j}{\partial x_k}=h_j(1-h_j)\,U_{jk}}
\qquad\Longleftrightarrow\qquad
J_h(x)=\operatorname{diag}\big(h\odot(1-h)\big)\,U .
$$

Row $j$ of the Jacobian is the row $U_{j,:}$ scaled by the scalar $h_j(1-h_j)$. Squaring and summing over $k$ and then $j$:

$$
\boxed{\|J_h(x)\|_F^2=\sum_{j=1}^{m}h_j(x)^2\big(1-h_j(x)\big)^2\ \|U_{j,:}\|_2^2}
$$

Each unit contributes (its squared slope $[h_j(1-h_j)]^2$) $\times$ (its squared weight norm). Compare with the linear case, where the penalty was $\|W\|_F^2$, with no activation factor.

## 2. Part (ii): the bound $\|J_h\|_F^2\le\tfrac1{16}\|U\|_F^2$

For $p\in[0,1]$, complete the square:

$$
p(1-p)=\frac14-\Big(p-\frac12\Big)^2\le\frac14 ,
$$

with equality iff $p=\tfrac12$. Since $h_j\in(0,1)$, $0<h_j(1-h_j)\le\tfrac14$ and so $\big[h_j(1-h_j)\big]^2\le\tfrac1{16}$. Substituting into (i):

$$
\|J_h(x)\|_F^2=\sum_j\big[h_j(1-h_j)\big]^2\|U_{j,:}\|^2
\le\frac1{16}\sum_j\|U_{j,:}\|^2=\boxed{\frac1{16}\|U\|_F^2}.
$$

The last step uses $\|U\|_F^2=\sum_{j,k}U_{jk}^2=\sum_j\|U_{j,:}\|^2$.

**When is it tight?** Equality needs $h_j=\tfrac12$ for every unit, i.e. $Ux+b=0$. Otherwise the inequality is strict.

**Why it matters.** The bound is **independent of $x$** and of the data: it depends only on the weights. It says the contractive penalty can never exceed a small multiple of the weight norm. Conversely it shows one cheap way to reduce the penalty: shrink $U$. Part (iii) shows a second, different way.

**Tiny worked example** (one unit, $d=1$, $U=4$, $b=0$): $J=4\,s(4x)(1-s(4x))$.

| $x$ | $a=4x$ | $h=s(a)$ | $h(1-h)$ | $J$ | $J^2$ vs. bound $U^2/16=1$ |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0.5 | 0.25 | 1.0 | $1.0$ — tight |
| 2 | 8 | 0.999665 | 0.000335 | 0.00134 | $1.8\times10^{-6}$ |

Same weights, same bound, but the Jacobian is **750 times smaller** at $x=2$ than at $x=0$. That is saturation.

## 3. Part (iii): saturation, and why the penalty alone is not enough

**What saturation does.** If unit $j$ saturates near $0$ or $1$, then $h_j(1-h_j)\to0$, so its contribution $[h_j(1-h_j)]^2\|U_{j,:}\|^2$ to the Jacobian **vanishes, whatever the size of $\|U_{j,:}\|$**. The sigmoid is flat there: a small move of $x$ barely changes $h_j$. In the slides' language, the encoder is locally "invariant" along every direction through that unit.

**Consequence: the penalty has cheap ways to reach zero that carry no information.** The penalty $\lambda\|J_h\|_F^2$ is $\ge0$ and is made small by

1. shrinking the weights, $U\to0$ (by the bound of (ii) the penalty then tends to $0$); the code becomes the constant $s(b)$;
2. saturating the units, e.g. making $|b_j|$ large so that $h_j\approx0$ or $1$ for **all** inputs; the code is again constant.

In both cases $h(x)$ (almost) does not depend on $x$, so the decoder cannot recover $x$ from it: **a constant code has zero Jacobian and is useless**. Minimizing $\|J_h\|_F^2$ alone would pick exactly such a degenerate solution; it is the global minimum (value $0$) of the penalty.

**Why the reconstruction term is indispensable.** It forces $h$ to keep the information needed to rebuild $x$, hence to stay sensitive along the directions in which the data vary. The CAE solution is a **compromise** governed by $\lambda$, as we saw in (c): there, for $\lambda\ge2\max_iv_i$ the code was switched off completely ($W=0$). The sigmoid case behaves the same way: too large a $\lambda$ collapses the code.

**A subtler point (worth one sentence).** The penalty is *local*: it measures infinitesimal sensitivity at the training points. A unit with very large weights is nearly a step function: its Jacobian is almost zero everywhere except right at its threshold, yet the unit can still encode one bit about which side of the hyperplane $x$ lies on. So a small penalty does not mean "the code ignores $x$" in every sense; it means "the code is locally flat around the data". This is a reason the penalty alone is not a faithful measure of how useful or robust a representation is, and is another way saturation can lower it without the usual cost.

## Numerical sanity check (not part of the answer)

For random $U\in\mathbb{R}^{3\times2}$ and $b$, I compared the formula $\sum_jh_j^2(1-h_j)^2\|U_{j,:}\|^2$ with a central finite-difference Jacobian at 2000 random inputs: they agree to numerical precision, the bound $\|U\|_F^2/16$ always holds (largest observed ratio $0.99$), and for one unit with $U=(1,2)$ at $Ux+b=0$ the penalty equals the bound exactly ($5/16$).

## What to retain for a concise answer

1. $J_{jk}=h_j(1-h_j)U_{jk}$, so $\|J_h\|_F^2=\sum_jh_j^2(1-h_j)^2\|U_{j,:}\|^2$.
2. $h_j(1-h_j)\le\tfrac14\Rightarrow\|J_h\|_F^2\le\tfrac1{16}\|U\|_F^2$.
3. A saturated unit has $h_j(1-h_j)\approx0$, so it contributes almost nothing to the penalty whatever $\|U_{j,:}\|$. The penalty alone is minimized by a **constant** (or saturated) encoder, which carries no information; the reconstruction term is what keeps the code informative.
