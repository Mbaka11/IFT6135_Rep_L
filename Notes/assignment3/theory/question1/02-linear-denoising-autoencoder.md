# Assignment 3 — Question 1(b): the linear tied-weight denoising autoencoder

**Goal:** compute the DAE loss in closed form for a diagonal linear autoencoder, find all its global minimizers, and see how the optimal weights react to the noise level.

- [Assignment statement](../../../../Assigments/IFT6135_A26__Student_/assignment3/en/assignment3_theory_en.tex)
- [Previous: 1(a) — Regularization mechanism](01-regularization-mechanism.md)

**Status:** notes only; the Question 1 LaTeX answer is blank. This note covers 1(b)(i)–(iii).

## 0. Setup and assumptions

Encoder $h(x)=Wx$, decoder $g(z)=W^\top z$ (tied weights), with

$$
W=\begin{pmatrix}w_1&0\\0&w_2\end{pmatrix},\qquad
\mathbb{E}[x]=0,\qquad
\mathbb{E}[xx^\top]=\begin{pmatrix}v_1&0\\0&v_2\end{pmatrix},\quad v_1,v_2>0 .
$$

The noise is $\xi\sim\mathcal N(0,\sigma^2 I_2)$, $\sigma^2>0$, and I take it **independent of $x$** (it is corruption added to the input). The objective is

$$
\mathcal L_{\mathrm{DAE}}(W)=\mathbb{E}_{x,\xi}\Big[\|x-W^\top W(x+\xi)\|_2^2\Big].
$$

The key simplification: $W$ is diagonal, so

$$
A:=W^\top W=\begin{pmatrix}w_1^2&0\\0&w_2^2\end{pmatrix}=\begin{pmatrix}u_1&0\\0&u_2\end{pmatrix},\qquad u_i=w_i^2\ge 0 .
$$

Everything is then **coordinate-wise**: no mixing between coordinate 1 and 2.

## 1. Part (i): the expected loss

Write the reconstruction error, using $\tilde x=x+\xi$ and $A=\operatorname{diag}(u_1,u_2)$:

$$
x-A(x+\xi)=(I-A)x-A\xi .
$$

Coordinate $i$ of this vector is $(1-u_i)\,x_i-u_i\,\xi_i$. Square it and take the expectation:

$$
\mathbb{E}\big[((1-u_i)x_i-u_i\xi_i)^2\big]
=(1-u_i)^2\,\mathbb{E}[x_i^2]\;-\;2(1-u_i)u_i\,\mathbb{E}[x_i\xi_i]\;+\;u_i^2\,\mathbb{E}[\xi_i^2].
$$

- $\mathbb{E}[x_i^2]=v_i$ (the diagonal of $\mathbb{E}[xx^\top]$);
- $\mathbb{E}[x_i\xi_i]=\mathbb{E}[x_i]\,\mathbb{E}[\xi_i]=0$ because $x$ and $\xi$ are independent and $\mathbb{E}[\xi_i]=0$ (this is the **cross term that vanishes**);
- $\mathbb{E}[\xi_i^2]=\sigma^2$.

Summing over $i=1,2$:

$$
\boxed{\mathcal L_{\mathrm{DAE}}=\sum_{i=1}^{2}\Big[(1-w_i^2)^2\,v_i+w_i^4\,\sigma^2\Big]}
$$

**Matrix check of the same result.** $\mathbb{E}\|(I-A)x-A\xi\|^2=\operatorname{tr}\big[(I-A)\,\mathbb{E}[xx^\top]\,(I-A)^\top\big]+\sigma^2\|A\|_F^2$, which for diagonal $A$ gives the formula above.

**Reading the two terms.** $(1-u_i)^2v_i$ is the *signal loss*: it is zero when $u_i=1$ (perfect copy). $u_i^2\sigma^2$ is the *noise leak*: it grows with $u_i$ because the decoder passes the noise through. Reconstruction wants $u_i$ large; denoising wants it small. This is the whole trade-off of a DAE in two lines. Note that $\mathbb{E}[x]=0$ is not needed for the cross term (independence and $\mathbb{E}[\xi]=0$ suffice); it only makes $\mathbb{E}[xx^\top]$ the covariance.

## 2. Part (ii): global minimizers

The loss is a **sum of two independent terms**, $\mathcal L=f_1(u_1)+f_2(u_2)$, with

$$
f_i(u)=(1-u)^2v_i+u^2\sigma^2,\qquad u\ge 0 .
$$

So we minimize each $f_i$ separately.

**In the variable $u$ the problem is easy.** $f_i$ is a quadratic in $u$ with

$$
f_i'(u)=-2(1-u)v_i+2u\sigma^2,\qquad f_i''(u)=2(v_i+\sigma^2)>0 ,
$$

so it is **strictly convex**. Setting $f_i'(u)=0$:

$$
u(v_i+\sigma^2)=v_i
\quad\Longrightarrow\quad
\boxed{u_i^\star=\frac{v_i}{v_i+\sigma^2}\in(0,1)} .
$$

It satisfies the constraint $u_i\ge 0$, so it is the unique minimizer on $[0,\infty)$. Its value is

$$
f_i(u_i^\star)=\frac{\sigma^4 v_i}{(v_i+\sigma^2)^2}+\frac{v_i^2\sigma^2}{(v_i+\sigma^2)^2}=\frac{v_i\,\sigma^2}{v_i+\sigma^2},
\qquad
\mathcal L^\star=\sum_{i=1}^{2}\frac{v_i\,\sigma^2}{v_i+\sigma^2}.
$$

**Back to $w$.** The loss depends on $w_i$ only through $w_i^2$, and $u_i^\star>0$, so $w_i=\pm\sqrt{u_i^\star}$ with independent signs:

$$
\boxed{(w_1,w_2)\in\Big\{\Big(\pm\sqrt{\tfrac{v_1}{v_1+\sigma^2}},\ \pm\sqrt{\tfrac{v_2}{v_2+\sigma^2}}\Big)\Big\}}
$$

That is **four global minimizers** (distinct since $u_i^\star\neq0$). The sign ambiguity is harmless: $W^\top W$ is the same for all four.

**Why "all" needs care: the loss in $w$ is not convex.** $f_i$ as a function of $w$ is $v_i(1-w^2)^2+\sigma^2w^4$, a double well. Its stationary points are $w=0$ and $w=\pm\sqrt{u_i^\star}$:

- near $w=0$: $f_i\approx v_i-2v_iw^2$, so $w=0$ is a **local maximum**, not a trap;
- hence in 2D the nine stationary points are the combinations of $\{0,\pm\sqrt{u_i^\star}\}$ per coordinate: $(0,0)$ is a maximum, the "mixed" ones such as $(0,\pm\sqrt{u_2^\star})$ are saddles, and only the four with both coordinates non-zero are minima, all with the same value $\mathcal L^\star$, hence all global.

This is why the statement suggests substituting $u_i=w_i^2$: it turns a non-convex problem into a convex one.

## 3. Part (iii): dependence on the noise variance

$$
u_i^\star(\sigma^2)=\frac{v_i}{v_i+\sigma^2}=\frac{1}{1+\sigma^2/v_i}.
$$

It depends on the **signal-to-noise ratio** $v_i/\sigma^2$ of each coordinate. It is **strictly decreasing** in $\sigma^2$ (derivative $-v_i/(v_i+\sigma^2)^2<0$): more noise means smaller squared weights.

Illustration with $v_i=1$:

| $\sigma^2$ | 0.01 | 0.1 | 1 | 10 | 100 |
| --- | --- | --- | --- | --- | --- |
| $u^\star$ | 0.990 | 0.909 | 0.500 | 0.091 | 0.0099 |

**Limits.**

- **$\sigma^2\to0$:** $u_i^\star\to1$, so $W^\top W\to I$ and $w_i\to\pm1$. Without noise there is nothing to remove: the optimum is the **identity map** and $\mathcal L^\star\to0$. This is the unregularized autoencoder's trivial solution, so a DAE with vanishing noise stops regularizing.
- **$\sigma^2\to\infty$:** $u_i^\star\to0$, so $W\to0$ and the output tends to $0=\mathbb{E}[x]$ (the best constant prediction). The input is then pure noise relative to the signal and the network ignores it; $\mathcal L^\star\to v_1+v_2$, the **total variance**.

**Which coordinate shrinks first?** For a given $\sigma^2$, the coordinate with the **smaller variance** has a smaller $u_i^\star$. In words: the DAE keeps the high-variance directions (high SNR) nearly intact and suppresses the low-variance ones, where the noise dominates. That ties back to 1(a): it keeps what is *structure* in the data and drops what looks like noise.

**Connection worth knowing (not required).** $u_i^\star=v_i/(v_i+\sigma^2)$ is exactly the **Wiener gain**: the optimal linear estimate of $x_i$ from $x_i+\xi_i$. The DAE learns a per-direction shrinkage, much like ridge regression shrinks coefficients; here the directions are the coordinate axes because the covariance is diagonal.

## Numerical sanity check (not part of the answer)

I checked the closed forms for $v=(2,0.5)$, $\sigma^2=0.5$: the formula gives $u^\star=(0.8,0.5)$ and $\mathcal L^\star=0.65$. A grid search over $u$ finds the same minimizer and value, and a Monte-Carlo estimate of the original objective at $w=\sqrt{u^\star}$ gives $0.6495$. At the identity $w=(1,1)$ the formula gives $\sum_i\sigma^2=1.0$ and the simulation $0.9985$.

## What to retain for a concise answer

1. Loss: $\sum_i[(1-w_i^2)^2v_i+w_i^4\sigma^2]$, with the cross term vanishing by independence.
2. Substitute $u_i=w_i^2$: convex quadratic, minimizer $u_i^\star=v_i/(v_i+\sigma^2)$; global minimizers $w_i=\pm\sqrt{u_i^\star}$ (four of them).
3. $u_i^\star$ decreases with $\sigma^2$: $\to1$ (identity) as $\sigma^2\to0$, $\to0$ (output $\to\mathbb{E}[x]=0$) as $\sigma^2\to\infty$.
