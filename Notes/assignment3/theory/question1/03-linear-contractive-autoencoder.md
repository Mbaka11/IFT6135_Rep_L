# Assignment 3 — Question 1(c): the linear contractive autoencoder

**Goal:** compute the Jacobian and the CAE objective for the same linear model as in (b), find the optimal squared weights as functions of $\lambda$ (with the constraint $u_i=w_i^2\ge0$), and test whether a single $\lambda$ can reproduce the DAE solution.

- [Assignment statement](../../../../Assigments/IFT6135_A26__Student_/assignment3/en/assignment3_theory_en.tex)
- [Previous: 1(b) — Linear denoising autoencoder](02-linear-denoising-autoencoder.md)

**Status:** notes only; the Question 1 LaTeX answer is blank. This note covers 1(c)(i)–(iii).

## 0. Setup

Same model and data as in (b): $h(x)=Wx$, $g(z)=W^\top z$, $W=\operatorname{diag}(w_1,w_2)$, $\mathbb{E}[x]=0$, $\mathbb{E}[xx^\top]=\operatorname{diag}(v_1,v_2)$ with $v_i>0$. With $u_i=w_i^2$ and $A=W^\top W=\operatorname{diag}(u_1,u_2)$. The objective is

$$
\mathcal L_{\mathrm{CAE}}(W)=\mathbb{E}_x\Big[\|x-W^\top Wx\|_2^2+\lambda\|J_h(x)\|_F^2\Big],\qquad\lambda\ge0 .
$$

There is **no noise** here: the input to the encoder is the clean $x$.

## 1. Part (i): Jacobian and objective

$h(x)=Wx$ is linear, so its Jacobian is the matrix itself and does not depend on $x$:

$$
J_h(x)=\frac{\partial h}{\partial x}=W=\begin{pmatrix}w_1&0\\0&w_2\end{pmatrix},
\qquad
\|J_h(x)\|_F^2=w_1^2+w_2^2=u_1+u_2 .
$$

Since it is constant, the expectation over $x$ of the penalty is just $\lambda(u_1+u_2)$.

The reconstruction term is $x-Ax=(I-A)x$, and $\mathbb{E}\|(I-A)x\|^2=\sum_i(1-u_i)^2\,\mathbb{E}[x_i^2]=\sum_i(1-u_i)^2v_i$ (the covariance is diagonal, so there are no cross terms). Hence

$$
\boxed{\mathcal L_{\mathrm{CAE}}=\sum_{i=1}^{2}\Big[(1-w_i^2)^2\,v_i+\lambda\,w_i^2\Big]}
$$

**Compare with the DAE of (b)**, $\sum_i[(1-u_i)^2v_i+\sigma^2u_i^2]$. The reconstruction part is identical; only the penalty differs:

| | penalty in terms of $u_i=w_i^2$ | as a norm |
| --- | --- | --- |
| DAE | $\sigma^2\sum_i u_i^2$ — **quadratic** in $u_i$ | $\sigma^2\|W^\top W\|_F^2=\sigma^2\|J_{g\circ h}\|_F^2$ |
| CAE | $\lambda\sum_i u_i$ — **linear** in $u_i$ | $\lambda\|W\|_F^2=\lambda\|J_h\|_F^2$ |

This is the first-order relation from note 1(a) made exact: for a *linear* model the Taylor expansion has no remainder, so the DAE is exactly "reconstruction $+\ \sigma^2\|J_{g\circ h}\|_F^2$", while the CAE penalizes the encoder only. The linear-versus-quadratic difference is what drives everything below.

## 2. Part (ii): optimal $u_i$, with the constraint

The loss separates again, $\mathcal L=f_1(u_1)+f_2(u_2)$, with

$$
f_i(u)=(1-u)^2v_i+\lambda u,\qquad u\ge0 .
$$

$f_i'(u)=-2(1-u)v_i+\lambda$ and $f_i''(u)=2v_i>0$: strictly convex, so there is one minimizer on $[0,\infty)$.

**Stationary point.** $f_i'(u)=0\Rightarrow u=1-\dfrac{\lambda}{2v_i}$. This is admissible only if it is $\ge0$, i.e. $\lambda\le2v_i$.

**Constraint active.** If $\lambda>2v_i$, then $f_i'(0)=\lambda-2v_i>0$ and $f_i'$ only increases, so $f_i$ is increasing on all of $[0,\infty)$ and the minimum sits at the boundary $u=0$. At $\lambda=2v_i$ both cases give $0$. Therefore

$$
\boxed{u_i^\star=\Big(1-\frac{\lambda}{2v_i}\Big)_+=\max\Big(0,\;1-\frac{\lambda}{2v_i}\Big)}
$$

Minimum values: $f_i(u_i^\star)=\lambda-\dfrac{\lambda^2}{4v_i}$ if $\lambda\le2v_i$, and $f_i(0)=v_i$ if $\lambda\ge2v_i$ (the two agree at $\lambda=2v_i$, where both equal $v_i$).

In terms of $w_i$: $w_i=\pm\sqrt{u_i^\star}$ when $\lambda<2v_i$ (two minimizers), and $w_i=0$ when $\lambda\ge2v_i$ (the loss $v_i(1-w^2)^2+\lambda w^2$ has second derivative $2\lambda-4v_i\ge0$ at $0$, so $w=0$ is a minimizer, and it is the unique one).

**Behaviour.**

- $\lambda=0$: $u_i^\star=1$, the identity (no regularization), as in the DAE with $\sigma^2\to0$.
- As $\lambda$ grows, $u_i^\star$ decreases **linearly** and the **smaller-variance coordinate hits zero first** (at $\lambda=2v_i$). For $\lambda\ge2\max(v_1,v_2)$ the whole code is switched off: $W=0$.
- This is a real difference from the DAE: the DAE's $u_i^\star=v_i/(v_i+\sigma^2)$ is always strictly positive for any finite $\sigma^2$, while the CAE produces **exact zeros** (a threshold). The reason is the linear penalty $\lambda u_i$ (L1-like in $u$): it has a non-zero slope at $u=0$, so it can overpower the reconstruction slope $-2v_i$. The DAE's quadratic penalty has zero slope at $u=0$, so it never reaches the boundary.

## 3. Part (iii): can one $\lambda$ reproduce the DAE?

**DAE optimum** for $v_1=1$, $v_2=4$, $\sigma^2=1$, using $u_i^\star=v_i/(v_i+\sigma^2)$ from (b):

$$
u_1^{\mathrm{DAE}}=\frac{1}{1+1}=\frac12,\qquad u_2^{\mathrm{DAE}}=\frac{4}{4+1}=\frac45 .
$$

**What $\lambda$ would match each coordinate?** Both targets are strictly positive, so the CAE must be in the unconstrained regime, $u_i^{\mathrm{CAE}}=1-\lambda/(2v_i)$:

- coordinate 1: $1-\dfrac{\lambda}{2}=\dfrac12\Rightarrow\lambda=1$;
- coordinate 2: $1-\dfrac{\lambda}{8}=\dfrac45\Rightarrow\lambda=\dfrac85=1.6$.

The two requirements conflict, and $\lambda=1$ and $\lambda=1.6$ are both admissible ($\le 2v_i$), so there is no hidden clamping to rescue it. **No single $\lambda\ge0$ gives the DAE's squared weights.** For instance $\lambda=1$ yields $(u_1,u_2)=(0.5,\,0.875)$ and $\lambda=1.6$ yields $(0.2,\,0.8)$: neither equals $(0.5,\,0.8)$.

**General reason.** Compare the "missing fraction" $1-u_i$ (how far from the identity):

$$
\text{DAE: }1-u_i=\frac{\sigma^2}{v_i+\sigma^2},\qquad
\text{CAE: }1-u_i=\frac{\lambda}{2v_i}.
$$

They coincide for coordinate $i$ iff $\lambda=\dfrac{2\sigma^2v_i}{v_i+\sigma^2}$. That value depends on $v_i$, so one $\lambda$ works for both coordinates only if $v_1=v_2$ (isotropic data). With $v=(1,4)$, $\sigma^2=1$ the required values are $1$ and $8/5$. So the two regularizers shrink **differently across directions**: the DAE's shrinkage follows the signal-to-noise ratio $v_i/(v_i+\sigma^2)$, the CAE's follows $1/v_i$. This is the answer to "are they equivalent?" in part (e).

## Numerical sanity check (not part of the answer)

A grid search over $u$ reproduces the formulas: for $v=1$, $\lambda=1$ gives $u^\star=0.5$ (value $0.75$); for $v=4$, $\lambda=1$ gives $0.875$; $v=1$, $\lambda=1.6$ gives $0.2$; $v=4$, $\lambda=1.6$ gives $0.8$. In the clamped case, $v=1$ with $\lambda=2$ or $3$ gives $u^\star=0$ with value $1=v$, while $v=4$, $\lambda=3$ gives $0.625$ (value $2.4375$).

## What to retain for a concise answer

1. $J_h=W$ (constant), $\|J_h\|_F^2=w_1^2+w_2^2$; objective $\sum_i[(1-w_i^2)^2v_i+\lambda w_i^2]$.
2. $u_i^\star=\max\big(0,\,1-\lambda/(2v_i)\big)$; the constraint is active when $\lambda\ge2v_i$.
3. DAE targets $(1/2,\,4/5)$ would need $\lambda=1$ and $\lambda=8/5$: **no single $\lambda$**; in general it requires $v_1=v_2$.
