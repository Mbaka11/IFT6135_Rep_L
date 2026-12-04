# Assignment 3 — Question 2(a): exact inference and likelihood

**Goal:** for each model (A and B) and each of the four observations, compute the marginal $p_M(x)$, the exact posterior $p_M(z=1\mid x)$, then the data-averaged log-likelihood $\ell_M=\sum_x r(x)\log p_M(x)$, and say which model it prefers.

- [Assignment statement](../../../../Assigments/IFT6135_A26__Student_/assignment3/en/assignment3_theory_en.tex)
- Course material: `Slides/VAE.pdf` (latent-variable models, posterior, ELBO).

**Status:** notes only; the Question 2 LaTeX answer is blank.

## 1. Tools

Prior $p(z=0)=p(z=1)=\tfrac12$. Two formulas are enough.

- Marginal (sum over the latent): $p_M(x)=\sum_z p(z)\,p_M(x\mid z)=\tfrac12\big[p_M(x\mid 0)+p_M(x\mid 1)\big]$.
- Posterior (Bayes): $p_M(z=1\mid x)=\dfrac{p(z=1)\,p_M(x\mid1)}{p_M(x)}=\dfrac{p_M(x\mid 1)}{p_M(x\mid0)+p_M(x\mid1)}$ (the $\tfrac12$ cancels because the prior is uniform).

## 2. Model A

| $x$ | $r(x)$ | $p_A(x\mid0)$ | $p_A(x\mid1)$ | $p_A(x)$ | $p_A(z=1\mid x)$ |
| --- | --- | --- | --- | --- | --- |
| (0,0) | 0.40 | 0.72 | 0.08 | $\tfrac12(0.80)=0.40$ | $0.08/0.80=0.1$ |
| (0,1) | 0.10 | 0.04 | 0.16 | $\tfrac12(0.20)=0.10$ | $0.16/0.20=0.8$ |
| (1,0) | 0.10 | 0.16 | 0.04 | $\tfrac12(0.20)=0.10$ | $0.04/0.20=0.2$ |
| (1,1) | 0.40 | 0.08 | 0.72 | $\tfrac12(0.80)=0.40$ | $0.72/0.80=0.9$ |

Observation: $p_A(x)=r(x)$ exactly, so model A reproduces the data distribution. The latent is informative: the posterior is $0.1$ at $(0,0)$ and $0.9$ at $(1,1)$, so $z$ tends to follow $x_1$.
e$ ... see below).

## 3. Model B

The decoder does not depend on $z$: $p_B(x\mid0)=p_B(x\mid1)$.

| $x$ | $r(x)$ | $p_B(x)$ | $p_B(z=1\mid x)$ |
| --- | --- | --- | --- |
| (0,0) | 0.40 | 0.35 | 0.5 |
| (0,1) | 0.10 | 0.15 | 0.5 |
| (1,0) | 0.10 | 0.15 | 0.5 |
| (1,1) | 0.40 | 0.35 | 0.5 |

The posterior equals the prior (0.5 everywhere): $z$ carries no information about $x$ (**posterior collapse** in the extreme). Model B is a fixed distribution that does not match $r$ (0.35 vs 0.40, 0.15 vs 0.10).

## 4. Log-likelihoods

Since $r=(0.4,0.1,0.1,0.4)$, group the two pairs:

$$
\ell_A=0.8\ln0.4+0.2\ln0.1=0.8(-0.9163)+0.2(-2.3026)=\boxed{-1.1935}
$$

$$
\ell_B=0.8\ln0.35+0.2\ln0.15=0.8(-1.0498)+0.2(-1.8971)=\boxed{-1.2193}
$$

$\ell_A>\ell_B$: the likelihood prefers **A** (difference $0.0257$ nats). This was expected: $\ell_A=-H(r)$, the maximum possible for any model, because $p_A=r$.

## Numerical check (not part of the answer)

Python reproduces all values: $p_A=(0.4,0.1,0.1,0.4)$, posteriors $(0.1,0.8,0.2,0.9)$, $p_B=(0.35,0.15,0.15,0.35)$, $\ell_A=-1.19355$, $\ell_B=-1.21928$.

## What to retain for a concise answer

1. $p_M(x)=\tfrac12[p_M(x\mid0)+p_M(x\mid1)]$ and $p_M(z=1\mid x)=p_M(x\mid1)/(p_M(x\mid0)+p_M(x\mid1))$; give the table of values for A and B.
2. A: $p_A=r$, posteriors $(0.1,0.8,0.2,0.9)$; B: $p_B=(0.35,0.15,0.15,0.35)$, posterior $0.5$ everywhere.
3. $\ell_A=-1.1935>\ell_B=-1.2193$: the likelihood prefers A.
