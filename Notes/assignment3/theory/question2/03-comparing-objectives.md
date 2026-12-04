# Assignment 3 — Question 2(c): comparing the ELBO and the log-likelihood

**Goal:** show that $\ell_M-\mathcal L_M(\alpha)$ is an average KL divergence between the encoder and the exact posterior, evaluate it at the optimal encoders of (b), and say whether the ELBO selects the same model as the likelihood.

- [Assignment statement](../../../../Assigments/IFT6135_A26__Student_/assignment3/en/assignment3_theory_en.tex)
- Previous: [2(a)](01-exact-inference.md), [2(b)](02-restricted-encoder.md)
- Course material: `Slides/VAE.pdf` (ELBO = log-likelihood minus KL to the posterior).

**Status:** notes only; the Question 2 LaTeX answer is blank.

## 1. The identity

For one observation $x$, since $\sum_z q(z\mid x_1)=1$, we can write $\log p_M(x)=\sum_z q(z\mid x_1)\log p_M(x)$. Subtract the ELBO term and use Bayes, $p_M(x)\,p_M(z\mid x)=p(z)\,p_M(x\mid z)$:

$$
\log p_M(x)-\sum_z q\log\frac{p(z)\,p_M(x\mid z)}{q}
=\sum_z q\,\log\frac{q\;p_M(x)}{p(z)\,p_M(x\mid z)}
=\sum_z q\log\frac{q(z\mid x_1)}{p_M(z\mid x)} .
$$

Average over $r(x)$:

$$
\boxed{\ell_M-\mathcal L_M(\alpha)=\sum_x r(x)\,\mathrm{KL}\big(q_\alpha(z\mid x_1)\,\|\,p_M(z\mid x)\big)\ \ge0 }
$$

So $\mathcal L_M\le\ell_M$ always (the ELBO is a lower bound), with equality iff $q=p_M(z\mid x)$ for every $x$ with $r(x)>0$.

## 2. Evaluating the gap at the optimal encoders

Binary KL: $\mathrm{KL}(q\|p)=q\ln\frac qp+(1-q)\ln\frac{1-q}{1-p}$.

**Model B.** $q=0.5$ and the exact posterior is $0.5$ everywhere: every KL is $0$, so $\ell_B-\mathcal L_B^*=\mathbf{0}$ (check: $-1.2193-(-1.2193)=0$).

**Model A.** $\alpha_0^*=0.1853$, $\alpha_1^*=0.8147$; exact posteriors $(0.1,0.8,0.2,0.9)$ for $(00,01,10,11)$.

| $x$ | $r(x)$ | $q$ | exact posterior | KL |
| --- | --- | --- | --- | --- |
| (0,0) | 0.4 | 0.1853 | 0.1 | 0.0332 |
| (0,1) | 0.1 | 0.1853 | 0.8 | 0.8731 |
| (1,0) | 0.1 | 0.8147 | 0.2 | 0.8731 |
| (1,1) | 0.4 | 0.8147 | 0.9 | 0.0332 |

$$
\ell_A-\mathcal L_A^*=0.8(0.0332)+0.2(0.8731)=\mathbf{0.2012}.
$$

Check: $-1.1935-(-1.3947)=0.2012$. ✓.

## 3. Same model selection? No

| | $\ell_M$ | $\mathcal L_M^*$ (restricted encoder) | gap |
| --- | --- | --- | --- |
| A | $-1.1935$ | $-1.3947$ | $0.2012$ |
| B | $-1.2193$ | $-1.2193$ | $0$ |

- Likelihood prefers **A** ($-1.1935>-1.2193$).
- The ELBO with the restricted encoder prefers **B** ($-1.2193>-1.3947$).

**Why.** $\mathcal L_M=\ell_M-\text{gap}$. The ELBO mixes two things: how well the model fits the data ($\ell_M$) and how well the encoder can approximate the model's posterior (the gap). Model A is the better model, but its posterior depends on $x_2$ (it is $0.8$ at $(0,1)$ and $0.1$ at $(0,0)$ for the same $x_1=0$), and the encoder cannot see $x_2$, so it pays a large KL ($0.2012$ in total). Model B has a posterior equal to the prior, which the restricted encoder matches exactly, so it pays nothing. The gap for A ($0.2012$) is larger than the likelihood advantage of A ($0.0257$), so the ranking flips.

Takeaway: ELBO-based model comparison is only reliable if the encoder is flexible enough; a poor encoder can make a better model look worse. This is the approximation-gap issue of VAEs from the slides.

## Numerical check (not part of the answer)

Python gives KLs $(0.03321,0.87308,0.87308,0.03321)$ and a weighted sum $0.201181$, which equals $\ell_A-\mathcal L_A^*=0.201181$.

## What to retain for a concise answer

1. $\ell_M-\mathcal L_M=\sum_x r(x)\,\mathrm{KL}(q(z\mid x_1)\,\|\,p_M(z\mid x))$, derived with $p_M(x)p_M(z\mid x)=p(z)p_M(x\mid z)$.
2. Gaps: B $=0$; A $=0.2012$ (KLs $0.0332$ at $(0,0),(1,1)$, $0.8731$ at $(0,1),(1,0)$).
3. The ELBO prefers B, the likelihood prefers A: the ELBO penalizes A because the encoder cannot see $x_2$, which A's posterior depends on.
