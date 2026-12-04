# Assignment 3 — Question 2(d): encoder that observes the full input

**Goal:** let the encoder see $x=(x_1,x_2)$ with a free parameter $\beta_x$ per observation, find the optimal encoder and maximum ELBO for each model, compare the ranking, and say whether a larger encoder that still sees only $x_1$ could do the same.

- [Assignment statement](../../../../Assigments/IFT6135_A26__Student_/assignment3/en/assignment3_theory_en.tex)
- Previous: [2(a)](01-exact-inference.md), [2(b)](02-restricted-encoder.md), [2(c)](03-comparing-objectives.md)

**Status:** notes only; the Question 2 LaTeX answer is blank.

## 1. Optimal encoder

By (c), with $q(z\mid x)$ now free for each $x$,

$$
\ell_M-\mathcal L_M=\sum_x r(x)\,\mathrm{KL}\big(q(z\mid x)\,\|\,p_M(z\mid x)\big)\ge0,
$$

and each KL is $0$ iff $q(\cdot\mid x)=p_M(\cdot\mid x)$. Since the $\beta_x$ are separate for each $x$ (no shared parameter), they can all be set to this value at once. So

$$
\boxed{\beta_x^*=p_M(z=1\mid x),\qquad \mathcal L_M^*=\ell_M}.
$$

(The same result follows by maximizing term by term: $\beta_x/(1-\beta_x)=p(1)p_M(x\mid1)/(p(0)p_M(x\mid0))$.)

- **Model A:** $\beta^*=(0.1,\,0.8,\,0.2,\,0.9)$ for $(00,01,10,11)$, $\mathcal L_A^*=\ell_A=\mathbf{-1.1935}$.
- **Model B:** $\beta^*=0.5$ for all $x$, $\mathcal L_B^*=\ell_B=\mathbf{-1.2193}$.

## 2. Ranking

$\mathcal L_A^*=-1.1935>\mathcal L_B^*=-1.2193$: the ELBO now **prefers A**, the same as the likelihood. The ranking that flipped in (b) is restored, because the gap is $0$ for both models.

Compare with (b): there the gap of A was $0.2012$ and made A look worse than B. Seeing $x_2$ removes that.

## 3. Could a bigger encoder that sees only $x_1$ do the same? No

The restricted encoder $q(z\mid x_1)$ can take **any** value for each of the two values of $x_1$; in (b) we optimized $\alpha_0,\alpha_1\in[0,1]$ freely, so these two numbers already describe every possible function of $x_1$. A bigger network (more layers, more width, more training) cannot do better, because its output is still a function of $x_1$ only.

The obstacle is the **information**, not the capacity. For model A the exact posterior is different for inputs with the same $x_1$:

- $x_1=0$: $p_A(z=1\mid x)=0.1$ at $x_2=0$ and $0.8$ at $x_2=1$,
- $x_1=1$: $0.2$ at $x_2=0$ and $0.9$ at $x_2=1$.

A function of $x_1$ cannot equal both, so the KL gap cannot reach $0$: the best possible is the value found in (b), $0.2012$. For model B the posterior is $0.5$ for every $x$ and does not depend on $x_2$, so the restricted encoder was already optimal there (and a bigger one adds nothing).

This is the **amortization/information** limit: an encoder can only match the posterior if its input contains what the posterior depends on.

## What to retain for a concise answer

1. $\beta_x^*=p_M(z=1\mid x)$ (KL $=0$ for every $x$), so $\mathcal L_M^*=\ell_M$: A $=-1.1935$ with $\beta=(0.1,0.8,0.2,0.9)$; B $=-1.2193$ with $\beta=0.5$.
2. The ranking is now A $>$ B, as for the likelihood.
3. A larger encoder seeing only $x_1$ cannot reach this: any function of $x_1$ is already covered by $\alpha_0,\alpha_1$, and A's posterior depends on $x_2$ too, so the gap stays at $0.2012$.
