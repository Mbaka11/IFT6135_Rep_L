# Assignment 3 — Question 3.1 and 3.2: GAN multiple-choice questions

**Goal:** answer 3.1 (which statement about a trained GAN is false) and 3.2 (which cost is the non-saturating generator cost), with a one-line reason each.

- [Assignment statement](../../../../Assigments/IFT6135_A26__Student_/assignment3/en/assignment3_theory_en.tex)
- Course material: `Slides/GANs.pdf` (GAN objective, GAN theory, "GAN Theory ... in practice").

**Status:** notes only; the Question 3 LaTeX answer is blank.

## Setup (from the slides)

$$
\min_G\max_D\ \mathbb{E}_{x\sim P_r}[\log D(x)]+\mathbb{E}_{\tilde x\sim P_g}[\log(1-D(\tilde x))],\qquad \tilde x=G(z),\ z\sim p(z).
$$

$D$ outputs the probability that its input is **real** (from $P_r$) rather than produced by $G$. The optimal discriminator is $D^*(x)=p_r(x)/(p_r(x)+p_g(x))$.

## 3.1 — Which proposition is false?

| Statement | True? | Why |
| --- | --- | --- |
| (a) The generator aims to learn the distribution of apple images | True | $G$ is trained so that $P_gpprox P_r$, the distribution of the real apple images. |
| (b) The discriminator can be used to classify apple vs. non-apple | True (approximately) | $D(x)$ is the probability that $x$ comes from the data, i.e. looks like a real apple; a non-apple image is out of distribution and gets a low score. |
| (c) After training, the discriminator loss reaches a constant value | **False** | $G$ and $D$ are trained against each other, so the losses keep oscillating and need not settle. The constant value $\log4$ (with $D^*=\tfrac12$) only holds at the theoretical equilibrium, which is rarely reached in practice. |
| (d) The generator can produce unseen images of apples | True | $G$ maps new noise $z$ to new samples from $P_g$; it is not a lookup of the training set. |

**Answer: (c).**

Decision history: a first draft answered (b) ("$D$ never saw non-apples"). Changed to (c) on review: (b) is defensible as true, and 3.5 of the same assignment stresses that GAN loss values do not indicate convergence. I believe the question comes from a Stanford CS230 exam with key (c), but I could not find the source online to confirm.

## 3.2 — Non-saturating generator cost

$G$ **minimizes** its cost. The original (saturating) generator cost comes from the minimax objective, $\frac1m\sum_i\log(1-D(G(z^{(i)})))$, which is option (a). The non-saturating cost keeps the same goal (make $D$ say "real" on fake samples) but with a different function:

$$
J^{(G)}=-\frac1m\sum_{i=1}^m\log D\big(G(z^{(i)})\big)\qquad\text{option (b).}
$$

Options (c) and (d) write $G(D(z))$, i.e. they apply the generator to the output of the discriminator: this makes no sense (type error), so they are out.

**Answer: (b).**

**Why it is called non-saturating** (this is also what 3.4 asks later). Early in training $D$ easily rejects fakes, so $D(G(z))\approx0$. Write $D=\sigma(a)$ with logit $a$:

- saturating: $\dfrac{d}{da}\log(1-\sigma(a))=-\sigma(a)\to0$ — the gradient **vanishes** exactly when the generator is bad and most needs a signal;
- non-saturating: $\dfrac{d}{da}\big[-\log\sigma(a)\big]=-(1-\sigma(a))\to-1$ — the gradient stays **large** there.

Both have the same optimum direction (push $D(G(z))$ up), but the second gives usable gradients at the start. The slides say the same: the minimax objective gives vanishing gradients as the discriminator saturates, hence the heuristic objective $\max_G\mathbb{E}[\log D(\tilde x)]$.

## What to retain for a concise answer

1. 3.1: **(c)**. GAN losses oscillate in an adversarial game and need not reach a constant; the equilibrium $D=\tfrac12$ is rarely reached.
2. 3.2: **(b)**, $J^{(G)}=-\frac1m\sum\log D(G(z))$. (c) and (d) are ill-formed ($G(D(z))$).
