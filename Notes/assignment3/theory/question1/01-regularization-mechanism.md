# Assignment 3 — Question 1(a): how DAEs and CAEs regularize

**Goal:** explain, for denoising (DAE) and contractive (CAE) autoencoders, *what is fed to the encoder*, *what is reconstructed*, *what is penalized*, and *which property of the representation this encourages*.

- [Assignment statement](../../../../Assigments/IFT6135_A26__Student_/assignment3/en/assignment3_theory_en.tex)
- Course material: `Slides/14_autoencoders.pdf` — sections *Denoising autoencoder*, *Contractive autoencoder* and *Which autoencoder?*.

**Status:** notes only; the Question 1 LaTeX answer is blank. This note covers 1(a) only. Parts (b)–(e) reuse the objects defined here.

## 1. Why regularize an autoencoder at all?

Setup of the question: encoder $h:\mathbb{R}^d\to\mathbb{R}^m$, decoder $g:\mathbb{R}^m\to\mathbb{R}^d$, reconstruction $\hat x=g(h(x))$, loss $\ell(x,\hat x)=\|x-\hat x\|_2^2$.

Training on this loss alone is not enough. When the hidden layer is **overcomplete** ($m\ge d$, see the slides), the network can learn $g\circ h=\mathrm{id}$: the loss is zero, but the code is just a copy of the input and tells us nothing about the data. The slides call these *uninteresting solutions*. Both methods add a constraint that makes copying impossible or costly, so the code must capture the **structure of the data distribution**.

## 2. Denoising autoencoder (DAE): corrupt the input, reconstruct the clean one

**Recipe.**

1. Take a training point $x$ and corrupt it: $\tilde x=x+\xi$ with $\xi\sim\mathcal N(0,\sigma^2 I)$ (other corruptions exist, e.g. masking; Gaussian noise is the one used in part (b)).
2. The **encoder receives the corrupted input** $\tilde x$.
3. The **reconstruction target is the clean input** $x$:

$$
\mathcal L_{\mathrm{DAE}}=\mathbb{E}_{x,\xi}\Big[\|x-g(h(x+\xi))\|_2^2\Big].
$$

**Why this gives robust representations.** If the target were $\tilde x$, copying would still work. With target $x$, copying the input *reproduces the noise*, which is penalized. The network must instead **remove** the noise, and it can only do that if it knows what clean data look like. Geometric view (the *manifold* picture in the slides): training points lie near a low-dimensional region; noise pushes them off it; the DAE learns to map a point back onto that region. Directions of variation that are just noise are discarded by the code.

A common slip is to say that the noise is added to the target. It is not: **noise on the input only**, clean target.

## 3. Contractive autoencoder (CAE): penalize the encoder's sensitivity

**Recipe.** The input is the **clean** $x$ and the target is $x$. A deterministic penalty is added to the loss:

$$
\mathcal L_{\mathrm{CAE}}=\mathbb{E}_x\Big[\|x-g(h(x))\|_2^2+\lambda\,\|J_h(x)\|_F^2\Big],
\qquad
\|J_h(x)\|_F^2=\sum_{j=1}^{m}\sum_{k=1}^{d}\Big(\frac{\partial h_j(x)}{\partial x_k}\Big)^2 .
$$

**What is regularized.** The **encoder mapping** $x\mapsto h(x)$, through its Jacobian $J_h(x)\in\mathbb{R}^{m\times d}$. It is *not* the decoder and not the full map $g\circ h$.

**What it encourages.** $\|J_h(x)\|_F$ measures how much the code changes when $x$ moves by a small amount in any direction. Making it small makes $h$ **locally contractive**: nearby inputs get nearby codes, i.e. the representation is **locally invariant**. The reconstruction term pulls the other way: the code must stay sensitive along the directions in which the training data actually vary, otherwise it cannot reconstruct. The balance (the slides' illustration) is:

- directions **not observed in the training set** → the encoder does not need to be sensitive, so the penalty drives the Jacobian to zero there;
- directions **observed in the training set** → the encoder must be sensitive to reconstruct well, so the Jacobian stays non-zero.

$\lambda$ sets the trade-off. $\lambda=0$ is the plain autoencoder; a very large $\lambda$ makes $h$ nearly constant and reconstruction poor (the slides' picture of an encoder that "throws away all information").

## 4. A small example that shows both mechanisms

Let the data lie on a line: $x=(t,t)$ with $t\sim\mathcal N(0,1)$, in $d=2$. Take a one-dimensional code and the fixed decoder $g(z)=(z,z)$. Consider the family of encoders

$$
h_K(x)=\Big(\tfrac12+K\Big)x_1+\Big(\tfrac12-K\Big)x_2 .
$$

On the data, $x_1-x_2=0$, so $h_K(x)=t$ for **every** $K$: reconstruction is perfect for all of them. Only the behaviour *off the line* differs.

**CAE view.** $J_{h_K}=\big(\tfrac12+K,\ \tfrac12-K\big)$, so

$$
\|J_{h_K}\|_F^2=\Big(\tfrac12+K\Big)^2+\Big(\tfrac12-K\Big)^2=\tfrac12+2K^2 .
$$

The reconstruction loss is $0$ for every $K$, so the penalty $\lambda(\tfrac12+2K^2)$ picks $K=0$. The parameter $K$ controls sensitivity to $x_1-x_2$, a direction **never seen** in the data, and the penalty removes it. The direction $(1,1)$, which carries the data, keeps its sensitivity (the $\tfrac12$ cannot go to $0$ without breaking reconstruction).

**DAE view.** With $\tilde x=x+\xi$, the code is $z=t+\tfrac{\xi_1+\xi_2}{2}+K(\xi_1-\xi_2)$ and the error is $\|x-(z,z)\|^2=2(z-t)^2$. The two noise terms are uncorrelated ($\operatorname{Cov}=\tfrac K2(\sigma^2-\sigma^2)=0$), with variances $\tfrac{\sigma^2}{2}$ and $2K^2\sigma^2$, so

$$
\mathbb{E}\big[\mathcal L_{\mathrm{DAE}}\big]=2\Big(\tfrac{\sigma^2}{2}+2K^2\sigma^2\Big)=\sigma^2\big(1+4K^2\big).
$$

It is also minimized at $K=0$. (I checked this formula by simulation: for $\sigma=0.7$ it gives $0.490,\,0.666,\,2.45$ for $K=0,\,0.3,\,1$, and the Monte-Carlo averages agree.)

**Both regularizers ask for the same thing here:** the code should ignore the direction off the data line. The DAE gets there by *noise it must undo*, the CAE by an *explicit penalty*.

## 5. How the two are related (preview of parts (b)–(e))

For small noise, expand the reconstruction function $r=g\circ h$ to first order: $r(x+\xi)\approx r(x)+J_r(x)\xi$. The cross term vanishes since $\mathbb{E}[\xi]=0$ and $\mathbb{E}\|J_r\xi\|^2=\sigma^2\|J_r\|_F^2$, so

$$
\mathbb{E}_\xi\|x-r(x+\xi)\|^2\;\approx\;\|x-r(x)\|^2+\sigma^2\,\|J_{g\circ h}(x)\|_F^2 .
$$

So a DAE with small Gaussian noise behaves like a **contractive penalty on the whole reconstruction map** $g\circ h$, whereas the CAE penalizes the **encoder alone**. They are related but **not the same objective**, which is why part (e) asks whether they are equivalent. (In the example above the decoder is fixed, so $\|J_{g\circ h}\|_F^2=2\|J_h\|_F^2$ and the two penalties are proportional; in general the decoder matters.) This expansion is valid only to first order in $\sigma$; part (b) computes the *exact* expectation for the linear model.

## 6. Comparison table

| | DAE | CAE |
| --- | --- | --- |
| Encoder input | corrupted $\tilde x=x+\xi$ | clean $x$ |
| Reconstruction target | clean $x$ | clean $x$ |
| What constrains the code | the need to undo noise | explicit penalty $\lambda\lVert J_h(x)\rVert_F^2$ |
| Regularized mapping | implicitly $g\circ h$ (to first order) | the encoder $h$ |
| Property encouraged | robustness to input corruption, denoising toward the data manifold | local invariance of the code, sensitivity only along data directions |
| Randomness | sampled noise → stochastic gradient | deterministic loss |
| Practical cost (slides) | simple: a line or two of code, no Jacobian | needs the Jacobian of the hidden layer |

The slides' *Which autoencoder?* section gives the practical side: the DAE is simpler to implement; the CAE has a deterministic gradient, so second-order optimizers can be used and it may be more stable.

## What to retain for a concise answer

- **DAE:** encoder gets $\tilde x=x+\xi$; target is the clean $x$; so the code must discard noise and capture the data structure.
- **CAE:** clean input and target; the penalty $\lambda\|J_h(x)\|_F^2$ regularizes the **encoder** and makes it locally invariant, staying sensitive only along the directions the data vary in.
- Mention the trade-off with the reconstruction term (and $\lambda$) in one sentence.
