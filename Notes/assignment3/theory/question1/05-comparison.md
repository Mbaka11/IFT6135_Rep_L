# Assignment 3 — Question 1(e): comparing denoising and contractive autoencoders

**Goal:** compare DAEs and CAEs in terms of the properties they encourage, say from the results of (b) and (c) whether they are generally equivalent, and give one practical advantage or limitation of each.

- [Assignment statement](../../../../Assigments/IFT6135_A26__Student_/assignment3/en/assignment3_theory_en.tex)
- Previous notes: [1(a)](01-regularization-mechanism.md), [1(b)](02-linear-denoising-autoencoder.md), [1(c)](03-linear-contractive-autoencoder.md), [1(d)](04-nonlinear-encoder.md)
- Course material: `Slides/14_autoencoders.pdf`, section *Which autoencoder?*.

**Status:** notes only; the Question 1 LaTeX answer is blank. This note covers 1(e), which has three required elements: properties, equivalence, one advantage/limitation per method.

## 1. Properties encouraged

Both methods try to prevent the identity solution and make the code depend on the **structure of the data** rather than on every detail of the input. They do it differently.

| | DAE | CAE |
| --- | --- | --- |
| Mechanism | corrupt the input, reconstruct the clean one | add $\lambda\lVert J_h(x)\rVert_F^2$ to the clean reconstruction loss |
| Property of the representation | **robustness**: the reconstruction of a corrupted point returns to the data (denoising toward the manifold) | **local invariance**: the encoder is contractive, nearly constant in directions that the data do not use |
| What is made insensitive | $g\circ h$ to noise (to first order the penalty is $\sigma^2\lVert J_{g\circ h}\rVert_F^2$, see 1(a)) | the encoder $h$ alone |
| Stochastic? | yes, the noise is sampled | no, the loss is deterministic |

**What they have in common (from the linear results).** In both models the optimal squared weight $u_i=w_i^2$ is **increasing in the data variance $v_i$**: the code keeps the high-variance directions and suppresses the low-variance ones.

- DAE (b): $u_i^\star=\dfrac{v_i}{v_i+\sigma^2}$, the signal-to-noise ratio of coordinate $i$;
- CAE (c): $u_i^\star=\Big(1-\dfrac{\lambda}{2v_i}\Big)_+$.

So both encourage a code that is sensitive along the main directions of variation of the data and insensitive elsewhere, which is the "structure vs. noise" idea of 1(a).

## 2. Are they equivalent? No, not in general

**Evidence from (b) and (c).** The two penalties have different shapes in $u_i$:

$$
\text{DAE: }\sigma^2\sum_iu_i^2\ \ (\text{quadratic}),\qquad
\text{CAE: }\lambda\sum_iu_i\ \ (\text{linear}).
$$

Consequences, all visible in the closed forms:

1. **Different shrinkage across directions.** The "missing fraction" is $1-u_i=\dfrac{\sigma^2}{v_i+\sigma^2}$ for the DAE and $\dfrac{\lambda}{2v_i}$ for the CAE. They match on coordinate $i$ only for $\lambda=\dfrac{2\sigma^2v_i}{v_i+\sigma^2}$, which depends on $i$. One $\lambda$ works for all coordinates only if $v_1=v_2$.
2. **Concrete counter-example** (from (c)(iii)): $v=(1,4)$, $\sigma^2=1$. The DAE gives $(u_1,u_2)=(\tfrac12,\tfrac45)$, whereas the CAE would need $\lambda=1$ for the first coordinate and $\lambda=\tfrac85$ for the second. No single $\lambda$ reproduces the DAE.
3. **Exact zeros vs. never zero.** The CAE switches a coordinate off completely when $\lambda\ge2v_i$; the DAE's $u_i^\star>0$ for every finite $\sigma^2$.
4. **Different mappings regularized.** DAE (to first order) penalizes $g\circ h$; CAE penalizes $h$ only. Even for the same $\lambda$-versus-$\sigma^2$ calibration, the decoder plays a different role.

**A nuance worth stating: approximate equivalence for small noise.** With $\lambda=2\sigma^2$ the two penalties have the **same slope at the identity** $u=1$ (the derivative of $\sigma^2u^2$ is $2\sigma^2u\to2\sigma^2$, that of $\lambda u$ is $\lambda$). Near the identity (small noise, $\sigma^2\ll v_i$) the optima therefore agree: for the missing fraction,

$$
\underbrace{\frac{\sigma^2}{v_i}}_{\text{CAE},\ \lambda=2\sigma^2}-\underbrace{\frac{\sigma^2}{v_i+\sigma^2}}_{\text{DAE}}=\frac{\sigma^4}{v_i(v_i+\sigma^2)}\le\frac{\sigma^4}{v_i^2}.
$$

Numerically, for $v=(1,4)$: at $\sigma^2=0.01$ the DAE gives $(0.9901,\,0.9975)$ and the CAE with $\lambda=0.02$ gives $(0.99,\,0.9975)$, with a gap of $10^{-4}$. At $\sigma^2=0.1$ the largest gap is $0.009$, and at $\sigma^2=1$ the approximation breaks down (the CAE with $\lambda=2$ switches the first coordinate off, $u_1=0$, whereas the DAE has $u_1=0.5$). So the two are **approximately equivalent only in the small-noise regime**, which matches the first-order expansion of 1(a); they are not equivalent in general.

## 3. One practical advantage or limitation of each

From the slides' *Which autoencoder?* section, plus the point from 1(d):

- **DAE**
  - *Advantage:* simple to implement, one or two extra lines (add noise to the input) and **no Jacobian**, so it scales easily to large, deep networks.
  - *Limitation:* the gradient is **stochastic** (sampled noise), so it is noisier and a second-order method is less natural. Its behaviour also depends on the choice of noise type and level $\sigma$.
- **CAE**
  - *Advantage:* the loss is **deterministic**, so second-order optimizers (conjugate gradient, L-BFGS) can be used and training may be more stable; the amount of contraction is controlled explicitly by $\lambda$.
  - *Limitation:* it needs the **Jacobian of the hidden layer** in the loss, which is more expensive and harder to implement for deep encoders. From 1(d), the penalty is also local and can be lowered by saturating units, so $\lambda$ must be balanced against the reconstruction term to avoid a collapsed code.

Pick one advantage and one limitation per method for the answer; the slides' two points (simplicity vs. Jacobian, stochastic vs. deterministic gradient) are the safest.

## What to retain for a concise answer

1. **Properties.** DAE: robustness to input corruption, denoising toward the data manifold. CAE: local invariance of the encoder, sensitivity kept only along data directions. Both keep high-variance directions and suppress low-variance ones.
2. **Equivalence.** Not in general: the penalties are $\sigma^2\sum u_i^2$ (quadratic) and $\lambda\sum u_i$ (linear), giving $u_i^\star=v_i/(v_i+\sigma^2)$ versus $\max(0,1-\lambda/(2v_i))$; for $v=(1,4)$, $\sigma^2=1$ no single $\lambda$ matches. They agree approximately only for small noise with $\lambda\approx2\sigma^2$.
3. **Practical.** DAE: easy to implement, no Jacobian, but stochastic gradient. CAE: deterministic gradient, but needs the Jacobian of the hidden layer.
