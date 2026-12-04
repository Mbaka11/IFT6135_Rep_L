# Assignment 3 — Question 3.5 and 3.6: loss values, JSD estimate, density ratio

**Goal:** answer 3.5 (why equal loss values do not mean equal image quality) and 3.6: (a) estimate the JSD with a trained discriminator, (b) show $f_1(x)=f_0(x)\,D^*(x)/(1-D^*(x))$.

- [Assignment statement](../../../../Assigments/IFT6135_A26__Student_/assignment3/en/assignment3_theory_en.tex)
- Previous: [3.1–3.2](01-multiple-choice.md), [3.3–3.4](02-dropout-and-cost-choice.md)
- Course material: `Slides/GANs.pdf` (GAN theory: optimal discriminator, JS divergence).

**Status:** notes only; the answers 3.5 and 3.6 are not yet in the LaTeX.

## 3.5 — Same losses at epoch 1 and epoch 100

A GAN loss is **not a quality measure**: each loss is defined **relative to the other player**. The generator loss depends on how good $D$ is, and the discriminator loss depends on how good $G$ is. Training is a game in which both improve together. At epoch 1, $D$ and $G$ are both poor; at epoch 100, both are much better (the generator produces better images, but the discriminator has also become better at spotting what is still wrong). The balance between them, and therefore the loss values, can stay about the same while the generated images are very different.

Two-sentence version:

> The generator and discriminator losses measure each network *relative to the other*, not an absolute quality. If the discriminator improves at the same pace as the generator, the losses stay about the same even though the generated images are much better at epoch 100.

## 3.6 (a) — Estimating the JSD with a trained discriminator

Here $p_1$ is the "real" distribution (the $\log D$ term) and $p_0$ the "fake" one. The optimum is pointwise $D^*(x)=\dfrac{f_1(x)}{f_0(x)+f_1(x)}$ (derived in (b)). With $\mu=\tfrac12(p_0+p_1)$ and density $f_\mu=\tfrac12(f_0+f_1)$:

$$
D^*=\frac{f_1}{2f_\mu},\qquad 1-D^*=\frac{f_0}{2f_\mu}.
$$

Plug into the objective $V(D)=\mathbb{E}_{p_1}[\log D]+\mathbb{E}_{p_0}[\log(1-D)]$:

$$
V(D^*)=\mathbb{E}_{p_1}\Big[\log\frac{f_1}{f_\mu}\Big]-\log2+\mathbb{E}_{p_0}\Big[\log\frac{f_0}{f_\mu}\Big]-\log2
=\mathrm{KL}(p_1\|\mu)+\mathrm{KL}(p_0\|\mu)-2\log2 .
$$

The two KLs sum to $2\,\mathrm{JSD}(p_0,p_1)$, so $V(D^*)=2\,\mathrm{JSD}-2\log2$, i.e.

$$
\boxed{\mathrm{JSD}(p_0,p_1)=\log2+\tfrac12\Big(\mathbb{E}_{x\sim p_1}[\log D^*(x)]+\mathbb{E}_{x\sim p_0}[\log(1-D^*(x))]\Big)}
$$

With a trained discriminator $D\approx D^*$, replace the expectations by sample averages over samples from $p_1$ and $p_0$.

**Sanity checks.** If $p_0=p_1$ then $D^*=\tfrac12$ and the bracket equals $-2\log 2$, so the JSD is $\log2-\log2=0$ ✓. If the supports are disjoint, $D^*=1$ on $p_1$ and $0$ on $p_0$, the bracket is $0$, and JSD $=\log2$ (its maximum) ✓.

**Numerical check (not part of the answer).** For $p_0=\mathcal N(0,1)$, $p_1=\mathcal N(1,1)$: the Monte Carlo estimate from the formula gives $0.1110$, and numerical integration of the JSD definition gives $0.1114$.

## 3.6 (b) — $f_1=f_0\,D^*/(1-D^*)$

We maximize over functions $D$ the quantity

$$
V(D)=\int\big[f_1(x)\log D(x)+f_0(x)\log(1-D(x))\big]\,dx .
$$

The integrand depends on $D$ only through its value at $x$, so the functional derivative at $x$ is the ordinary derivative of the integrand:

$$
\frac{\delta V}{\delta D(x)}=\frac{f_1(x)}{D(x)}-\frac{f_0(x)}{1-D(x)}=0
\ \Longrightarrow\
f_1(1-D)=f_0D
\ \Longrightarrow\
\boxed{D^*(x)=\frac{f_1(x)}{f_0(x)+f_1(x)}} .
$$

It is a maximum: the second derivative of the integrand, $-f_1/D^2-f_0/(1-D)^2$, is negative. (Equivalent route: for fixed $x$, maximize $a\log t+b\log(1-t)$ in $t\in(0,1)$ with $a=f_1,b=f_0$, which gives $t=a/(a+b)$.)

Then $1-D^*=\dfrac{f_0}{f_0+f_1}$, so

$$
\frac{D^*(x)}{1-D^*(x)}=\frac{f_1(x)}{f_0(x)}
\quad\Longrightarrow\quad
\boxed{f_1(x)=f_0(x)\,\frac{D^*(x)}{1-D^*(x)}} .
$$

The same-support assumption guarantees that $f_0(x)>0$ wherever $f_1(x)>0$, so the ratio and the division by $1-D^*$ are well defined. With a trained discriminator $D\approx D^*$ this gives the estimate $f_1(x)\approx f_0(x)D(x)/(1-D(x))$.

**Numerical check.** For the two Gaussians above at $x=0.3$, $f_1(x)=0.3123$ and $f_0\,D^*/(1-D^*)=0.3123$.

## What to retain for a concise answer

1. 3.5: the losses are relative to the other player; if $D$ improves as $G$ does, the values stay similar though the images improve.
2. 3.6(a): $D^*=f_1/(f_0+f_1)$, $V(D^*)=2\,\mathrm{JSD}-2\log2$, so $\mathrm{JSD}=\log2+\tfrac12\big(\mathbb{E}_{p_1}\log D+\mathbb{E}_{p_0}\log(1-D)\big)$ estimated with sample means.
3. 3.6(b): pointwise maximization gives $D^*=f_1/(f_0+f_1)$, hence $D^*/(1-D^*)=f_1/f_0$.
