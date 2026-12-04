# Assignment 3 — Question 3.3 and 3.4: reducing overfitting, saturating vs. non-saturating cost

**Goal:** answer 3.3 (method that reduces a large train/test gap) and 3.4 (which GAN generator cost to choose, in 1-2 sentences).

- [Assignment statement](../../../../Assigments/IFT6135_A26__Student_/assignment3/en/assignment3_theory_en.tex)
- Previous: [3.1–3.2](01-multiple-choice.md)
- Course material: `Slides/dropout.pdf`, `Slides/10_regularization.pdf`, `Slides/GANs.pdf`.

**Status:** notes only; the answers 3.3 and 3.4 are not yet in the LaTeX.

## 3.3 — Large gap between training and test accuracy

Training accuracy $100\%$ and test accuracy $42\%$: the network **overfits** (it memorizes the training set and does not generalize). We need a **regularization** method.

| Option | Reduces the gap? | Why |
| --- | --- | --- |
| (a) GANs | No | A GAN is a generative model, not a regularizer for a classifier (data augmentation with GAN samples is possible but is not "commonly used" for this). |
| (b) **Dropout** | **Yes** | During training each hidden unit is dropped with some probability, which prevents units from co-adapting and acts like averaging many sub-networks. This reduces overfitting. |
| (c) Sigmoid activation | No | An activation function; it does not control overfitting (it may even cause vanishing gradients). |
| (d) RMSprop | No | An optimizer: it speeds up or stabilizes training, i.e. it helps to *fit* the training data, not to generalize. |

**Answer: (b) Dropout.**

## 3.4 — Saturating or non-saturating cost?

**Choose (B), the non-saturating cost** $J^{(G)}=-\frac1m\sum\log D(G(z))$.

Reason (use the computation of [3.2](01-multiple-choice.md)): at the start of training the discriminator easily rejects the generated samples, $D(G(z))\approx0$. With the saturating cost $\log(1-D(G(z)))$ the gradient is then close to $0$ (vanishing gradient), so the generator learns very slowly exactly when it is bad. With the non-saturating cost the gradient stays large in this regime, so training starts and keeps going. Both costs push $D(G(z))$ in the same direction.

Optional caveat from the slides: the non-saturating loss "can still misbehave in the presence of a good discriminator", but it is the standard practical choice.

Two-sentence version for the answer:

> (B). When the discriminator is confident that samples are fake, $D(G(z))\approx0$ and the gradient of $\log(1-D(G(z)))$ vanishes, so the generator barely learns; the gradient of $-\log D(G(z))$ stays large in that regime, so training makes progress.

## What to retain for a concise answer

1. 3.3: **(b) Dropout**: it regularizes (reduces co-adaptation), the other options are not regularizers of a classifier.
2. 3.4: **(B) non-saturating**: it avoids the vanishing gradient early in training when $D(G(z))\approx0$.
