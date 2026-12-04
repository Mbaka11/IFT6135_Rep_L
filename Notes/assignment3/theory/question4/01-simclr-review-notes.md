# Assignment 3 — Question 4: one-page review of SimCLR

**Goal:** write a **one-page** review of *A Simple Framework for Contrastive Learning of Visual Representations* (Chen, Kornblith, Norouzi, Hinton, ICML 2020, [arXiv 2002.05709](https://arxiv.org/pdf/2002.05709)) with four sections: Summary, Strengths, Weaknesses, Reflections. The questions in the statement are guides; not every one has to be answered.

- [Assignment statement](../../../../Assigments/IFT6135_A26__Student_/assignment3/en/assignment3_theory_en.tex)
- Course material: `Slides/Talk Slides - Self-Supervised Learning - Mila 29_11_2023.pdf` (contrastive learning, InfoNCE, SimCLR as "vanilla contrastive learning", then BYOL/DINO), `Slides/autoregressive_gen.pdf`, `Slides/VAE.pdf`, `Slides/GANs.pdf` for links to other generative/representation methods.

**Status:** notes and a draft. The facts below come from my memory of the paper; **check the numbers against the paper before submitting** (marked with ⚠). The reflections section must be in *your* voice: the draft only proposes ideas.

## 1. What the paper does (facts for the Summary)

- **Problem.** Learn visual representations from unlabeled images (self-supervised), good enough to match supervised pre-training for downstream classification.
- **Method (the "simple framework").** For each image $x$ in a mini-batch, make two random augmented views $\tilde x_i,\tilde x_j$ (random crop + resize, random color distortion, Gaussian blur). Pass them through an encoder $f(\cdot)$ (a ResNet) giving $h$, then a small MLP **projection head** $g(\cdot)$ giving $z$. Train with the **NT-Xent loss** (normalized temperature-scaled cross entropy, an InfoNCE variant): the two views of the same image are the positive pair; the other $2(N-1)$ views in the batch are negatives:
  $$\ell_{i,j}=-\log\frac{\exp(\mathrm{sim}(z_i,z_j)/\tau)}{\sum_{k\ne i}\exp(\mathrm{sim}(z_i,z_k)/\tau)},\quad\mathrm{sim}=\text{cosine similarity}.$$
  After training, the head $g$ is thrown away and $h$ is used as the representation.
- **Main findings (ablations).**
  1. The **composition of augmentations** matters; random crop combined with color distortion is the key pair (color distortion prevents the network from matching crops by color histogram alone).
  2. A **nonlinear projection head** improves the quality of the representation $h$ before it (⚠ by more than 10% linear-eval accuracy in the paper).
  3. Contrastive learning benefits from **larger batches** and **longer training** (more negatives) more than supervised learning does; no memory bank is needed.
  4. Normalized embeddings and a tuned **temperature** $\tau$ help.
- **Results (⚠ verify).** ResNet-50 linear evaluation on ImageNet: ~69.3% top-1; the wider ResNet-50 (4×) reaches ~76.5% top-1, matching supervised ResNet-50; with 1% of the labels, ~85.8% top-5 (semi-supervised); transfer to 12 downstream datasets competitive with or better than supervised pre-training on most.

## 2. Strengths (candidate points)

- **Simplicity.** No specialized architecture, no memory bank (unlike MoCo), no momentum encoder; just augmentations, an encoder, a projection head and a contrastive loss. The recipe is easy to reproduce (matches "a very simple recipe" in the course slides).
- **Significant empirical advance.** First time a purely self-supervised method matched a supervised ResNet-50 on ImageNet linear evaluation; strong data-efficiency in the semi-supervised setting.
- **Systematic ablations.** Clear studies of augmentations, head, batch size, temperature, depth/width: the paper tells the reader *which* ingredients matter, which is useful beyond SimCLR itself.

## 3. Weaknesses (candidate points)

- **Compute.** The best results use batch sizes of 4096–8192 on TPUs and long schedules (hundreds of epochs); out of reach for most labs.
- **Dependence on negatives and large batches.** Performance degrades with small batches because negatives are few; later methods (BYOL, DINO, shown at the end of the course slides) remove negatives.
- **Hand-designed, image-specific augmentations.** The choice of augmentations injects human prior knowledge about which invariances matter (crop, color); it may not transfer to other modalities, and invariance to color can hurt tasks where color matters (slides: "invariance OK, equivariance better").
- **Limited novelty of the ingredients.** Each component (contrastive loss from CPC/InfoNCE, augmentations, projection head ideas) existed; the contribution is combining and tuning them well. Also, the explanation of *why* the projection head helps is empirical, with little theory.
- **Scope.** Evaluated mainly on ImageNet-like natural images and ResNets; no vision transformers or other modalities in the original paper.

## 4. Reflections (ideas linking to the course; adapt in your own words)

- **Link with the course.** InfoNCE/NT-Xent is a lower bound on mutual information between views (slides: contrastive learning "maximize similarity of positives, minimize similarity of negatives"). Compare with the **autoencoders** of Question 1 (DAE/CAE): both seek representations invariant to perturbations, but a DAE reconstructs the input while SimCLR only compares embeddings; no decoder is needed. Compare with **VAEs and GANs** (Questions 2–3): those model the data distribution, SimCLR learns features without a generative model.
- **Next directions.** Removing negatives (BYOL, DINO, per the slides), using ViTs, multimodal contrastive learning (CLIP, in the slides), and reducing the need for large batches.
- **What I would try** (pick one that is really yours): e.g. test whether learned augmentations or domain-specific augmentations (for non-image data) work as well; study how the representation behaves on tasks where color or orientation matters; use SimCLR features as the conditioning for a generative model.

## 5. Draft structure for the one-page review (≈ 450–500 words)

1. **Summary** (≈ 120 words): problem, method in 3 sentences, key result.
2. **Strengths** (≈ 120 words): simplicity, empirical result, careful ablations.
3. **Weaknesses** (≈ 120 words): compute/batch size, augmentation dependence, limited novelty.
4. **Reflections** (≈ 120 words): link to autoencoders/VAEs/GANs from the course, one next direction, one thing to try.

## Open points for you

- Have you read the paper? The review is graded on engagement, so the *Reflections* and the weaknesses that you really find convincing should come from you; tell me which of the ideas above you agree with, and I will write them in a plain, first-person style.
- Which one idea would you actually like to try (Reflections 3)?
