# Assignment 3 — Notes et programmation

L’espace de travail est prêt et les énoncés théorique et pratique sont disponibles en anglais et en français. Aucune réponse n’a encore été créée.

- [Documents et rapports](../../Assigments/IFT6135_A26__Student_/assignment3/) : dossiers `en/` et `fr/`.
- [Notes théoriques](theory/) : un dossier par question.
- [Code Python](python-code/) : fichiers de départ et implémentations.
- [Notebooks](python-code/notebooks/) : notebooks de travail et versions exécutées.

Suivre les [principes de rédaction](../README.md#principes-de-rédaction) : les notes expliquent les étapes difficiles; les réponses LaTeX restent concises et justifiées. **Écrire les notes de l’Assignment 3 en anglais**, comme la remise. Ne pas inventer de résultats.

Dates de remise (énoncés) : théorie le 7 décembre 2026; pratique Q2 le 7 décembre 2026 et Q1 le 13 décembre 2026, avec des soumissions Gradescope séparées.

Les quatre documents LaTeX compilent avec la recette VS Code **MiKTeX (local)** (`Ctrl+Alt+B`). Les PDF sont générés dans `en/latex-build/` et `fr/latex-build/`, ignorés par Git. Les préambules ont été corrigés : chemin `../../math_commands.tex` et Babel `english` / `french` (l’option `canadien` n’existe pas sous MiKTeX).

## Théorie

- **Question 1 — Denoising and contractive autoencoders (20 pts)** : mécanismes DAE/CAE, autoencodeur linéaire à poids liés, encodeur sigmoïde, comparaison. [theory/question1/](theory/question1/)
  - [1(a) — Regularization mechanism](theory/question1/01-regularization-mechanism.md) : entrée/cible du DAE, pénalité jacobienne du CAE, exemple sur une droite, lien DAE ≈ pénalité sur $g\circ h$.
  - [1(b) — Linear denoising autoencoder](theory/question1/02-linear-denoising-autoencoder.md) : perte exacte $\sum_i[(1-w_i^2)^2v_i+w_i^4\sigma^2]$, minimiseurs $u_i^\star=v_i/(v_i+\sigma^2)$, limites en $\sigma^2$.
  - [1(c) — Linear contractive autoencoder](theory/question1/03-linear-contractive-autoencoder.md) : $J_h=W$, $u_i^\star=\max(0,1-\lambda/(2v_i))$, pas de $\lambda$ unique qui reproduit le DAE.
  - [1(d) — Nonlinear (sigmoid) encoder](theory/question1/04-nonlinear-encoder.md) : $J_{jk}=h_j(1-h_j)U_{jk}$, borne $	frac1{16}\|U\|_F^2$, saturation et solutions dégénérées.
  - [1(e) — Comparison](theory/question1/05-comparison.md) : propriétés, non-équivalence (pénalités quadratique vs linéaire), équivalence approchée pour $\lambdapprox2\sigma^2$ et petit bruit.
- **Question 2 — VAEs and approximate inference (20 pts)** : inférence exacte, encodeur restreint, écart ELBO/log-vraisemblance (KL), encodeur complet. [theory/question2/](theory/question2/)
- **Question 3 — Generative Adversarial Networks** : questions courtes (2-2-2-3-3-10), JSD et discriminateur optimal. [theory/question3/](theory/question3/)
- **Question 4 — Paper review: SimCLR (10 pts)** : résumé, forces, faiblesses, réflexions (une page). [theory/question4/](theory/question4/)

## Pratique

- **Question 1 — Diffusion models (38 pts)** : un notebook Colab, remise le 13 décembre.
- **Question 2 — Comparing VAEs and GANs on Fashion-MNIST (50 pts)** : un notebook Colab, remise le 7 décembre.

Conserver le code, les notebooks et les petits résumés CSV/JSON dans Git. Les datasets, checkpoints, tableaux NumPy générés et graphiques d’expériences redondants restent locaux; les figures utilisées dans un rapport sont conservées avec celui-ci.
