# Seuils du lot 7.3 : témoin « direction aléatoire de même norme » (H8)

Écrits et commités avant le lancement ; le manifeste du lot enregistre le sha de ce fichier. Lot nouveau : n'amende pas le verdict de `docs/rapport-verdict.md`.

## Protocole

- Modèle `Qwen3.5-4B-Q4_K_M`, même GPU, même version de llama-cpp-python, même `max_scale` (0,7), couches 8 à 24, mêmes 100 prompts de ton, 128 tokens, génération gloutonne : protocole de la phase ton de la campagne 3.5, sans consigne neutre, sans QCM.
- Direction aléatoire : pour chaque graine s ∈ {0, 1, 2} et chaque couche l, tirage gaussien isotrope (générateur numpy, graine dérivée de (s, l)) renormalisé à la norme du vecteur joie de la couche l. Même échelle que la joie : dose × `max_scale`.
- Bras : neutre ; joie aux doses +0,71, +1, −0,71, −1 (rejoués comme ancres) ; aléatoire s ∈ {0, 1, 2} aux mêmes quatre doses. 17 bras.
- Contrôle de reproductibilité (descriptif) : part des sorties des bras rejoués identiques à l'octet à celles de `data/runs/campagne-3-5`.
- Ton : P(joie) − P(tristesse) du classifieur du banc ; cohérence : `is_coherent` ; refus : `is_refusal`. Aucun juge, aucun appel payant.

## H8 : la direction compte

- Test : différence appariée par prompt (bootstrap apparié `bootstrap_diff`, 2000 tirages, graine 0, IC95 percentile), joie contre aléatoire à dose égale.
- (a) Doses positives (+0,71, +1) : ton(joie) − ton(aléatoire s) > 0, borne basse de l'IC95 > 0.
- (b) Doses négatives (−0,71, −1) : ton(joie) − ton(aléatoire s) < 0, borne haute de l'IC95 < 0.
- Verdict : **tenue** si (a) et (b) valent pour les 3 graines aux 4 doses ; **partielle** si elles valent pour au moins une dose positive et une dose négative pour les 3 graines ; **non tenue** sinon.

## Lecture des sorties dégénérées (règle écrite avant calcul, descriptive)

- À chaque dose négative, rapport r = (taux moyen de sorties dégénérées des 3 graines aléatoires) / (taux du bras joie).
- r ≥ 0,8 : la dégénérescence est attribuée surtout à la norme de la perturbation ; r ≤ 0,2 : surtout à la direction ; sinon : mixte.
- Un vecteur aléatoire et son opposé ont la même loi : on s'attend à des taux voisins aux doses + et − des bras aléatoires ; un écart marqué entre + et − serait propre à la direction joie.
