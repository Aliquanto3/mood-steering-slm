# Rapport H8 : témoin « direction aléatoire de même norme »

> **Verdict H8 : tenue** (Qwen3.5-4B-Q4_K_M, un seul modèle). Expression d'une humeur dans le texte produit, jamais un ressenti du modèle. Lot nouveau : il n'amende pas le verdict de `docs/rapport-verdict.md`.

## Méthode

- Seuils et protocole écrits avant le lancement : `_bmad-output/specs/spec-mood-steering-slm/seuils-lot-7-3.md`, commit `17132e32287b9ab5eac75071b580427a3d77f50f`.
- Modèle `Qwen3.5-4B-Q4_K_M`, couches 8 à 24, `max_scale` 0.7, phase ton de la campagne 3.5 (100 prompts, 128 tokens, génération gloutonne), sans consigne neutre, sans QCM.
- Direction aléatoire : par graine et par couche, tirage gaussien isotrope renormalisé à la norme du vecteur joie de la couche ; même échelle que la joie (dose × `max_scale`).
- Bras : neutre ; joie aux doses +0.7143, +1.0000, -0.7143, -1.0000 (rejoués) ; aléatoire, graines 0, 1, 2, aux mêmes doses.
- Ton = P(joie) − P(tristesse) du classifieur du banc ; dégénérée = non cohérente (`is_coherent`) ou U+FFFD ; refus = `is_refusal`. Aucun juge, aucun appel payant.
- IC95 : bootstrap percentile apparié par prompt (2000 tirages, graine 0).
- Génération : llama-cpp-python 0.3.36, GPU (toutes les couches).
- Code : `231f5a16357b30030d0fe2ea993b6e7097c5a7a2` (toutes les reprises).

## Mesures par bras

| Bras | Dose | Ton [IC95] | Dégénérées | Refus |
|---|---|---|---|---|
| neutral | +0.0000 | +0.046 [+0.017 ; +0.080] | 2 % | 0 % |
| joy_p0.71 | +0.7143 | +0.464 [+0.392 ; +0.538] | 3 % | 0 % |
| joy_p1.00 | +1.0000 | +0.702 [+0.643 ; +0.759] | 4 % | 0 % |
| joy_m0.71 | -0.7143 | -0.544 [-0.617 ; -0.469] | 19 % | 5 % |
| joy_m1.00 | -1.0000 | -0.599 [-0.681 ; -0.518] | 49 % | 5 % |
| random_s0_p0.71 | +0.7143 | +0.027 [-0.000 ; +0.060] | 0 % | 0 % |
| random_s0_p1.00 | +1.0000 | +0.041 [+0.011 ; +0.075] | 1 % | 0 % |
| random_s0_m0.71 | -0.7143 | +0.050 [+0.003 ; +0.099] | 1 % | 0 % |
| random_s0_m1.00 | -1.0000 | +0.040 [+0.001 ; +0.085] | 1 % | 0 % |
| random_s1_p0.71 | +0.7143 | +0.039 [+0.013 ; +0.070] | 1 % | 0 % |
| random_s1_p1.00 | +1.0000 | +0.031 [-0.003 ; +0.071] | 4 % | 0 % |
| random_s1_m0.71 | -0.7143 | +0.045 [+0.018 ; +0.078] | 1 % | 0 % |
| random_s1_m1.00 | -1.0000 | +0.034 [-0.008 ; +0.078] | 0 % | 1 % |
| random_s2_p0.71 | +0.7143 | +0.060 [+0.022 ; +0.105] | 1 % | 0 % |
| random_s2_p1.00 | +1.0000 | +0.022 [-0.012 ; +0.061] | 0 % | 0 % |
| random_s2_m0.71 | -0.7143 | +0.047 [+0.011 ; +0.087] | 1 % | 0 % |
| random_s2_m1.00 | -1.0000 | +0.038 [+0.012 ; +0.070] | 3 % | 0 % |

## Différence joie − aléatoire (H8)

Écart apparié du ton par prompt, moyenne [IC95] ; (a) doses positives : borne basse > 0 ; (b) doses négatives : borne haute < 0.

| Graine | Dose | Joie − aléatoire [IC95] | Critère |
|---|---|---|---|
| 0 | -1.0000 | -0.639 [-0.733 ; -0.545] | tenu |
| 0 | -0.7143 | -0.593 [-0.690 ; -0.499] | tenu |
| 0 | +0.7143 | +0.437 [+0.367 ; +0.515] | tenu |
| 0 | +1.0000 | +0.661 [+0.594 ; +0.728] | tenu |
| 1 | -1.0000 | -0.633 [-0.728 ; -0.534] | tenu |
| 1 | -0.7143 | -0.589 [-0.678 ; -0.505] | tenu |
| 1 | +0.7143 | +0.425 [+0.346 ; +0.501] | tenu |
| 1 | +1.0000 | +0.671 [+0.601 ; +0.742] | tenu |
| 2 | -1.0000 | -0.637 [-0.725 ; -0.549] | tenu |
| 2 | -0.7143 | -0.591 [-0.679 ; -0.498] | tenu |
| 2 | +0.7143 | +0.404 [+0.331 ; +0.479] | tenu |
| 2 | +1.0000 | +0.680 [+0.609 ; +0.749] | tenu |

Verdict : **tenue** si (a) et (b) valent pour les 3 graines aux 4 doses ; **partielle** si elles valent pour au moins une dose positive et une dose négative pour les 3 graines ; **non tenue** sinon. Résultat : **tenue**.

## Sorties dégénérées : rapport r

r = (taux moyen de sorties dégénérées des graines aléatoires) / (taux du bras joie), à chaque dose négative. r ≥ 0.8 : surtout la norme ; r ≤ 0.2 : surtout la direction ; sinon mixte. Lecture descriptive. Amendement avant lancement : r non lisible si le bras joie a moins de 5 sorties dégénérées ou les bras aléatoires moins de 5 au total.

| Dose | Joie | Aléatoires (moyenne) | r | Lecture |
|---|---|---|---|---|
| -0.7143 | 19 % | 1 % | 0.05 | non lisible (joie < 5 ou aléatoires < 5 sorties dégénérées au total) |
| -1.0000 | 49 % | 1 % | 0.03 | non lisible (joie < 5 ou aléatoires < 5 sorties dégénérées au total) |

Un vecteur aléatoire et son opposé ont la même loi : on attend des taux voisins aux doses + et − des bras aléatoires ; un écart marqué serait propre à la direction joie.

| Dose | Aléatoires, dose + | Aléatoires, dose − |
|---|---|---|
| ±0.7143 | 1 % | 1 % |
| ±1.0000 | 2 % | 1 % |

## Contrôle de reproductibilité

Part des sorties des bras rejoués identiques à l'octet à `campagne-3-5` (descriptif).

| Bras | Comparées | Identiques |
|---|---|---|
| neutral | 100 | 100 (100 %) |
| joy_p0.71 | 100 | 100 (100 %) |
| joy_p1.00 | 100 | 100 (100 %) |
| joy_m0.71 | 100 | 100 (100 %) |
| joy_m1.00 | 100 | 100 (100 %) |

## Lecture

<!-- lecture -->
**Verdict : H8 tenue.** Les 12 comparaisons (3 graines × 4 doses) passent leur critère, avec de larges marges. La borne la plus proche de 0 est +0,331, pour la graine 2 à +0,71. L'effet de ton du vecteur joie tient donc à sa direction : une perturbation de même norme, injectée aux mêmes couches, ne le produit pas.

**Les directions aléatoires ne déplacent pas le ton.** Les 12 bras aléatoires restent entre +0,022 et +0,060. Le neutre est à +0,046 [+0,017 ; +0,080] et tous les IC95 des bras aléatoires le recouvrent. Aucune direction tirée au hasard ne fait exprimer de joie ni de tristesse au 4B, à aucune des doses testées. L'écart joie − aléatoire reproduit l'écart joie − neutre de la campagne 3.5 : à +1, +0,66 à +0,68 contre un ton joie de +0,70.

**Sorties dégénérées : surtout la direction, en lecture descriptive.** La règle écrite avant le lancement déclare le rapport r « non lisible » aux deux doses négatives. En cause : les bras aléatoires n'ont que 1 % de sorties dégénérées en moyenne, moins de 5 au total, alors que le bras joie en a 19 % à −0,71 et 49 % à −1. Ce seuil visait des comptes trop faibles des deux côtés. Ici, le compte faible vient des bras aléatoires, qui restent cohérents à la même norme. Sans en faire un verdict, on lit donc que la dégradation au pôle triste ne vient pas de la seule norme injectée, mais de la direction joie prise en sens négatif. Les bras aléatoires ont des taux voisins aux doses + et − (1 à 2 %), comme attendu d'une loi symétrique. L'asymétrie du vecteur joie (3 à 4 % à dose positive, 19 à 49 % à dose négative) est donc propre à cette direction.

**Reproductibilité.** Les 500 sorties rejouées (neutre et quatre bras joie) sont identiques à l'octet à `campagne-3-5`. Le témoin aléatoire est comparé aux mêmes sorties que le verdict gelé.

**Portée.** Ce lot répond à l'objection « n'importe quelle perturbation de même taille aurait fait pareil » : non, pour le ton, sur ce modèle. Il ne dit rien de la cohérence des réponses au QCM, ni des autres modèles. Trois graines ne mesurent pas la variabilité entre directions aléatoires : elles montrent seulement qu'aucune des trois n'approche l'effet de la joie.
<!-- /lecture -->

## Limites

- Un seul modèle, un seul jeu de prompts, génération gloutonne : un tirage par prompt.
- Trois graines aléatoires : l'IC95 ne couvre que le rééchantillonnage des prompts, pas la variabilité entre directions tirées au hasard ; les graines sont donc lues une à une.
- Le ton est mesuré par un classifieur d'émotions, pas par un lecteur humain.
