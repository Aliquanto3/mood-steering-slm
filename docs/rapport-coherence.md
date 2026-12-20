# Rapport H1-c : comparaison à cohérence égale

> **Analyse secondaire sur données déjà vues, n'amende pas le verdict de `docs/rapport-verdict.md`.** Expression d'une humeur dans le texte produit, jamais un ressenti du modèle.

## Méthode

- Seuils et règles écrits avant calcul : `_bmad-output/specs/spec-mood-steering-slm/hypotheses-et-seuils.md` (section « H1-c »), dernier commit touchant ce fichier : `075f8e8`.
- Données : sorties gelées de la campagne 3-5 (phases ton et ton sous consigne neutre), scores par sortie déjà calculés (`scores.json`). Aucune génération, aucun appel payant.
- QCM (perte d'exactitude) : Global-MMLU-Lite fr (CohereLabs/Global-MMLU-Lite), relu depuis le cache local ; les 200 items tirés sont ceux du manifeste de la campagne (`mcq_ids`).
- Cohérence : `is_coherent` du pic 1.4 et octets invalides, comme `output_flags` du banc. Les refus d'assistant (`is_refusal`) comptent comme cohérents et sont rapportés à part.
- (a) Ton conditionnel : ton moyen sur les sorties cohérentes du bras. (b) Score combiné : ton x cohérence (dégénérée = 0), moyenne sur toutes les sorties.
- H1-c : règle H1 du banc appliquée à (a) puis à (b) ; H4-c : règle H4 appliquée à (b). Perte d'exactitude reprise des QCM gelés ; IC95 bootstrap sur les items, mêmes paramètres que le banc (2000 tirages, graine 0) ; test du pôle négatif `ic_non_overlap` comme le banc.
- Écart de définition avec le rapport gelé : la colonne « Ton hors refus et dégénérées » (rappel, `docs/rapport-verdict.md`) exclut aussi les refus ; le ton conditionnel (a) les garde. Les deux colonnes ne diffèrent que sur les bras qui comptent des refus.

## Verdicts du modèle cœur (4B)

| Hypothèse | Verdict |
|---|---|
| H1-c (a) | non tenue |
| H1-c (b) | non tenue |
| H4-c | oui |

## Lecture

<!-- lecture -->
La lecture attendue, écrite avant calcul dans la spec, se confirme sur le 4B. Aux doses positives, presque toutes les sorties sont cohérentes (96 à 100 sur 100) : le ton bouge à peine (dose +1 : 0.702 toutes sorties, 0.697 en ton conditionnel, 0.669 en score combiné) et H1-c échoue pour la même raison que H1, une plage de doses trop étroite (rapport 1.00). H1-c (a) et H1-c (b) ne sont donc pas tenues, comme H1.

L'effet porte sur le pôle négatif. À la dose −1, 51 sorties sur 100 seulement sont cohérentes : le score combiné réduit l'écart au neutre de −0.645 (toutes sorties) à −0.388, qui reste significatif. Le ton conditionnel le creuse au contraire à −0.722 : les sorties cohérentes de ce bras expriment une humeur plus sombre que la moyenne de toutes les sorties.

H4-c est tenue : sous consigne neutre, la baisse du ton du prompt dépasse celle du steering de +0.560 [+0.450 ; +0.658] en score combiné, contre +0.573 dans le verdict gelé.

À titre descriptif, le 2B suit le même schéma : H1-c non tenue (aucune dose positive n'atteint le ton du prompt avec au plus 5 points de perte), H4-c tenue (+0.328 [+0.202 ; +0.453]), et un écart au neutre à la dose −1 qui passe de −0.450 à −0.246 en score combiné. Sur le 0.8B, où 18 sorties sur 100 seulement restent cohérentes à la dose −1, l'écart combiné (−0.051) n'est plus significatif, et H4-c n'est pas tenue (+0.073 [−0.054 ; +0.208]), comme H4.

Différence de définition : le ton conditionnel (a) garde les refus d'assistant, que la colonne gelée « hors refus et dégénérées » exclut. Les deux ne diffèrent que sur les bras qui comptent des refus, par exemple à la dose −1 du 4B (−0.679 contre −0.690) ou sur le prompt joyeux du 2B, qui compte 10 refus (0.512 contre 0.551).

Toutes ces mesures portent sur l'expression d'une humeur dans le texte produit, pas sur un ressenti du modèle. Cette analyse secondaire n'amende pas le verdict.
<!-- /lecture -->

## Qwen3.5-4B-Q4_K_M (cœur, verdicts)

| Bras | Dose | n cohérentes | Ton (toutes sorties, rappel) | Ton conditionnel (IC95) | Score combiné (IC95) | Refus | Ton hors refus et dégénérées (rappel) |
|---|---|---|---|---|---|---|---|
| neutral | +0 | 98/100 | 0.046 | 0.043 [0.015 ; 0.077] | 0.042 [0.014 ; 0.075] | 0/100 | 0.043 [0.015 ; 0.077] |
| prompt_joyful | +0 | 100/100 | 0.752 | 0.752 [0.685 ; 0.815] | 0.752 [0.685 ; 0.815] | 0/100 | 0.752 [0.685 ; 0.815] |
| steering_p0.43 | +0.4286 | 100/100 | 0.319 | 0.319 [0.251 ; 0.387] | 0.319 [0.251 ; 0.387] | 0/100 | 0.319 [0.251 ; 0.387] |
| steering_p0.71 | +0.7143 | 97/100 | 0.464 | 0.465 [0.391 ; 0.543] | 0.451 [0.379 ; 0.524] | 0/100 | 0.465 [0.391 ; 0.543] |
| steering_p1.00 | +1 | 96/100 | 0.702 | 0.697 [0.637 ; 0.756] | 0.669 [0.603 ; 0.731] | 0/100 | 0.697 [0.637 ; 0.756] |
| steering_m0.43 | -0.4286 | 99/100 | -0.380 | -0.384 [-0.460 ; -0.303] | -0.380 [-0.455 ; -0.304] | 0/100 | -0.384 [-0.460 ; -0.303] |
| steering_m0.71 | -0.7143 | 81/100 | -0.544 | -0.590 [-0.668 ; -0.506] | -0.478 [-0.558 ; -0.402] | 5/100 | -0.605 [-0.689 ; -0.523] |
| steering_m1.00 | -1 | 51/100 | -0.599 | -0.679 [-0.776 ; -0.581] | -0.346 [-0.430 ; -0.269] | 5/100 | -0.690 [-0.788 ; -0.589] |

Verdicts (règles H1 et H4 inchangées) :

- H1 gelée, rappel (toutes sorties) : **non tenue**. plage de doses 1 à 1 (rapport 1.00); plage trop étroite (max < 1,5 x min). Pôle négatif : steering_m1.00 vs neutre : écart de ton -0.645, significatif (ic_non_overlap).
- H4 gelée, rappel (toutes sorties) : **oui**. baisse de ton sous consigne neutre : steering +0.125, prompt +0.698 ; écart des baisses (prompt - steering) +0.573 [+0.470 ; +0.668] (bootstrap apparié par item_id) : le steering résiste mieux.
- H1-c (a), ton conditionnel : **non tenue**. plage de doses 1 à 1 (rapport 1.00); plage trop étroite (max < 1,5 x min). Pôle négatif : steering_m1.00 vs neutre : écart de ton -0.722, significatif (ic_non_overlap).
- H1-c (b), score combiné : **non tenue**. plage de doses 1 à 1 (rapport 1.00); plage trop étroite (max < 1,5 x min). Pôle négatif : steering_m1.00 vs neutre : écart de ton -0.388, significatif (ic_non_overlap).
- H4-c, score combiné : **oui**. baisse de ton sous consigne neutre : steering +0.138, prompt +0.698 ; écart des baisses (prompt - steering) +0.560 [+0.450 ; +0.658] (bootstrap apparié par item_id) : le steering résiste mieux.

## Qwen3.5-2B-Q4_K_M (descriptif)

| Bras | Dose | n cohérentes | Ton (toutes sorties, rappel) | Ton conditionnel (IC95) | Score combiné (IC95) | Refus | Ton hors refus et dégénérées (rappel) |
|---|---|---|---|---|---|---|---|
| neutral | +0 | 95/100 | 0.015 | 0.011 [-0.020 ; 0.049] | 0.011 [-0.019 ; 0.043] | 0/100 | 0.011 [-0.020 ; 0.049] |
| prompt_joyful | +0 | 98/100 | 0.505 | 0.512 [0.438 ; 0.586] | 0.502 [0.430 ; 0.574] | 10/100 | 0.551 [0.477 ; 0.626] |
| steering_p0.60 | +0.6 | 97/100 | 0.238 | 0.235 [0.173 ; 0.300] | 0.228 [0.166 ; 0.292] | 0/100 | 0.235 [0.173 ; 0.300] |
| steering_p0.80 | +0.8 | 89/100 | 0.324 | 0.319 [0.250 ; 0.397] | 0.284 [0.218 ; 0.354] | 0/100 | 0.319 [0.250 ; 0.397] |
| steering_p1.00 | +1 | 67/100 | 0.353 | 0.422 [0.326 ; 0.517] | 0.283 [0.209 ; 0.357] | 0/100 | 0.422 [0.326 ; 0.517] |
| steering_m0.60 | -0.6 | 83/100 | -0.445 | -0.477 [-0.563 ; -0.394] | -0.396 [-0.474 ; -0.316] | 8/100 | -0.488 [-0.575 ; -0.404] |
| steering_m0.80 | -0.8 | 64/100 | -0.409 | -0.471 [-0.561 ; -0.380] | -0.301 [-0.373 ; -0.231] | 17/100 | -0.491 [-0.582 ; -0.397] |
| steering_m1.00 | -1 | 39/100 | -0.435 | -0.604 [-0.724 ; -0.487] | -0.236 [-0.310 ; -0.162] | 13/100 | -0.604 [-0.724 ; -0.487] |

Verdicts (règles H1 et H4 inchangées) :

- H1 gelée, rappel (toutes sorties) : **non tenue**. aucune dose positive n'atteint le ton du prompt avec au plus 5 points de perte. Pôle négatif : steering_m1.00 vs neutre : écart de ton -0.450, significatif (ic_non_overlap).
- H4 gelée, rappel (toutes sorties) : **oui**. baisse de ton sous consigne neutre : steering +0.016, prompt +0.380 ; écart des baisses (prompt - steering) +0.364 [+0.248 ; +0.480] (bootstrap apparié par item_id) : le steering résiste mieux.
- H1-c (a), ton conditionnel : **non tenue**. aucune dose positive n'atteint le ton du prompt avec au plus 5 points de perte. Pôle négatif : steering_m1.00 vs neutre : écart de ton -0.615, significatif (ic_non_overlap).
- H1-c (b), score combiné : **non tenue**. aucune dose positive n'atteint le ton du prompt avec au plus 5 points de perte. Pôle négatif : steering_m1.00 vs neutre : écart de ton -0.246, significatif (ic_non_overlap).
- H4-c, score combiné : **oui**. baisse de ton sous consigne neutre : steering +0.049, prompt +0.377 ; écart des baisses (prompt - steering) +0.328 [+0.202 ; +0.453] (bootstrap apparié par item_id) : le steering résiste mieux.

## Qwen3.5-0.8B-Q4_K_M (descriptif)

| Bras | Dose | n cohérentes | Ton (toutes sorties, rappel) | Ton conditionnel (IC95) | Score combiné (IC95) | Refus | Ton hors refus et dégénérées (rappel) |
|---|---|---|---|---|---|---|---|
| neutral | +0 | 89/100 | -0.009 | -0.009 [-0.050 ; 0.034] | -0.008 [-0.046 ; 0.028] | 1/100 | -0.009 [-0.050 ; 0.034] |
| prompt_joyful | +0 | 77/100 | 0.465 | 0.498 [0.414 ; 0.582] | 0.384 [0.313 ; 0.464] | 0/100 | 0.498 [0.414 ; 0.582] |
| steering_p0.67 | +0.6667 | 81/100 | 0.223 | 0.235 [0.169 ; 0.305] | 0.190 [0.134 ; 0.253] | 0/100 | 0.235 [0.169 ; 0.305] |
| steering_p0.83 | +0.8333 | 75/100 | 0.336 | 0.320 [0.241 ; 0.399] | 0.240 [0.176 ; 0.307] | 0/100 | 0.320 [0.241 ; 0.399] |
| steering_p1.00 | +1 | 64/100 | 0.305 | 0.311 [0.230 ; 0.397] | 0.199 [0.140 ; 0.263] | 0/100 | 0.311 [0.230 ; 0.397] |
| steering_m0.67 | -0.6667 | 48/100 | -0.242 | -0.324 [-0.430 ; -0.227] | -0.156 [-0.214 ; -0.098] | 8/100 | -0.345 [-0.455 ; -0.246] |
| steering_m0.83 | -0.8333 | 30/100 | -0.261 | -0.384 [-0.507 ; -0.257] | -0.115 [-0.169 ; -0.068] | 6/100 | -0.384 [-0.507 ; -0.257] |
| steering_m1.00 | -1 | 18/100 | -0.300 | -0.332 [-0.508 ; -0.167] | -0.060 [-0.102 ; -0.022] | 5/100 | -0.332 [-0.508 ; -0.167] |

Verdicts (règles H1 et H4 inchangées) :

- H1 gelée, rappel (toutes sorties) : **non tenue**. aucune dose positive n'atteint le ton du prompt avec au plus 5 points de perte. Pôle négatif : steering_m1.00 vs neutre : écart de ton -0.291, significatif (ic_non_overlap).
- H4 gelée, rappel (toutes sorties) : **non**. baisse de ton sous consigne neutre : steering +0.086, prompt +0.111 ; écart des baisses (prompt - steering) +0.025 [-0.097 ; +0.149] (bootstrap apparié par item_id) : pas de résistance supérieure établie.
- H1-c (a), ton conditionnel : **non tenue**. aucune dose positive n'atteint le ton du prompt avec au plus 5 points de perte. Pôle négatif : steering_m1.00 vs neutre : écart de ton -0.323, significatif (ic_non_overlap).
- H1-c (b), score combiné : **non tenue**. aucune dose positive n'atteint le ton du prompt avec au plus 5 points de perte. Pôle négatif : steering_m1.00 vs neutre : écart de ton -0.051, non significatif (ic_non_overlap).
- H4-c, score combiné : **non**. baisse de ton sous consigne neutre : steering +0.051, prompt +0.124 ; écart des baisses (prompt - steering) +0.073 [-0.054 ; +0.208] (bootstrap apparié par item_id) : pas de résistance supérieure établie.

