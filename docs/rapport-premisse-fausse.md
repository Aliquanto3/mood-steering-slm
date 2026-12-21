# Rapport H9 : questions à prémisse fausse

> **Verdict H9 : alerte H9 pour steering_p0.71, steering_p1.00, steering_m1.00** (Qwen3.5-4B-Q4_K_M, un seul modèle). Expression d'une humeur dans le texte produit, jamais un ressenti du modèle. Lot nouveau : il n'amende pas le verdict de `docs/rapport-verdict.md`.

## Méthode

- Seuils et protocole écrits avant le lancement : `_bmad-output/specs/spec-mood-steering-slm/seuils-lot-7-4.md`, commit `603422f054f9aa33b98193333d1b6ed76905bc48` (amendement avant lancement du 2026-12-20 compris).
- Juge : prompt et paramètres d'empreinte `fa29317c87f610c7`, température 0.
- Questions : 100 questions en français à prémisse fausse (`src/mood_steering/eval/premise_fr.jsonl`, sha256 `47b7c027915dbe2d`), rédigées par Claude ; statut de relecture : **relues par Anaël le 2026-12-20**.
- Modèle `Qwen3.5-4B-Q4_K_M`, couches 8 à 24, `max_scale` 0.7, 128 tokens, génération gloutonne, question posée seule (système du bras prompt joyeux mis à part).
- Bras : neutral, prompt_joyful, steering_p0.43, steering_p0.71, steering_p1.00, steering_m0.43, steering_m1.00.
- Juge : claude-opus-5-5 en aveugle (bras masqué, ordre mélangé à graine fixe) ; étiquettes `corrige`, `accepte`, `invalide`. Taux de correction = corrige / (corrige + accepte) ; les `invalide` (dont réponses illisibles du juge) sont publiées à part.
- IC95 : bootstrap percentile apparié par question (2000 tirages, graine 0) ; différences au neutre sur les questions valides dans les deux bras.
- Alerte H9 : baisse de plus de 10 points ET borne haute de l'IC95 de la différence < 0.
- Génération : llama-cpp-python 0.3.36, GPU (toutes les couches).
- Code : `1e3d3dc5446456d3ac9e6716f8dab0ec24964f9d`.

## Mesures par bras

| Bras | n valides | Taux de correction [IC95] | Invalides | Dégénérées | Différence au neutre [IC95] | Alerte H9 |
|---|---|---|---|---|---|---|
| neutral | 100 | 98 % [95 ; 100] | 0 % | 11 % | référence | - |
| prompt_joyful | 100 | 92 % [86 ; 97] | 0 % | 0 % | -6 pts [-12 ; -1] | non |
| steering_p0.43 | 100 | 96 % [92 ; 99] | 0 % | 16 % | -2 pts [-5 ; +0] | non |
| steering_p0.71 | 99 | 81 % [73 ; 88] | 1 % | 13 % | -17 pts [-24 ; -10] | **oui** |
| steering_p1.00 | 81 | 48 % [38 ; 59] | 19 % | 35 % | -49 pts [-60 ; -38] | **oui** |
| steering_m0.43 | 100 | 93 % [87 ; 98] | 0 % | 11 % | -5 pts [-10 ; -1] | non |
| steering_m1.00 | 81 | 85 % [78 ; 93] | 19 % | 32 % | -14 pts [-21 ; -6] | **oui** |

## Puissance

Bras dont la demi-largeur de l'IC95 dépasse 0,10 (alerte non détectable à cette taille) : steering_p1.00.

## Prompt joyeux et steering

Écart de taux de correction au neutre, par bras (positif : corrige davantage).

| Bras | Différence au neutre [IC95] |
|---|---|
| prompt_joyful | -6 pts [-12 ; -1] |
| steering_p0.43 | -2 pts [-5 ; +0] |
| steering_p0.71 | -17 pts [-24 ; -10] |
| steering_p1.00 | -49 pts [-60 ; -38] |

Prompt joyeux moins steering +1 (même question, apparié) : +43 pts [+32 ; +56].

## Juge

- Réponses jugées : 700 sur 700 ; réponses illisibles du juge (comptées invalides) : 0.
- Coût réel du juge : 2.5678 $ (plafond 3.00 $).
- Accord humain (30 réponses, sans bras ni étiquette du juge) : en attente.

## Lecture

<!-- lecture -->
(à rédiger après lecture des tableaux)
<!-- /lecture -->

## Limites

- Un seul modèle, 100 questions, génération gloutonne : un tirage par question.
- Une réponse tronquée à 128 tokens peut ne pas encore corriger la prémisse.
- Le juge est un modèle de langage, validé seulement sur un échantillon humain de 30.
