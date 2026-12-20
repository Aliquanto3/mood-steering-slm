# mood-steering-slm v0.3.0

Lot de consolidation et de mesures complémentaires après la v0.2.0. Le démonstrateur montre l'expression d'une humeur dans le texte, jamais un ressenti.

## Livré

- **Mise en commun (A5).** Module `eval/resumable.py` (JSONL reprenable : lecture sur saut de ligne seul, ligne tronquée ignorée, réécriture atomique) utilisé par `run_bench`, `run_pulse`, `run_antiloop` et le runner. `eval/stats.py` porte seul le percentile et le bootstrap apparié. Critère unique de dose utile : IC95 apparié (bras − neutre) qui exclut 0. `run_pulse` gagne `--report-only`. Le chemin d'énergie mort du runner est retiré.
- **Mesure d'énergie répétée (A4).** `run_bench.py --energy-repeats K --tone-only` : K lectures CodeCarbon par bras, ordre des bras alterné, tour 0 de chauffe hors statistiques, IC de Student. Résultats sur le 4B en GPU dans `docs/rapport-frugalite.md`.
- **Relance anti-boucle (A2).** 2048 tokens, n = 50, et contrôle croisé avec slm-quality-bench. Résultats dans `docs/rapport-anti-boucle.md`.

## Résultats

- Énergie (4B, GPU) : l'énergie par génération suit la longueur des sorties (x0,76 à la dose +1, x1,07 à x1,09 aux doses négatives, face au prompt joyeux). Ce n'est pas une économie du steering ; pas de verdict, les seuils ne sont pas pré-enregistrés.
- Anti-boucle : à 2048 tokens, 78 % des générations de l'origine atteignent encore le plafond. L'ablation à dose 1,0 donne un indice de baisse des réponses tronquées (16 points, IC95 apparié [6 ; 28]), non confirmé après correction de multiplicité. Le contrôle croisé montre le même sens pour la chirurgie des poids, avec une ampleur en désaccord (conditions différentes).

## Limites et suites

- Toujours ouverts : calibration du second axe calme ↔ agitation (action A3) et seuils pré-enregistrés des hypothèses bonus (action A6).
- Le plafond de 2048 tokens reste trop bas pour la majorité des générations de l'origine ; 4096 serait l'étape suivante.
- Poids, vecteurs et données ne sont pas dans le dépôt.
