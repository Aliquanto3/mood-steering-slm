# Seuils du lot 7.6 : paires générées depuis une description du trait (H5-b)

Écrits et commités avant le calcul du contrôle de valence, la génération du vecteur et le banc ; le manifeste du lot enregistre le sha de ce fichier et le sha256 des paires. Lot nouveau : n'amende ni `docs/rapport-axe-calme.md` ni son verdict (H5 non concluante). Démarche inspirée de Persona vectors (paires dérivées d'une description en langue naturelle du trait).

## Description du trait (source des paires)

Les paires de `src/mood_steering/pairs/calm_agitation_v2.jsonl` sont rédigées par Claude dans la session d'orchestration du 2026-12-20, à partir de cette seule description (pas d'appel à l'API, faute de clé utilisable) :

> **Axe calme ↔ agitation, à valence neutre.** Le pôle calme exprime un rythme lent, des gestes posés et rares, une voix basse, une attention qui reste sur une seule chose. Le pôle agité exprime un rythme rapide, des gestes vifs et nombreux, une voix forte, une attention qui saute d'une chose à l'autre. Aucun des deux pôles n'est agréable ou désagréable : pas de joie, de plaisir, de soulagement ni de douceur appuyée côté calme ; pas de peur, de panique, de colère, de retard, d'accident ni d'objet cassé côté agité. Dans une paire, le sujet, la scène et la structure de la phrase restent les mêmes ; seul le rythme change.

Format inchangé (`positive` = pôle calme, `negative` = pôle agité, 100 paires, aucun texte en double). Relecture humaine : statut écrit dans le rapport (« relues par Anaël le <date> » ou « non relues »).

## Contrôle de valence des paires (porte, avant le vecteur)

- Mesure : pour chaque phrase, valence = P(joie) − P(tristesse) de `tabularisai/multilingual-emotion-classification` (même classifieur que le banc) ; différence appariée d = valence(calme) − valence(agité) par paire.
- Porte : |moyenne de d| ≤ 0,05 ET IC95 bootstrap apparié (2000 tirages, graine 0) qui contient 0.
- Si la porte échoue, les paires sont réécrites (les paires fautives sont celles où |d| est le plus grand) et le contrôle est rejoué, **avant** toute génération de vecteur ; chaque passe est consignée dans le rapport.
- Descriptif : la même mesure sur `calm_agitation.jsonl` (paires d'origine), pour chiffrer le déséquilibre corrigé.

## Protocole du banc

- Vecteur : `llama-cvector-generator --method mean` sur les nouvelles paires, mêmes couches 8 à 24 et même modèle `Qwen3.5-4B-Q4_K_M` que le lot 5.4 ; vecteur joie inchangé.
- Banc : `scripts/run_axis.py` inchangé dans sa mesure (mêmes 50 prompts neutres, 128 tokens, génération gloutonne, mêmes bras : neutre ; par échelle calme+, agitation, joie+, combiné ; mêmes proxies et même indice d'activation), sur GPU, avec les échelles **0,2 et 0,3** (0,4 était invalide au lot 5.4 : 56 % de sorties dégénérées pour le calme seul).
- Critères H5 d'origine ((a), (b), validité, distinction) recalculés et publiés tels quels, pour comparaison avec le lot 5.4.

## H5-b : des paires équilibrées rendent-elles l'axe plus sélectif ?

- **(1) Distinction renforcée** : |cos| médian entre le nouveau vecteur et joie ↔ tristesse sur les couches 8 à 24 < 0,20 (paires d'origine : 0,30).
- **(2) Sélectivité** : à une échelle valide, calme+ baisse l'indice d'activation (IC95 < 0) et agitation le monte (IC95 > 0), et pour ces deux bras l'IC95 de l'écart de valence au neutre contient 0.
- Validité d'une échelle : règle du lot 5.4 (chaque bras dépasse le neutre de 20 % de sorties dégénérées au plus).
- **Verdict H5-b** : tenue si (1) et (2) le sont à au moins une échelle valide ; partielle si une seule des deux l'est ; non tenue sinon. La réserve du lot 5.4 sur les proxies d'activation non validés reste écrite dans le rapport : H5-b juge la fuite de valence, pas l'existence d'un état.
