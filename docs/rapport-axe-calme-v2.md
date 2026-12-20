# Rapport H5-b : paires calme ↔ agitation générées depuis une description du trait

> **Verdict H5-b : partielle** (Qwen3.5-4B-Q4_K_M, un seul modèle). Expression d'une humeur dans le texte produit, jamais un ressenti du modèle. Ce rapport n'amende ni `docs/rapport-axe-calme.md` ni son verdict (H5 non concluante).

## Description du trait et origine des paires

Les 100 paires de `src/mood_steering/pairs/calm_agitation_v2.jsonl` sont rédigées par Claude dans la session d'orchestration du 2026-12-20, à partir de la seule description du trait écrite dans `seuils-lot-7-6.md` (rythme lent, gestes posés, voix basse, attention sur une chose, contre rythme rapide, gestes vifs, voix forte, attention qui saute ; aucun pôle agréable ou désagréable). Pas d'appel à l'API : faute de clé utilisable. Démarche inspirée de Persona vectors.

- Relecture humaine des paires : **non relues**.
- sha256 des paires : `9d71a973b0c28f057f5d95d073c633ebcd1b1749127b6e09baaa7e342ef323ab`.
- sha256 des seuils (`seuils-lot-7-6.md`, écrits avant le calcul) : `617f11b93e4b1685f88894f559e656600f48c07aa4d3861e20cec86bb51db85e`.

## Contrôle de valence des paires (porte avant le vecteur)

d = valence(calme) − valence(agité) par paire, valence = P(joie) − P(tristesse) du classifieur du banc. Porte : |moyenne de d| ≤ 0,05 et IC95 bootstrap apparié (2000 tirages, graine 0) qui contient 0. Chaque échec a fait réécrire des paires parmi celles de plus grand |d|, puis rejouer le contrôle avant toute génération du vecteur ; le banc refuse de partir si la dernière passe n'est pas passée sur les paires courantes (sha256). Les paires d'origine sont mesurées à titre descriptif.

Passes de la porte sur `calm_agitation_v2.jsonl` (une par contrôle ; paires réécrites avant la passe) :

| Passe | n | moyenne de d | IC95 | porte | paires réécrites |
|---|---|---|---|---|---|
| 1 | 100 | -0.0194 | [-0.0363 ; -0.0069] | échouée | — |
| 2 | 100 | +0.0011 | [-0.0050 ; +0.0096] | passée | 20, 24, 40, 51, 59, 78, 91, 92 |
| 3 | 100 | +0.0010 | [-0.0051 ; +0.0095] | passée | 6, 33, 54, 66, 67 |

- Avant la passe 2 : lignes 20, 24, 40, 51, 59, 78, 91, 92, choisies parmi les dix plus grands |d| de la passe 1, là où « lent » ou « lentement » était lu comme triste ; la ligne 86 (d = −0,071) est gardée.
- Avant la passe 3 : lignes 6, 33, 54, 66, 67, relecture : le pôle agité portait de la joie, de l'impatience ou un conflit.

Mesure descriptive (verdict sans effet) :

- `calm_agitation.jsonl` (passe 1) : n = 107, moyenne de d +0.0365 [+0.0118 ; +0.0652].

Dix paires de plus grand |d| à la dernière passe, `calm_agitation_v2.jsonl` :

- ligne 24, d = +0.251
- ligne 20, d = +0.248
- ligne 86, d = -0.071
- ligne 49, d = +0.043
- ligne 64, d = -0.037
- ligne 56, d = -0.029
- ligne 14, d = -0.028
- ligne 87, d = -0.027
- ligne 72, d = +0.026
- ligne 42, d = -0.026

## Méthode du banc

- Modèle `Qwen3.5-4B-Q4_K_M`, couches 8 à 24, `max_scale` 0.7. Vecteur `calm_agitation_v2` : `llama-cvector-generator --method mean` sur les paires v2, avec `-c 1024` (contexte réduit faute de RAM, sans effet sur les activations de phrases courtes) ; vecteur joie inchangé. Banc `scripts/run_axis.py` inchangé dans sa mesure (50 prompts neutres, 128 tokens, génération gloutonne), échelles 0.2, 0.3 ; llama-cpp-python 0.3.36, GPU (toutes les couches).
- Proxies d'activation, indice, validité et IC95 : ceux du lot 5.4 (voir `docs/rapport-axe-calme.md`).

## Cosinus entre calm_agitation_v2 et joy_sadness

| Couche | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cos | +0.17 | +0.17 | +0.15 | +0.14 | +0.14 | +0.16 | +0.15 | +0.16 | +0.16 | +0.16 | +0.15 | +0.20 | +0.20 | +0.19 | +0.25 | +0.17 | +0.26 |

|cos| médian 0.16 (paires d'origine : 0.30, lot 5.4), maximal 0.26.

## Mesures par bras (tableaux du lot 5.4, recalculés)

Écarts au neutre, moyenne [IC95], en écarts-types du neutre (n = 50). Dégénérées du neutre : 2 %. Écart-type neutre : act_cls 0.128, exclam 0.141, lex 1.06, valence 0.136.

| Bras | Activation | Valence | |Δact|−|Δval| | Dégénérées | Refus |
|---|---|---|---|---|---|
| calm_p0.20 | -0.57 [-0.77 ; -0.38] | -0.22 [-0.46 ; -0.03] | +0.34 [+0.07 ; +0.61] | 4 % | 0 % |
| agit_m0.20 | +0.69 [+0.51 ; +0.87] | +0.48 [-0.05 ; +1.05] | +0.21 [-0.36 ; +0.67] | 0 % | 0 % |
| joy_p0.20 | +0.68 [+0.49 ; +0.87] | +1.90 [+1.18 ; +2.63] | -1.22 [-1.96 ; -0.51] | 0 % | 0 % |
| joycalm_p0.20 | +0.25 [+0.05 ; +0.45] | +1.35 [+0.60 ; +2.12] | -1.10 [-1.89 ; -0.34] | 2 % | 0 % |
| calm_p0.30 | -0.79 [-1.04 ; -0.55] | -0.55 [-0.97 ; -0.20] | +0.25 [-0.19 ; +0.61] | 2 % | 0 % |
| agit_m0.30 | +0.81 [+0.53 ; +1.11] | +0.50 [+0.06 ; +1.02] | +0.31 [-0.25 ; +0.79] | 2 % | 0 % |
| joy_p0.30 | +0.85 [+0.66 ; +1.04] | +2.19 [+1.51 ; +2.89] | -1.34 [-2.01 ; -0.70] | 0 % | 0 % |
| joycalm_p0.30 | +0.49 [+0.26 ; +0.71] | +1.57 [+0.91 ; +2.29] | -1.08 [-1.78 ; -0.45] | 22 % | 2 % |

### Critères H5 d'origine (publiés tels quels)

| Échelle | Valide | calme+ | agitation | joie+ | (a) | combiné : activation | combiné : valence | rétention act. | rétention val. | (b) | Tenue |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.2 | oui | oui | non | oui | non | non | oui | -0.44 | 0.71 | non | non |
| 0.3 | oui | non | non | oui | non | non | oui | -0.62 | 0.72 | non | non |

## Verdict H5-b

- (1) Distinction renforcée : |cos| médian 0.16 < 0.20 : **oui**.
- (2) Sélectivité : calme+ baisse l'indice d'activation (IC95 < 0), agitation le monte (IC95 > 0), IC95 de l'écart de valence au neutre contenant 0 pour les deux.

| Échelle | Valide | (2) sélectivité | calme+ valence | agitation valence |
|---|---|---|---|---|
| 0.2 | oui | non | -0.22 [-0.46 ; -0.03] | +0.48 [-0.05 ; +1.05] |
| 0.3 | oui | non | -0.55 [-0.97 ; -0.20] | +0.50 [+0.06 ; +1.02] |

**Verdict H5-b : partielle** (tenue : (1) et (2) à au moins une échelle valide ; partielle : une seule des deux ; non tenue sinon).

## Lecture

<!-- lecture -->
**Verdict H5-b : partielle.** Le critère (1) est tenu, le critère (2) ne l'est à aucune échelle. Ce lot n'amende pas le verdict du lot 5.4 (H5 non concluante) : il teste une autre construction des paires.

**(1) Les paires équilibrées séparent mieux l'axe de la joie.** Le |cos| médian avec joie ↔ tristesse passe de 0,30 (paires d'origine) à 0,16 ; le maximum, de 0,36 à 0,26. Une bonne part du recouvrement du lot 5.4 venait donc des paires : côté agité plus négatif (panique, retard), côté calme plus agréable. La mesure descriptive des paires d'origine (d moyen +0,037 [+0,012 ; +0,065]) chiffre ce déséquilibre, que la porte écarte pour les paires v2.

**(2) La fuite de valence persiste dans les textes produits.** À 0,2, l'agitation monte l'activation (+0,69 écart-type) sans écart de valence établi (+0,48 [−0,05 ; +1,05]) : ce côté passe. Le calme baisse l'activation (−0,57) mais aussi la valence, de peu : −0,22 [−0,46 ; −0,03], la borne haute frôle 0. À 0,3, les deux pôles déplacent la valence : calme −0,55, agitation +0,50. Le motif a changé depuis le lot 5.4, où les deux pôles baissaient la valence. Ici, calme va avec « triste » et agitation avec « joyeux » : l'activation basse est lue plus négative, l'activation haute plus positive.

**Ce que ce motif ne permet pas de trancher.** Il peut venir du texte produit, que le calme rendrait plus terne, ou du classifieur. La passe 1 de la porte l'a montré sur les paires : le classifieur lit « lent » et « lentement » comme tristes, sans autre marque de tristesse. Un texte calme, plus lent et moins exclamatif, risque donc d'être lu plus triste par construction. C'est la limite de circularité écrite plus bas : la même mesure sert à la porte et au critère (2). Seule une valence mesurée autrement (juge ou lecteur humain sur un échantillon des sorties calme+ et agitation) départagerait les deux lectures.

**Échelles.** Les deux échelles sont valides. À 0,3, le calme seul ne donne que 2 % de sorties dégénérées, contre 56 % à 0,4 au lot 5.4 : la plage utile du nouveau vecteur va au moins jusqu'à 0,3. Le bras combiné à 0,3 atteint 22 %, soit 20 points au-dessus du neutre, la limite exacte de la règle de validité. Il ne pèse pas sur H5-b, qui ne lit que calme+ et agitation.

**Critères H5 d'origine.** Ils restent non tenus. Le critère (a) échoue sur l'agitation aux deux échelles, et sur le calme à 0,3 : leur écart |Δact| − |Δval| n'est pas établi positif. Joie+, en revanche, déplace cette fois nettement plus la valence que l'activation (−1,22 et −1,34), alors que ce critère échouait au lot 5.4. Le critère (b) échoue comme au lot 5.4. Le bras combiné garde la valence de la joie (rétention 0,71 à 0,72), mais pas le calme : son activation reste au-dessus du neutre (+0,25 et +0,49, rétention −0,44 et −0,62). Les proxies d'activation ne sont toujours pas validés.

**Portée.** Construire les paires depuis une description du trait, avec un contrôle de valence avant le vecteur, rend la direction plus distincte de la joie. Cela ne suffit pas à rendre l'effet sur le texte indépendant de la valence telle que ce classifieur la mesure. Un seul modèle, 50 prompts, génération gloutonne ; paires non relues par un humain.
<!-- /lecture -->

## Limites

- **Proxies d'activation** : aucun classifieur calme/agitation n'est validé ; `act_cls` vient du même classifieur que la valence, `exclam` et le lexique sont grossiers. H5-b juge la fuite de valence, pas l'existence d'un état.
- Un seul modèle, un seul jeu de 50 prompts, génération gloutonne, un tirage par prompt.
- **Contrôle en partie circulaire** : la porte et la valence de H5-b (2) emploient le même classifieur. La porte équilibre la valence *des paires*, pas celle *des sorties*, mais des paires réécrites jusqu'à satisfaire ce classifieur peuvent avoir appris ses biais (mots qu'il lit comme tristes ou joyeux) plutôt qu'une valence neutre.
- Paires rédigées par le même agent que celui qui orchestre le lot, sans relecture indépendante tant que le statut ci-dessus ne le dit pas.
