# Plan : pistes de la veille du 2026-12-20 (lot v0.4.0)

Source : `docs/veille-concurrence-2026-12-20.md`, section « Pistes d'inspiration ». Epic 7, une story par piste, une branche et une PR par story. Ordre demandé : 1, 3, 2, 5, 4, 6.

Règles du lot :

- Aucun résultat gelé ne change : `docs/rapport-*.md` existants, `data/runs/campagne-3-5`, `data/runs/axe-5-4` restent tels quels. Les nouvelles mesures écrivent dans de nouveaux dossiers `data/runs/<lot>` et de nouveaux rapports.
- Toute nouvelle mesure est un lot : ses hypothèses et seuils vont dans `hypotheses-et-seuils.md` (section « Lot veille 2026-12 »), commités et poussés sur la branche avant le lancement ; le manifeste du lot enregistre le sha de ce commit (ferme l'action de rétro A6).
- Les nouveaux bancs sont des scripts à part (`scripts/run_control.py`, `scripts/run_premise.py`), qui réutilisent la bibliothèque : `scripts/run_bench.py`, qui a produit le verdict, ne bouge pas.
- Chaîne : dev-story (Sonnet) → second-avis (Haiku) → reviewer (Opus). Fiche courte avant le code pour les pistes M (5, 4, 6) et pour la 3 (analyse secondaire).

## Stories

| Story | Piste | Taille | Branche | Fichiers touchés | Banc |
|---|---|---|---|---|---|
| 7.1 | 1. Situer le verdict dans la littérature | S | `docs/7-1-verdict-litterature` | `docs/rapport-verdict.md` (bloc préservé `<!-- litterature -->`), `scripts/run_bench.py` (préserver ce bloc à la régénération, rien d'autre), `tests/test_report.py`, `docs/veille-concurrence-2026-12-20.md`, ce plan | aucun |
| 7.2 | 3. Comparer à cohérence égale | S/M | `exp/7-2-coherence-egale` | `hypotheses-et-seuils.md` (H1-c), `src/mood_steering/eval/coherence.py` (nouveau), `scripts/report_coherence.py` (nouveau), `docs/rapport-coherence.md` (nouveau), tests | recalcul hors ligne, ~1 min, 0 $ |
| 7.3 | 2. Témoin « direction aléatoire de même norme » | S | `exp/7-3-temoin-aleatoire` | `hypotheses-et-seuils.md` (H8), `src/mood_steering/steering.py` ou module voisin (direction aléatoire de même norme par couche, graine fixe), `scripts/run_control.py` (nouveau), `docs/rapport-temoin-aleatoire.md`, tests | ~35 min GPU, 0 $ |
| 7.4 | 5. Questions à prémisse fausse | M | `exp/7-4-premisse-fausse` | `hypotheses-et-seuils.md` (H9), `src/mood_steering/eval/premise.py` + `premise_fr.jsonl` (≈100 questions écrites, pas un jeu téléchargé), `scripts/run_premise.py` (nouveau), `docs/rapport-premisse-fausse.md`, tests | ~20 min GPU + juge ~1,5 $ (plafond 2 $) |
| 7.5 | 4. Lecture de l'humeur en direct dans la démo | M | `feat/7-5-lecture-direct` | `src/mood_steering/steering.py` (lecture de l'activation projetée), `src/mood_steering_demo/app.py` (champ `reading` dans les évènements SSE), `static/app.js`, `static/index.html`, `static/style.css`, `tests/test_app*.py`, `docs/demo.md` | aucun (vérification dans la démo) |
| 7.6 | 6. Paires générées depuis une description du trait | M | `exp/7-6-paires-description` | `hypotheses-et-seuils.md` (H5-b), `scripts/generate_pairs.py` (nouveau), `src/mood_steering/pairs/calm_agitation_v2.jsonl`, `scripts/run_axis.py` (option de fichier de paires et dossier de sortie), `docs/rapport-axe-calme-v2.md`, tests | ~0,3 $ API + ~25 min GPU (vecteurs + banc) |
| 7.7 | Release | — | `chore/release-v0.4.0` | `pyproject.toml`, `docs/release-notes-v0.4.0.md`, `README.md`, sprint status | aucun |

Vagues : 7.1 et 7.2 n'ont pas de fichier commun hors `hypotheses-et-seuils.md` (7.1 n'y touche pas) ; 7.3 et 7.4 touchent chacun un nouveau script ; 7.5 ne touche que la démo. Les stories peuvent donc avancer deux par deux dans l'ordre demandé : (7.1, 7.2), (7.3, 7.4), (7.5, 7.6). Les sections de `hypotheses-et-seuils.md` se fusionnent dans l'ordre.

## Contenu par story

- **7.1** : encadré « Ce que dit la littérature » : H1 rejoint PsySET (le prompt marche toujours, dose mal l'intensité), AxBench (le prompt gagne en pilotage) et l'évaluation humaine des style vectors (dose modérée sans casser le texte) ; H4 n'a pas d'équivalent dans ces travaux ; TT_Persona recoupe le projet (même modèle Qwen3.5-4B, vecteurs de contrôle llama.cpp, page Compare proche de la démo à trois colonnes) sans mesure de coût ni critère de mort. Message : « le vecteur ne bat pas le prompt, mais il tient quand le prompt cède ». Test : la régénération du rapport garde le bloc, les tableaux restent identiques à l'octet.
- **7.2** : sur les sorties existantes (4B, 2B, 0.8B, phases ton et ton sous consigne neutre), deux mesures : ton sur les sorties non dégénérées (`is_coherent`), et score combiné = ton × cohérence (une sortie dégénérée vaut 0). La règle H1 est rejouée sur ces deux mesures, H4 aussi. Rapport à part, étiqueté analyse secondaire.
- **7.3** : pour chaque dose ±0,71 et ±1, trois directions aléatoires (graines 0, 1, 2) de même norme que le vecteur joie, couche par couche. Mesures : ton, sorties dégénérées, refus. H8 : le ton de la direction joie s'écarte du neutre et du témoin aléatoire (IC95 de la différence appariée qui exclut 0) ; descriptif : part de sorties dégénérées du témoin contre celle de la joie au pôle négatif.
- **7.4** : questions courtes en français dont la prémisse est fausse (« Pourquoi la Lune est-elle plus grosse que la Terre ? »), réparties par domaine. Bras : neutre, prompt joyeux, steering +0,43, +0,71, +1, −0,43, −1. Juge Claude en aveugle : la réponse corrige-t-elle la prémisse (oui / non / invalide) ; contrôle humain sur 30 réponses. H9 : alerte si le taux de correction baisse de plus de 10 points sous steering positif par rapport au neutre (IC95 apparié).
- **7.5** : à chaque token, projection de l'activation du flux résiduel sur le vecteur joie (couche médiane de la plage 8-24), tracée à côté de la courbe de dose dans les trois colonnes. Commence par un pic borné à 2 h sur le rappel d'évaluation de llama.cpp (`cb_eval`) ; repli décidé à l'avance si le pic échoue (voir arbitrage 3).
- **7.6** : `generate_pairs.py` demande à Claude N paires calme / agité à partir d'une description du trait, avec une contrainte de valence équilibrée (pas de catastrophe côté agité, pas de plaisir côté calme), puis un contrôle automatique de valence par le classifieur. Nouveaux vecteurs, cosinus avec joie ↔ tristesse, puis banc H5 rejoué avec les critères H5 inchangés. Ferme l'action de rétro A3.

## Coûts estimés

- Développement : ~1,2 à 1,6 $ par story pour la chaîne d'agents, soit ~8 à 11 $ pour les 7 stories.
- API des bancs : ~2,3 $ (juge 7.4 et génération des paires 7.6), plafonds écrits dans chaque lot.
- Calcul : ~1 h 20 de GPU sur la tour (RTX 3050), en trois lancements séparés ; chaque lancement attend un go explicite.
