# Run autonome — plan et état (epic 7, pistes de la veille)

Fichier d'état de l'orchestrateur, à relire en premier après chaque `/clear`. Lu par `/agent-cost-kit:avancement-run`. Machine du run : la tour (RTX 3050, 8 Go). Plan validé par Anaël le 2026-12-20 : `_bmad-output/planning-artifacts/plan-veille-2026-12.md`. Run précédent : `archive/run-autonome-2026-11.md`.

## Périmètre

| Périmètre | Epics | Note |
|---|---|---|
| Dans le run | Epics 7 à 7 | Pistes 1, 3, 2, 5, 4, 6 de `docs/veille-concurrence-2026-12-20.md`, puis release v0.4.0 |
| Hors run | Epics 1 à 6 | Résultats gelés, jamais modifiés |

Au plus 2 stories en développement à la fois, chacune dans son worktree.

## Règles

- Chaîne : dev-story (Sonnet) → second-avis (Haiku) → reviewer (Opus) → PR → CI verte → fusion. Fiche courte avant le code pour 7.2, 7.4, 7.5, 7.6.
- Aucun résultat gelé ne change (`docs/rapport-*.md` existants, `data/runs/campagne-3-5`, `data/runs/axe-5-4`). Seule exception : l'encadré de 7.1, dans un bloc préservé, tableaux identiques à l'octet.
- Toute nouvelle mesure est un lot : hypothèses et seuils dans `hypotheses-et-seuils.md`, commités et poussés avant le lancement ; le manifeste du lot enregistre ce sha.
- Banc long (GPU ou API) : durée et coût annoncés à Anaël, lancement seulement après son go.
- Fichiers d'état (ce fichier, `sprint-status.yaml`) : PR `chore/etat-run-epic7` à part, jamais dans une PR de story.
- Fusion par merge commit, jamais de push sur `main` ; journaliser `fusion` après `MERGED` vérifié, puis `git log -1` sur `main`. Mise à jour d'une branche : `git merge origin/main`, jamais de push forcé.
- `gh run watch <id> --interval 60` ; pas de suite complète en local pendant le run ; `git worktree prune` avant chaque lancement ; heure prise par `date` ; `uv run python`.

## Décisions d'Anaël (2026-12-20)

- 7.2 : analyse secondaire (données déjà vues), score combiné = ton × cohérence binaire (`is_coherent`), pas de juge de fluidité.
- 7.3 : trois directions aléatoires (graines 0, 1, 2), doses ±0,71 et ±1, ton et sorties dégénérées seulement (~35 min, 0 $).
- 7.5 : pic borné à 2 h sur la lecture d'activation (`cb_eval`) ; repli sur le ton du texte (classifieur toutes les 8 tokens) si le pic échoue.
- 7.4 et 7.6 : questions et paires rédigées par Claude, relues par Anaël avant le banc (attente humaine).
- Deux stories à la fois ; release v0.4.0 à la fin.

## Contrats partagés en cours

- Clé du juge : `ANTHROPIC_API_KEY` ou `.env` du dépôt principal (absent des worktrees), jamais affichée.
- Nouveaux lots : sorties dans `data/runs/<lot>/`, jamais versionnées ; rapports nouveaux dans `docs/`.
- `hypotheses-et-seuils.md` : section « Lot veille 2026-12 », une sous-section par story (H1-c, H8, H9, H5-b) ; la seconde PR à fusionner fusionne `main`.

## Sprint 5 — Pistes de la veille (Epic 7)

| Vague | Stories en parallèle | Après | Fichiers ou écrans touchés |
|---|---|---|---|
| V0 | 7.1 · 7.2 | — | 7.1 `docs/rapport-verdict.md`, `scripts/run_bench.py` (bloc préservé) ; 7.2 `eval/coherence.py`, `scripts/report_coherence.py`, `docs/rapport-coherence.md` |
| V1 | 7.3 (mixte) · 7.4 (mixte) | 7.3 ← 7.1 ; 7.4 ← 7.2 | 7.3 `scripts/run_control.py`, `steering.py` ; 7.4 `eval/premise.py`, `scripts/run_premise.py` |
| V2 | 7.5 · 7.6 (mixte) | 7.5 ← 7.3 ; 7.6 ← 7.4 | 7.5 démo (`app.py`, `static/`) ; 7.6 `scripts/generate_pairs.py`, `scripts/run_axis.py`, paires |
| V3 | 7.7 | 7.7 ← 7.5, 7.6 | `pyproject.toml`, notes de release |

## Journal

- 2026-12-20 17:15 · run · décision · plan validé par Anaël, recommandations retenues · —
- 2026-12-20 17:19 · 7.2 · décision · seuils H1-c commités avant calcul · 075f8e8
- 2026-12-20 17:19 · 7.1 · dev · fini, encadré + bloc préservé, 95 tests verts · 32e7c53
- 2026-12-20 17:19 · 7.2 · dev · lancé · 075f8e8
- 2026-12-20 17:19 · 7.3 · décision · seuils H8 commités (seuils-lot-7-3.md) · d0cc9f1
- 2026-12-20 17:19 · 7.4 · décision · seuils H9 et 100 questions commités, relecture d'Anaël attendue · 2adae3a
- 2026-12-20 17:19 · 7.1 · second-avis · lancé · 32e7c53
- 2026-12-20 17:23 · 7.2 · dev · fini, H1-c (a) et (b) non tenues, H4-c oui, verdict inchangé · b3b7ce5
- 2026-12-20 17:23 · 7.1 · second-avis · 0 high, 2 medium (tests), 3 low · 32e7c53
- 2026-12-20 17:23 · 7.1 · review · passe 1 (Opus) : formulation bornée à la veille, test ajouté ; aucun Important ouvert · cce0429
- 2026-12-20 17:23 · 7.1 · PR · #37 ouverte · cce0429
- 2026-12-20 17:23 · 7.3 · dev · lancé · d0cc9f1
- 2026-12-20 17:23 · 7.2 · second-avis · lancé · b3b7ce5
- 2026-12-20 17:24 · 7.1 · CI · verte (6 jobs) · cce0429
- 2026-12-20 17:24 · 7.1 · fusion · PR #37 MERGED · f054eb0
- 2026-12-20 17:30 · 7.2 · second-avis · 0 high, 2 medium (lecture vide, repli QCM silencieux) · b3b7ce5
- 2026-12-20 17:30 · 7.2 · review · passe 1 (Opus) : 3 Important corrigés, chiffres inchangés · d57412e
- 2026-12-20 17:30 · 7.3 · dev · fini, essai 3 prompts identique au gelé, banc estimé 1 h 15 à 1 h 30 · f60a293
- 2026-12-20 17:30 · 7.3 · second-avis · 0 high, 1 medium (sha du code non vérifié à la reprise) · f60a293
- 2026-12-20 17:30 · 7.3 · review · lancée · f60a293
- 2026-12-20 17:30 · 7.2 · PR · ouverte · d57412e
- 2026-12-20 17:32 · 7.2 · CI · verte (6 jobs) · d57412e
- 2026-12-20 17:32 · 7.2 · fusion · PR #38 MERGED · 5eaa7a9
- 2026-12-20 17:32 · 7.4 · dev · lancé · 2adae3a
- 2026-12-20 17:36 · 7.3 · review · passe 1 (Opus) : aucun Important ; garde-fous de reprise, amendement r avant lancement · 231f5a1
- 2026-12-20 17:36 · 7.3 · PR · brouillon ouvert, banc en attente du go d'Anaël · 231f5a1
- 2026-12-20 17:36 · 7.3 · attente humaine · go du banc (1 h 15 à 1 h 30 GPU, 0 $) · 231f5a1
- 2026-12-20 17:38 · 7.4 · dev · fini, 39 tests ; essai juge en échec 401 (clé API refusée), génération ~3 s/sortie · aa8dcbf
- 2026-12-20 17:38 · 7.4 · blocked · clé ANTHROPIC_API_KEY du .env refusée (401) : à renouveler par Anaël avant le juge · aa8dcbf
- 2026-12-20 17:38 · 7.4 · second-avis · lancé · aa8dcbf
- 2026-12-20 17:38 · 7.5 · dev · lancé (pic cb_eval borné à 2 h) · 5eaa7a9
- 2026-12-20 17:52 · 7.3 · décision · go d'Anaël pour le banc (17 bras) · 231f5a1
- 2026-12-20 17:52 · 7.3 · banc · lancé sur la tour (GPU), sortie data/runs/temoin-7-3 · 231f5a1
- 2026-12-20 17:52 · 7.4 · décision · 100 questions validées par Anaël (relecture du 2026-12-20) · 2adae3a
- 2026-12-20 17:53 · 7.4 · review · passe 1 (Opus) : 6 Important corrigés, amendement avant lancement 4639639 ; banc réestimé 70 à 75 min GPU + ~1,4 $ · 1e3d3dc
- 2026-12-20 17:56 · 7.4 · décision · go d'Anaël pour le banc (génération après 7.3, juge dès la clé API remise) · 1e3d3dc
- 2026-12-20 17:56 · 7.4 · PR · #40 en brouillon · 1e3d3dc
- 2026-12-20 17:56 · 7.4 · blocked · ANTHROPIC_API_KEY vide dans .env, absente de l'environnement : juge en attente d'Anaël · 1e3d3dc
- 2026-12-20 18:11 · 7.4 · décision · clé API remise par Anaël, vérifiée (liste des modèles) ; blocage levé · 1e3d3dc
- 2026-12-20 18:11 · 7.6 · décision · paires rédigées dans la session (choix d'Anaël), seuils H5-b commités avant calcul · 55bf0a3
- 2026-12-20 18:11 · 7.6 · dev · lancé (porte de valence sur CPU, pas de banc) · 55bf0a3
- 2026-12-20 18:19 · 7.6 · dev · fini ; porte de valence passe 1 en échec (d -0,019 [-0,036 ; -0,007]), 8 paires réécrites, passe 2 passée (+0,001 [-0,005 ; +0,010]) · 4f24989
- 2026-12-20 18:19 · 7.6 · décision · vecteur calm_agitation_v2 généré sur CPU (nouveau fichier, ancien conservé) · 4f24989
- 2026-12-20 18:19 · 7.5 · dev · fini ; pic cb_eval réussi (activation, +17,6 % de latence par token, couche 16) · 40c2b0b
- 2026-12-20 18:19 · 7.5 · second-avis · lancé · 40c2b0b
- 2026-12-20 18:19 · 7.6 · second-avis · lancé · 4f24989
- 2026-12-20 18:37 · 7.6 · second-avis · 8 constats (5 medium) ; 5 paires hors description réécrites, porte passe 3 passée (+0,001 [-0,005 ; +0,010]) · 461c4f8
- 2026-12-20 18:37 · 7.6 · décision · vecteur v2 régénéré sur les paires finales (sha paires 9d71a973…, -c 1024 faute de RAM) · 461c4f8
- 2026-12-20 18:37 · 7.6 · review · 3 Important et 2 Nit corrigés (porte bloquante, lien paires-vecteur, historique des passes) · 75dabcb
- 2026-12-20 18:37 · 7.5 · second-avis · 4 medium (couche lue dans la plage injectée, NaN, couche non bornée, layout ggml) ; review lancée · 40c2b0b
- 2026-12-20 19:05 · 7.5 · review · 4 medium corrigés, couche lue par défaut après la plage injectée (25 sur le 4B) · babb0e7
- 2026-12-20 19:05 · 7.5 · CI · verte (6 jobs) · babb0e7
- 2026-12-20 19:05 · 7.5 · fusion · PR #41 MERGED · 7d14680
- 2026-12-20 19:23 · 7.3 · dev · banc fini (17:51 → 19:18, exit 0), H8 tenue, lecture rédigée · bc8cc92
- 2026-12-20 19:23 · 7.3 · CI · verte (6 jobs) · bc8cc92
- 2026-12-20 19:23 · 7.3 · fusion · PR #39 MERGED 44d45ef
- 2026-12-20 19:23 · 7.4 · dev · génération + juge lancés sur GPU (19:20) · 1e3d3dc
- 2026-12-20 19:24 · 7.6 · décision · banc GPU approuvé par Anaël (~25 min, 0 $), démarrage automatique à la fin de la génération 7.4 · 75dabcb
- 2026-12-20 19:55 · 7.4 · dev · génération finie (19:18 → 19:50, 700 réponses) ; juge en échec sur TypeError (SDK 2.5 refuse temperature), 0 $ · 1e3d3dc
- 2026-12-20 19:55 · 7.4 · décision · amendement avant appel facturé : sans température, effort low, max_tokens 1024 · 603422f
- 2026-12-20 19:55 · 7.4 · review · correctif du juge et tests (60 passent) · 47626cf
- 2026-12-20 19:55 · 7.4 · attente humaine · essai du juge plafonné 0,10 $ : 21 jugées, 0,0038 $/requête, total estimé 2,66 $ > plafond 2 $ ; nouveau plafond à décider par Anaël · 47626cf
- 2026-12-20 19:55 · 7.6 · dev · banc GPU lancé (19:51), fin prévue vers 20:12 · 75dabcb
- 2026-12-20 20:02 · 7.4 · décision · plafond du juge relevé à 3 $ par Anaël ; juge complet lancé · 47626cf
- 2026-12-20 20:11 · 7.6 · dev · banc fini (19:51 → 20:10, exit 0), H5-b partielle ((1) |cos| 0,16 tenu ; (2) non tenue), lecture rédigée · 6f67bc0
- 2026-12-20 20:11 · 7.6 · review · PR #42 ouverte, CI en cours · a217302
- 2026-12-20 20:13 · 7.6 · CI · verte (6 jobs) · a217302
- 2026-12-20 20:13 · 7.6 · fusion · PR #42 MERGED ca862ff
- 2026-12-20 20:21 · 7.4 · dev · juge fini (20:02 → 20:20), 700/700, 2,57 $ ; alertes H9 à +0,71, +1 et -1 · 47626cf
- 2026-12-20 20:21 · 7.4 · attente humaine · 30 réponses à étiqueter par Anaël (data/runs/premisse-7-4/humain/echantillon.csv) · 5ae75be
