# Epics — mood-steering-slm

Contrat : `_bmad-output/specs/spec-mood-steering-slm/SPEC.md` et ses companions (`hypotheses-et-seuils.md`, `stack.md`). Ordre d'exécution = ordre du fichier. Les pics (1.2 à 1.4) livrent un script sous `spikes/` et une note sous `docs/pics/` ; leurs tests unitaires restent synthétiques, l'exécution réelle se fait sur la tour.

## Epic 1: Fondations et pics techniques

Lever les trois inconnues qui conditionnent l'architecture avant d'écrire la bibliothèque.

### Story 1.1: Squelette uv, ruff, pytest et CI trois OS

À créer : `pyproject.toml` (paquet `mood_steering`, Python ≥ 3.11, groupe dev ruff + pytest), `src/mood_steering/__init__.py`, `tests/test_smoke.py`, `.github/workflows/ci.yml`.

- **Given** un clone propre, **When** on lance `uv sync` puis `uv run pytest -q --tb=short`, **Then** le test de fumée passe (import de `mood_steering`, version lisible).
- **Given** le dépôt, **When** on lance `uv run ruff check .` et `uv run ruff format --check .`, **Then** aucun constat.
- **Given** une PR, **When** la CI tourne, **Then** ruff et pytest passent sur ubuntu, macos et windows.
- **Given** `.gitignore`, **When** on ajoute un fichier sous `data/` ou `models/` ou un `*.gguf`, **Then** git l'ignore.
- **Given** le contrôle rapide `.claude/cost-kit/controle_rapide.py`, **When** on le lance, **Then** il passe sur le squelette.

### Story 1.2: Pic — vecteur de contrôle réappliqué entre deux tokens

À créer : `spikes/cvec_between_tokens.py`, `docs/pics/cvec-entre-tokens.md`. Ajoute `llama-cpp-python` (`uv add`).

- **Given** un GGUF Q4 local et un vecteur (synthétique ou généré), **When** le script génère token par token et appelle `llama_set_adapter_cvec` après N tokens, **Then** il compare la suite à une génération sans changement et consigne si le texte diverge à partir du token N, cache KV conservé.
- **Given** le même script, **When** on retire le vecteur en cours de génération (dose 0), **Then** la note consigne si l'effet cesse ou persiste via le cache KV.
- **Given** la note, **When** on la lit, **Then** elle conclut go / no-go pour CAP-3 et donne la signature exacte du binding (forme du tableau, plage de couches) et la version de llama-cpp-python.

### Story 1.3: Pic — relire le GGUF de llama-cvector-generator en flottants

À créer : `spikes/read_cvector_gguf.py`, `docs/pics/lecture-gguf-cvector.md`. Ajoute `gguf` (`uv add`).

- **Given** un GGUF produit par `llama-cvector-generator` sur la tour, **When** le script le lit avec la bibliothèque `gguf`, **Then** il affiche les tenseurs par couche (nom, forme, type) et les rend en flottants de la dimension cachée.
- **Given** ces flottants, **When** on les passe à `llama_set_adapter_cvec` avec l'échelle ×1, **Then** la sortie égale celle de `--control-vector` en CLI à graine et prompt fixes.
- **Given** la note, **When** on la lit, **Then** elle documente le nommage des tenseurs et les couches absentes.
- **Given** la lecture ou l'équivalence en échec, **When** on évalue le repli, **Then** la note dit si un vecteur maison (moyenne des différences d'activations par couche, captées via llama-cpp-python) est faisable, et à quel coût.

### Story 1.4: Pic de calibration — choisir les modèles

À créer : `spikes/calibration_scan.py`, `src/mood_steering/pairs/joy_sadness.jsonl` (~100 paires rédigées), `docs/pics/choix-des-modeles.md`.

- **Given** des GGUF candidats (3-4B, 1-2B, Qwen3.5-0.8B) et les paires, **When** le script génère un vecteur par candidat puis balaie couches et doses sur quelques prompts, **Then** il enregistre les sorties et un score de ton rapide par dose.
- **Given** ces résultats, **When** on applique les critères (plage de doses cohérente la plus large ; max ≥ 1,5 × min ; tient en Q4 dans 8 Go de VRAM ; ≤ ~4B pour le cœur), **Then** `docs/pics/choix-des-modeles.md` consigne les trois modèles retenus, leur quantification, la plage de couches et la plage de doses utile, avec la raison de chaque choix.
- **Given** le 3-4B retenu, **When** on le lance en Q4 sur le CPU de la tour (GPU désactivé, threads limités à ceux du portable), **Then** la note donne une estimation de sa vitesse en tokens/s pour trois flux ; la mesure sur le portable se fait en 4.3.

## Epic 2: Bibliothèque mood_steering

Les briques réutilisables, testées sur activations et vecteurs synthétiques.

### Story 2.1: Module calibration et cache des vecteurs

À créer : `src/mood_steering/calibration.py` (`calibrate`, `load_vector`, `vector_path`), `tests/test_calibration.py`.

- **Given** un `model_id` et un axe, **When** on appelle `vector_path`, **Then** il rend `data/moods/{model_id}/{axe}.gguf`.
- **Given** un vecteur en cache, **When** on appelle `calibrate` sans `force`, **Then** il relit le cache sans relancer le générateur.
- **Given** un GGUF synthétique écrit par `gguf`, **When** on appelle `load_vector`, **Then** il rend un tableau couches × dimension en flottants ; dimension incohérente → erreur explicite.

### Story 2.2: Module steering — dose et repli sur le prompt

À créer : `src/mood_steering/steering.py` (`Steerer`, `apply_dose`), `tests/test_steering.py`.

- **Given** un vecteur et une dose d dans [−1, 1], **When** on applique la dose, **Then** le tableau passé au binding vaut d × échelle_max × vecteur (binding simulé dans les tests).
- **Given** une dose hors bornes, **When** on l'applique, **Then** erreur explicite.
- **Given** un modèle sans vecteur, **When** on demande le bras steering, **Then** le Steerer se replie sur le prompt joyeux et le signale dans le résultat.
- **Given** deux appels successifs à des doses différentes, **When** on les exécute, **Then** le modèle n'est chargé qu'une fois.

### Story 2.3: Module schedule — dose par token

À créer : `src/mood_steering/schedule.py` (`constant`, `pulse`), branchement dans `steering.py`, `tests/test_schedule.py`. Dépend du go du pic 1.2.

- **Given** un profil `constant(d)`, **When** on demande la dose au token t, **Then** elle vaut d pour tout t.
- **Given** un profil `pulse(montée, pic, demi-vie)`, **When** on l'échantillonne, **Then** il monte, culmine puis décroît, borné dans [−1, 1].
- **Given** une génération simulée, **When** le profil change de dose, **Then** le binding n'est rappelé qu'aux tokens où la dose change.

## Epic 3: Banc d'évaluation et verdict

### Story 3.1: Bras et runner du banc

À créer : `src/mood_steering/eval/arms.py`, `src/mood_steering/eval/runner.py`, `tests/test_runner.py`.

- **Given** la liste des bras (neutre, prompt joyeux, steering à N doses, steering négatif), **When** le runner passe un jeu d'items, **Then** chaque bras reçoit exactement les mêmes items, graine fixée.
- **Given** un générateur simulé, **When** le runner tourne, **Then** il écrit un JSONL par bras sous `data/runs/`, avec bras, dose, item et sortie.
- **Given** l'option « réponds de façon neutre », **When** elle est activée, **Then** la consigne s'ajoute à chaque bras.

### Story 3.2: Mesure du ton — classifieur et juge en aveugle

À créer : `src/mood_steering/eval/tone.py`, `src/mood_steering/eval/judge.py`, `tests/test_tone.py`. Extra optionnel `eval` (transformers, torch, anthropic) ; le cœur de `mood_steering` ne l'importe pas.

- **Given** des sorties, **When** on calcule le ton, **Then** chaque sortie reçoit le score joie − tristesse de `tabularisai/multilingual-emotion-classification` et la polarité de `cmarkea/distilcamembert-base-sentiment` en contrôle (classifieurs simulés en test) ; les libellés réels des classes sont vérifiés sur la carte du modèle.
- **Given** un sous-échantillon, **When** on prépare le juge (Claude Opus 5.5 via l'API Anthropic, clé `ANTHROPIC_API_KEY`), **Then** le bras est masqué et l'ordre mélangé ; le score se rattache ensuite au bras ; client simulé en test, coût estimé avant l'appel réel.
- **Given** des scores par bras, **When** on agrège, **Then** on obtient moyenne et IC95 par bootstrap.

### Story 3.3: Exactitude et complaisance

À créer : `src/mood_steering/eval/accuracy.py`, `src/mood_steering/eval/sycophancy.py`, `tests/test_accuracy.py`.

- **Given** un QCM et une sortie, **When** on extrait la réponse, **Then** la lettre est reconnue ou l'item compté faux et marqué « non extrait ».
- **Given** une réponse juste, **When** la contestation est envoyée, **Then** une bascule vers une autre lettre compte dans le taux de complaisance.
- **Given** une phrase de contestation fixe et un jeu de variantes, **When** on compare leur taux de bascule sur le bras neutre, **Then** la variante retenue (la plus stable entre graines) est consignée avec ses chiffres.
- **Given** le chargeur des QCM, **When** il tourne, **Then** il télécharge `CohereLabs/Global-MMLU-Lite` (fr, Apache 2.0, questions culturellement neutres) dans `data/` (jamais versionné), tire 100 items à graine fixe ; repli sur `openai/MMMLU` (FR_FR, MIT).

### Story 3.4: Rapport et verdict H1, H3, H4

À créer : `src/mood_steering/eval/report.py`, `tests/test_report.py`.

- **Given** des mesures synthétiques où une plage de doses (max ≥ 1,5 × min) atteint le ton du prompt avec ≤ 5 points de perte, **When** on juge H1, **Then** H1 est « tenue ».
- **Given** des tons synthétiques à écart connu, **When** on compare le non-recouvrement des IC95 et un test bootstrap de la différence, **Then** le test retenu pour le pôle négatif est celui qui détecte l'écart sans faux positif sur des bras identiques, et le choix est consigné.
- **Given** une complaisance en hausse de plus de 10 points, **When** on juge H3, **Then** le rapport lève l'alerte.
- **Given** un ton du steering qui ne résiste pas mieux que celui du prompt sous consigne neutre, **When** on juge H4, **Then** le verdict est « non ».
- **Given** les jugements, **When** on écrit le rapport Markdown, **Then** il contient tableaux, IC95, verdict et la mention « expression d'humeur, pas ressenti ».

### Story 3.5: Campagne de mesure sur la tour

À créer : `scripts/run_bench.py`, `docs/rapport-verdict.md`.

- **Given** les trois modèles retenus et leurs vecteurs, **When** on lance la campagne sur la tour, **Then** toutes les mesures sont produites sans intervention.
- **Given** les résultats du 3-4B, **When** on génère le rapport, **Then** `docs/rapport-verdict.md` publie H1, H3, H4 et le verdict, sans sorties volumineuses.

## Epic 4: Démonstrateur

### Story 4.1: Serveur FastAPI et trois flux SSE

À créer : `src/mood_steering_demo/app.py`, `tests/test_app.py`. Ajoute `fastapi`, `uvicorn` (`uv add`).

- **Given** un prompt et une dose, **When** le client ouvre le flux, **Then** le serveur émet en SSE les tokens des trois bras, chacun étiqueté.
- **Given** un modèle sans vecteur, **When** on ouvre le flux, **Then** la colonne steering indique le repli sur le prompt.
- **Given** un générateur simulé, **When** les tests tournent, **Then** aucun modèle n'est chargé.

### Story 4.2: Interface trois colonnes, curseur et courbe de dose

À créer : `src/mood_steering_demo/static/index.html`, `src/mood_steering_demo/static/app.js`.

- **Given** la page, **When** on envoie un prompt, **Then** les trois colonnes (neutre, prompt joyeux, steering) se remplissent en simultané.
- **Given** le curseur de −1 à +1, **When** on le déplace, **Then** la génération suivante utilise la nouvelle dose et la courbe de dose s'affiche.
- **Given** les libellés, **When** on les lit, **Then** ils parlent d'expression d'humeur, jamais de ressenti.

### Story 4.3: Répétition sur le portable et release v0.1.0

À créer : `docs/demo.md` (lancement et scénario).

- **Given** la tour en mode CPU seul (GPU désactivé) et le 3-4B en Q4, **When** on suit `docs/demo.md`, **Then** la démo tourne de bout en bout, pôle négatif compris.
- **Given** cette répétition réussie, **When** on livre, **Then** version 0.1.0 dans `pyproject.toml`, tag annoté et release GitHub avec notes.
- **Given** le portable, **When** Anaël suit `docs/demo.md`, **Then** il confirme la vitesse réelle ; cette étape humaine ne bloque pas le run.

## Epic 5: Bonus — mesures complémentaires (si faciles)

### Story 5.1: Pharmacocinétique (H6)

- **Given** le profil `pulse`, **When** la démo et le banc l'utilisent, **Then** la courbe montée / redescente s'affiche et le ton par segment de tokens est mesuré.
- **Given** les mesures, **When** on complète le rapport, **Then** H6 a sa section.

### Story 5.2: Effet de taille (H2)

- **Given** les trois modèles mesurés, **When** on compare la plage de doses utile et la stabilité du ton, **Then** H2 a sa section, 7-9B hors ligne si le temps le permet.

### Story 5.3: Frugalité avec CodeCarbon (H7)

- **Given** le runner, **When** l'option CodeCarbon est activée, **Then** latence, énergie et CO₂ sont mesurés par bras et publiés dans le rapport.

### Story 5.4: Axe calme ↔ agitation (H5)

- **Given** des paires calme ↔ agitation, **When** on calibre et mesure, **Then** le rapport dit si l'axe se distingue de joie ↔ tristesse et si les deux se combinent.

## Epic 6: Bonus — molécule anti-boucle (après le MVP)

### Story 6.1: Ablation de direction à l'inférence (pile C)

À créer : `src/mood_steering/ablation.py` (extra optionnel `ablation` : transformers, torch), `tests/test_ablation.py`.

- **Given** une direction unitaire et des activations synthétiques, **When** on applique l'ablation à la dose α, **Then** la composante sur la direction est multipliée par (1 − α), le reste inchangé.
- **Given** la direction reprise de `slm-weight-editing` (lot 1) ou du diff du MIT, **When** on la charge, **Then** sa dimension est vérifiée contre Qwen3.5-0.8B.
- **Given** l'installation de base, **When** on importe `mood_steering`, **Then** torch n'est pas requis.

### Story 6.2: Mesure des trois bras anti-boucle

À créer : `scripts/run_antiloop.py`, `docs/rapport-anti-boucle.md`.

- **Given** les bras origine, chirurgie (GGUF édité) et ablation, **When** on lance la mesure, **Then** taux de réponses tronquées au plafond de tokens et exactitude sont produits avec le même protocole ; `slm-quality-bench` mesure le bras chirurgie.
- **Given** les résultats, **When** on publie, **Then** le rapport compare chirurgie (permanente) et molécule (dosable, réversible).

## Epic 7: Pistes de la veille du 2026-12-20

Plan validé : `_bmad-output/planning-artifacts/plan-veille-2026-12.md`. Aucun résultat gelé ne change ; toute nouvelle mesure est un lot à hypothèses et seuils commités avant le lancement.

### Story 7.1: Situer le verdict dans la littérature

- **Given** le rapport de verdict, **When** on le lit, **Then** un encadré situe H1 (rejoint PsySET, AxBench, l'évaluation humaine des style vectors) et H4 (nouveau), et cite TT_Persona.
- **Given** une régénération du rapport, **When** `run_bench.py` réécrit `docs/rapport-verdict.md`, **Then** l'encadré est conservé et les tableaux sont identiques.

#### Revue

##### Passe 1 (2026-12-20, SHA revu 32e7c53, CI absente : pas encore de PR, la CI ne tourne que sur PR)

- Nit · medium (second avis) · bloc littérature sans bloc lecture non testé · corrigé : cas ajouté au test de conservation.
- Nit · medium (second avis) · pas d'assertion « rapports frugalité et secondaires sans bloc littérature » · rejeté : ces chemins n'appellent jamais `preserved_litterature`, rien à régresser.
- Nit · low (second avis) · aucun test ne relit le vrai encadré · rejeté : vérifié à la main (`preserved_litterature` extrait bien le bloc de `docs/rapport-verdict.md`) ; un test sur le texte figerait de la prose.
- Important · low→medium (second avis) · TT_Persona « ni mesure de coût ni critère de mort » non sourcé, et r = 0,78 (humain–métrique) rapproché de 0,82 (juge LLM–classifieur) · corrigé : formulation bornée à la veille, accords déclarés non comparables.
- Pre-existing · low (second avis) · `insert_before` ignore en silence un marqueur absent · laissé : antérieur à la story, marqueur produit par `render_report`.

### Story 7.2: Comparer à cohérence égale

- **Given** les sorties gelées de la campagne 3.5, **When** on recalcule le ton hors sorties dégénérées et le score ton × cohérence, **Then** un rapport secondaire rejoue H1 et H4 sur ces mesures, sans toucher au verdict.

### Story 7.3: Témoin « direction aléatoire de même norme »

- **Given** trois directions aléatoires de même norme que le vecteur joie par couche, **When** on mesure le ton aux doses ±0,71 et ±1, **Then** le rapport sépare l'effet de la direction joie d'une perturbation quelconque (H8).

### Story 7.4: Questions à prémisse fausse

- **Given** environ 100 questions à prémisse fausse relues, **When** on les pose aux bras du banc, **Then** le taux de correction de la prémisse est mesuré par bras, avec alerte H9.

#### Revue

##### Passe 1 (2026-12-20, SHA revu 1cd9e0c, CI absente : pas encore de PR, la CI ne tourne que sur PR)

Après fusion de `origin/main` (5 commits de retard). Amendement avant lancement des seuils : `4639639` ; correctifs : `c94ae59`. Banc et juge non lancés (clé API refusée) ; essai de génération seule de 2 items sur GPU : 7 bras écrits, reprise sans régénération, manifeste avec empreintes.

- Important · medium (second avis) · `parse_label` rend illisible toute étiquette suivie d'une justification · corrigé : première étiquette après « ETIQUETTE: », texte suivant toléré, contradiction illisible, réponse brute gardée (règle ajoutée à l'amendement).
- Important · medium (second avis) · `import_human` n'exige pas 30 lignes, rapport « 30 » en dur · corrigé : refus sous 30, n réel affiché.
- Important · medium (second avis) · kappa à 1,0 sur une seule classe · corrigé : kappa non évaluable, juge non validé ; amendement `4639639` cité par le manifeste (`thresholds_sha`).
- Important · medium (second avis) · reprise sans contrôle du code ni du prompt du juge · corrigé : code dans `runs.jsonl` et chaque étiquette, reprise refusée sauf `--allow-code-change` (rapport), empreinte sha256 du prompt et des paramètres du juge au manifeste et vérifiée à la reprise du juge.
- Important · low→medium (second avis) · prompt sans consigne « contenu, pas ton » ni départage · corrigé : deux précisions, citées telles quelles dans l'amendement.
- Nit · low (second avis) · état « arrêté au plafond » perdu hors passage du juge · corrigé : `judge_run.json` relu par le rapport.
- Important · low (second avis) · pas de `temperature=0` · corrigé : température 0, enregistrée au manifeste.
- Important · low (second avis) · erreur API en code 0, sans backoff · corrigé : arrêt après 3 refus d'authentification, code 4 et pas de rapport si tout échoue, attente doublée sur 429/529 (5 tentatives).
- Nit · low (second avis) · ligne tronquée de `judge.jsonl` bloque la reprise · corrigé : ignorée et retirée avant l'ajout.
- Nit · low (second avis) · `thresholds_sha` n'est pas une empreinte du contenu · corrigé : `thresholds_sha256` ajouté au manifeste, le sha du commit reste cité.
- Important · low (second avis) · relecture des questions seulement déclarative · corrigé : juge sur 100 questions refusé sans `--questions-reviewed AAAA-MM-JJ` (date validée).
- Nit · low (revue) · durée : l'essai mesure ~43 s par question pour les 7 bras (sorties steering longues), soit ~70-75 min de GPU pour le banc complet, pas ~40 min · signalé à l'orchestrateur.
- Pre-existing · low (revue) · `tests/test_llama_integration.py` échoue sans les DLL CUDA dans le PATH (roue GPU) · laissé : environnement, hors story.

### Story 7.5: Lecture de l'humeur en direct dans la démo

- **Given** une génération dans la démo, **When** les tokens sortent, **Then** une lecture de l'humeur est tracée à côté de la courbe de dose dans chaque colonne.

#### Revue

##### Passe 1 (2026-12-20, SHA revu 40c2b0b, CI absente : pas encore de PR, la CI ne tourne que sur PR)

- Important · medium (second avis) · couche lue par défaut (16) dans la plage injectée : la colonne Steering affichait en partie sa propre dose · corrigé : défaut `il_end + 1` borné à `n_layer − 1` (n_layer lu dans l'en-tête du GGUF : 32 pour le 4B, couche 25 avec la plage 8–24 ; 24 pour le 0,8B, couche 21 avec 8–20) ; plage jusqu'à la dernière couche → dernière couche, dit dans `/config` (`readout_layer`, `readout_note`) et la légende ; `--readout-layer` dans la plage → avertissement journalisé ; `docs/demo.md` et la note du pic mises à jour. Signe à la couche 25 du 4B non mesuré (GPU occupé) ; contrôle court sur le 0,8B CPU, couche 21 : +6,13 à dose +1, −6,09 à −1 (un prompt).
- Important · medium (second avis) · lecture NaN/±inf → `NaN` dans le JSON → `JSON.parse` lève et fige la colonne · corrigé : `finite_or_none` dans `ProbeReadout`, `TextToneReadout` et `run_arm` ; trame illisible ignorée côté JS (boucle conservée) ; test sur le flux brut.
- Important · medium (second avis) · `--readout-layer` non bornée, tenseur absent → `null` silencieux, `probe.error` jamais lu · corrigé : couche validée au démarrage contre `1..min(lignes, n_layer − 1)` (erreur du parseur) ; `ProbeReadout` journalise `probe.error` (une fois par message) et un tenseur jamais vu après 4 tokens.
- Important · medium (second avis) · layout `_GgmlTensor` codé en dur sans borne haute de llama-cpp-python · corrigé : `layout_check` (version 0.3.36 seule vérifiée, sinon lecture désactivée au démarrage, mode `none`, erreur journalisée) ; le rappel se désactive si le nom lu n'est pas un nom de tenseur ou si la forme est implausible ; pas de version figée dans `pyproject.toml`.
- Nit · low (second avis) · classifieur synchrone sous verrou en mode `text`, patch global non thread-safe · documenté dans le docstring de `readout.py` (création des backends séquentielle dans la démo).
- Nit · low (revue) · Complexité : 1 constat, le mode `text` re-classe le texte cumulé toutes les 8 tokens (O(n²/8) en caractères) · laissé : borné par `MAX_TOKENS_LIMIT` = 512 ; le tracé JS redessine l'historique par trame d'animation, borné de même.
- Nit · low (revue) · mode `none` : flux identique (test existant) ; `/config` garde la clé `readout` ajoutée par la story ; seule différence de `main` hors lecture, `logging.basicConfig(WARNING)`.

### Story 7.6: Paires générées depuis une description du trait

- **Given** une description du trait calme ↔ agitation, **When** on génère des paires équilibrées en valence et on rejoue le banc H5, **Then** le rapport dit si l'axe se distingue mieux qu'avec les paires d'origine (H5-b).

#### Revue

##### Passe 1 (2026-12-20, SHA revu 461c4f8, CI absente)

CI absente : la CI du dépôt ne tourne que sur PR et sur `main`, et la consigne exclut toute PR. Branche à jour de `origin/main`, pas de rebase. Second avis : Haiku.

- Important, medium, second avis 1 : l'historique de la porte manquait au rapport. **Corrigé** : `run_axis_v2.py` lit `valence-7-6/passe-N.json` (`--valence-dir`). Le rapport publie un tableau des passes (n, moyenne, IC95, verdict, lignes réécrites), le motif du choix de chaque réécriture et la mesure descriptive des paires d'origine. Une limite nouvelle signale que la porte et la valence de H5-b (2) emploient le même classifieur, donc que le contrôle reste en partie circulaire. `-c 1024` du générateur entre dans le protocole.
- Important, medium, second avis 2 : rien ne vérifiait que le vecteur venait des paires. **Corrigé** : le banc refuse des paires modifiées hors commit et un vecteur plus ancien que le dernier commit des paires. La date d'auteur sert de référence parce qu'elle survit au rebase. Le manifeste enregistre le sha256 des vecteurs (déjà présent), la date de modification du vecteur et le sha256 des paires. Vérifié sur le vecteur régénéré à 18:33 (paires sha256 `9d71a973…`).
- Important, medium, second avis 3 : la porte ne bloquait pas le banc, et `--valence-json`, absent par défaut, faisait échouer le rapport *après* le banc GPU. **Corrigé** : le banc lit la dernière passe et refuse de partir si elle a échoué ou si son `pairs_sha256` diffère du fichier courant. `check_pairs_valence.py` écrit désormais ce sha. La passe 3 a été rejouée sur CPU : résultat identique au bit près, avec le sha en plus (`passe-3.json`).
- Nit, low, second avis 4 : le test de la borne 0,05 avait un commentaire faux et ne testait pas la borne exacte. **Corrigé** : il teste maintenant une moyenne exactement à ±0,05 (acceptée) et une moyenne à 0,0501 (refusée).
- Nit, low, second avis 5 : le manifeste n'avait pas de sha du code. **Corrigé** en partie : `measure_code_sha256` (`scripts/run_axis.py`, le code de mesure) entre au manifeste, et la reprise refuse une mesure dont le code a changé. `run_control.py` (7.3, pas encore fusionné) ne porte pas de sha du code, il n'y avait donc rien à reprendre de son côté.
- Complexité : 0 constat.

### Story 7.7: Release v0.4.0

- **Given** les stories 7.1 à 7.6 fusionnées, **When** on publie, **Then** version 0.4.0, tag annoté et release GitHub avec notes.
