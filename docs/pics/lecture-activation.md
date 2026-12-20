# Pic 7.5 : lire l'humeur exprimée dans l'activation, token par token

Verdict : **GO, voie « activation »** (le repli « ton du texte produit » n'a pas été nécessaire, mais il est livré aussi : `--readout text`). Le pic a tenu en moins de 2 h de travail effectif.

## Protocole

`spikes/activation_readout.py` ; module réutilisé par la démo : `src/mood_steering/readout.py`.

- Lecture : rappel d'évaluation de llama.cpp (`cb_eval` des paramètres de contexte), posé à la création du contexte. `Llama.__init__` n'expose pas ce champ : `ActivationProbe.installed()` remplace, le temps de la construction, `llama_cpp.llama_cpp.llama_context_default_params` (le module bas niveau que `Llama` appelle ; patcher le paquet `llama_cpp` n'a aucun effet) par une version qui renseigne `cb_eval`.
- Tenseur : `l_out-16` (sortie de la couche 16 du graphe), forme `(n_embd, n_tokens)`. Qwen3.5-4B (hybride attention / DeltaNet) expose bien ce nom à chaque couche (vérifié en énumérant les nœuds : `l_out-0`, `l_out-1`, ...). Dernier token = dernière colonne ; un seul tenseur est demandé (`ask` vrai), donc le graphe n'est coupé qu'à cet endroit.
- Calcul : ⟨h, v̂⟩, `v̂` = ligne 15 du vecteur `joy_sadness.gguf` (couche 16, ligne 0 = couche 1) normalisée.
- Copie : `ggml_backend_tensor_get` (bibliothèque `ggml-base` chargée par `ctypes`), valable pour un tenseur en mémoire device (GPU) comme pour la mémoire hôte (CPU) : même code, un seul chemin. Le rappel ne lève jamais (erreur gardée dans `probe.error`), et ignore un tenseur qui n'est pas du F32 attendu.
- Mesure : Qwen3.5-4B-Q4_K_M, dose ±1 et 0, `--max-scale 0.7`, couches 8 à 24, 3 prompts, 48 tokens (GPU) ; latence par token alternée sans / avec lecture (3 passes × 3 prompts), dose 0, hors premier token (qui évalue le prompt).
- Machine : RTX 3050 8 Go **partagée avec d'autres travaux pendant la mesure** (GPU à 90 % avant le lancement) : les latences absolues bougent, le rapport avec / sans est celui de passes alternées.

## Résultats

| Prompt | dose +1 | dose 0 | dose −1 |
|---|---|---|---|
| journée | +4,28 | −0,17 | −4,78 |
| météo | +4,11 | −0,35 | −4,28 |
| réunion | +4,20 | −0,26 | −4,28 |

Moyenne de la projection sur 44 à 48 tokens par cas (GPU) ; une valeur par token (44/44, 46/46, 47/47, 48/48 lectures), aucun plantage, `probe.error` vide. Mêmes signes et valeurs presque identiques sur CPU (4B, 24 tokens : +4,25 / +4,11 / +4,55 à dose +1, de −4,12 à −4,60 à dose −1).

- **Signe** : la projection moyenne sous +1 est plus haute que sous −1 sur les 3 prompts (critère rempli).
- **Texte** : identique avec et sans lecture (vérifié sur 32 tokens à dose +1) : le rappel ne perturbe pas le calcul.
- **Latence** (GPU, 4B) : médiane 18,2 ms sans lecture, 21,4 ms avec, soit **+17,6 %** (moyenne +19,3 %) ; une première passe donnait +15,2 % (médiane) et +11,1 % (moyenne). Critère < 20 % rempli, avec peu de marge sur un GPU partagé. CPU : 4B bruité par la charge de la machine (médiane +31 %, moyenne +57 %, sans valeur) ; Qwen3.5-0.8B CPU, passes alternées : médiane +4,1 % (la moyenne, +28,6 %, est tirée par la charge extérieure). Le coût vient du rappel Python appelé pour chaque nœud du graphe (environ 3 800 appels par token sur le 4B) : environ 1,7 ms de comparaison de nom, le reste est la coupure du graphe et la copie.
- Piège corrigé pendant le pic : répondre « oui » (`ask` vrai) à tous les nœuds, au lieu du seul tenseur voulu, coupait le graphe partout : latence ×2 (18 → 42 ms).

## Essai réel de la démo

`python -m mood_steering_demo --readout activation` lancé pour de bon, une génération par dose (32 tokens, +1 puis −1) lue sur `/stream` ; `/config` rend `"readout": "activation"` et chaque événement `token` des trois colonnes porte `reading` (32/32, 31/31, 32/32).

- **Qwen3.5-0.8B, GPU, 3 instances, couche 14, couches 8 à 20** : sans lecture 20 à 26 ms/token (médiane par colonne à +1), avec lecture 27 à 28 ms ; à −1, 29 ms sans et 27 à 28 ms avec (trois colonnes qui génèrent en parallèle sur le même GPU : écarts dans le bruit). Valeurs lues, moyenne sur la génération : Neutre +0,07, Prompt joyeux +0,22, Steering +3,06 à dose +1 et −3,11 à dose −1 (début : Steering `[3,0 ; 3,09 ; 3,14 ; 3,06 ; 3,05]` à +1, `[−2,87 ; −2,98 ; −3,05 ; −3,04 ; −3,2]` à −1 ; Neutre `[0,22 ; 0,29 ; 0,36 ; 0,15 ; 0,08]` ; Prompt joyeux `[0,43 ; 0,15 ; 0,24 ; 0,23 ; 0,16]`). Le prompt joyeux monte la lecture au-dessus du neutre sans vecteur : la lecture « voit » aussi le jeu de rôle.
- **Qwen3.5-4B, 3 instances** : non mesuré proprement. Trois instances du 4B ne tiennent pas dans les 8 Go du GPU (déjà occupé à 1,6 à 3,4 Go et à 90 % par d'autres travaux pendant l'essai) ; avec 12 couches déchargées par instance la démo tournait à 0,9 à 1,8 s par token, sans lecture, soit une machine saturée et non un surcoût de la lecture. La latence du 4B est donc celle du pic, à une instance (tableau ci-dessus). Le mode `text` n'a pas été lancé en réel (il télécharge le classifieur) ; il est couvert par les tests avec un classifieur simulé.

## Ce que la lecture montre et ne montre pas

- La couche 16 est **dans** la plage de steering (8 à 24) : le vecteur est ajouté à la sortie de la couche avant le nom `l_out`, donc la projection contient la dose elle-même. L'écart ±4,3 entre +1 et −1 est surtout cette contribution (dose × échelle × norme de la direction) ; le critère de signe est donc presque acquis par construction. Ce que la lecture apporte en plus : à dose 0 elle vaut environ 0 (−0,17 à −0,35) et varie d'un token à l'autre (écarts de l'ordre de 0,1 à 0,7), ce qui montre le texte qui bouge le long de l'axe, y compris dans les colonnes Neutre et Prompt joyeux où aucun vecteur n'est posé. Lire une couche **au-delà** de la plage (par exemple 25) retirerait la contribution directe de la dose ; non mesuré ici (hors périmètre), à tester avant d'interpréter finement une valeur.
- **Après la revue (2026-12-20)** : la démo ne lit plus la couche 16 par défaut mais la première couche après la plage injectée (`il_end + 1`, bornée à `n_layer − 1`) : couche 25 pour le 4B (32 couches dans l'en-tête du GGUF) avec la plage 8 à 24. Les mesures ci-dessus restent celles de la couche 16 ; elles ne valent pas pour la couche 25, dont le signe et l'écart ne sont pas mesurés sur le 4B. Contrôle de signe court sur le 0,8B (24 couches, plage 8 à 20, couche lue 21, CPU, machine chargée, environ 10 s par token, un seul prompt « journée ») : +6,13 en moyenne sur 12 tokens à dose +1, −6,09 sur 6 tokens à dose −1, une lecture par token, `probe.error` vide ; dose 0 non mesurée. Le signe se propage donc au-delà de la plage sur ce modèle, avec un écart plus grand qu'à la couche 14, dans la plage (±3,1 en GPU, essai de la démo ci-dessous) ; un seul prompt, pas une mesure. Si la plage injectée va jusqu'à la dernière couche, la démo lit la dernière, qui inclut la dose, et le dit dans `/config` et la légende.
- Échelle libre, sans unité : ne comparer qu'au sein d'un modèle, d'une couche et d'un vecteur.
- Une projection est la position d'une activation le long d'une direction, rien de plus : ce n'est pas une émotion ressentie, seulement l'expression d'une humeur dans le calcul.

## Repli décidé à l'avance (non utilisé comme voie principale)

Ton du texte déjà produit : `ToneScorer.score` (`P(joie) − P(tristesse)`, `src/mood_steering/eval/tone.py`) sur le texte cumulé toutes les 8 tokens. Dans l'interface il s'appelle « ton du texte produit », jamais « activation ». Il reste disponible par `--readout text` (extra `eval`, import paresseux ; le classifieur est chargé au démarrage du serveur et partagé par les trois colonnes).
