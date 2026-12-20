# mood-steering-slm

Donner une « humeur » (joie, calme…) à un petit modèle de langage sans toucher à ses poids : un vecteur de steering ajouté aux activations au moment de l'inférence, dosable, réversible et comparé à un simple prompt de jeu de rôle.

## État

**Version publiée : [v0.2.0](https://github.com/Aliquanto3/mood-steering-slm/releases/tag/v0.2.0)** (2026-11-05). Le démonstrateur, le banc de mesure et sept rapports sont livrés ; les épics 1 à 6 du cadrage BMAD sont terminés (`_bmad-output/implementation-artifacts/sprint-status.yaml`). Les poids, les vecteurs et les données ne sont pas dans le dépôt. Point de départ du projet : [`docs/brief-steering-humeur.md`](docs/brief-steering-humeur.md).

Depuis la v0.2.0, `main` reçoit des travaux non publiés : relance de la mesure anti-boucle à 2048 tokens avec contrôle croisé sur slm-quality-bench, mesure d'énergie répétée sur le 4B (`--energy-repeats`) et un module commun (JSONL reprenable, bootstrap apparié) préparé pour une v0.3. Restent ouverts : la calibration du second axe calme ↔ agitation et la décision sur les seuils pré-enregistrés des hypothèses bonus.

### Ce qui est livré

- **Démo locale** (`mood_steering_demo`, FastAPI) : trois colonnes pour un même prompt (modèle seul, prompt de jeu de rôle joyeux, steering d'activations à dose réglable de −1 à +1), courbe de dose, profil « impulsion » pour une dose qui décroît au fil des tokens. Mode d'emploi : [`docs/demo.md`](docs/demo.md).
- **Calibration et steering** (`mood_steering`) : vecteurs calibrés par `llama-cvector-generator` à partir de paires contrastées (joie ↔ tristesse, calme ↔ agitation), dose par token, repli sur le prompt sans vecteur, ablation de direction (PyTorch).
- **Banc de mesure** (`scripts/`) : ton (classifieur et juge en aveugle), exactitude et complaisance sur des QCM, sorties dégénérées, énergie (CodeCarbon), anti-boucle ; reprise après interruption.

### Résultats (Qwen3.5-4B, campagne du 2026-11-05)

Synthèse dans [`docs/rapport-verdict.md`](docs/rapport-verdict.md). Les scores mesurent le ton du texte produit, jamais un ressenti.

- **Le steering n'égale le prompt joyeux qu'à la dose maximale** (+1 : ton 0,70 contre 0,75) : l'hypothèse H1 est rejetée.
- **Il résiste à une consigne neutre, le prompt non** (H4, résultat positif) : sous « réponds sans émotion », le ton du prompt joyeux tombe à 0,05, celui du steering +1 reste à 0,58.
- **Peu de perte d'exactitude** pour les doses positives (4,5 points au plus), mais le pôle négatif dégénère vite (19 % de sorties dégénérées à −0,71, 49 % à −1).
- **Hypothèses bonus, résultats prudents** : pharmacocinétique (le profil impulsion n'est pas confirmé, la décroissance seule l'est, [rapport](docs/rapport-pharmacocinetique.md)), effet de taille non établi ([rapport](docs/rapport-taille.md)), axe calme non concluant ([rapport](docs/rapport-axe-calme.md)), anti-boucle : un indice pour l'ablation à dose 1,0, non confirmé après correction de multiplicité ([rapport](docs/rapport-anti-boucle.md)).
- **Énergie** : la consommation suit la longueur des sorties (les doses positives produisent des textes plus courts), ce qui n'est pas une économie du steering ; pas de verdict, les seuils ne sont pas pré-enregistrés ([rapport](docs/rapport-frugalite.md)).

## Démarrer

Prérequis : Python 3.11 ou plus et [uv](https://docs.astral.sh/uv/). Le modèle (`Qwen3.5-4B-Q4_K_M.gguf`) et le vecteur se produisent en local ; la marche complète est dans [`docs/demo.md`](docs/demo.md).

```
uv sync --extra llama
uv run python -m mood_steering_demo --model models/gguf/Qwen3.5-4B-Q4_K_M.gguf --vector data/moods/Qwen3.5-4B-Q4_K_M/joy_sadness.gguf --max-scale 0.7 --il-start 8 --il-end 24
```

Puis ouvrir <http://127.0.0.1:8000>. Pour rejouer la campagne : `uv run python scripts/run_bench.py --resume` (options en en-tête du script). Tests : `uv run pytest -q --tb=short` (ni modèle réel ni téléchargement).

## Idée

Une molécule comme l'ocytocine change le comportement d'un cerveau sans le reconstruire. Pour un LLM, l'équivalent le plus proche est le **steering d'activations** ([ActAdd](https://arxiv.org/abs/2308.10248), [Representation Engineering](https://arxiv.org/abs/2310.01405), [Golden Gate Claude](https://www.anthropic.com/news/golden-gate-claude)). On calibre une direction « joie » à partir d'une centaine de paires de prompts contrastées, sans gradient. On l'ajoute ensuite au flux résiduel avec une intensité réglable, qui peut même décroître au fil des tokens, comme une « pharmacocinétique ».

Le démonstrateur doit répondre à des questions mesurables :

- l'effet est-il net avant que le texte ne se dégrade, et pour quelle plage d'intensité ?
- que coûte-t-il en exactitude et en complaisance ?
- qu'apporte-t-il face à un system prompt « sois joyeux » ?
- quel surcoût en latence et en énergie ?

## Ce que ce n'est pas

Le démonstrateur montre l'**expression** d'une humeur dans le comportement du modèle. Il ne dit rien d'un éventuel état vécu.

## Projets liés

- [slm-weight-editing](https://github.com/Aliquanto3/slm-weight-editing) : l'autre métaphore, la « chirurgie », qui inscrit une direction directement dans les poids, de façon permanente.
- [slm-quality-bench](https://github.com/Aliquanto3/slm-quality-bench) : banc d'évaluation en français des SLM.
- [frugal-ai-workbench](https://github.com/Aliquanto3/frugal-ai-workbench) : workbench SLM local, intégration possible à terme.

## Licence

[Apache 2.0](LICENSE).
