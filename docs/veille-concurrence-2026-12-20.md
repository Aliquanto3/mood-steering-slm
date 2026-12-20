<!-- Veille concurrentielle du 2026-12-20, faite depuis la recherche par topic GitHub et le web. Synthèse des dix projets : https://claude.ai/artifact/V3WtjaFGqRpjUdtVXCkREA -->

# mood-steering-slm

**Objectif initial** : montrer, sur un petit modèle (3-4 Md de paramètres) qui tourne sur un portable sans GPU, qu'un vecteur ajouté aux activations donne au texte une « humeur » dosable que le prompt de jeu de rôle ne reproduit pas, pour un coût mesuré (exactitude, complaisance, énergie). Thèse jugée par des hypothèses à seuils fixés d'avance (H1 effet dosable, H3 coût, H4 critère de mort : résister à la consigne « réponds neutre »).
**Topics étudiés** : activation-steering, interpretability, llama-cpp, slm (recherches GitHub par topic, puis web). Les topics génériques (interpretability, llama-cpp, slm) ne remontent que des outils sans rapport (SHAP, llamafile, moteurs d'inférence), sauf neuron-explorer, cité en piste.

## Concurrents principaux

| Concurrent (lien) | Type / maturité | Features | Fond technique | Interface |
|---|---|---|---|---|
| [PsySET](https://arxiv.org/abs/2510.04484) (Banayeeanzade et al.) | Banc de recherche, ACL 2026 (v2 juillet 2026) ; pas de code lié sur arXiv | Pilote émotions et traits de personnalité ; mesure l'intensité, la qualité de sortie et les effets de bord (sécurité, véracité, équité, toxicité, vie privée) | Compare prompt, fine-tuning et injection de vecteurs sur 4 modèles. Résultat : le prompt marche toujours mais dose mal l'intensité ; les vecteurs dosent finement mais dégradent un peu la qualité. La joie réduit la résistance aux fausses prémisses | Article seulement |
| [AxBench](https://arxiv.org/abs/2501.17148) (Stanford, [code](https://github.com/stanfordnlp/axbench)) | Banc, ICML 2025 ; 223 ★, dernier push mars 2026 | Compare le pilotage par concept et la détection de concept, à grande échelle | Gemma-2 2B et 9B ; prompt, fine-tuning, SAE, différence de moyennes, ReFT-r1. Le prompt arrive premier en pilotage | Banc reproductible, classement publié |
| [Persona vectors](https://arxiv.org/abs/2507.21509) (Anthropic, [code](https://github.com/safety-research/persona_vectors)) | Article NeurIPS 2026 ; 491 ★, dernier push avril 2026 | Extrait un vecteur de trait à partir de sa seule description en langue naturelle ; surveille la dérive de personnalité ; pilotage « préventif » pendant le fine-tuning | Différence d'activations entre réponses avec et sans le trait ; Qwen2.5-7B, Llama-3.1-8B ; traits méchanceté, complaisance, hallucination, optimisme, humour | Code Python, pipeline automatisé |
| [Neural-State-OS](https://github.com/ShutongLiang/Neural-State-OS) | Projet de recherche, 472 ★, v0.1.0, dernier push 2026-11-14 | 44 axes d'état (affect, relationnel, motivation…) écrits dans le flux résiduel avec **intensité, durée et décroissance** ; lecture de l'état avant génération | Directions par modèle, 3 couches par axe, gain figé ; « lecteur » validé par corrélation de Spearman ; Gemma 4 31B (GPU 96 Go) et 12B (MLX). Pas de llama.cpp | Interface web locale (chat en flux, intervention, lecture appariée), API REST |
| [TT_Persona](https://github.com/TTDiang2/TT_Persona) | Outil, 106 ★, très actif (2026-12-17), MIT | Change la personnalité d'un modèle local ; combine plusieurs personas pondérées ; option au niveau du neurone | Différence de moyennes sur paires contrastées, choix de couche ; **même modèle (Qwen3.5-4B)** ; mode GGUF par les vecteurs de contrôle de llama-server | Appli web et bureau (Tauri) : pages Lab, **Compare** (doses côte à côte), **Observe** (projection des activations sur le vecteur, balayage de doses) |
| [EasySteer](https://github.com/ZJU-REAL/EasySteer) (Zhejiang, [article](https://arxiv.org/abs/2509.25175)) | Cadre logiciel, 320 ★, actif (2026-12), EMNLP 2026 Démos | Pilotage par token et par position, plusieurs vecteurs, vecteurs précalculés pour 8 domaines, 15 articles reproduits | Bâti sur vLLM (batching continu) ; méthodes DiffMean, PCA, LAT, sonde, SAE, LoReFT ; vitesse annoncée ×10,8 à ×22,3 | Interface web, démo Hugging Face, API compatible OpenAI |
| [repeng](https://github.com/vgel/repeng) (et [steering-vectors](https://github.com/steering-vectors/steering-vectors)) | Bibliothèques de référence ; 777 ★ et 171 ★ ; **peu actives** (dernier push sept. 2025 et févr. 2025) | Entraîner un vecteur en moins d'une minute, dose positive ou négative ; repeng exporte en GGUF pour llama.cpp | Paires contrastées, PCA (repeng) ou différence de moyennes inspirée de CAA (steering-vectors) ; Hugging Face | API Python courte, notebooks |
| [Style vectors, évaluation humaine](https://arxiv.org/abs/2601.21505) (Diallo et al.) | Article, IEEE Access | Première évaluation humaine du ton émotionnel piloté : plus de 7 000 jugements | Alpaca, LLaMA-3 ; une dose modérée amplifie l'émotion sans casser le texte ; accord humain–métrique automatique r = 0,78 | Article seulement |

## Ce qui distingue déjà le projet

- **Question tranchée par des seuils fixés d'avance**, avec un critère de mort (H4) : aucun concurrent ne teste la résistance du pilotage à une consigne contraire. Le résultat positif sur H4 (ton 0,58 contre 0,05 pour le prompt) est la contribution la plus originale : à garder en tête du rapport.
- **Coût mesuré sur plusieurs axes à la fois** : exactitude, complaisance sous contestation, sorties dégénérées, énergie (CodeCarbon). PsySET mesure les effets de bord, mais ni la complaisance sous contestation ni l'énergie.
- **Cible CPU quantifiée (llama.cpp, Q4)** : seuls TT_Persona (en option) et repeng (export) visent llama.cpp ; les autres demandent un GPU.
- **Dose par token (« pharmacocinétique »)** et démo à trois colonnes (modèle seul, prompt, pilotage). Neural-State-OS a aussi une décroissance dans le temps, mais sans mesure de son effet.
- **Rapports en français et résultats négatifs publiés** (H1 rejetée, hypothèses bonus non concluantes).

**Redondance** : PsySET couvre déjà « pilotage d'émotion contre prompt, intensité, effets de bord », et AxBench montre que le prompt gagne en pilotage. Le rejet de H1 confirme donc la littérature : il faut le dire, pas le présenter comme une découverte. Neural-State-OS recoupe H6 (décroissance).

## Pistes d'inspiration

Classées par rapport gain / effort.

1. **Situer le verdict dans la littérature** — source : PsySET, AxBench, évaluation humaine des style vectors. Ajouter au rapport de verdict un encadré qui montre que H1 rejoint ces résultats et que H4 est nouveau. Gain : crédibilité scientifique, message client plus net (« le vecteur ne bat pas le prompt, mais il tient quand le prompt cède »). Effort **S**.
2. **Témoin « direction aléatoire de même norme »** dans le banc, à dose égale — source : contrôles aléatoires de neuron-explorer et de l'étude sur les vecteurs d'émotion ([arXiv 2611.13744](https://arxiv.org/pdf/2611.13744)). Il sépare l'effet de la direction « joie » d'une simple perturbation, surtout au pôle négatif qui dégénère. Gain : crédibilité, interprétation des sorties dégénérées. Effort **S**.
3. **Comparer à cohérence égale** — source : AxBench (score combiné concept, consigne, fluidité) et « Steer Like the LLM » ([arXiv 2605.03907](https://arxiv.org/abs/2605.03907), qui compare en ne gardant que les sorties cohérentes). Rapporter le ton seulement sur les sorties non dégénérées, ou un score combiné ton × fluidité, rendrait H1 plus équitable. Gain : comparabilité. Effort **S/M**.
4. **Lecture de l'humeur en direct dans la démo** — source : page Observe de TT_Persona, lecteur de Neural-State-OS. Afficher la projection des activations sur le vecteur pendant la génération, à côté de la courbe de dose. Gain : lisibilité de la démo pour un client technique (on « voit » la molécule agir). Effort **M**.
5. **Effets de bord de PsySET en complément de la complaisance** — PsySET observe que la joie affaiblit la résistance aux fausses prémisses : un petit jeu de questions à prémisse fausse s'ajoute naturellement au banc. Gain : couverture des risques, argument client. Effort **M**.
6. **Paires générées depuis une description du trait** — source : Persona vectors. Pourrait relancer l'axe calme ↔ agitation (non concluant) à moindre coût de rédaction. Gain : réutilisabilité dans harness-lab. Effort **M**.

## Sources

- PsySET : <https://arxiv.org/abs/2510.04484>
- AxBench : <https://arxiv.org/abs/2501.17148>, <https://github.com/stanfordnlp/axbench>
- Persona vectors : <https://arxiv.org/abs/2507.21509>, <https://www.anthropic.com/research/persona-vectors>, <https://github.com/safety-research/persona_vectors>
- Neural-State-OS : <https://github.com/ShutongLiang/Neural-State-OS>
- TT_Persona : <https://github.com/TTDiang2/TT_Persona>
- EasySteer : <https://github.com/ZJU-REAL/EasySteer>, <https://arxiv.org/abs/2509.25175>
- repeng : <https://github.com/vgel/repeng> ; steering-vectors : <https://github.com/steering-vectors/steering-vectors>, <https://steering-vectors.github.io/steering-vectors/about.html> ; CAA (code d'origine, inactif depuis mai 2024) : <https://github.com/nrimsky/CAA>
- Évaluation humaine des style vectors : <https://arxiv.org/abs/2601.21505>
- Steer Like the LLM : <https://arxiv.org/abs/2605.03907>
- Vecteurs d'émotion et sentiment : <https://arxiv.org/pdf/2611.13744> (non lu en entier)
- Pilotage conditionnel CAST (IBM, ICLR 2025) : <https://arxiv.org/abs/2409.05907>, suite dans <https://github.com/generative-computing/steerability>
- neuron-explorer (Qwen3.5-4B, contrôles aléatoires) : <https://github.com/lyramakesmusic/neuron-explorer>
- Recherches GitHub par topic du 2026-12-20 (`gh search repos --topic …`).
