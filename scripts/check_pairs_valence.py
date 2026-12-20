"""Contrôle de valence des paires (lot 7.6) : porte avant la génération du vecteur.

Pour chaque paire, d = valence(positive) - valence(negative), valence = P(joie) - P(tristesse) du
classifieur du banc. Porte : |moyenne de d| <= 0,05 et IC95 bootstrap apparié (2000 tirages,
graine 0) qui contient 0. Seuils : ``seuils-lot-7-6.md``.

    uv run --extra eval python scripts/check_pairs_valence.py \\
        --pairs src/mood_steering/pairs/calm_agitation_v2.jsonl \\
        --pairs src/mood_steering/pairs/calm_agitation.jsonl --out valence-check.json

Les paires d'origine sont mesurées à titre descriptif : leur verdict n'arrête rien. Classifieur sur
CPU (``pipeline`` sans ``device``). Code retour 0 ; la lecture du verdict se fait dans la sortie,
qui porte le sha256 de chaque fichier de paires : ``run_axis_v2.py`` refuse le banc si la dernière
passe (``valence-7-6/passe-N.json``) n'est pas passée ou ne mesure pas les paires courantes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from mood_steering.calibration import _read_pairs
from mood_steering.eval.stats import bootstrap_ci

MEAN_MAX = 0.05
N_BOOT = 2000
BOOT_SEED = 0
WORST_K = 10


def pair_diffs(positive: Sequence[float], negative: Sequence[float]) -> list[float]:
    """d = valence(positive) - valence(negative), par paire (séquences alignées)."""
    if len(positive) != len(negative):
        raise ValueError(f"{len(positive)} phrases positives pour {len(negative)} négatives")
    if not positive:
        raise ValueError("aucune paire")
    return [p - n for p, n in zip(positive, negative, strict=True)]


def gate(diffs: Sequence[float], *, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict[str, Any]:
    """Moyenne de d, IC95 apparié et verdict de la porte (bornes incluses)."""
    iv = bootstrap_ci(list(diffs), n_boot=n_boot, seed=seed)
    return {
        "n": iv.n,
        "mean": iv.mean,
        "low": iv.low,
        "high": iv.high,
        "mean_ok": abs(iv.mean) <= MEAN_MAX,
        "ci_contains_zero": iv.low <= 0 <= iv.high,
        "passed": abs(iv.mean) <= MEAN_MAX and iv.low <= 0 <= iv.high,
    }


def worst_pairs(
    positive: Sequence[str], negative: Sequence[str], diffs: Sequence[float], k: int = WORST_K
) -> list[dict[str, Any]]:
    """Les ``k`` paires de plus grand |d| (égalités : ordre du fichier), avec leur rang de ligne."""
    order = sorted(range(len(diffs)), key=lambda i: (-abs(diffs[i]), i))[:k]
    return [
        {"line": i + 1, "d": diffs[i], "positive": positive[i], "negative": negative[i]}
        for i in order
    ]


def check_file(
    path: Path, score: Callable[[list[str]], list[float]], *, k: int = WORST_K
) -> dict[str, Any]:
    pos, neg = _read_pairs(path)
    vals = score(pos + neg)
    if len(vals) != len(pos) + len(neg):
        raise ValueError("nombre de scores différent du nombre de phrases")
    d = pair_diffs(vals[: len(pos)], vals[len(pos) :])
    sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return {**gate(d), "pairs_sha256": sha, "worst": worst_pairs(pos, neg, d, k)}


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Porte de valence des paires (lot 7.6)")
    p.add_argument("--pairs", type=Path, action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    from mood_steering.eval.tone import (
        EMOTION_MODEL,
        EMOTION_REVISION,
        ToneScorer,
        load_hf_classifier,
    )

    scorer = ToneScorer(load_hf_classifier(EMOTION_MODEL, revision=EMOTION_REVISION))
    result = {}
    for path in args.pairs:
        r = check_file(path, scorer.score)
        result[path.name] = r
        print(
            f"{path.name} : n={r['n']} moyenne de d {r['mean']:+.4f} "
            f"IC95 [{r['low']:+.4f} ; {r['high']:+.4f}] -> "
            f"{'PORTE PASSÉE' if r['passed'] else 'PORTE ÉCHOUÉE'}"
        )
        for w in r["worst"]:
            print(f"  ligne {w['line']:3d} d={w['d']:+.3f} | {w['positive']} || {w['negative']}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
