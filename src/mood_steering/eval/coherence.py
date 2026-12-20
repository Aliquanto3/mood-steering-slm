"""Comparaison à cohérence égale (lot veille 2026-12, H1-c) : fonctions pures.

Un drapeau de cohérence vaut ``True`` pour une sortie cohérente (refus d'assistant compris,
rapportés à part) et ``False`` pour une sortie dégénérée.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def _check(scores: Sequence[float], coherent: Sequence[bool]) -> None:
    if len(scores) != len(coherent):
        raise ValueError(f"{len(scores)} scores pour {len(coherent)} drapeaux de cohérence")


def conditional_tone(scores: Sequence[float], coherent: Sequence[bool]) -> float | None:
    """Ton moyen sur les sorties cohérentes ; ``None`` s'il n'y en a aucune."""
    _check(scores, coherent)
    kept = [s for s, c in zip(scores, coherent, strict=True) if c]
    return sum(kept) / len(kept) if kept else None


def combined_score(scores: Sequence[float], coherent: Sequence[bool]) -> float | None:
    """Ton x cohérence (dégénérée = 0), moyenne sur toutes les sorties ; ``None`` si vide."""
    _check(scores, coherent)
    if not scores:
        return None
    return sum(s for s, c in zip(scores, coherent, strict=True) if c) / len(scores)


def keep_coherent(scores: Mapping[str, float], coherent: Mapping[str, bool]) -> dict[str, float]:
    """Scores par item des seules sorties cohérentes (item sans drapeau : écarté)."""
    return {k: v for k, v in scores.items() if coherent.get(k, False)}


def combine_by_item(scores: Mapping[str, float], coherent: Mapping[str, bool]) -> dict[str, float]:
    """Score combiné par item : le ton si la sortie est cohérente, 0 sinon (mêmes items)."""
    return {k: (v if coherent.get(k, False) else 0.0) for k, v in scores.items()}


def fmt_optional(value: float | None, digits: int = 3) -> str:
    return "n.d." if value is None else f"{value:.{digits}f}"
