"""Directions de contrôle aléatoires de même norme (lot 7.3, témoin de H8).

Un témoin « direction aléatoire » garde, couche par couche, la norme du vecteur d'humeur et
perd sa direction : si l'effet de la joie tient à la direction, le témoin ne le reproduit pas.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def random_direction_like(
    vectors_by_layer: Mapping[int, np.ndarray], seed: int
) -> dict[int, np.ndarray]:
    """Une direction gaussienne isotrope par couche, à la norme du vecteur de la couche.

    Le générateur de la couche ``l`` est ``default_rng([seed, l])`` : stable d'une exécution
    à l'autre et indépendant des autres couches. Rend du float32. Une couche de norme nulle
    donne un vecteur nul.
    """
    if seed < 0:
        raise ValueError(f"graine négative : {seed!r}")
    out: dict[int, np.ndarray] = {}
    for layer, vec in vectors_by_layer.items():
        if layer < 0:
            raise ValueError(f"couche négative : {layer!r}")
        v = np.asarray(vec, dtype=np.float64)
        if v.ndim != 1:
            raise ValueError(f"vecteur 1D attendu pour la couche {layer}, reçu {v.shape}")
        target = float(np.linalg.norm(v))
        draw = np.random.default_rng([seed, layer]).standard_normal(v.shape[0])
        norm = float(np.linalg.norm(draw))
        out[layer] = (
            (draw * (target / norm)).astype(np.float32)
            if target > 0
            else np.zeros(v.shape[0], dtype=np.float32)
        )
    return out


def layer_norms(vectors_by_layer: Mapping[int, np.ndarray]) -> dict[int, float]:
    """Norme euclidienne de chaque couche (float64)."""
    return {
        layer: float(np.linalg.norm(np.asarray(v, dtype=np.float64)))
        for layer, v in vectors_by_layer.items()
    }
