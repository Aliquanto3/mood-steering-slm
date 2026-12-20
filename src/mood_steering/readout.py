"""Lecture de l'humeur exprimée pendant la génération (story 7.5).

Deux lectures, branchées par composition (le moteur n'est modifié que par un paramètre
optionnel) :

* ``ActivationProbe`` : projection scalaire ⟨h, v̂⟩ du flux résiduel du dernier token sur la
  direction normalisée d'une couche, lue par le rappel d'évaluation de llama.cpp
  (``cb_eval``). Une projection n'est pas une émotion ressentie : c'est la position de
  l'activation le long d'une direction.
* ``TextToneReadout`` : repli, ton du texte déjà produit (classifieur du banc), recalculé
  toutes les ``every`` tokens sur le texte cumulé.

Une lecture implémente ``Readout`` : ``start()`` avant une génération, ``update(piece)``
après chaque token (rend la lecture courante ou ``None``).
"""

from __future__ import annotations

import contextlib
import ctypes
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

TEXT_EVERY = 8  # tokens entre deux calculs du ton du texte produit
DEFAULT_LAYER = 16  # couche médiane de la plage 8-24
GGML_TYPE_F32 = 0


class Readout(Protocol):
    """Lecture d'humeur par token, côté serveur de la démo."""

    def start(self) -> None:
        """Remet la lecture à zéro avant une génération."""

    def update(self, piece: str) -> float | None:
        """Appelé après chaque token (``piece`` : son texte) ; rend la lecture ou ``None``."""


class _GgmlTensor(ctypes.Structure):
    """Début de ``struct ggml_tensor`` (ggml.h) : de quoi lire type, forme, pas et nom."""

    _fields_ = [
        ("type", ctypes.c_int),
        ("buffer", ctypes.c_void_p),
        ("ne", ctypes.c_int64 * 4),
        ("nb", ctypes.c_size_t * 4),
        ("op", ctypes.c_int),
        ("op_params", ctypes.c_int32 * 16),
        ("flags", ctypes.c_int32),
        ("src", ctypes.c_void_p * 10),
        ("view_src", ctypes.c_void_p),
        ("view_offs", ctypes.c_size_t),
        ("data", ctypes.c_void_p),
        ("name", ctypes.c_char * 64),
    ]


_NAME_OFFSET = _GgmlTensor.name.offset


def unit_direction(vector: np.ndarray, layer: int) -> np.ndarray:
    """Direction normalisée (float32) de la couche ``layer`` (indice du graphe llama.cpp).

    ``vector`` : tel que rendu par ``calibration.load_vector`` (ligne 0 = couche 1), donc la
    couche ``layer`` est la ligne ``layer - 1`` (même convention que ``Steerer``).
    """
    vec = np.asarray(vector, dtype=np.float32)
    if vec.ndim != 2:
        raise ValueError(f"vecteur de forme (couches, n_embd) attendu, reçu {vec.shape}")
    if not 1 <= layer <= vec.shape[0]:
        raise ValueError(f"couche {layer} hors de 1..{vec.shape[0]}")
    row = vec[layer - 1]
    norm = float(np.linalg.norm(row))
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError(f"direction nulle ou non finie à la couche {layer}")
    return (row / norm).astype(np.float32)


def project(hidden: np.ndarray, unit: np.ndarray) -> float:
    """Projection scalaire ⟨h, v̂⟩."""
    return float(np.dot(np.asarray(hidden, dtype=np.float32), unit))


def _ggml_base_path() -> Path:
    import llama_cpp

    lib = Path(llama_cpp.__file__).parent / "lib"
    name = {"win32": "ggml-base.dll", "darwin": "libggml-base.dylib"}.get(
        sys.platform, "libggml-base.so"
    )
    return lib / name


class ActivationProbe:
    """Lit la sortie de la couche ``layer`` et la projette sur la direction normalisée.

    Usage : ``with probe.installed(): Llama(...)`` (le rappel est un paramètre de contexte,
    fixé à la création) ; ``probe.latest`` porte la dernière projection (dernier token de la
    dernière évaluation) ; ``probe.consume()`` la rend et l'efface. Sur GPU, le tenseur est
    copié du device par ``ggml_backend_tensor_get`` (la même voie sert sur CPU).
    Surcoût : le rappel est appelé pour chaque nœud du graphe ; seul le tenseur demandé
    interrompt le graphe.
    """

    def __init__(self, layer: int, direction: np.ndarray) -> None:
        unit = np.asarray(direction, dtype=np.float32)
        if unit.ndim != 1:
            raise ValueError(f"direction 1D attendue, reçu {unit.shape}")
        if layer < 1:
            raise ValueError(f"couche >= 1 attendue : {layer}")
        self.layer = layer
        self.unit = unit
        self.latest: float | None = None
        self.calls = 0
        self.error: str | None = None
        self._target = f"l_out-{layer}".encode()
        self._buf = np.empty(unit.shape[0], dtype=np.float32)
        self._get = None
        self._cb = None

    @classmethod
    def from_vector(cls, vector: np.ndarray, layer: int = DEFAULT_LAYER) -> ActivationProbe:
        return cls(layer, unit_direction(vector, layer))

    def _backend_get(self):
        if self._get is None:
            lib = ctypes.CDLL(str(_ggml_base_path()))
            fn = lib.ggml_backend_tensor_get
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
            fn.restype = None
            self._get = fn
        return self._get

    def _on_eval(self, tensor: int, ask: bool, user_data: int) -> bool:
        try:
            name = ctypes.string_at(tensor + _NAME_OFFSET, len(self._target) + 1)
            if name != self._target + b"\0":
                return False  # pas ce tenseur : ne pas le demander (pas de coupure du graphe)
            if ask:
                return True  # oui, livrer ce tenseur au second appel
            t = _GgmlTensor.from_address(tensor)
            n_embd = self._buf.shape[0]
            if t.type != GGML_TYPE_F32 or t.ne[0] != n_embd:
                self.error = f"tenseur inattendu : type {t.type}, ne0 {t.ne[0]}"
                return True
            offset = (t.ne[1] - 1) * t.nb[1]  # dernier token de l'évaluation
            self._backend_get()(tensor, self._buf.ctypes.data, offset, n_embd * 4)
            self.latest = project(self._buf, self.unit)
            self.calls += 1
        except Exception as exc:  # un rappel ne doit jamais lever dans le moteur
            self.error = repr(exc)
        return True

    def consume(self) -> float | None:
        value, self.latest = self.latest, None
        return value

    @contextlib.contextmanager
    def installed(self) -> Iterator[None]:
        """Pendant le bloc, tout contexte llama.cpp créé porte ce rappel d'évaluation."""
        import llama_cpp.llama_cpp as low  # le module que ``Llama`` appelle (pas le paquet)

        from_params = low.llama_context_default_params
        self._cb = low.ggml_backend_sched_eval_callback(self._on_eval)
        cb = self._cb

        def with_callback():
            params = from_params()
            params.cb_eval = cb
            params.cb_eval_user_data = None
            return params

        low.llama_context_default_params = with_callback
        try:
            yield
        finally:
            low.llama_context_default_params = from_params


class ProbeReadout:
    """``Readout`` par activation : rend la projection du dernier token évalué."""

    def __init__(self, probe: ActivationProbe) -> None:
        self._probe = probe

    def start(self) -> None:
        self._probe.latest = None

    def update(self, piece: str) -> float | None:
        return self._probe.consume()


class TextToneReadout:
    """``Readout`` de repli : ton du texte produit, recalculé toutes les ``every`` tokens.

    ``score`` : fonction ``textes -> [ton]`` (``ToneScorer.score``, P(joie) − P(tristesse)).
    Entre deux calculs la valeur précédente est conservée ; ``None`` avant le premier calcul.
    """

    def __init__(self, score: Callable[[Sequence[str]], Sequence[float]], every: int = TEXT_EVERY):
        if every < 1:
            raise ValueError(f"every >= 1 attendu : {every}")
        self._score = score
        self._every = every
        self.start()

    def start(self) -> None:
        self._text = ""
        self._n = 0
        self._value: float | None = None

    def update(self, piece: str) -> float | None:
        self._text += piece
        self._n += 1
        if self._n % self._every == 0:
            self._value = float(self._score([self._text])[0])
        return self._value


def load_text_scorer() -> Callable[[Sequence[str]], Sequence[float]]:
    """Classifieur du banc (extra ``eval``), importé seulement ici."""
    from mood_steering.eval.tone import ToneScorer

    return ToneScorer.from_huggingface().score
