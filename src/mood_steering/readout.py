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
après chaque token (rend la lecture courante, toujours finie, ou ``None``).

Couche lue par défaut (``resolve_layer``) : la première couche *après* la plage injectée
(``il_end + 1``), pour mesurer ce qui se propage après l'injection et non la dose elle-même ;
si la plage va jusqu'à la dernière couche, la dernière couche (la lecture inclut alors la dose).

Limites connues :

* ``ActivationProbe`` lit ``struct ggml_tensor`` par un layout ctypes codé en dur, vérifié sur
  llama-cpp-python ``VERIFIED_LLAMA_CPP`` : ``layout_check()`` refuse une autre version, et le
  rappel se désactive de lui-même si le nom lu n'est pas un nom de tenseur ou si la forme est
  implausible (``probe.error``).
* ``installed()`` remplace une fonction globale du module ``llama_cpp.llama_cpp`` le temps de
  créer un contexte : pas sûr entre threads (la démo crée ses trois backends l'un après l'autre).
* ``TextToneReadout`` appelle le classifieur de façon synchrone dans la boucle de génération ; en
  démo, sous un verrou partagé par les trois colonnes : un calcul du ton retarde les autres
  colonnes d'autant (toutes les 8 tokens).
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import math
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

TEXT_EVERY = 8  # tokens entre deux calculs du ton du texte produit
GGML_TYPE_F32 = 0
GGML_MAX_DIMS = 4
VERIFIED_LLAMA_CPP = ("0.3.36",)  # versions dont le layout de ggml_tensor a été vérifié

logger = logging.getLogger(__name__)


def finite_or_none(value: float | None) -> float | None:
    """``None`` pour une valeur absente ou non finie (NaN, ±inf n'existent pas en JSON)."""
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def gguf_n_layer(path: str | Path) -> int:
    """Nombre de couches (``<arch>.block_count``) lu dans l'en-tête du GGUF, sans le modèle."""
    from gguf import GGUFReader

    reader = GGUFReader(str(path))
    try:
        arch_field = reader.fields["general.architecture"]
        arch = bytes(arch_field.parts[arch_field.data[0]]).decode()
        field = reader.fields[f"{arch}.block_count"]
        return int(field.parts[field.data[0]][0])
    except (KeyError, IndexError) as exc:
        raise ValueError(f"nombre de couches introuvable dans {path} : {exc}") from exc
    finally:
        del reader


def resolve_layer(
    n_layer: int,
    il_start: int,
    il_end: int | None,
    rows: int,
    requested: int | None = None,
) -> tuple[int, str]:
    """Couche lue et phrase qui dit pourquoi (pour ``/config`` et la légende).

    ``il_end`` ``None`` : défaut du ``Steerer``, ``min(rows, n_layer - 1)``. Sans ``requested`` :
    ``il_end + 1`` borné à ``n_layer - 1`` (si la plage injectée va jusqu'à la dernière couche,
    la dernière couche, dans la plage). ``requested`` : validé contre ``1..min(rows, n_layer-1)``
    (les tenseurs ``l_out-N`` existent pour ``N < n_layer``, la direction pour ``N <= rows``),
    avertissement journalisé s'il tombe dans la plage injectée. ``ValueError`` sinon.
    """
    end = min(rows, n_layer - 1) if il_end is None else il_end
    top = min(rows, n_layer - 1)
    if requested is None:
        layer = min(end + 1, n_layer - 1)
        if layer > rows:
            raise ValueError(
                f"couche lue par défaut {layer} (après la plage {il_start}-{end}) absente du "
                f"vecteur ({rows} lignes) : préciser --readout-layer"
            )
        if layer > end:
            return layer, (
                f"couche {layer}, juste après la plage injectée ({il_start}-{end}) : "
                "mesure ce qui se propage après l'injection"
            )
        return layer, (
            f"couche {layer}, la dernière : la plage injectée ({il_start}-{end}) va jusqu'à la "
            "dernière couche, la lecture inclut donc la dose elle-même"
        )
    if not 1 <= requested <= top:
        raise ValueError(
            f"--readout-layer {requested} hors de 1..{top} "
            f"(modèle à {n_layer} couches, vecteur à {rows} lignes)"
        )
    if il_start <= requested <= end:
        logger.warning(
            "couche lue %d dans la plage injectée %d-%d : la lecture de la colonne Steering "
            "inclut la dose elle-même",
            requested,
            il_start,
            end,
        )
        return requested, (
            f"couche {requested}, choisie dans la plage injectée ({il_start}-{end}) : "
            "la lecture inclut la dose elle-même"
        )
    return requested, f"couche {requested}, hors de la plage injectée ({il_start}-{end})"


def layout_check(version: str | None = None) -> str | None:
    """``None`` si le layout ctypes de ``ggml_tensor`` est vérifié pour cette version de
    llama-cpp-python, sinon la raison (la lecture d'activation doit alors être désactivée)."""
    if version is None:
        from importlib.metadata import PackageNotFoundError
        from importlib.metadata import version as dist_version

        try:
            version = dist_version("llama-cpp-python")
        except PackageNotFoundError:
            return "llama-cpp-python absent"
    if version not in VERIFIED_LLAMA_CPP:
        return (
            f"llama-cpp-python {version} non vérifié (layout de ggml_tensor vérifié pour "
            f"{', '.join(VERIFIED_LLAMA_CPP)})"
        )
    return None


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

    MAX_UNNAMED = 256  # nœuds consécutifs sans nom avant de conclure à un layout faux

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
        self.disabled = False  # layout incohérent : le rappel ne demande plus rien
        self._checked = False
        self._unnamed = 0
        self._target = f"l_out-{layer}".encode()
        self._buf = np.empty(unit.shape[0], dtype=np.float32)
        self._get = None
        self._cb = None

    @classmethod
    def from_vector(cls, vector: np.ndarray, layer: int) -> ActivationProbe:
        return cls(layer, unit_direction(vector, layer))

    def _backend_get(self):
        if self._get is None:
            lib = ctypes.CDLL(str(_ggml_base_path()))
            fn = lib.ggml_backend_tensor_get
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
            fn.restype = None
            self._get = fn
        return self._get

    def _disable(self, why: str) -> bool:
        self.disabled = True
        self.error = f"lecture d'activation désactivée : {why}"
        return False

    def _on_eval(self, tensor: int, ask: bool, user_data: int) -> bool:
        if self.disabled:
            return False
        try:
            if not self._checked:  # le nom doit être lisible au décalage codé en dur
                raw = ctypes.string_at(tensor + _NAME_OFFSET, 64).split(b"\0", 1)[0]
                if raw and not all(0x20 <= c < 0x7F for c in raw):
                    return self._disable(f"nom de tenseur illisible ({raw[:16]!r})")
                self._unnamed = 0 if raw else self._unnamed + 1
                if self._unnamed >= self.MAX_UNNAMED:
                    return self._disable(f"{self._unnamed} nœuds sans nom au décalage attendu")
                self._checked = bool(raw)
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
            if not (1 <= t.ne[1] <= 1 << 20 and t.ne[2] == 1 and t.ne[3] == 1) or (
                t.nb[0] != 4 or t.nb[1] < n_embd * 4
            ):
                self._disable(f"forme implausible : ne {list(t.ne)}, nb {list(t.nb)}")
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
    """``Readout`` par activation : rend la projection du dernier token évalué.

    Fait remonter les échecs du rappel (``probe.error``) dans le journal, une fois par message,
    et signale un tenseur jamais vu (couche absente du graphe) après ``MISSING_AFTER`` tokens.
    """

    MISSING_AFTER = 4

    def __init__(self, probe: ActivationProbe) -> None:
        self._probe = probe
        self._reported: str | None = None
        self._n = 0
        self._missing_reported = False

    def start(self) -> None:
        self._probe.latest = None
        self._n = 0

    def update(self, piece: str) -> float | None:
        self._n += 1
        probe = self._probe
        if probe.error and probe.error != self._reported:
            self._reported = probe.error
            logger.error("lecture d'activation (couche %d) : %s", probe.layer, probe.error)
        if (
            not self._missing_reported
            and not probe.disabled
            and probe.calls == 0
            and self._n >= self.MISSING_AFTER
        ):
            self._missing_reported = True
            logger.error(
                "lecture d'activation : tenseur %s jamais vu après %d tokens",
                probe._target.decode(),
                self._n,
            )
        return finite_or_none(probe.consume())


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
            self._value = finite_or_none(self._score([self._text])[0])
        return self._value


def load_text_scorer() -> Callable[[Sequence[str]], Sequence[float]]:
    """Classifieur du banc (extra ``eval``), importé seulement ici."""
    from mood_steering.eval.tone import ToneScorer

    return ToneScorer.from_huggingface().score
