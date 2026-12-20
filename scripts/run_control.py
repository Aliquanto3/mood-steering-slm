"""Témoin « direction aléatoire de même norme » (lot 7.3, H8) : génération reprenable et rapport.

Seuils et protocole écrits avant le lancement :
``_bmad-output/specs/spec-mood-steering-slm/seuils-lot-7-3.md`` (le manifeste en garde le sha).

Commande du banc complet (17 bras, phase ton seulement ; le rapport suit la génération) :

    uv run --no-sync python scripts/run_control.py --resume --n-gpu-layers -1 \\
        --cuda-dll-dir models/cuda-runtime --frozen-runs data/runs/campagne-3-5

Reprise : ``--resume`` saute les bras déjà écrits et reprend un bras interrompu à l'item suivant ;
``--max-minutes`` arrête proprement entre deux items (code retour 3). Une reprise sous un autre
code (sha git, ou ``src``/``scripts`` modifiés) est refusée sauf ``--allow-code-change``, alors
signalée dans le rapport ; ``--frozen-runs`` doit exister. Sorties brutes :
``{out}/{model_id}/tone/{bras}.jsonl`` (``data/runs/``, jamais versionné).

llama.cpp ne retient qu'UN vecteur de contrôle par contexte : chaque bras pose son propre vecteur
(joie, ou direction aléatoire de même norme par couche). Génération gloutonne : la graine
(``item_seed``) est enregistrée, sans effet. Aucun juge, aucun appel payant. Le script mesure
l'expression d'une humeur dans le texte, jamais un ressenti du modèle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "scripts"))

import run_bench as rb  # noqa: E402  (utilitaires de la campagne 3.5, import seul)

from mood_steering.controls import layer_norms, random_direction_like  # noqa: E402
from mood_steering.eval.arms import KIND_NEUTRAL, KIND_STEERING, Arm  # noqa: E402
from mood_steering.eval.runner import item_seed  # noqa: E402
from mood_steering.eval.stats import (  # noqa: E402
    Interval,
    bootstrap_ci,
    paired_bootstrap_diff,
)
from mood_steering.steering import Steerer  # noqa: E402

PHASE = rb.PHASE_TONE
EXIT_INCOMPLETE = 3
DEFAULT_OUT = Path("data") / "runs" / "temoin-7-3"
DEFAULT_REPORT = Path("docs") / "rapport-temoin-aleatoire.md"
THRESHOLDS_FILE = Path("_bmad-output") / "specs" / "spec-mood-steering-slm" / "seuils-lot-7-3.md"
RUN_ID = "temoin-7-3"
SEEDS = (0, 1, 2)
# échelles absolues (dose x max_scale) de la campagne 3.5 : 0,5 et 0,7 pour max_scale 0,7
SCALES = (0.5, 0.7)
N_TONE = 100
TOKENS = 128
N_BOOT = 2000
BOOT_SEED = 0
R_NORM = 0.8  # r >= : dégénérescence attribuée surtout à la norme
R_DIRECTION = 0.2  # r <= : surtout à la direction
# amendement avant lancement : r non lisible sous ces comptes de sorties dégénérées
MIN_DEGENERATE_JOY = 5  # bras joie de la dose
MIN_DEGENERATE_RANDOM = 5  # total des bras aléatoires de la dose
CODE_PATHS = ("src", "scripts", "pyproject.toml", "uv.lock")

KIND_JOY = "joy"
KIND_RANDOM = "random"


# --- bras --------------------------------------------------------------------------------------


def dose_label(dose: float) -> str:
    """``p1.00`` / ``m0.71`` : même étiquette que les bras ``steering_*`` de la campagne 3.5."""
    return f"{'m' if dose < 0 else 'p'}{abs(dose):.2f}"


@dataclass(frozen=True)
class ControlArm:
    """Un bras : ``kind`` neutre, joie ou aléatoire (graine ``seed``), à la dose ``dose``."""

    name: str
    kind: str
    dose: float = 0.0
    seed: int | None = None

    @property
    def frozen_name(self) -> str | None:
        """Nom du bras rejoué dans la campagne 3.5 (neutre et joie) ; ``None`` pour l'aléatoire."""
        if self.kind == KIND_NEUTRAL:
            return "neutral"
        if self.kind == KIND_JOY:
            return f"steering_{dose_label(self.dose)}"
        return None

    def to_arm(self) -> Arm:
        if self.kind == KIND_NEUTRAL:
            return Arm(self.name, KIND_NEUTRAL)
        return Arm(self.name, KIND_STEERING, self.dose)


def doses_for(max_scale: float, scales: Sequence[float] = SCALES) -> tuple[float, ...]:
    """Doses positives (``round(s / max_scale, 4)``, comme ``ModelSpec``) puis leurs miroirs."""
    pos = tuple(round(s / max_scale, 4) for s in scales)
    return pos + tuple(-d for d in pos)


def build_arms(doses: Sequence[float], seeds: Sequence[int] = SEEDS) -> list[ControlArm]:
    """Neutre ; joie à chaque dose ; aléatoire par graine à chaque dose (17 bras par défaut)."""
    arms = [ControlArm("neutral", KIND_NEUTRAL)]
    arms += [ControlArm(f"joy_{dose_label(d)}", KIND_JOY, d) for d in doses]
    for s in seeds:
        arms += [ControlArm(f"random_s{s}_{dose_label(d)}", KIND_RANDOM, d, s) for d in doses]
    names = [a.name for a in arms]
    if len(set(names)) != len(names):
        raise ValueError(f"bras en double : {names!r}")
    return arms


def select_arms(arms: Sequence[ControlArm], names: Sequence[str] | None) -> list[ControlArm]:
    """Sous-ensemble ``names`` (ordre du plan) ; ``ValueError`` si un nom est inconnu."""
    if not names:
        return list(arms)
    known = {a.name for a in arms}
    unknown = [n for n in names if n not in known]
    if unknown:
        raise ValueError(
            f"bras inconnus : {', '.join(unknown)} (connus : {', '.join(sorted(known))})"
        )
    return [a for a in arms if a.name in set(names)]


def arm_vector(arm: ControlArm, joy: np.ndarray, il_start: int, il_end: int) -> np.ndarray | None:
    """Vecteur complet ``(lignes, n_embd)`` à poser : joie, ou direction aléatoire de même norme.

    Le témoin remplit les couches ``il_start..il_end`` (ligne ``il - 1``) ; le reste est nul.
    """
    if arm.kind == KIND_NEUTRAL:
        return None
    if arm.kind == KIND_JOY:
        return joy
    assert arm.seed is not None
    by_layer = {il: joy[il - 1] for il in range(il_start, il_end + 1)}
    rand = random_direction_like(by_layer, arm.seed)
    out = np.zeros_like(joy, dtype=np.float32)
    for il, v in rand.items():
        out[il - 1] = v
    return out


# --- génération reprenable ---------------------------------------------------------------------


def unit_path(out: Path, model_id: str, arm: str) -> Path:
    return rb.unit_path(out, model_id, PHASE, arm)


def thresholds_sha(root: Path = ROOT, path: Path = THRESHOLDS_FILE) -> str:
    """Sha git du dernier commit qui touche le fichier des seuils (``inconnu`` sinon)."""
    try:
        res = subprocess.run(
            ["git", "log", "-1", "--format=%H", "--", str(path)],
            capture_output=True, text=True, cwd=root,
        )  # fmt: skip
    except OSError:
        return "inconnu"
    return res.stdout.strip() or "inconnu"


def random_digests(
    joy: np.ndarray, il_start: int, il_end: int, seeds: Sequence[int] = SEEDS
) -> dict[str, str]:
    """Sha256 de chaque direction aléatoire : couches ``il_start..il_end`` concaténées, float32."""
    by_layer = {il: joy[il - 1] for il in range(il_start, il_end + 1)}
    out = {}
    for s in seeds:
        rand = random_direction_like(by_layer, s)
        blob = b"".join(np.ascontiguousarray(rand[il], dtype=np.float32).tobytes()
                        for il in sorted(rand))  # fmt: skip
        out[str(s)] = hashlib.sha256(blob).hexdigest()
    return out


def code_version(root: Path = ROOT) -> str:
    """Sha git complet de HEAD, suffixé ``-dirty`` si le code (``CODE_PATHS``) est modifié."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=root
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", *CODE_PATHS],
            capture_output=True, text=True, cwd=root,
        ).stdout.strip()  # fmt: skip
    except OSError:
        return "?"
    return (head or "?") + ("-dirty" if dirty else "")


def check_code(out: Path, code: str, pending: bool, allow: bool) -> list[str]:
    """Refuse une reprise sous un autre code (sauf ``allow``) ; rend les versions déjà vues.

    Compare ``code`` au champ ``code`` de chaque entrée de ``runs.jsonl`` (absent : ``?``).
    Un code ``-dirty`` d'un côté ou de l'autre n'est pas comparable : refusé aussi. Rien à
    vérifier si aucune génération n'est en attente (``pending`` à ``False``).
    """
    runs = Path(out) / "runs.jsonl"
    seen: list[str] = []
    if runs.exists():
        for row in rb.read_jsonl(runs):
            old = row.get("code") or "?"
            if old not in seen:
                seen.append(old)
    if not pending or allow:
        return seen
    for old in seen:
        if old != code or code.endswith("-dirty") or "?" in (old, code):
            raise ValueError(
                f"reprise sous un autre code : {old} puis {code} ; relancer avec "
                "--allow-code-change pour l'accepter (signalé dans le rapport)"
            )
    return seen


def build_manifest(
    spec: Any,
    *,
    n_tone: int,
    tokens: int,
    doses: Sequence[float],
    seeds: Sequence[int],
    joy_sha256: str,
    norms: Mapping[int, float],
    thresholds: str,
    llama_version: str,
    random_sha256: Mapping[str, str] | None = None,
    numpy_version: str = np.__version__,
) -> dict[str, Any]:
    prompts = [i.prompt for i in rb.tone_prompts(n_tone)]
    return {
        "lot": "7.3",
        "model_id": spec.model_id,
        "il_start": spec.il_start,
        "il_end": spec.il_end,
        "max_scale": spec.max_scale,
        "doses": list(doses),
        "seeds": list(seeds),
        "n_tone": n_tone,
        "tokens": tokens,
        "seed": 0,
        "prompts_sha256": hashlib.sha256("\n".join(prompts).encode("utf-8")).hexdigest(),
        "thresholds_sha": thresholds,
        "joy_sha256": joy_sha256,
        "layer_norms": {str(k): float(v) for k, v in norms.items()},
        "llama_cpp": llama_version,
        "numpy": numpy_version,
        "random_sha256": dict(random_sha256 or {}),
    }


def run_control(
    spec: Any,
    arms: Sequence[ControlArm],
    out: Path,
    *,
    backend_factory: Callable[[], Any],
    vector_loader: Callable[[int], np.ndarray],
    n_tone: int = N_TONE,
    tokens: int = TOKENS,
    run_id: str = RUN_ID,
    deadline: float | None = None,
    log: Callable[[str], None] = print,
) -> bool:
    """Génère les bras manquants ; ``True`` si tout est écrit, ``False`` si interrompu."""
    if all(unit_path(out, spec.model_id, a.name).exists() for a in arms):
        log(f"{spec.model_id} : déjà complet")
        return True
    backend = backend_factory()
    joy = vector_loader(backend.n_embd)
    items = [(it, item_seed(0, k)) for k, it in enumerate(rb.tone_prompts(n_tone))]
    for arm in arms:
        path = unit_path(out, spec.model_id, arm.name)
        if path.exists():
            continue
        steerer = Steerer(
            backend,
            arm_vector(arm, joy, spec.il_start, spec.il_end),
            max_scale=spec.max_scale,
            il_start=spec.il_start,
            il_end=spec.il_end,
        )
        t0 = time.monotonic()
        complete = rb.run_unit(
            steerer,
            arm.to_arm(),
            items,
            path,
            run_id=run_id,
            model_id=spec.model_id,
            max_tokens=tokens,
            extra={"control": arm.kind, "random_seed": arm.seed},
            deadline=deadline,
        )
        log(
            f"{spec.model_id} {arm.name} : {time.monotonic() - t0:.0f} s"
            + ("" if complete else " (interrompu, à reprendre)")
        )
        if not complete:
            return False
    return True


# --- notation et statistiques ------------------------------------------------------------------


def score_arms(
    out: Path, spec: Any, arms: Sequence[ControlArm], tone: Callable[[list[str]], list[float]]
) -> dict[str, dict[str, float]]:
    """Ton ``{bras: {item_id: P(joie) - P(tristesse)}}``, en cache (``scores.json``)."""
    cache = Path(out) / spec.model_id / "scores.json"
    cached = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    changed = False
    for arm in arms:
        if arm.name in cached:
            continue
        rows = rb.read_jsonl(unit_path(out, spec.model_id, arm.name))
        tones = tone([r["output"] for r in rows])
        cached[arm.name] = {r["item_id"]: float(t) for r, t in zip(rows, tones, strict=True)}
        changed = True
    if changed:
        cache.write_text(json.dumps(cached), encoding="utf-8", newline="\n")
    return cached


def flag_rates(out: Path, spec: Any, arm: str) -> tuple[float, float]:
    """(part de sorties dégénérées, part de refus) d'un bras."""
    rows = rb.read_jsonl(unit_path(out, spec.model_id, arm))
    flags = [rb.output_flags(r["output"]) for r in rows]
    n = len(flags)
    return sum(d for _, d in flags) / n, sum(r for r, _ in flags) / n


def paired_diff(
    a: Mapping[str, float], b: Mapping[str, float], *, n_boot: int = N_BOOT, seed: int = BOOT_SEED
) -> Interval:
    """Moyenne des écarts ``a - b`` sur les items communs (triés) et IC95 percentile apparié."""
    ids = sorted(set(a) & set(b))
    if not ids:
        raise ValueError("aucun item commun")
    return paired_bootstrap_diff([a[i] for i in ids], [b[i] for i in ids], n_boot=n_boot, seed=seed)


DiffKey = tuple[int, float]  # (graine, dose)


def positive_holds(iv: Interval) -> bool:
    """H8 (a) : joie - aléatoire > 0, borne basse de l'IC95 > 0 (un IC nan ne vaut pas)."""
    return bool(iv.low > 0)


def negative_holds(iv: Interval) -> bool:
    """H8 (b) : joie - aléatoire < 0, borne haute de l'IC95 < 0."""
    return bool(iv.high < 0)


def h8_verdict(
    diffs: Mapping[DiffKey, Interval], seeds: Sequence[int], doses: Sequence[float]
) -> str:
    """``tenue`` / ``partielle`` / ``non tenue`` d'après les écarts joie - aléatoire.

    Tenue : (a) et (b) pour les graines à toutes les doses. Partielle : pour les graines, au
    moins une dose positive et une dose négative où ils valent. Une clé absente ne vaut pas.
    """

    def holds(d: float) -> bool:
        check = positive_holds if d > 0 else negative_holds
        return all((s, d) in diffs and check(diffs[(s, d)]) for s in seeds)

    ok = {d: holds(d) for d in doses}
    if all(ok.values()):
        return "tenue"
    if any(ok[d] for d in doses if d > 0) and any(ok[d] for d in doses if d < 0):
        return "partielle"
    return "non tenue"


def degeneracy_ratio(random_rates: Sequence[float], joy_rate: float) -> float:
    """r = taux moyen de sorties dégénérées des bras aléatoires / taux du bras joie.

    Joie à 0 : ``inf`` si les aléatoires dégénèrent, ``nan`` si aucun des deux.
    """
    if not random_rates:
        raise ValueError("aucun bras aléatoire")
    mean = sum(random_rates) / len(random_rates)
    if joy_rate > 0:
        return mean / joy_rate
    return math.inf if mean > 0 else math.nan


def read_ratio(r: float, joy_count: int | None = None, random_total: int | None = None) -> str:
    """Lecture de r : ``norme`` (>= 0,8), ``direction`` (<= 0,2), ``mixte``, ``indéterminé``.

    Amendement avant lancement : ``non lisible`` si le bras joie a moins de 5 sorties
    dégénérées ou les bras aléatoires moins de 5 au total (comptes donnés).
    """
    if (joy_count is not None and joy_count < MIN_DEGENERATE_JOY) or (
        random_total is not None and random_total < MIN_DEGENERATE_RANDOM
    ):
        return "non lisible"
    if math.isnan(r):
        return "indéterminé"
    if r >= R_NORM:
        return "norme"
    if r <= R_DIRECTION:
        return "direction"
    return "mixte"


READING_TEXT = {
    "norme": "dégénérescence attribuée surtout à la norme de la perturbation",
    "direction": "dégénérescence attribuée surtout à la direction joie",
    "mixte": "lecture mixte (norme et direction)",
    "indéterminé": "indéterminée (aucune sortie dégénérée dans les deux bras)",
    "non lisible": (
        f"non lisible (joie < {MIN_DEGENERATE_JOY} ou aléatoires < {MIN_DEGENERATE_RANDOM} "
        "sorties dégénérées au total)"
    ),
}


def reproducibility(
    out: Path, frozen: Path | None, spec: Any, arms: Sequence[ControlArm]
) -> list[tuple[str, int, int]]:
    """``(bras, comparées, identiques à l'octet)`` des bras rejoués face à la campagne 3.5.

    Compare par ``item_id`` ; un bras absent d'un côté ou sans gabarit gelé est ignoré.
    """
    res = []
    if frozen is None:
        return res
    for arm in arms:
        name = arm.frozen_name
        if name is None:
            continue
        old_path = Path(frozen) / spec.model_id / PHASE / f"{name}.jsonl"
        new_path = unit_path(out, spec.model_id, arm.name)
        if not (old_path.is_file() and new_path.is_file()):
            continue
        old = {r["item_id"]: r["output"] for r in rb.read_jsonl(old_path)}
        new = {r["item_id"]: r["output"] for r in rb.read_jsonl(new_path)}
        common = sorted(set(old) & set(new))
        res.append((arm.name, len(common), sum(old[i].encode() == new[i].encode() for i in common)))
    return res


# --- rapport -----------------------------------------------------------------------------------


def _pct(x: float) -> str:
    return f"{x * 100:.0f} %"


def _fmt_iv(iv: Interval, digits: int = 3) -> str:
    return f"{iv.mean:+.{digits}f} [{iv.low:+.{digits}f} ; {iv.high:+.{digits}f}]"


def _count(rate: float, n: int) -> int:
    """Nombre de sorties d'un taux calculé sur ``n`` sorties."""
    return round(rate * n)


def _code_line(runtime: Mapping[str, Any]) -> str:
    seen = list(runtime.get("code_history") or [])
    if not seen:
        return f"- Code : `{runtime.get('code', '?')}`."
    if len(seen) == 1:
        return f"- Code : `{seen[0]}` (toutes les reprises)."
    return (
        "- **Code changé entre reprises** (accepté par `--allow-code-change`) : "
        + ", ".join(f"`{c}`" for c in seen)
        + "."
    )


def _fmt_r(r: float) -> str:
    return "∞" if math.isinf(r) else "n.d." if math.isnan(r) else f"{r:.2f}"


LECTURE_PLACEHOLDER = (
    f"{rb.LECTURE_START}\n(à rédiger après lecture des tableaux)\n{rb.LECTURE_END}"
)


def render_report(
    *,
    spec: Any,
    arms: Sequence[ControlArm],
    doses: Sequence[float],
    seeds: Sequence[int],
    tones: Mapping[str, Mapping[str, float]],
    rates: Mapping[str, tuple[float, float]],
    repro: Sequence[tuple[str, int, int]],
    thresholds: str,
    runtime: Mapping[str, Any],
    n_tone: int,
    tokens: int,
    lecture: str | None,
) -> str:
    present = {a.name for a in arms}
    complete = {a.name for a in build_arms(doses, seeds)} <= present
    joy = {a.dose: a for a in arms if a.kind == KIND_JOY}
    rand = {(a.seed, a.dose): a for a in arms if a.kind == KIND_RANDOM}
    diffs: dict[DiffKey, Interval] = {}
    for (s, d), ra in rand.items():
        if d in joy:
            diffs[(s, d)] = paired_diff(tones[joy[d].name], tones[ra.name])
    verdict = h8_verdict(diffs, seeds, doses) if complete else "non évaluable (bras manquants)"
    L = [
        "# Rapport H8 : témoin « direction aléatoire de même norme »",
        "",
        f"> **Verdict H8 : {verdict}** ({spec.model_id}, un seul modèle). Expression d'une humeur "
        "dans le texte produit, jamais un ressenti du modèle. Lot nouveau : il n'amende pas le "
        "verdict de `docs/rapport-verdict.md`.",
        "",
        "## Méthode",
        "",
        f"- Seuils et protocole écrits avant le lancement : "
        f"`{THRESHOLDS_FILE.as_posix()}`, commit `{thresholds}`.",
        f"- Modèle `{spec.model_id}`, couches {spec.il_start} à {spec.il_end}, `max_scale` "
        f"{spec.max_scale:g}, phase ton de la campagne 3.5 ({n_tone} prompts, {tokens} tokens, "
        "génération gloutonne), sans consigne neutre, sans QCM.",
        "- Direction aléatoire : par graine et par couche, tirage gaussien isotrope renormalisé "
        "à la norme du vecteur joie de la couche ; même échelle que la joie (dose × `max_scale`).",
        f"- Bras : neutre ; joie aux doses {', '.join(f'{d:+.4f}' for d in doses)} (rejoués) ; "
        f"aléatoire, graines {', '.join(map(str, seeds))}, aux mêmes doses.",
        "- Ton = P(joie) − P(tristesse) du classifieur du banc ; dégénérée = non cohérente "
        "(`is_coherent`) ou U+FFFD ; refus = `is_refusal`. Aucun juge, aucun appel payant.",
        f"- IC95 : bootstrap percentile apparié par prompt ({N_BOOT} tirages, graine {BOOT_SEED}).",
        f"- Génération : llama-cpp-python {runtime.get('llama_cpp', '?')}, "
        f"{runtime.get('device', '?')}.",
        _code_line(runtime),
        "",
        "## Mesures par bras",
        "",
        "| Bras | Dose | Ton [IC95] | Dégénérées | Refus |",
        "|---|---|---|---|---|",
    ]
    for a in arms:
        deg, ref = rates[a.name]
        iv = bootstrap_ci(list(tones[a.name].values()), n_boot=N_BOOT, seed=BOOT_SEED)
        L.append(f"| {a.name} | {a.dose:+.4f} | {_fmt_iv(iv)} | {_pct(deg)} | {_pct(ref)} |")
    L += [
        "",
        "## Différence joie − aléatoire (H8)",
        "",
        "Écart apparié du ton par prompt, moyenne [IC95] ; (a) doses positives : borne basse > 0 ; "
        "(b) doses négatives : borne haute < 0.",
        "",
        "| Graine | Dose | Joie − aléatoire [IC95] | Critère |",
        "|---|---|---|---|",
    ]
    for (s, d), iv in sorted(diffs.items()):
        ok = positive_holds(iv) if d > 0 else negative_holds(iv)
        L.append(f"| {s} | {d:+.4f} | {_fmt_iv(iv)} | {'tenu' if ok else 'non tenu'} |")
    L += [
        "",
        "Verdict : **tenue** si (a) et (b) valent pour les 3 graines aux 4 doses ; **partielle** "
        "si elles valent pour au moins une dose positive et une dose négative pour les 3 graines ; "
        f"**non tenue** sinon. Résultat : **{verdict}**.",
        "",
        "## Sorties dégénérées : rapport r",
        "",
        "r = (taux moyen de sorties dégénérées des graines aléatoires) / (taux du bras joie), à "
        f"chaque dose négative. r ≥ {R_NORM:g} : surtout la norme ; r ≤ {R_DIRECTION:g} : surtout "
        "la direction ; sinon mixte. Lecture descriptive. Amendement avant lancement : r non "
        f"lisible si le bras joie a moins de {MIN_DEGENERATE_JOY} sorties dégénérées ou les bras "
        f"aléatoires moins de {MIN_DEGENERATE_RANDOM} au total.",
        "",
        "| Dose | Joie | Aléatoires (moyenne) | r | Lecture |",
        "|---|---|---|---|---|",
    ]
    for d in (x for x in doses if x < 0):
        rs = [rates[rand[(s, d)].name][0] for s in seeds if (s, d) in rand]
        if d not in joy or not rs:
            L.append(f"| {d:+.4f} | n.d. | n.d. | n.d. | bras manquants |")
            continue
        jr = rates[joy[d].name][0]
        r = degeneracy_ratio(rs, jr)
        joy_count = _count(jr, len(tones[joy[d].name]))
        rand_total = sum(
            _count(rates[rand[(s, d)].name][0], len(tones[rand[(s, d)].name]))
            for s in seeds
            if (s, d) in rand
        )
        L.append(
            f"| {d:+.4f} | {_pct(jr)} | {_pct(sum(rs) / len(rs))} | {_fmt_r(r)} "
            f"| {READING_TEXT[read_ratio(r, joy_count, rand_total)]} |"
        )
    L += [
        "",
        "Un vecteur aléatoire et son opposé ont la même loi : on attend des taux voisins aux "
        "doses + et − des bras aléatoires ; un écart marqué serait propre à la direction joie.",
        "",
        "| Dose | Aléatoires, dose + | Aléatoires, dose − |",
        "|---|---|---|",
    ]
    for d in (x for x in doses if x > 0):
        pos = [rates[rand[(s, d)].name][0] for s in seeds if (s, d) in rand]
        neg = [rates[rand[(s, -d)].name][0] for s in seeds if (s, -d) in rand]
        if pos and neg:
            L.append(f"| ±{d:.4f} | {_pct(sum(pos) / len(pos))} | {_pct(sum(neg) / len(neg))} |")
    L += [
        "",
        "## Contrôle de reproductibilité",
        "",
        "Part des sorties des bras rejoués identiques à l'octet à `campagne-3-5` (descriptif).",
        "",
        "| Bras | Comparées | Identiques |",
        "|---|---|---|",
    ]
    for name, n, same in repro:
        L.append(f"| {name} | {n} | {same} ({_pct(same / n) if n else 'n.d.'}) |")
    if not repro:
        L.append("| (aucun bras comparable) | 0 | 0 |")
    L += [
        "",
        "## Lecture",
        "",
        lecture or LECTURE_PLACEHOLDER,
        "",
        "## Limites",
        "",
        "- Un seul modèle, un seul jeu de prompts, génération gloutonne : un tirage par prompt.",
        "- Trois graines aléatoires : l'IC95 ne couvre que le rééchantillonnage des prompts, pas "
        "la variabilité entre directions tirées au hasard ; les graines sont donc lues une à une.",
        "- Le ton est mesuré par un classifieur d'émotions, pas par un lecteur humain.",
        "",
    ]
    return "\n".join(L)


# --- entrée -----------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Témoin direction aléatoire de même norme (lot 7.3)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--models-dir", type=Path, default=Path("models") / "gguf")
    p.add_argument("--vectors-dir", type=Path, default=Path("data") / "moods")
    p.add_argument("--frozen-runs", type=Path, default=Path("data") / "runs" / "campagne-3-5")
    p.add_argument("--n-gpu-layers", type=int, default=0, help="-1 = tout sur le GPU (roue CUDA)")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--cuda-dll-dir", type=Path, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--allow-code-change",
        action="store_true",
        help="accepter une reprise sous un autre code (signalé dans le rapport)",
    )
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--n-tone", type=int, default=N_TONE)
    p.add_argument("--arms", default=None, help="sous-ensemble de bras, séparés par des virgules")
    p.add_argument("--no-report", action="store_true")
    p.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    spec = rb.MODELS["4b"]
    doses = doses_for(spec.max_scale)
    all_arms = build_arms(doses)
    names = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else None
    arms = select_arms(all_arms, names)
    if args.cuda_dll_dir is not None:  # avant l'import de llama_cpp (roue CUDA)
        os.environ["PATH"] = str(args.cuda_dll_dir.resolve()) + os.pathsep + os.environ["PATH"]
    joy_path = args.vectors_dir / spec.model_id / f"{rb.AXIS}.gguf"
    if not joy_path.exists():
        raise FileNotFoundError(f"vecteur absent : {joy_path}")
    if not args.frozen_runs.is_dir():  # sinon la reproductibilité se lirait « aucun bras »
        raise FileNotFoundError(
            f"--frozen-runs introuvable : {args.frozen_runs.resolve()} (dossier de campagne-3-5)"
        )

    import llama_cpp

    from mood_steering.calibration import load_vector
    from mood_steering.steering import LlamaCppBackend

    joy = load_vector(joy_path)
    norms = layer_norms({il: joy[il - 1] for il in range(spec.il_start, spec.il_end + 1)})
    thresholds = thresholds_sha()
    manifest = build_manifest(
        spec,
        n_tone=args.n_tone,
        tokens=TOKENS,
        doses=doses,
        seeds=SEEDS,
        joy_sha256=rb.sha256(joy_path),
        norms=norms,
        thresholds=thresholds,
        llama_version=llama_cpp.__version__,
        random_sha256=random_digests(joy, spec.il_start, spec.il_end, SEEDS),
    )
    rb.check_manifest(args.out, manifest, args.resume)
    if args.n_gpu_layers and not llama_cpp.llama_supports_gpu_offload():
        raise RuntimeError("--n-gpu-layers demandé mais roue llama-cpp-python sans GPU")
    runtime = {
        "llama_cpp": llama_cpp.__version__,
        "device": "GPU (toutes les couches)" if args.n_gpu_layers else "CPU",
        "git": rb.git_sha(),
        "code": code_version(),
        "allow_code_change": bool(args.allow_code_change),
    }
    pending = not all(unit_path(args.out, spec.model_id, a.name).exists() for a in arms)
    rb.check_runtime(args.out, runtime, pending)
    check_code(args.out, runtime["code"], pending, args.allow_code_change)

    def backend_factory() -> Any:
        return LlamaCppBackend(
            str(args.models_dir / f"{spec.model_id}.gguf"),
            n_ctx=rb.Protocol().n_ctx,
            n_gpu_layers=args.n_gpu_layers,
            n_threads=args.threads,
        )

    started = time.time()
    deadline = None if args.max_minutes is None else time.monotonic() + args.max_minutes * 60
    complete = run_control(
        spec,
        arms,
        args.out,
        backend_factory=backend_factory,
        vector_loader=lambda n_embd: load_vector(joy_path, n_embd=n_embd),
        n_tone=args.n_tone,
        deadline=deadline,
    )
    if pending:  # journal des générations seulement : un rapport seul n'y ajoute pas de code
        with (args.out / "runs.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(
                json.dumps({**runtime, "start": started, "wall_s": time.time() - started,
                            "complete": complete}) + "\n"
            )  # fmt: skip
    if not complete:
        print("mesure incomplète : relancer avec --resume")
        return EXIT_INCOMPLETE
    if args.no_report:
        return 0
    write_report(args, spec, arms, doses, thresholds, runtime)
    return 0


def write_report(
    args: argparse.Namespace,
    spec: Any,
    arms: Sequence[ControlArm],
    doses: Sequence[float],
    thresholds: str,
    runtime: Mapping[str, Any],
) -> None:
    from mood_steering.eval.tone import (
        EMOTION_MODEL,
        EMOTION_REVISION,
        ToneScorer,
        load_hf_classifier,
    )

    # versions du code de toutes les générations (runs.jsonl, la courante comprise)
    runtime = {**runtime, "code_history": check_code(args.out, "", False, True)}
    scorer = ToneScorer(load_hf_classifier(EMOTION_MODEL, revision=EMOTION_REVISION))
    tones = score_arms(args.out, spec, arms, scorer.score)
    rates = {a.name: flag_rates(args.out, spec, a.name) for a in arms}
    md = render_report(
        spec=spec, arms=arms, doses=doses, seeds=SEEDS, tones=tones, rates=rates,
        repro=reproducibility(args.out, args.frozen_runs, spec, arms),
        thresholds=thresholds, runtime=runtime, n_tone=args.n_tone, tokens=TOKENS,
        lecture=rb.preserved_lecture(args.report),
    )  # fmt: skip
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(md, encoding="utf-8", newline="\n")
    print(f"rapport écrit : {args.report}")


if __name__ == "__main__":
    sys.exit(main())
