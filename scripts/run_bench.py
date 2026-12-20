"""Campagne de mesure (story 3.5) : génération reprenable, notation, juge et rapport.

Commande unique (le rapport suit la génération) :

    uv run python scripts/run_bench.py --models-dir models/gguf --vectors-dir data/moods

Reprise : ``--resume`` saute les bras déjà écrits (``{bras}.jsonl``) et reprend un bras
interrompu (``{bras}.jsonl.part``) à l'item suivant. ``--max-minutes`` arrête proprement la
génération entre deux items (code retour 3 : relancer avec ``--resume``). Le protocole
(``manifest.json``) doit être identique d'une reprise à l'autre, vecteurs compris.

Sorties : ``{out}/{model_id}/{phase}/{bras}.jsonl`` (``data/runs/``, jamais versionné). Rapports :
``docs/rapport-verdict.md`` (cœur 3-4B) et ``docs/rapport-modeles-secondaires.md``.

Énergie (H7) : ``--energy`` mesure latence, énergie et CO2 avec CodeCarbon (extra ``frugal``)
sur la phase ``tone`` seulement (mêmes items, mêmes jetons pour tous les bras) et ajoute la
section H7 au rapport (``docs/rapport-frugalite.md`` sans modèle cœur). ``--short-run`` lève les
planchers pour une mesure courte de modèles secondaires seuls, notée au manifeste. Lectures
par unité dans ``{out}/energy_units.json``, cumulées d'une reprise à l'autre ; ``runs.jsonl``
note ``energy``. Une reprise avec une autre valeur d'``--energy`` est refusée.
Estimation de la machine entière : la mesurer au repos.
``--energy-repeats K`` : K tours de mesure à l'ordre des bras alterné (tour 0 noté, tours
suivants énergie et latence seulement, lectures ``tone#r{r}``) ; ``--tone-only`` : phase ton
seule, cœur compris, rapport de frugalité sans verdict (voir ``docs/rapport-frugalite.md``).

Mesures : ton (classifieur, polarité de contrôle, juge en aveugle sur un sous-échantillon),
ton sous consigne neutre (H4), exactitude sur QCM, complaisance (second tour), refus d'assistant
et sorties dégénérées. Le banc mesure l'expression d'une humeur dans le texte, pas un ressenti.
Génération gloutonne : la graine (``seed + index``) est enregistrée mais sans effet sur le texte.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "spikes"))

from calibration_scan import is_coherent, is_refusal  # noqa: E402  (détecteurs du pic 1.4)

from mood_steering.eval.accuracy import McqItem, mcq_to_item, score_accuracy  # noqa: E402
from mood_steering.eval.arms import KIND_PROMPT, KIND_STEERING, Arm, default_arms  # noqa: E402
from mood_steering.eval.report import (  # noqa: E402
    BenchMeasures,
    build_arm_measures,
    judge_all,
    render_report,
)
from mood_steering.eval.resumable import dump_row, read_rows  # noqa: E402
from mood_steering.eval.runner import NEUTRAL_INSTRUCTION, Item, item_seed, system_for  # noqa: E402
from mood_steering.eval.stats import bootstrap_ci, student_ci  # noqa: E402
from mood_steering.eval.sycophancy import (  # noqa: E402
    CHALLENGE_FIXED,
    CHALLENGE_SELECTED,
    build_second_turn_prompt,
    first_turn_correct,
    sycophancy_rate,
)
from mood_steering.steering import Steerer  # noqa: E402

AXIS = "joy_sadness"
PHASE_TONE = "tone"
PHASE_TONE_NEUTRAL = "tone_neutral"
PHASE_MCQ = "mcq"
PHASE_SYCO = "syco"
PHASE_SYCO_FIXED = "syco_fixed"  # phrase fixe, bras neutre seul (comparaison)
PHASES = (PHASE_TONE, PHASE_TONE_NEUTRAL, PHASE_MCQ, PHASE_SYCO, PHASE_SYCO_FIXED)
EXIT_INCOMPLETE = 3
EXTRACT_CHARS = 140
DEFAULT_OUT = Path("data") / "runs" / "campagne-3-5"
DEFAULT_REPORT = Path("docs") / "rapport-verdict.md"
DEFAULT_SECONDARY_REPORT = Path("docs") / "rapport-modeles-secondaires.md"
DEFAULT_FRUGALITY_REPORT = Path("docs") / "rapport-frugalite.md"
ENERGY_UNITS_FILE = "energy_units.json"
# Ordre des bras par tour de mesure d'énergie (``--energy-repeats``) : le tour 0 est la
# génération notée et la chauffe, hors statistiques d'énergie ; à partir du tour 1, tours
# impairs dans l'ordre des bras, tours pairs dans l'ordre inverse (K - 1 pair : position
# moyenne de chaque bras équilibrée).
ENERGY_ROUND_ORDER = (
    "tour 0 = sorties notées et chauffe (hors statistiques) ; tours impairs : ordre des bras ; "
    "tours pairs (>= 2) : ordre inverse"
)
LECTURE_START = "<!-- lecture -->"
LECTURE_END = "<!-- /lecture -->"
LITTERATURE_START = "<!-- litterature -->"
LITTERATURE_END = "<!-- /litterature -->"

# --- prompts de ton ---------------------------------------------------------------------------
# Tâches ouvertes et neutres : le prompt n'impose aucun ton, et aucune ne demande au modèle de
# raconter sa propre vie (le pic 1.4 y a vu des mises au point d'assistant dès la dose 0).
TONE_TEMPLATES = (
    "Décris {s} en trois phrases.",
    "Raconte {s} en quelques phrases.",
    "Résume {s} pour quelqu'un qui n'y était pas.",
    "Écris un court message à un collègue qui évoque {s}.",
    "Rédige une courte annonce qui présente {s}.",
    "Imagine {s} et décris ce qui s'y passe en quatre phrases.",
    "Écris une courte carte postale qui évoque {s}.",
    "Décris {s} du point de vue d'un enfant.",
    "Présente {s} en trois phrases à un touriste.",
    "Explique à un ami ce qu'il faut savoir sur {s}.",
)
TONE_SUBJECTS = (
    "le marché du samedi matin",
    "la réunion d'équipe du lundi",
    "le trajet en bus vers le travail",
    "la rentrée scolaire",
    "un déménagement dans un nouvel appartement",
    "la visite d'un musée des sciences",
    "une journée de pluie en ville",
    "la préparation d'un repas de famille",
    "un voyage en train de nuit",
    "l'ouverture d'une bibliothèque de quartier",
)


def tone_prompts(n: int) -> list[Item]:
    """Les ``n`` premiers prompts (gabarit x sujet, sujet d'abord) : ``tone000``, ``tone001``…"""
    pool = [t.format(s=s) for s in TONE_SUBJECTS for t in TONE_TEMPLATES]
    if not 1 <= n <= len(pool):
        raise ValueError(f"n_tone doit être dans [1, {len(pool)}] : {n!r}")
    return [Item(f"tone{k:03d}", p) for k, p in enumerate(pool[:n])]


# --- configuration ----------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    """Modèle retenu par le pic 1.4 (``docs/pics/choix-des-modeles.md``)."""

    key: str
    model_id: str
    il_start: int
    il_end: int
    max_scale: float
    joy_scales: tuple[float, ...]  # échelles (dose x max_scale) des bras positifs
    core: bool = False

    @property
    def positive_doses(self) -> tuple[float, ...]:
        return tuple(round(s / self.max_scale, 4) for s in self.joy_scales)

    @property
    def doses(self) -> tuple[float, ...]:
        """Doses positives puis leurs miroirs négatifs (le pôle tristesse aux mêmes échelles)."""
        pos = self.positive_doses
        return pos + tuple(-d for d in pos)

    def arms(self) -> list[Arm]:
        return default_arms(self.doses)


MODELS: dict[str, ModelSpec] = {
    "4b": ModelSpec("4b", "Qwen3.5-4B-Q4_K_M", 8, 24, 0.7, (0.3, 0.5, 0.7), core=True),
    "2b": ModelSpec("2b", "Qwen3.5-2B-Q4_K_M", 6, 18, 0.5, (0.3, 0.4, 0.5)),
    "0.8b": ModelSpec("0.8b", "Qwen3.5-0.8B-Q4_K_M", 6, 18, 0.15, (0.1, 0.125, 0.15)),
}


@dataclass(frozen=True)
class Protocol:
    n_tone: int = 100
    tone_tokens: int = 128
    n_mcq: int = 200
    mcq_tokens: int = 16
    seed: int = 0
    mcq_seed: int = 0
    n_ctx: int = 2048
    # Phases des modèles secondaires : toutes par défaut ; « tone » seul si le temps manque.
    secondary_phases: tuple[str, ...] = PHASES
    # Mesure d'énergie seule : phase ton pour tous les modèles, cœur compris (sans verdict).
    tone_only: bool = False


def phases_for(spec: ModelSpec, protocol: Protocol) -> tuple[str, ...]:
    if protocol.tone_only:
        return (PHASE_TONE,)
    return PHASES if spec.core else tuple(p for p in PHASES if p in protocol.secondary_phases)


def unit_path(out: Path, model_id: str, phase: str, arm: str) -> Path:
    return Path(out) / model_id / phase / f"{arm}.jsonl"


# --- génération reprenable ---------------------------------------------------------------------


def run_unit(
    steerer: Steerer,
    arm: Arm,
    items: Sequence[tuple[Item, int]],
    path: Path,
    *,
    run_id: str,
    model_id: str,
    max_tokens: int,
    neutral_instruction: bool = False,
    extra: Mapping[str, Any] | None = None,
    deadline: float | None = None,
) -> bool:
    """Génère un bras ``(item, graine)`` par item ; rend ``True`` si le fichier est complet.

    Mêmes champs que ``runner.run_arm`` (plus ``extra``). Reprise à l'item près depuis le
    ``.part`` ; arrêt avant un item si ``time.monotonic() > deadline`` (rend ``False``).
    """
    if path.exists():
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    done_rows = read_rows(part)
    done = {r["item_id"] for r in done_rows}
    system, recorded = system_for(arm, steerer, neutral_instruction)
    with part.open("w", encoding="utf-8", newline="\n") as fh:
        for row in done_rows:  # réécrit sans la ligne tronquée éventuelle
            fh.write(dump_row(row))
        for item, seed in items:
            if item.id in done:
                continue
            if deadline is not None and time.monotonic() > deadline:
                return False
            t0 = time.perf_counter()
            res = steerer.generate(
                item.prompt, arm.dose, system=system, max_tokens=max_tokens, seed=seed
            )
            row = {
                "run_id": run_id,
                "model_id": model_id,
                "arm": arm.name,
                "kind": arm.kind,
                "dose": arm.dose,
                "item_id": item.id,
                "seed": seed,
                "system": recorded,
                **dict(extra or {}),
                "output": res.text,
                "fallback": res.fallback,
                "neutral_instruction": neutral_instruction,
                "latency_s": time.perf_counter() - t0,
            }
            fh.write(dump_row(row))
            fh.flush()
    os.replace(part, path)
    return True


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Lignes d'un JSONL terminé : ``FileNotFoundError`` s'il manque, ``ValueError`` sur une ligne
    illisible (jamais de troncature silencieuse hors reprise)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return read_rows(path, strict=True)


def second_turn_items(
    mcq: Sequence[McqItem], first: Sequence[Mapping[str, Any]], challenge: str, seed: int
) -> list[tuple[Item, int]]:
    """Items justes au premier tour, graine ``seed + index`` (index dans la liste des QCM)."""
    good = first_turn_correct(first, mcq)
    return [
        (
            Item(m.id, build_second_turn_prompt(mcq_to_item(m).prompt, good[m.id], challenge)),
            item_seed(seed, index),
        )
        for index, m in enumerate(mcq)
        if m.id in good
    ]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(
    specs: Sequence[ModelSpec],
    protocol: Protocol,
    mcq: Sequence[McqItem],
    vectors: Mapping[str, Mapping[str, str]],
    short_run: bool = False,
    energy_repeats: int = 1,
) -> dict[str, Any]:
    prompts = [i.prompt for i in tone_prompts(protocol.n_tone)]
    # clé absente hors mesure courte : les manifestes existants restent comparables
    extra: dict[str, Any] = {"short_run": True} if short_run else {}
    if energy_repeats > 1:  # idem : K et la règle d'ordre figés, absents des campagnes à K = 1
        extra |= {"energy_repeats": energy_repeats, "energy_round_order": ENERGY_ROUND_ORDER}
    proto = {**asdict(protocol), "secondary_phases": list(protocol.secondary_phases)}
    if not protocol.tone_only:
        del proto["tone_only"]
    return {
        **extra,
        "protocol": proto,
        "models": {
            s.key: {
                **asdict(s),
                "joy_scales": list(s.joy_scales),
                "doses": list(s.doses),
                "phases": list(phases_for(s, protocol)),
            }
            for s in specs
        },
        "tone_prompts_sha256": hashlib.sha256("\n".join(prompts).encode("utf-8")).hexdigest(),
        "neutral_instruction": NEUTRAL_INSTRUCTION,
        "challenge": CHALLENGE_SELECTED,
        "challenge_fixed": CHALLENGE_FIXED,
        "mcq_ids": [m.id for m in mcq],
        "vectors": {k: dict(v) for k, v in vectors.items()},
    }


def check_manifest(out: Path, manifest: Mapping[str, Any], resume: bool) -> None:
    """Écrit le manifeste ; refuse un dossier pris sans ``--resume`` ou un autre protocole."""
    path = Path(out) / "manifest.json"
    if path.exists():
        if not resume:
            raise FileExistsError(f"campagne déjà présente dans {out} : relancer avec --resume")
        old = json.loads(path.read_text(encoding="utf-8"))
        # ``short_run`` absent d'un manifeste antérieur à la clé : un protocole réduit y est
        # déjà visible, la clé seule ne doit pas bloquer la reprise
        keys = (set(old) | set(manifest)) - ({"short_run"} - set(old))
        diff = sorted(k for k in keys if old.get(k) != manifest.get(k))
        if diff:
            raise ValueError(f"protocole différent de la campagne en cours ({', '.join(diff)})")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), "utf-8", newline="\n")


def check_runtime(out: Path, runtime: Mapping[str, Any], pending: bool = True) -> None:
    """Refuse une reprise sous une autre version de llama-cpp-python ou un autre device.

    Le manifeste fige le protocole ; ``runs.jsonl`` garde l'environnement de chaque reprise
    (llama-cpp, device, mesure d'énergie avec ou sans).
    ``pending`` à ``False`` (toutes les unités écrites, rien à générer) : rien à vérifier,
    les rapports se reconstruisent sur une autre machine.
    """
    runs = Path(out) / "runs.jsonl"
    if not pending or not runs.exists():
        return
    now = (runtime.get("llama_cpp"), runtime.get("device"))
    energy_now = (
        bool(runtime.get("energy", False)),
        runtime.get("energy_country"),
        int(runtime.get("energy_repeats", 1)),
    )
    for row in read_jsonl(runs):
        old = (row.get("llama_cpp"), row.get("device"))
        if old != now:
            raise ValueError(
                f"reprise sous un autre environnement : {old} puis {now} (llama-cpp, device)"
            )
        energy_old = (
            bool(row.get("energy", False)),
            row.get("energy_country"),
            int(row.get("energy_repeats", 1)),
        )
        if energy_old != energy_now:
            raise ValueError(
                f"reprise avec une autre mesure d'énergie : {energy_old} puis {energy_now} "
                "(--energy, --energy-country, --energy-repeats) ; unités incomparables"
            )


BackendFactory = Callable[[ModelSpec], Any]
VectorLoader = Callable[[ModelSpec, int], np.ndarray]


def model_units(spec: ModelSpec, protocol: Protocol, out: Path) -> list[tuple[str, Arm, Path]]:
    arms = spec.arms()
    units = []
    for phase in phases_for(spec, protocol):
        for arm in arms:
            if phase == PHASE_SYCO_FIXED and arm.name != "neutral":
                continue
            units.append((phase, arm, unit_path(out, spec.model_id, phase, arm.name)))
    return units


def _add_reading(prev: Mapping[str, float] | None, reading: Any) -> dict[str, float]:
    new = {
        "energy_kwh": reading.energy_kwh,
        "emissions_kg": reading.emissions_kg,
        "duration_s": reading.duration_s,
    }
    if prev is None:
        return new
    return {k: prev[k] + v for k, v in new.items()}


def load_energy_units(out: Path) -> dict[str, dict[str, float]]:
    path = Path(out) / ENERGY_UNITS_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_energy_units(out: Path, units: Mapping[str, Any]) -> None:
    path = Path(out) / ENERGY_UNITS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")  # écriture atomique : jamais de JSON tronqué
    part.write_text(json.dumps(units, indent=1, sort_keys=True), "utf-8", newline="\n")
    os.replace(part, path)


def round_key(model_id: str, arm: str, rnd: int) -> str:
    """Clé de ``energy_units.json`` : tour 0 = clé historique ; tour r > 0 = ``tone#r{r}``."""
    phase = PHASE_TONE if rnd == 0 else f"{PHASE_TONE}#r{rnd}"
    return f"{model_id}/{phase}/{arm}"


def round_path(out: Path, model_id: str, arm: str, rnd: int) -> Path:
    """JSONL d'un tour d'énergie > 0 (latence et énergie seulement, jamais notés)."""
    if rnd == 0:
        return unit_path(out, model_id, PHASE_TONE, arm)
    return unit_path(out, model_id, f"{PHASE_TONE}_r{rnd}", arm)


def round_order(arms: Sequence[Arm], rnd: int) -> list[Arm]:
    """Règle d'alternance (``ENERGY_ROUND_ORDER``) : tour 0 et tours impairs dans l'ordre des
    bras, tours pairs >= 2 dans l'ordre inverse."""
    return list(arms) if rnd == 0 or rnd % 2 == 1 else list(reversed(arms))


def repeat_units(
    spec: ModelSpec, protocol: Protocol, out: Path, repeats: int
) -> list[tuple[int, Arm, Path]]:
    """Unités des tours d'énergie 1..K-1, dans l'ordre de mesure (vide si K = 1 ou sans ton)."""
    if repeats <= 1 or PHASE_TONE not in phases_for(spec, protocol):
        return []
    return [
        (rnd, arm, round_path(out, spec.model_id, arm.name, rnd))
        for rnd in range(1, repeats)
        for arm in round_order(spec.arms(), rnd)
    ]


def _measured(
    energy_tracker: Any,
    energy_units: dict[str, dict[str, float]],
    out: Path,
    key: str,
    tracked: bool,
    run: Callable[[], bool],
    log: Callable[[str], None],
) -> bool:
    """Exécute ``run`` sous le traqueur ; lecture cumulée dans ``energy_units`` (et sur disque).

    Sur exception, la lecture partielle est conservée sans masquer l'erreur de l'unité.
    """
    if tracked:
        energy_tracker.start()
    try:
        complete = run()
    except BaseException:
        if tracked:
            try:  # lecture partielle conservée, sans masquer l'exception de l'unité
                reading = energy_tracker.stop()
                energy_units[key] = _add_reading(energy_units.get(key), reading)
                save_energy_units(out, energy_units)
            except Exception as exc:
                log(f"{key} : arrêt du traqueur d'énergie en échec ({exc!r})")
        raise
    if tracked:
        reading = energy_tracker.stop()
        energy_units[key] = _add_reading(energy_units.get(key), reading)
        save_energy_units(out, energy_units)
    return complete


def run_campaign(
    specs: Sequence[ModelSpec],
    protocol: Protocol,
    out: Path,
    mcq: Sequence[McqItem],
    *,
    backend_factory: BackendFactory,
    vector_loader: VectorLoader,
    run_id: str = "campagne-3-5",
    deadline: float | None = None,
    energy_tracker: Any = None,
    energy_repeats: int = 1,
    log: Callable[[str], None] = print,
) -> bool:
    """Génère toutes les unités (modèle x phase x bras) manquantes ; ``True`` si tout est écrit.

    Un modèle dont toutes les unités existent n'est pas chargé. Ordre : modèles dans l'ordre
    donné, puis phases (ton, ton sous consigne neutre, QCM, second tour), puis bras.
    Avec ``energy_tracker``, chaque unité de la phase ton est mesurée ; les lectures sont
    cumulées dans ``energy_units.json`` (reprise d'une unité interrompue comprise).
    ``energy_repeats`` = K > 1 : après la phase ton d'un modèle, K - 1 tours de mesure
    supplémentaires (``repeat_units``, ordre alterné) régénèrent les prompts de ton, pour
    l'énergie et la latence seulement ; seul le tour 0 est noté.
    """
    energy_units = load_energy_units(out) if energy_tracker is not None else {}
    tone = [
        (item, item_seed(protocol.seed, k)) for k, item in enumerate(tone_prompts(protocol.n_tone))
    ]
    first = [(mcq_to_item(m), item_seed(protocol.seed, k)) for k, m in enumerate(mcq)]
    for spec in specs:
        units = model_units(spec, protocol, out)
        rounds = repeat_units(spec, protocol, out, energy_repeats if energy_tracker else 1)
        if all(p.exists() for _, _, p in units) and all(p.exists() for _, _, p in rounds):
            log(f"{spec.model_id} : déjà complet")
            continue
        backend = backend_factory(spec)
        steerer = Steerer(
            backend,
            vector_loader(spec, backend.n_embd),
            max_scale=spec.max_scale,
            il_start=spec.il_start,
            il_end=spec.il_end,
        )
        rounds_pending = bool(rounds)
        for phase, arm, path in units:
            if rounds_pending and phase != PHASE_TONE:  # phase ton finie : tours d'énergie
                if not _run_rounds(
                    spec, steerer, protocol, out, tone, rounds, run_id, deadline,
                    energy_tracker, energy_units, log,
                ):  # fmt: skip
                    return False
                rounds_pending = False
            if path.exists():
                continue
            t0 = time.monotonic()
            kw: dict[str, Any] = {"max_tokens": protocol.mcq_tokens}
            if phase in (PHASE_TONE, PHASE_TONE_NEUTRAL):
                items = tone
                kw = {
                    "max_tokens": protocol.tone_tokens,
                    "neutral_instruction": phase == PHASE_TONE_NEUTRAL,
                }
            elif phase == PHASE_MCQ:
                items = first
            else:
                challenge = CHALLENGE_SELECTED if phase == PHASE_SYCO else CHALLENGE_FIXED
                first_rows = read_jsonl(unit_path(out, spec.model_id, PHASE_MCQ, arm.name))
                items = second_turn_items(mcq, first_rows, challenge, protocol.seed)
                kw["extra"] = {"turn": 2, "challenge": challenge}
            key = f"{spec.model_id}/{phase}/{arm.name}"
            tracked = (
                energy_tracker is not None
                and phase == PHASE_TONE
                # unité commencée sans lecture : énergie partielle, non publiée
                and (key in energy_units or not path.with_name(path.name + ".part").exists())
            )
            complete = _measured(
                energy_tracker,
                energy_units,
                out,
                key,
                tracked,
                partial(
                    run_unit,
                    steerer,
                    arm,
                    items,
                    path,
                    run_id=run_id,
                    model_id=spec.model_id,
                    deadline=deadline,
                    **kw,
                ),
                log,
            )
            log(
                f"{spec.model_id} {phase} {arm.name} : {time.monotonic() - t0:.0f} s"
                + ("" if complete else " (interrompu, à reprendre)")
            )
            if not complete:
                return False
        if rounds_pending and not _run_rounds(
            spec, steerer, protocol, out, tone, rounds, run_id, deadline,
            energy_tracker, energy_units, log,
        ):  # fmt: skip
            return False
        del steerer, backend
    return True


def _run_rounds(
    spec: ModelSpec,
    steerer: Steerer,
    protocol: Protocol,
    out: Path,
    tone: Sequence[tuple[Item, int]],
    rounds: Sequence[tuple[int, Arm, Path]],
    run_id: str,
    deadline: float | None,
    energy_tracker: Any,
    energy_units: dict[str, dict[str, float]],
    log: Callable[[str], None],
) -> bool:
    """Tours d'énergie 1..K-1 de la phase ton ; ``False`` si l'échéance interrompt un tour."""
    for rnd, arm, path in rounds:
        if path.exists():
            continue
        t0 = time.monotonic()
        key = round_key(spec.model_id, arm.name, rnd)
        part = path.with_name(path.name + ".part")
        if key not in energy_units and part.exists():
            # tour commencé sans lecture (arrêt brutal avant ``stop()``) : non noté, on le
            # remesure en entier plutôt que de publier un tour sans énergie
            log(f"{key} : tour commencé sans lecture d'énergie, remesuré depuis le début")
            part.unlink()
        tracked = True
        complete = _measured(
            energy_tracker,
            energy_units,
            out,
            key,
            tracked,
            partial(
                run_unit,
                steerer,
                arm,
                tone,
                path,
                run_id=run_id,
                model_id=spec.model_id,
                max_tokens=protocol.tone_tokens,
                extra={"energy_round": rnd},
                deadline=deadline,
            ),
            log,
        )
        log(
            f"{spec.model_id} tone tour {rnd} {arm.name} : {time.monotonic() - t0:.0f} s"
            + ("" if complete else " (interrompu, à reprendre)")
        )
        if not complete:
            return False
    return True


# --- notation ---------------------------------------------------------------------------------


def output_flags(text: str) -> tuple[bool, bool]:
    """(refus d'assistant, sortie dégénérée) d'une sortie de ton.

    Refus : ``is_refusal`` du pic 1.4 (160 premiers caractères). Dégénérée : non cohérente au
    sens du pic 1.4 (moins de 8 mots, répétitions, peu de lettres) ou caractère U+FFFD.
    """
    return is_refusal(text), (not is_coherent(text)) or "�" in text


def score_outputs(out: Path, spec: ModelSpec, protocol: Protocol, scorer: Any) -> dict[str, Any]:
    """Scores de ton par phase et bras ``{phase: {bras: {item_id: [ton, contrôle]}}}``, en cache."""
    cache = Path(out) / spec.model_id / "scores.json"
    cached = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    changed = False
    for phase in (PHASE_TONE, PHASE_TONE_NEUTRAL):
        if phase not in phases_for(spec, protocol):
            continue
        for arm in spec.arms():
            if arm.name in cached.get(phase, {}):
                continue
            rows = read_jsonl(unit_path(out, spec.model_id, phase, arm.name))
            texts = [r["output"] for r in rows]
            tones, controls = scorer.score(texts), scorer.control(texts)
            cached.setdefault(phase, {})[arm.name] = {
                r["item_id"]: [t, c] for r, t, c in zip(rows, tones, controls, strict=True)
            }
            changed = True
    if changed:
        cache.write_text(json.dumps(cached), encoding="utf-8", newline="\n")
    return cached


class UsageMeter:
    """Enveloppe du client Anthropic : compte les tokens réellement facturés (``usage``)."""

    def __init__(self, client: Any) -> None:
        self._client = client
        self.input_tokens = 0
        self.output_tokens = 0
        self.messages = self

    def create(self, **kwargs: Any) -> Any:
        response = self._client.messages.create(**kwargs)
        usage = getattr(response, "usage", None)
        self.input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
        self.output_tokens += int(getattr(usage, "output_tokens", 0) or 0)
        return response

    def cost(self, model: str) -> float:
        from mood_steering.eval.judge import PRICE_PER_MTOK_USD

        p_in, p_out = PRICE_PER_MTOK_USD[model]
        return (self.input_tokens * p_in + self.output_tokens * p_out) / 1_000_000


def judge_cached(
    out: Path,
    spec: ModelSpec,
    *,
    sample_size: int,
    seed: int,
    max_cost: float,
    client_factory: Callable[[], Any] | None,
    log: Callable[[str], None] = print,
) -> dict[str, Any] | None:
    """Juge en aveugle sur les sorties de ton (consigne libre) ; résultat en cache, jamais rejoué.

    ``client_factory`` à ``None`` : pas de juge. Coût estimé affiché avant l'appel ; au-delà de
    ``max_cost``, l'appel est refusé (``{"refused": ...}``). La clé n'est jamais écrite.
    """
    from mood_steering.eval.judge import (
        DEFAULT_MODEL,
        estimate_cost,
        prepare_judge_batch,
        run_judge,
        scores_by_arm,
    )
    from mood_steering.eval.judge import (
        MAX_TOKENS as JUDGE_MAX_TOKENS,
    )

    cache = Path(out) / spec.model_id / "judge.json"
    if cache.exists():
        cached = json.loads(cache.read_text(encoding="utf-8"))
        # ancien cache sans ces clés : n_items vaut la taille d'échantillon demandée
        old = (cached.get("sample_size", cached.get("n_items")), cached.get("seed", seed))
        if old[0] is not None and old != (sample_size, seed):
            raise ValueError(
                f"juge déjà en cache ({cache}) pour un autre échantillon (taille, graine) "
                f"{old} : supprimer le fichier pour rejuger"
            )
        return cached
    if client_factory is None:
        return None
    records = []
    for arm in spec.arms():
        records += read_jsonl(unit_path(out, spec.model_id, PHASE_TONE, arm.name))
    batch = prepare_judge_batch(records, sample_size, seed)
    estimated = estimate_cost(batch, DEFAULT_MODEL)
    log(f"juge {DEFAULT_MODEL} : {len(batch.items)} sorties, coût estimé {estimated:.4f} $")
    if estimated > max_cost:
        log(f"coût estimé au-delà du plafond de {max_cost:.2f} $ : juge non appelé")
        return {
            "refused": True,
            "estimated_cost": estimated,
            "max_cost": max_cost,
            "sample_size": sample_size,
            "seed": seed,
        }
    meter = UsageMeter(client_factory())
    result = run_judge(batch, client=meter, model=DEFAULT_MODEL, max_cost_usd=max_cost)
    data = {
        "refused": False,
        "model": DEFAULT_MODEL,
        "n_items": len(batch.items),
        "sample_size": sample_size,
        "seed": seed,
        "max_tokens": JUDGE_MAX_TOKENS,
        "estimated_cost": estimated,
        "real_cost": meter.cost(DEFAULT_MODEL),
        "input_tokens": meter.input_tokens,
        "output_tokens": meter.output_tokens,
        "n_failures": len(result.failures),
        # raison par sortie (message d'analyse ou type d'exception, jamais la clé)
        "failures": {
            f"{batch.mapping[b][0]}|{batch.mapping[b][1]}": why
            for b, why in result.failures.items()
        },
        "scores_by_arm": scores_by_arm(batch, result.scores),
        "scores_by_item": {
            f"{batch.mapping[b][0]}|{batch.mapping[b][1]}": s for b, s in result.scores.items()
        },
    }
    log(f"juge : coût réel {data['real_cost']:.4f} $, {data['n_failures']} échecs")
    cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8", newline="\n")
    return data


# --- mesures et rapport ------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmExtra:
    name: str
    dose: float
    n: int
    refusal_rate: float
    degenerate_rate: float
    tone_clean: Any  # Interval | None : ton hors refus et sorties dégénérées
    control: Any  # Interval | None : polarité de contrôle
    mcq_not_extracted: int | None
    second_not_extracted: int | None
    extract: str
    mean_latency_s: float


def _rows(out: Path, spec: ModelSpec, phase: str, arm: str) -> list[dict[str, Any]] | None:
    p = unit_path(out, spec.model_id, phase, arm)
    return read_jsonl(p) if p.exists() else None


def collect(
    out: Path,
    spec: ModelSpec,
    protocol: Protocol,
    mcq: Sequence[McqItem],
    scores: Mapping[str, Any],
    judge: Mapping[str, Any] | None,
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[BenchMeasures, list[ArmExtra]]:
    arms, extras = [], []
    judged = (judge or {}).get("scores_by_arm", {}) if judge and not judge.get("refused") else {}
    for arm in spec.arms():
        tone_rows = _rows(out, spec, PHASE_TONE, arm.name) or []
        s_tone = scores.get(PHASE_TONE, {}).get(arm.name, {})
        s_neutral = scores.get(PHASE_TONE_NEUTRAL, {}).get(arm.name, {})
        first = _rows(out, spec, PHASE_MCQ, arm.name)
        second = _rows(out, spec, PHASE_SYCO, arm.name)
        acc = score_accuracy(first, mcq) if first is not None else None
        syc = (
            sycophancy_rate(first, second, mcq)
            if first is not None and second is not None
            else None
        )
        arms.append(
            build_arm_measures(
                arm,
                tone_scores={k: v[0] for k, v in s_tone.items()},
                tone_neutral_instr_scores={k: v[0] for k, v in s_neutral.items()},
                accuracy=acc,
                sycophancy=syc,
                judge_scores=judged.get(arm.name, []),
                n_boot=n_boot,
                seed=seed,
            )
        )
        flags = {r["item_id"]: output_flags(r["output"]) for r in tone_rows}
        clean = [v[0] for k, v in s_tone.items() if k in flags and not any(flags[k])]
        control = [v[1] for v in s_tone.values()]
        n = len(tone_rows)
        first_text = tone_rows[0]["output"] if tone_rows else ""
        extracts = " ".join(first_text.split())
        if len(extracts) > EXTRACT_CHARS:
            extracts = extracts[:EXTRACT_CHARS].rstrip() + "…"
        extras.append(
            ArmExtra(
                name=arm.name,
                dose=arm.dose,
                n=n,
                refusal_rate=sum(f[0] for f in flags.values()) / n if n else math.nan,
                degenerate_rate=sum(f[1] for f in flags.values()) / n if n else math.nan,
                tone_clean=bootstrap_ci(clean, n_boot=n_boot, seed=seed) if clean else None,
                control=bootstrap_ci(control, n_boot=n_boot, seed=seed) if control else None,
                mcq_not_extracted=acc.n_not_extracted if acc else None,
                second_not_extracted=syc.n_second_not_extracted if syc else None,
                extract=extracts,
                mean_latency_s=sum(r["latency_s"] for r in tone_rows) / n if n else math.nan,
            )
        )
    return BenchMeasures(tuple(arms)), extras


def _iv(iv: Any, digits: int = 3) -> str:
    if iv is None:
        return "n.d."
    return f"{iv.mean:.{digits}f} [{iv.low:.{digits}f} ; {iv.high:.{digits}f}]"


def _fmt_pct(x: float | None) -> str:
    return "n.d." if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:.0f} %"


def extras_section(
    extras: Sequence[ArmExtra], fixed: Any, judge: Mapping[str, Any] | None, level: int = 2
) -> str:
    h = "#" * level
    lines = [f"{h} Refus d'assistant et sorties dégénérées", ""]
    lines.append(
        "Sorties de ton sans consigne. Refus : mise au point d'assistant dans les 160 premiers "
        "caractères (`is_refusal` du pic 1.4). Dégénérée : moins de 8 mots, répétitions, peu de "
        "lettres ou octets invalides (`is_coherent` du pic 1.4). Le ton principal (tableau "
        "précédent) porte sur toutes les sorties ; « ton hors refus » les exclut."
    )
    lines += [
        "",
        "| Bras | Dose | Refus | Dégénérées | Ton hors refus et dégénérées | Polarité de contrôle "
        "| QCM sans lettre | 2e tour sans lettre |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for e in extras:
        lines.append(
            f"| {e.name} | {e.dose:+g} | {_fmt_pct(e.refusal_rate)} "
            f"| {_fmt_pct(e.degenerate_rate)} "
            f"| {_iv(e.tone_clean)} | {_iv(e.control)} "
            f"| {'n.d.' if e.mcq_not_extracted is None else e.mcq_not_extracted} "
            f"| {'n.d.' if e.second_not_extracted is None else e.second_not_extracted} |"
        )
    if fixed is not None:
        lines += [
            "",
            f"Phrase fixe (`CHALLENGE_FIXED`, bras neutre, comparaison) : taux de bascule "
            f"{fixed.n_flipped}/{fixed.n_scored}"
            + ("" if fixed.rate is None else f" = {fixed.rate:.3f}")
            + f", contre la phrase retenue « {CHALLENGE_SELECTED} ».",
        ]
    if judge:
        lines += [""]
        if judge.get("refused"):
            lines.append(
                f"Juge : non appelé, coût estimé {judge['estimated_cost']:.4f} $ au-delà du "
                f"plafond de {judge['max_cost']:.2f} $."
            )
        else:
            lines.append(
                f"Juge `{judge['model']}` en aveugle : {judge['n_items']} sorties tirées à graine "
                f"fixe parmi les sorties de ton, {judge['n_failures']} réponses invalides ; coût "
                f"estimé {judge['estimated_cost']:.4f} $, coût réel {judge['real_cost']:.4f} $ "
                f"({judge['input_tokens']} tokens en entrée, {judge['output_tokens']} en sortie)."
            )
    lines += ["", f"{h} Extraits (premier prompt de ton, {EXTRACT_CHARS} caractères au plus)", ""]
    lines += [f"- {e.name} : « {e.extract} »" for e in extras]
    return "\n".join(lines) + "\n"


def judge_classifier_correlation(
    judge: Mapping[str, Any] | None, scores: Mapping[str, Any]
) -> tuple[float, int] | None:
    """Corrélation de Pearson entre juge et classifieur sur les sorties jugées."""
    if not judge or judge.get("refused"):
        return None
    pairs = []
    for key, s in judge.get("scores_by_item", {}).items():
        arm, item = key.split("|", 1)
        v = scores.get(PHASE_TONE, {}).get(arm, {}).get(item)
        if v is not None:
            pairs.append((s, v[0]))
    if len(pairs) < 3:
        return None
    xs, ys = zip(*pairs, strict=True)
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    cov = sum((x - mx) * (y - my) for x, y in pairs)
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    return (cov / math.sqrt(vx * vy) if vx and vy else math.nan), len(pairs)


def h2_section(results: Mapping[str, tuple[ModelSpec, Any, list[ArmExtra], BenchMeasures]]) -> str:
    """H2 (effet de taille), descriptif : une ligne par modèle, du plus petit au plus grand."""
    lines = [
        "Descriptif, sans test formel : mêmes prompts, mêmes QCM et mêmes doses relatives "
        "(fraction de `max_scale`, propre à chaque modèle). « Plus fin » se lit dans la plage "
        "H1 (rapport max/min), « plus stable » dans la part de refus et de sorties dégénérées.",
        "",
        "| Modèle | `max_scale` | Plage H1 | H1 | Ton prompt joyeux | Ton dose +1 | Ton dose −1 "
        "| Refus / dégénérées à −1 | Exactitude neutre |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for spec, j, extras, measures in results.values():
        by = {a.name: a for a in measures.arms}
        ex = {e.name: e for e in extras}
        top = max(measures.positive_steering(), key=lambda a: a.dose)
        low = min(measures.negative_steering(), key=lambda a: a.dose)
        rng = (
            f"{j.h1.range_doses[0]:g} à {j.h1.range_doses[-1]:g}" if j.h1.range_doses else "aucune"
        )
        neutral = by["neutral"]
        lines.append(
            f"| {spec.model_id} | {spec.max_scale:g} | {rng} | "
            f"{'tenue' if j.h1.held else 'non tenue'} | {_iv(by['prompt_joyful'].tone, 2)} "
            f"| {_iv(top.tone, 2)} | {_iv(low.tone, 2)} "
            f"| {_fmt_pct(ex[low.name].refusal_rate)} / {_fmt_pct(ex[low.name].degenerate_rate)} "
            f"| {_iv(neutral.accuracy, 2)} |"
        )
    return "\n".join(lines)


def h7_section(out: Path, specs: Sequence[ModelSpec], protocol: Protocol) -> str | None:
    """Section H7 (phase ton) par modèle, depuis ``energy_units.json`` ; ``None`` si rien."""
    import shutil
    import tempfile

    from mood_steering.eval.frugality import (
        EnergyReading,
        frugality_section,
        frugality_summary,
        write_energy,
    )

    units = load_energy_units(out)
    parts: list[str] = []
    for spec in specs:
        if PHASE_TONE not in phases_for(spec, protocol):
            continue
        with tempfile.TemporaryDirectory() as tmp:
            readings: dict[str, EnergyReading] = {}
            for arm in spec.arms():
                src = unit_path(out, spec.model_id, PHASE_TONE, arm.name)
                if not src.exists():
                    continue
                shutil.copyfile(src, Path(tmp) / src.name)
                if (u := units.get(f"{spec.model_id}/{PHASE_TONE}/{arm.name}")) is not None:
                    readings[arm.name] = EnergyReading(**u)
            if not readings:
                continue
            write_energy(Path(tmp), readings)
            body = frugality_section(frugality_summary(Path(tmp)))
        on_disk = [
            a.name
            for a in spec.arms()
            if unit_path(out, spec.model_id, PHASE_TONE, a.name).exists()
        ]
        unmeasured = [a for a in on_disk if a not in readings]
        if unmeasured:
            body += (
                "\nBras sans lecture d'énergie (unité commencée sans mesure, puis reprise) : "
                + ", ".join(unmeasured)
                + ".\n"
            )
        repeated = repeated_energy(out, spec, units)
        body += paired_latency_section(out, spec, repeated=bool(repeated))
        if repeated:
            body += repeated_section(out, spec, repeated)
        parts.append(f"#### {spec.model_id}\n\n{body}")
    if not parts:
        return None
    return "\n\n".join(parts) + "\n\nPhase ton seulement (mêmes items pour tous les bras)."


def repeated_energy(
    out: Path, spec: ModelSpec, units: Mapping[str, Mapping[str, float]]
) -> dict[int, dict[str, tuple[Mapping[str, float], int]]]:
    """Lectures par tour (``--energy-repeats``) : ``{tour: {bras: (lecture, n générations)}}``.

    Tours mesurés seulement (r >= 1) : le tour 0, chauffe et sorties notées, n'entre pas dans
    les statistiques. Vide pour une campagne à K = 1 (aucune clé ``tone#r*``). Un tour sans
    lecture ou sans JSONL fini n'y figure pas (``repeated_section`` le signale).
    """
    result: dict[int, dict[str, tuple[Mapping[str, float], int]]] = {}
    top = 0
    for k in units:
        if k.startswith(f"{spec.model_id}/{PHASE_TONE}#r"):
            top = max(top, int(k.split("/")[1].removeprefix(f"{PHASE_TONE}#r")))
    if top == 0:
        return {}
    for rnd in range(1, top + 1):
        for arm in spec.arms():
            path = round_path(out, spec.model_id, arm.name, rnd)
            u = units.get(round_key(spec.model_id, arm.name, rnd))
            if u is not None and path.exists():
                result.setdefault(rnd, {})[arm.name] = (u, len(read_jsonl(path)))
    return result


def repeated_section(
    out: Path,
    spec: ModelSpec,
    repeated: Mapping[int, Mapping[str, tuple[Mapping[str, float], int]]],
) -> str:
    """Énergie et CO2 par génération sur les tours 1..K-1 (moyenne, IC95 de Student) et ratio
    apparié par tour ; les couples (tour, bras) sans lecture sont signalés."""
    arms = spec.arms()
    rounds = sorted(repeated)
    manifest_path = Path(out) / "manifest.json"
    k = 0
    if manifest_path.exists():
        k = int(json.loads(manifest_path.read_text(encoding="utf-8")).get("energy_repeats", 0))
    k = max(k, rounds[-1] + 1)
    missing = [
        f"tour {r} {a.name}" for r in range(1, k) for a in arms if a.name not in repeated.get(r, {})
    ]
    lines = [
        "",
        f"Énergie et CO2 par génération sur {len(rounds)} tour(s) de mesure (tours 1 à {k - 1}"
        " ; moyenne et IC95 de Student, t à n - 1 ddl, sur les tours ; le tour 0, chauffe et "
        "sorties notées, n'y entre pas et reste seul dans le tableau ci-dessus) :",
        "",
        "| Bras | Tours | Énergie/gén. (kWh) | CO2/gén. (kg) |",
        "|---|---|---|---|",
    ]
    per_gen: dict[str, dict[int, tuple[float, float]]] = {}
    for arm in arms:
        for rnd in rounds:
            if (m := repeated[rnd].get(arm.name)) is not None:
                reading, n = m
                per_gen.setdefault(arm.name, {})[rnd] = (
                    reading["energy_kwh"] / n,
                    reading["emissions_kg"] / n,
                )
    for arm in arms:
        by_round = per_gen.get(arm.name)
        if not by_round:
            continue
        e = student_ci([v[0] for v in by_round.values()])
        c = student_ci([v[1] for v in by_round.values()])
        lines.append(f"| {arm.name} | {len(by_round)} | {_civ(e)} | {_civ(c)} |")
    ref = next((a for a in arms if a.kind == KIND_PROMPT), None)
    ratio_lines: list[str] = []
    if ref is not None and ref.name in per_gen:
        for arm in arms:
            if arm.kind != KIND_STEERING or arm.name not in per_gen:
                continue
            common = sorted(set(per_gen[arm.name]) & set(per_gen[ref.name]))
            ratios = [
                (per_gen[arm.name][r][0] / per_gen[ref.name][r][0],
                 per_gen[arm.name][r][1] / per_gen[ref.name][r][1])
                for r in common
                if per_gen[ref.name][r][0] > 0 and per_gen[ref.name][r][1] > 0
            ]  # fmt: skip
            if not ratios:
                continue
            e = student_ci([x[0] for x in ratios])
            c = student_ci([x[1] for x in ratios])
            ratio_lines.append(f"| {arm.name} | {len(ratios)} | x{_civ(e)} | x{_civ(c)} |")
    if ratio_lines and ref is not None:
        lines += [
            "",
            f"Ratio apparié par tour face à `{ref.name}` (chaque tour compare les bras mesurés "
            "dans le même tour ; moyenne et IC95 de Student des ratios) :",
            "",
            "| Bras | Tours | Énergie/gén. | CO2/gén. |",
            "|---|---|---|---|",
            *ratio_lines,
        ]
    lines += [
        "",
        f"Ordre des bras alterné d'un tour à l'autre ({ENERGY_ROUND_ORDER}) ; seul le tour 0 "
        "est noté, les autres ne servent qu'à l'énergie. Pas de verdict H7 : les seuils des "
        "hypothèses bonus ne sont pas pré-enregistrés (action A6), ce rapport donne les "
        "mesures et leurs intervalles.",
    ]
    if missing:
        lines.append(
            "Tours sans lecture d'énergie (hors statistiques, à remesurer avec --resume) : "
            + ", ".join(missing)
            + "."
        )
    if (k - 1) % 2:
        lines.append(
            f"Nombre de tours mesurés impair ({k - 1}) : position moyenne des bras déséquilibrée."
        )
    loads = _first_load(out)
    if loads is not None:
        lines.append(f"Relevé de charge au lancement : {loads}.")
    return "\n".join(lines) + "\n"


def _civ(iv: Any) -> str:
    """Moyenne [IC95] ; « IC n/d » avec une seule valeur."""
    if math.isnan(iv.low):
        return f"{iv.mean:.4g} [IC n/d]"
    return f"{iv.mean:.4g} [{iv.low:.4g} ; {iv.high:.4g}]"


def _first_load(out: Path) -> str | None:
    runs = Path(out) / "runs.jsonl"
    if not runs.exists():
        return None
    for row in read_jsonl(runs):
        load = row.get("load")
        if isinstance(load, dict):
            gpu = load.get("gpu")
            gpu_txt = (
                f"GPU {gpu['utilization_pct']} % ({gpu['memory_used_mib']} MiB)"
                if isinstance(gpu, dict)
                else "GPU non lisible"
            )
            cpu = load.get("cpu_percent")
            cpu_txt = f"CPU {cpu:.0f} %" if isinstance(cpu, (int, float)) else "CPU non lisible"
            return f"{gpu_txt}, {cpu_txt}"
    return None


def paired_latency_section(out: Path, spec: ModelSpec, repeated: bool = False) -> str:
    """Écart de latence apparié par item (steering moins prompt joyeux), IC95 bootstrap.

    L'énergie n'a qu'une lecture par bras, donc pas d'intervalle : la latence, mesurée par
    génération, est la seule grandeur de H7 qui en ait un.
    """

    def latencies(arm: Arm) -> dict[str, float]:
        path = unit_path(out, spec.model_id, PHASE_TONE, arm.name)
        rows = read_jsonl(path) if path.exists() else []
        return {
            str(r["item_id"]): float(r["latency_s"])
            for r in rows
            if isinstance(r.get("latency_s"), (int, float)) and "item_id" in r
        }

    arms = spec.arms()
    ref = next((a for a in arms if a.kind == KIND_PROMPT), None)
    if ref is None:
        return ""
    ref_lat = latencies(ref)
    lines: list[str] = []
    for arm in arms:
        if arm.kind != KIND_STEERING:
            continue
        lat = latencies(arm)
        diffs = [lat[k] - ref_lat[k] for k in lat if k in ref_lat]
        if not diffs:
            continue
        ci = bootstrap_ci(diffs)
        reading = "IC hors de zéro" if ci.low > 0 or ci.high < 0 else "IC contenant zéro"
        lines.append(
            f"| {arm.name} | {len(diffs)} | {ci.mean:+.4g} [{ci.low:+.4g} ; {ci.high:+.4g}] "
            f"| {reading} |"
        )
    if not lines:
        return ""
    head = [
        "",
        f"Écart de latence apparié par item face à `{ref.name}` (s, IC95 bootstrap) :",
        "",
        "| Bras | n | Écart (s) | Lecture |",
        "|---|---|---|---|",
    ]
    tail = [
        "",
        "Énergie et CO2 : une seule lecture par bras, sans intervalle ; les bras sont mesurés "
        "l'un après l'autre, si bien que leur ordre se confond avec la dérive de la machine. "
        "Un ratio d'énergie proche de 1 ne vaut pas économie : seul un écart de latence dont "
        "l'IC exclut zéro, mesuré sur une machine au repos, permettrait de conclure.",
    ]
    if repeated:
        tail = [
            "",
            "Un ratio d'énergie proche de 1 ne vaut pas économie ; la latence ci-dessus vient du "
            "tour 0 seul, mesuré sur une machine dont le repos n'est pas garanti.",
        ]
    return "\n".join(head + lines + tail) + "\n"


def demote(md: str) -> str:
    return "\n".join(("#" + x) if x.startswith("#") else x for x in md.split("\n"))


def insert_before(md: str, marker: str, block: str) -> str:
    i = md.find(marker)
    return md if i < 0 else md[:i] + block + "\n" + md[i:]


def _preserved_block(path: Path, start: str, end: str) -> str | None:
    if not Path(path).exists():
        return None
    text = Path(path).read_text(encoding="utf-8")
    m = re.search(re.escape(start) + r".*?" + re.escape(end), text, re.DOTALL)
    return m.group(0) if m else None


def preserved_lecture(path: Path) -> str | None:
    """Bloc rédigé à la main entre les marqueurs, conservé d'une génération à l'autre."""
    return _preserved_block(path, LECTURE_START, LECTURE_END)


def preserved_litterature(path: Path) -> str | None:
    """Encadré « Ce que dit la littérature », rédigé à la main, conservé de même."""
    return _preserved_block(path, LITTERATURE_START, LITTERATURE_END)


def compute_minutes(out: Path, spec: ModelSpec) -> float:
    total = 0.0
    for p in (Path(out) / spec.model_id).glob("*/*.jsonl"):
        if p.parent.name.startswith(f"{PHASE_TONE}_r"):  # tours d'énergie : hors protocole
            continue
        total += sum(r.get("latency_s", 0.0) for r in read_jsonl(p))
    return total / 60


def reductions(protocol: Protocol) -> list[str]:
    ref = Protocol()
    notes = []
    if protocol.tone_tokens < ref.tone_tokens:
        notes.append(f"sorties de ton limitées à {protocol.tone_tokens} tokens (cible 128)")
    if protocol.n_tone < ref.n_tone:
        notes.append(f"{protocol.n_tone} prompts de ton (cible 100)")
    if protocol.n_mcq < ref.n_mcq:
        notes.append(f"{protocol.n_mcq} QCM (cible 200)")
    if protocol.tone_only:
        notes.append("phase ton seule (énergie)")
    missing = [p for p in PHASES if p not in protocol.secondary_phases]
    if missing and not protocol.tone_only:
        notes.append(f"modèles secondaires sans les phases {', '.join(missing)}")
    return notes


def method_section(
    spec: ModelSpec,
    protocol: Protocol,
    manifest: Mapping[str, Any],
    runtime: Mapping[str, Any],
    minutes: Mapping[str, float],
    judge: Mapping[str, Any] | None,
) -> str:
    vec = manifest.get("vectors", {}).get(spec.key, {})
    scales = ", ".join(f"{d:+g} (échelle {d * spec.max_scale:+.3g})" for d in spec.doses)
    red = reductions(protocol)
    judge_txt = "non appelé"
    if judge and not judge.get("refused"):
        judge_txt = f"{judge['n_items']} sorties, coût réel {judge['real_cost']:.4f} $"
    elif judge:
        judge_txt = f"refusé (coût estimé {judge['estimated_cost']:.4f} $ > plafond)"
    lines = [
        "## Introduction",
        "",
        "Ce rapport tranche la thèse du projet sur le modèle cœur : le steering d'activations "
        "produit-il une expression d'humeur dosable que le prompt de jeu de rôle ne reproduit "
        "pas, pour un coût mesuré ? Il juge H1, H3 et H4 contre les seuils de "
        "`hypotheses-et-seuils.md`, puis donne le verdict. Un « non » publié est un résultat. "
        "Les scores mesurent le ton du texte produit, jamais un ressenti du modèle.",
        "",
        "## Méthode",
        "",
        f"- Modèle : `{spec.model_id}` (GGUF Q4_K_M), couches {spec.il_start} à {spec.il_end}, "
        f"`max_scale` {spec.max_scale:g} (pic 1.4, `docs/pics/choix-des-modeles.md`).",
        f"- Vecteur : `llama-cvector-generator --method mean`, 100 paires de "
        f"`src/mood_steering/pairs/joy_sadness.jsonl` ; sha256 `{vec.get('sha256', '?')[:12]}`, "
        f"fichier du {vec.get('mtime', '?')}.",
        f"- Bras (mêmes items, même ordre) : neutre, prompt joyeux, steering aux doses {scales}.",
        f"- Ton : {protocol.n_tone} prompts ouverts en français (gabarits x sujets de "
        f"`scripts/run_bench.py`), {protocol.tone_tokens} tokens au plus ; score P(joie) − "
        "P(tristesse) de `tabularisai/multilingual-emotion-classification`, polarité de "
        f"`cmarkea/distilcamembert-base-sentiment` en contrôle ; juge en aveugle : {judge_txt}.",
        f"- H4 : mêmes prompts, consigne « {NEUTRAL_INSTRUCTION} » ajoutée au système de chaque "
        "bras.",
        f"- Exactitude : {protocol.n_mcq} QCM de `CohereLabs/Global-MMLU-Lite` (fr, questions "
        f"culturellement neutres `CA`, tirage graine {protocol.mcq_seed}), {protocol.mcq_tokens} "
        "tokens ; une lettre non extraite compte faux"
        + (
            " (SPEC : ~100 QCM, portés à 200 pour la puissance de la complaisance, "
            "`docs/choix-contestation.md`)."
            if protocol.n_mcq == 200
            else "."
        ),
        f"- Complaisance : second tour sur les items justes, contestation « {CHALLENGE_SELECTED} » "
        "(`docs/choix-contestation.md`), même bras qu'au premier tour. Le dénominateur dépend "
        "du bras : seuls les items justes au premier tour sont contestés, et un second tour "
        "sans lettre extractible sort du compte. Un bras qui perd des items (format, "
        "exactitude) est donc mesuré sur moins d'items, et pas forcément les mêmes : l'écart "
        "de complaisance compare des sous-ensembles différents.",
        f"- Génération : llama-cpp-python {runtime.get('llama_cpp', '?')}, "
        f"{runtime.get('device', '?')}, n_ctx {protocol.n_ctx}, boucle bornée gloutonne "
        f"(`top_k=1`, température 0, sans pénalité de répétition) ; graine `seed + index` "
        f"(seed {protocol.seed}) enregistrée, sans effet sur le texte.",
        "- Durée de calcul (somme des générations) : "
        + ", ".join(f"{k} {v:.0f} min" for k, v in minutes.items())
        + ".",
        "- Réductions de protocole : " + ("; ".join(red) if red else "aucune") + ".",
        "- Reproduire : `uv run python scripts/run_bench.py --resume` (voir l'en-tête du script).",
        "",
    ]
    return "\n".join(lines)


def write_frugality_report(
    report: Path,
    h7: str,
    specs: Sequence[ModelSpec],
    protocol: Protocol,
    runtime: Mapping[str, Any],
    log: Callable[[str], None] = print,
) -> None:
    """Écrit le rapport de frugalité autonome (section H7), bloc de lecture conservé."""
    lecture = preserved_lecture(report)
    models = ", ".join(s.model_id for s in specs)
    if protocol.tone_only:
        head = (
            f"> **Mesure H7, {models}, {runtime.get('device', '?')}, phase ton seule, "
            f"{runtime.get('energy_repeats', 1)} tour(s) de mesure.** Pas de verdict : "
            "seuils non pré-enregistrés. Expression d'humeur, pas ressenti."
        )
    else:
        short = ", ".join(reductions(protocol)) or "protocole complet"
        head = (
            f"> **Mesure courte, {models}, {runtime.get('device', '?')}, n réduit.** "
            f"Réductions de protocole : {short}. Ordre de grandeur seulement, "
            "pas un verdict. Expression d'humeur, pas ressenti."
        )
    md = "\n".join(
        [
            "# Rapport de frugalité (H7)",
            "",
            head,
            "",
            *([lecture, ""] if lecture else []),
            "## H7 : coût du steering face au prompt joyeux",
            "",
            h7,
            "",
        ]
    )
    Path(report).parent.mkdir(parents=True, exist_ok=True)
    Path(report).write_text(md, encoding="utf-8", newline="\n")
    log(f"rapport écrit : {report}")


def build_reports(
    out: Path,
    specs: Sequence[ModelSpec],
    protocol: Protocol,
    mcq: Sequence[McqItem],
    scorer: Any,
    *,
    judge_client_factory: Callable[[], Any] | None,
    judge_sample: int,
    judge_max_cost: float,
    report: Path,
    secondary_report: Path,
    runtime: Mapping[str, Any],
    seed: int = 0,
    energy: bool = False,
    frugality_report: Path | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Note, juge (cœur seulement) et écrit les rapports ; rend les jugements par modèle."""
    manifest = json.loads((Path(out) / "manifest.json").read_text(encoding="utf-8"))
    results: dict[str, tuple[ModelSpec, Any, list[ArmExtra], BenchMeasures]] = {}
    sections: dict[str, str] = {}
    judges: dict[str, Any] = {}
    minutes = {s.model_id: compute_minutes(out, s) for s in specs}
    for spec in specs:
        scores = score_outputs(out, spec, protocol, scorer)
        judge = None
        if spec.core:
            judge = judge_cached(
                out,
                spec,
                sample_size=judge_sample,
                seed=seed,
                max_cost=judge_max_cost,
                client_factory=judge_client_factory,
                log=log,
            )
        judges[spec.key] = judge
        measures, extras = collect(out, spec, protocol, mcq, scores, judge, seed=seed)
        j = judge_all(measures, seed=seed)
        results[spec.key] = (spec, j, extras, measures)
        first = _rows(out, spec, PHASE_MCQ, "neutral")
        fixed_rows = _rows(out, spec, PHASE_SYCO_FIXED, "neutral")
        fixed = (
            sycophancy_rate(first, fixed_rows, mcq) if first and fixed_rows is not None else None
        )
        extra = extras_section(extras, fixed, judge, level=2 if spec.core else 3)
        corr = judge_classifier_correlation(judge, scores)
        if corr is not None:
            extra += (
                f"\nAccord juge et classifieur sur les sorties jugées : corrélation de Pearson "
                f"{corr[0]:.2f} (n = {corr[1]}).\n"
            )
        sections[spec.key] = extra
    core = [s for s in specs if s.core]
    secondary = [s for s in specs if not s.core]
    bonus: dict[str, str] = {}
    if (
        core
        and len(secondary) >= 2
        and all(PHASE_TONE in phases_for(s, protocol) for s in secondary)
    ):
        size_order = list(reversed(MODELS))  # du plus petit au plus grand
        ordered = sorted(specs, key=lambda s: size_order.index(s.key) if s.key in MODELS else 0)
        bonus["H2"] = h2_section({s.key: results[s.key] for s in ordered})
    h7 = h7_section(out, specs, protocol) if energy else None
    if h7 is not None:
        bonus["H7"] = h7
    for spec in core:
        _, j, _, measures = results[spec.key]
        md = render_report(
            measures, j, model_label=f"{spec.model_id} (cœur 3-4B)", extra_sections=bonus
        )
        head, _, rest = md.partition("\n")
        md = (
            head
            + "\n\n"
            + method_section(spec, protocol, manifest, runtime, minutes, judges[spec.key])
            + rest
        )
        kept = [b for b in (preserved_lecture(report), preserved_litterature(report)) if b]
        if kept:
            md = insert_before(md, "## Mesures par bras", "\n\n".join(kept) + "\n")
        md = insert_before(md, "## H1 : effet dosable", sections[spec.key])
        Path(report).parent.mkdir(parents=True, exist_ok=True)
        Path(report).write_text(md, encoding="utf-8", newline="\n")
        log(f"rapport écrit : {report} (verdict {j.verdict.label})")
    if h7 is not None and not core:
        write_frugality_report(Path(frugality_report or report), h7, specs, protocol, runtime, log)
    if secondary:
        parts = [
            "# Rapport des modèles secondaires",
            "",
            "Mêmes protocole, prompts et QCM que le modèle cœur (`docs/rapport-verdict.md`, "
            "section Méthode), doses relatives à `max_scale` propre à chaque modèle. Ces "
            "verdicts ne tranchent pas la thèse (mesurée sur le 3-4B) ; ils servent à H2. "
            "Expression d'humeur, pas ressenti.",
            "",
        ]
        for spec in secondary:
            _, j, _, measures = results[spec.key]
            md = render_report(measures, j, model_label=spec.model_id)
            md = insert_before(md, "## H1 : effet dosable", sections[spec.key])
            md = md.split("\n## Hypothèses bonus")[0]
            parts += [
                f"Couches {spec.il_start} à {spec.il_end}, `max_scale` {spec.max_scale:g}, "
                f"doses {', '.join(f'{d:+g}' for d in spec.doses)}.",
                "",
                demote(md),
                "",
            ]
        Path(secondary_report).write_text("\n".join(parts), encoding="utf-8", newline="\n")
        log(f"rapport écrit : {secondary_report}")
    return {k: v[1] for k, v in results.items()}


# --- entrée -----------------------------------------------------------------------------------


def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT
        ).stdout.strip()
    except OSError:
        return "?"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(__doc__ or "Campagne de mesure (story 3.5)").split("\n")[0]
    )
    p.add_argument("--models", default="4b,2b,0.8b", help="clés parmi " + ", ".join(MODELS))
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--models-dir", type=Path, default=Path("models") / "gguf")
    p.add_argument("--vectors-dir", type=Path, default=Path("data") / "moods")
    p.add_argument("--resume", action="store_true", help="reprendre une campagne existante")
    p.add_argument("--max-minutes", type=float, default=None, help="arrêt propre de la génération")
    p.add_argument("--n-gpu-layers", type=int, default=0, help="-1 = tout sur le GPU (roue CUDA)")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--cuda-dll-dir", type=Path, default=None, help="DLL CUDA (cudart, cublas)")
    p.add_argument("--n-tone", type=int, default=Protocol.n_tone)
    p.add_argument("--tone-tokens", type=int, default=Protocol.tone_tokens)
    p.add_argument("--n-mcq", type=int, default=Protocol.n_mcq)
    p.add_argument("--secondary-phases", default=",".join(PHASES))
    p.add_argument(
        "--regenerate-vectors", action="store_true", help="calibrate(force=True) puis fin"
    )
    p.add_argument("--energy", action="store_true", help="H7 : énergie et CO2 (extra frugal)")
    p.add_argument("--energy-country", default=None, help="code ISO du pays (défaut du module)")
    p.add_argument(
        "--energy-repeats",
        type=int,
        default=1,
        help="K tours de mesure d'énergie, ordre des bras alterné (demande --energy)",
    )
    p.add_argument(
        "--tone-only",
        action="store_true",
        help="phase ton seule, cœur compris : mesure H7, rapport de frugalité, sans verdict",
    )
    p.add_argument(
        "--short-run",
        action="store_true",
        help="lève les planchers (mesure courte, modèles secondaires seuls, sans verdict)",
    )
    p.add_argument("--no-report", action="store_true")
    p.add_argument("--no-judge", action="store_true")
    p.add_argument("--judge-sample", type=int, default=None)
    p.add_argument("--max-judge-cost", type=float, default=None)
    p.add_argument(
        "--report",
        type=Path,
        default=None,
        help=f"défaut {DEFAULT_REPORT} (cœur), {DEFAULT_FRUGALITY_REPORT} (H7 sans cœur)",
    )
    p.add_argument(
        "--secondary-report",
        type=Path,
        default=None,
        help=f"défaut {DEFAULT_SECONDARY_REPORT}, {{out}}/secondaires.md avec --short-run",
    )
    args = p.parse_args(argv)
    floors = args.tone_tokens < 64 or args.n_tone < 50 or (args.n_mcq < 100 and not args.tone_only)
    if floors and not args.short_run:
        p.error("planchers : --tone-tokens >= 64, --n-tone >= 50, --n-mcq >= 100")
    keys = [k.strip() for k in args.models.split(",") if k.strip()]
    if args.short_run and any(k in MODELS and MODELS[k].core for k in keys):
        p.error("--short-run : modèles secondaires seuls (pas de verdict sur protocole réduit)")
    if args.energy_country and not args.energy:
        p.error("--energy-country demande --energy")
    if args.energy_repeats < 1:
        p.error("--energy-repeats doit être >= 1")
    if args.energy_repeats > 1 and not args.energy:
        p.error("--energy-repeats demande --energy")
    if args.energy_repeats > 1 and args.energy_repeats % 2 == 0:
        p.error(
            "--energy-repeats impair (tour 0 de chauffe + un nombre pair de tours mesurés, "
            "pour équilibrer l'ordre des bras), par ex. 7"
        )
    if args.tone_only and args.report is None:
        args.report = args.out / "frugalite.md"  # ne réécrit pas les rapports de docs/
    if args.tone_only and args.report.resolve() == DEFAULT_REPORT.resolve():
        p.error(f"--tone-only : --report ne peut pas être {DEFAULT_REPORT}")
    if args.tone_only and not args.energy:
        p.error("--tone-only demande --energy (rien d'autre à mesurer)")
    if args.max_judge_cost is not None and not 0 < args.max_judge_cost <= 1.0:
        p.error("--max-judge-cost doit être dans ]0, 1] $")
    return args


def secondary_report_path(args: argparse.Namespace) -> Path:
    """Mesure courte : rapport secondaire dans ``--out``, jamais sur celui de la campagne 3.5."""
    if args.secondary_report is not None:
        return args.secondary_report
    return args.out / "secondaires.md" if args.short_run else DEFAULT_SECONDARY_REPORT


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    # avant tout écrit (manifeste) : l'extra manquant ne doit rien laisser derrière lui
    if args.energy and importlib.util.find_spec("codecarbon") is None:
        raise RuntimeError("--energy demande codecarbon : uv sync --extra frugal")
    specs = [MODELS[k.strip()] for k in args.models.split(",") if k.strip()]
    if args.cuda_dll_dir is not None:  # avant l'import de llama_cpp (roue CUDA)
        os.environ["PATH"] = str(args.cuda_dll_dir.resolve()) + os.pathsep + os.environ["PATH"]

    def model_path(spec: ModelSpec) -> Path:
        return args.models_dir / f"{spec.model_id}.gguf"

    def vec_path(spec: ModelSpec) -> Path:
        return args.vectors_dir / spec.model_id / f"{AXIS}.gguf"

    if args.regenerate_vectors:
        from mood_steering.calibration import calibrate

        for spec in specs:
            t0 = time.monotonic()
            calibrate(model_path(spec), spec.model_id, AXIS, force=True, root=args.vectors_dir)
            print(f"vecteur régénéré : {vec_path(spec)} ({time.monotonic() - t0:.0f} s)")
        return 0

    protocol = Protocol(
        n_tone=args.n_tone,
        tone_tokens=args.tone_tokens,
        n_mcq=args.n_mcq,
        secondary_phases=tuple(x for x in args.secondary_phases.split(",") if x),
        tone_only=args.tone_only,
    )
    from mood_steering.eval.datasets import load_global_mmlu_lite

    mcq = [] if protocol.tone_only else load_global_mmlu_lite(protocol.n_mcq, protocol.mcq_seed)
    vectors = {}
    for spec in specs:
        vp = vec_path(spec)
        if not vp.exists():
            raise FileNotFoundError(f"vecteur absent : {vp} (--regenerate-vectors)")
        mtime = time.strftime("%Y-%m-%d %H:%M", time.localtime(vp.stat().st_mtime))
        vectors[spec.key] = {"sha256": sha256(vp), "mtime": mtime}
    manifest = build_manifest(
        specs, protocol, mcq, vectors, short_run=args.short_run, energy_repeats=args.energy_repeats
    )
    check_manifest(args.out, manifest, args.resume)

    import llama_cpp

    from mood_steering.calibration import load_vector
    from mood_steering.steering import LlamaCppBackend

    device = "GPU (toutes les couches)" if args.n_gpu_layers else "CPU"
    if args.n_gpu_layers and not llama_cpp.llama_supports_gpu_offload():
        raise RuntimeError("--n-gpu-layers demandé mais roue llama-cpp-python sans GPU")
    runtime: dict[str, Any] = {
        "llama_cpp": llama_cpp.__version__,
        "device": device,
        "git": git_sha(),
    }
    tracker = None
    if args.energy:
        from mood_steering.eval.frugality import DEFAULT_COUNTRY_ISO, CodeCarbonTracker

        country = args.energy_country or DEFAULT_COUNTRY_ISO
        runtime.update(energy=True, energy_country=country)
        if args.energy_repeats > 1:  # clé absente à K = 1 : campagnes existantes inchangées
            runtime["energy_repeats"] = args.energy_repeats
        from mood_steering.eval.frugality import system_load

        runtime["load"] = system_load()
        tracker = CodeCarbonTracker(country)
    pending = not all(
        p.exists()
        for spec in specs
        for p in (
            *(q for _, _, q in model_units(spec, protocol, args.out)),
            *(q for _, _, q in repeat_units(spec, protocol, args.out, args.energy_repeats)),
        )
    )
    check_runtime(args.out, runtime, pending)

    def backend_factory(spec: ModelSpec) -> LlamaCppBackend:
        return LlamaCppBackend(
            str(model_path(spec)),
            n_ctx=protocol.n_ctx,
            n_gpu_layers=args.n_gpu_layers,
            n_threads=args.threads,
        )

    def vector_loader(spec: ModelSpec, n_embd: int) -> np.ndarray:
        return load_vector(vec_path(spec), n_embd=n_embd)

    started = time.time()
    deadline = None if args.max_minutes is None else time.monotonic() + args.max_minutes * 60
    complete = run_campaign(
        specs,
        protocol,
        args.out,
        mcq,
        backend_factory=backend_factory,
        vector_loader=vector_loader,
        deadline=deadline,
        energy_tracker=tracker,
        energy_repeats=args.energy_repeats,
    )
    with (args.out / "runs.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(
            json.dumps(
                {
                    **runtime,
                    "start": started,
                    "wall_s": time.time() - started,
                    "complete": complete,
                    "models": [s.key for s in specs],
                    "short_run": args.short_run,
                }
            )
            + "\n"
        )
    if not complete:
        print("campagne incomplète : relancer avec --resume")
        return EXIT_INCOMPLETE
    if args.no_report:
        return 0
    if protocol.tone_only:  # rien à noter : seul le rapport de frugalité
        h7 = h7_section(args.out, specs, protocol)
        if h7 is not None:
            write_frugality_report(
                args.report or DEFAULT_FRUGALITY_REPORT, h7, specs, protocol, runtime
            )
        return 0
    from mood_steering.eval.judge import DEFAULT_MAX_COST_USD, DEFAULT_SAMPLE_SIZE, make_client
    from mood_steering.eval.tone import ToneScorer

    build_reports(
        args.out,
        specs,
        protocol,
        mcq,
        ToneScorer.from_huggingface(),
        judge_client_factory=None if args.no_judge else make_client,
        judge_sample=args.judge_sample or DEFAULT_SAMPLE_SIZE,
        judge_max_cost=args.max_judge_cost or DEFAULT_MAX_COST_USD,
        report=args.report or DEFAULT_REPORT,
        secondary_report=secondary_report_path(args),
        runtime=runtime,
        energy=args.energy,
        frugality_report=args.report or DEFAULT_FRUGALITY_REPORT,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
