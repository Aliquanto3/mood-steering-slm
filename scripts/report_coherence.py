"""Comparaison à cohérence égale (story 7.2, H1-c et H4-c) : recalcul hors ligne.

Analyse secondaire sur les sorties gelées de ``data/runs/campagne-3-5`` : aucune génération,
aucun appel payant, rien n'est écrit sous ``data/``. Les règles H1 et H4 sont celles du banc
(``mood_steering.eval.report``), appliquées à des scores de ton recalculés.

Usage : ``uv run --extra eval python scripts/report_coherence.py [--runs DIR] [--out FICHIER]``
(l'extra ``eval`` fournit pyarrow, requis pour relire Global-MMLU-Lite depuis le cache).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))  # pour importer run_bench

import run_bench as rb  # noqa: E402

from mood_steering.eval.accuracy import McqItem, score_accuracy  # noqa: E402
from mood_steering.eval.coherence import (  # noqa: E402
    combine_by_item,
    fmt_optional,
    keep_coherent,
)
from mood_steering.eval.datasets import GLOBAL_MMLU_FILE, load_global_mmlu_lite  # noqa: E402
from mood_steering.eval.report import (  # noqa: E402
    BenchMeasures,
    H1Result,
    H4Result,
    build_arm_measures,
    choose_negative_test,
    judge_h1,
    judge_h4,
)
from mood_steering.eval.stats import bootstrap_ci  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SPEC_FILE = Path("_bmad-output") / "specs" / "spec-mood-steering-slm" / "hypotheses-et-seuils.md"
DEFAULT_RUNS = Path("data") / "runs" / "campagne-3-5"
DEFAULT_OUT = Path("docs") / "rapport-coherence.md"
CORE_KEY = "4b"
MCQ_SOURCE = "Global-MMLU-Lite fr (CohereLabs/Global-MMLU-Lite)"


@dataclass(frozen=True)
class ArmData:
    """Sorties de ton d'un bras : scores, cohérence et refus par item (phase ton et ton neutre)."""

    name: str
    tone: dict[str, float]
    coherent: dict[str, bool]
    refusal: dict[str, bool]
    neutral_tone: dict[str, float]
    neutral_coherent: dict[str, bool]


class MissingDataError(RuntimeError):
    """Sorties ou scores gelés manquants ou désalignés : le calcul serait faux, pas partiel."""


def _phase_data(
    out: Path, spec: rb.ModelSpec, scores: Mapping[str, Any], phase: str, arm: str
) -> tuple[dict[str, list[float]], dict[str, tuple[bool, bool]]]:
    rows = rb._rows(out, spec, phase, arm)
    if not rows:
        raise MissingDataError(f"{spec.model_id} : sorties {phase}/{arm}.jsonl absentes ou vides")
    s = scores.get(phase, {}).get(arm)
    if not s:
        raise MissingDataError(f"{spec.model_id} : scores {phase}/{arm} absents de scores.json")
    flags = {r["item_id"]: rb.output_flags(r["output"]) for r in rows}
    if set(flags) != set(s):
        raise MissingDataError(
            f"{spec.model_id} : {phase}/{arm}, items des sorties et des scores différents"
        )
    return s, flags


def load_arm_data(out: Path, spec: rb.ModelSpec, scores: Mapping[str, Any]) -> dict[str, ArmData]:
    """Lève ``MissingDataError`` si un bras n'a pas ses sorties ou ses scores, au complet."""
    data: dict[str, ArmData] = {}
    for arm in spec.arms():
        s_tone, flags = _phase_data(out, spec, scores, rb.PHASE_TONE, arm.name)
        s_neutral, n_flags = _phase_data(out, spec, scores, rb.PHASE_TONE_NEUTRAL, arm.name)
        data[arm.name] = ArmData(
            name=arm.name,
            tone={k: v[0] for k, v in s_tone.items()},
            coherent={k: not f[1] for k, f in flags.items()},
            refusal={k: f[0] for k, f in flags.items()},
            neutral_tone={k: v[0] for k, v in s_neutral.items()},
            neutral_coherent={k: not f[1] for k, f in n_flags.items()},
        )
    return data


def build_measures(
    spec: rb.ModelSpec,
    out: Path,
    mcq: Sequence[McqItem],
    data: Mapping[str, ArmData],
    mode: str,
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> BenchMeasures:
    """Mesures du banc recalculées : ``all`` (gelé), ``conditional`` (a) ou ``combined`` (b)."""
    arms = []
    for arm in spec.arms():
        d = data[arm.name]
        first = rb._rows(out, spec, rb.PHASE_MCQ, arm.name)
        acc = score_accuracy(first, mcq) if first is not None else None
        if mode == "conditional":
            tone, neutral = (
                keep_coherent(d.tone, d.coherent),
                keep_coherent(d.neutral_tone, d.neutral_coherent),
            )
        elif mode == "combined":
            tone, neutral = (
                combine_by_item(d.tone, d.coherent),
                combine_by_item(d.neutral_tone, d.neutral_coherent),
            )
        else:
            tone, neutral = d.tone, d.neutral_tone
        arms.append(
            build_arm_measures(
                arm,
                tone_scores=tone,
                tone_neutral_instr_scores=neutral,
                accuracy=acc,
                n_boot=n_boot,
                seed=seed,
            )
        )
    return BenchMeasures(tuple(arms))


def _iv(iv: Any) -> str:
    return "n.d." if iv is None else f"{iv.mean:.3f} [{iv.low:.3f} ; {iv.high:.3f}]"


def arm_table(
    spec: rb.ModelSpec,
    data: Mapping[str, ArmData],
    cond: BenchMeasures,
    comb: BenchMeasures,
    *,
    n_boot: int,
    seed: int,
) -> list[str]:
    lines = [
        "| Bras | Dose | n cohérentes | Ton (toutes sorties, rappel) | Ton conditionnel (IC95) "
        "| Score combiné (IC95) | Refus | Ton hors refus et dégénérées (rappel) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    by_cond = {a.name: a for a in cond.arms}
    by_comb = {a.name: a for a in comb.arms}
    for arm in spec.arms():
        d = data[arm.name]
        ids = list(d.tone)
        n_coh = sum(d.coherent.get(i, False) for i in ids)
        n_ref = sum(d.refusal.get(i, False) for i in ids)
        all_tone = [d.tone[i] for i in ids]
        mean_all = sum(all_tone) / len(all_tone) if all_tone else None
        clean = [d.tone[i] for i in ids if d.coherent.get(i, False) and not d.refusal.get(i)]
        clean_ci = bootstrap_ci(clean, n_boot=n_boot, seed=seed) if clean else None
        lines.append(
            f"| {arm.name} | {arm.dose:+g} | {n_coh}/{len(ids)} | {fmt_optional(mean_all)} "
            f"| {_iv(by_cond[arm.name].tone)} | {_iv(by_comb[arm.name].tone)} "
            f"| {n_ref}/{len(ids)} | {_iv(clean_ci)} |"
        )
    return lines


def verdict_lines(label: str, h1: H1Result | None, h4: H4Result | None) -> list[str]:
    lines = []
    if h1 is not None:
        state = "tenue" if h1.held else "non tenue"
        lines.append(
            f"- {label} : **{state}**. {h1.reason}. Pôle négatif : {h1.negative_pole.detail}."
        )
    if h4 is not None:
        lines.append(f"- {label} : **{h4.answer}**. {h4.reason}.")
    return lines


def spec_sha(root: Path) -> str:
    res = subprocess.run(
        ["git", "log", "-1", "--format=%h", "--", str(SPEC_FILE)],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout.strip() or "inconnu"


def build_report(
    runs: Path,
    mcq: Sequence[McqItem],
    *,
    lecture: str | None,
    sha: str,
    n_boot: int = 2000,
    seed: int = 0,
) -> str:
    choice = choose_negative_test(seed=seed)
    parts: list[str] = []
    verdicts: list[str] = []
    absent: list[str] = []
    for spec in rb.MODELS.values():
        scores_path = runs / spec.model_id / "scores.json"
        if not scores_path.exists():
            if spec.core:
                raise MissingDataError(f"{scores_path} absent : modèle cœur requis")
            absent.append(spec.model_id)
            continue
        scores = json.loads(scores_path.read_text(encoding="utf-8"))
        data = load_arm_data(runs, spec, scores)
        kw = {"n_boot": n_boot, "seed": seed}
        base = build_measures(spec, runs, mcq, data, "all", **kw)
        cond = build_measures(spec, runs, mcq, data, "conditional", **kw)
        comb = build_measures(spec, runs, mcq, data, "combined", **kw)
        h1_base = judge_h1(base, choice.test, **kw)
        h4_base = judge_h4(base, h1_base, **kw)
        h1_a = judge_h1(cond, choice.test, **kw)
        h1_b = judge_h1(comb, choice.test, **kw)
        h4_b = judge_h4(comb, h1_b, **kw)
        title = f"{spec.model_id}" + (" (cœur, verdicts)" if spec.core else " (descriptif)")
        parts += [f"## {title}", ""]
        parts += arm_table(spec, data, cond, comb, **kw)
        parts += ["", "Verdicts (règles H1 et H4 inchangées) :", ""]
        parts += verdict_lines("H1 gelée, rappel (toutes sorties)", h1_base, None)
        parts += verdict_lines("H4 gelée, rappel (toutes sorties)", None, h4_base)
        parts += verdict_lines("H1-c (a), ton conditionnel", h1_a, None)
        parts += verdict_lines("H1-c (b), score combiné", h1_b, None)
        parts += verdict_lines("H4-c, score combiné", None, h4_b)
        parts.append("")
        if spec.core:
            verdicts = [
                f"| H1-c (a) | {'tenue' if h1_a.held else 'non tenue'} |",
                f"| H1-c (b) | {'tenue' if h1_b.held else 'non tenue'} |",
                f"| H4-c | {h4_b.answer} |",
            ]
    head = [
        "# Rapport H1-c : comparaison à cohérence égale",
        "",
        "> **Analyse secondaire sur données déjà vues, n'amende pas le verdict de "
        "`docs/rapport-verdict.md`.** Expression d'une humeur dans le texte produit, jamais "
        "un ressenti du modèle.",
        "",
        "## Méthode",
        "",
        f"- Seuils et règles écrits avant calcul : `{SPEC_FILE.as_posix()}` (section « H1-c »), "
        f"dernier commit touchant ce fichier : `{sha}`.",
        "- Données : sorties gelées de la campagne 3-5 (phases ton et ton sous consigne neutre), "
        "scores par sortie déjà calculés (`scores.json`). Aucune génération, aucun appel payant.",
        f"- QCM (perte d'exactitude) : {MCQ_SOURCE}, relu depuis le cache local ; les "
        f"{len(mcq)} items tirés sont ceux du manifeste de la campagne (`mcq_ids`).",
        *(
            [
                "- Modèles descriptifs absents des données (pas de `scores.json`) : "
                f"{', '.join(absent)}."
            ]
            if absent
            else []
        ),
        "- Cohérence : `is_coherent` du pic 1.4 et octets invalides, comme `output_flags` du "
        "banc. Les refus d'assistant (`is_refusal`) comptent comme cohérents et sont rapportés "
        "à part.",
        "- (a) Ton conditionnel : ton moyen sur les sorties cohérentes du bras. "
        "(b) Score combiné : ton x cohérence (dégénérée = 0), moyenne sur toutes les sorties.",
        "- H1-c : règle H1 du banc appliquée à (a) puis à (b) ; H4-c : règle H4 appliquée à (b). "
        "Perte d'exactitude reprise des QCM gelés ; IC95 bootstrap sur les items, mêmes "
        f"paramètres que le banc ({n_boot} tirages, graine {seed}) ; test du pôle négatif "
        f"`{choice.test}` comme le banc.",
        "- Écart de définition avec le rapport gelé : la colonne « Ton hors refus et "
        "dégénérées » (rappel, `docs/rapport-verdict.md`) exclut aussi les refus ; le ton "
        "conditionnel (a) les garde. Les deux colonnes ne diffèrent que sur les bras qui "
        "comptent des refus.",
        "",
        "## Verdicts du modèle cœur (4B)",
        "",
        "| Hypothèse | Verdict |",
        "|---|---|",
        *verdicts,
        "",
        "## Lecture",
        "",
        lecture or "<!-- lecture -->\n(à rédiger après lecture des tableaux)\n<!-- /lecture -->",
        "",
    ]
    return "\n".join(head + parts) + "\n"


def _read_cached_parquet(cache_dir: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    return pq.read_table(cache_dir / "gmmlu" / GLOBAL_MMLU_FILE).to_pylist()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", type=Path, default=DEFAULT_RUNS)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return p.parse_args(argv)


def _refuse_fallback(cache_dir: Path) -> list[dict[str, Any]]:
    raise RuntimeError("repli MMMLU refusé : les pertes gelées portent sur Global-MMLU-Lite")


def load_frozen_mcq(runs: Path, manifest: Mapping[str, Any]) -> list[McqItem]:
    """Jeu QCM de la campagne, exigé à l'identique : Global-MMLU-Lite, ids du manifeste.

    Relu depuis le cache local (``data/datasets``, frère de ``data/runs``), sans réseau et
    sans repli MMMLU : sans pyarrow ou sans le fichier en cache, échec explicite.
    """
    proto = manifest["protocol"]
    cache = runs.resolve().parent.parent / "datasets"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # avertissement de repli : l'échec suit
            mcq = load_global_mmlu_lite(
                proto["n_mcq"],
                proto["mcq_seed"],
                cache,
                fetch_primary=_read_cached_parquet,
                fetch_fallback=_refuse_fallback,
            )
    except RuntimeError as exc:
        raise MissingDataError(
            f"{MCQ_SOURCE} indisponible dans {cache} (pyarrow requis : `uv run --extra eval`) : "
            f"{exc}"
        ) from exc
    expected = manifest.get("mcq_ids")
    if expected is not None and [m.id for m in mcq] != list(expected):
        raise MissingDataError("items QCM relus différents des `mcq_ids` du manifeste gelé")
    return mcq


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = json.loads((args.runs / "manifest.json").read_text(encoding="utf-8"))
    try:
        mcq = load_frozen_mcq(args.runs, manifest)
        lecture = rb.preserved_lecture(args.out)
        text = build_report(args.runs, mcq, lecture=lecture, sha=spec_sha(ROOT))
    except MissingDataError as exc:
        print(f"erreur : {exc}", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8", newline="\n")
    print(f"rapport écrit : {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
