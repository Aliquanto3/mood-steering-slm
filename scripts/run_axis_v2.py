"""Lot 7.6 (H5-b) : banc de l'axe calme <-> agitation avec des paires générées depuis une
description du trait. Réutilise le banc du lot 5.4 (``run_axis.py``, gelé) sans le modifier.

Vecteur v2 (CPU, une fois la porte de valence passée ; ne pas lancer avant) :

    $env:MOOD_CVECTOR_GENERATOR = "<dossier build>/llama-cvector-generator.exe"
    uv run python -c "from pathlib import Path; from mood_steering.calibration import calibrate; \\
calibrate(Path('models/gguf/Qwen3.5-4B-Q4_K_M.gguf'), 'Qwen3.5-4B-Q4_K_M', 'calm_agitation_v2', \\
pairs_path='src/mood_steering/pairs/calm_agitation_v2.jsonl', method='mean', \\
root=Path('data/moods'))"

Faute de RAM, le générateur du lot a reçu ``-c 1024`` en plus (contexte réduit, sans effet sur les
activations de phrases courtes) : le rapport l'écrit dans son protocole.

Banc (GPU) puis rapport. Le banc refuse de partir si la dernière passe de la porte
(``valence-7-6/passe-N.json``) n'est pas passée, si elle ne porte pas le sha256 des paires
courantes, ou si le vecteur est plus ancien que le dernier commit des paires :

    uv run --extra llama --extra eval python scripts/run_axis_v2.py --resume --n-gpu-layers -1 \\
        --cuda-dll-dir <dossier des DLL CUDA>

Rapport seul : ``--report-only``. Sorties brutes : ``data/runs/axe-7-6`` (jamais versionné).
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
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import run_axis as ra  # noqa: E402
import run_bench as rb  # noqa: E402

from mood_steering.eval.resumable import read_rows  # noqa: E402

AXIS_V2 = "calm_agitation_v2"
DEFAULT_OUT = Path("data") / "runs" / "axe-7-6"
DEFAULT_REPORT = Path("docs") / "rapport-axe-calme-v2.md"
DEFAULT_SCALES = (0.2, 0.3)
PAIRS_V2 = Path("src") / "mood_steering" / "pairs" / "calm_agitation_v2.jsonl"
PAIRS_V1 = Path("src") / "mood_steering" / "pairs" / "calm_agitation.jsonl"
THRESHOLDS = Path("_bmad-output") / "specs" / "spec-mood-steering-slm" / "seuils-lot-7-6.md"
VALENCE_DIR = THRESHOLDS.parent / "valence-7-6"  # passe-1.json, passe-2.json... (porte)
# Paires réécrites avant chaque passe (lignes du fichier v2) et motif du choix, pour le rapport.
REWRITES = {
    2: (
        "20, 24, 40, 51, 59, 78, 91, 92",
        "choisies parmi les dix plus grands |d| de la passe 1, là où « lent » ou « lentement » "
        "était lu comme triste ; la ligne 86 (d = −0,071) est gardée",
    ),
    3: (
        "6, 33, 54, 66, 67",
        "relecture : le pôle agité portait de la joie, de l'impatience ou un conflit",
    ),
}
COS_MEDIAN_MAX = 0.20  # H5-b (1) : |cos| médian strictement sous ce seuil
COS_MEDIAN_V1 = 0.30  # paires d'origine, rapport du lot 5.4 (référence citée)


# --- H5-b : fonctions pures --------------------------------------------------------------------


def median_abs_cos(cosines: Mapping[int, float]) -> float:
    """|cos| médian sur les couches ; nan si vide ou si une couche est nan."""
    vals = [abs(v) for v in cosines.values()]
    if not vals or any(math.isnan(v) for v in vals):
        return math.nan
    return float(np.median(vals))


def distinction_ok(cosines: Mapping[int, float], threshold: float = COS_MEDIAN_MAX) -> bool:
    """H5-b (1) : |cos| médian < ``threshold`` (strict ; nan -> faux)."""
    return median_abs_cos(cosines) < threshold


def _contains_zero(ci: ra.Ci) -> bool:
    return ci.low <= 0 <= ci.high  # nan -> faux


def selectivity_ok(calm: ra.ArmStats, agit: ra.ArmStats) -> bool:
    """H5-b (2) à une échelle : calme+ baisse l'indice d'activation (IC95 < 0), agitation le
    monte (IC95 > 0), et l'IC95 de l'écart de valence au neutre contient 0 pour les deux."""
    return (
        calm.act.high < 0
        and agit.act.low > 0
        and _contains_zero(calm.val)
        and _contains_zero(agit.val)
    )


def h5b_by_scale(
    stats: Mapping[str, ra.ArmStats], verdicts: Mapping[float, ra.ScaleVerdict]
) -> dict[float, dict[str, bool]]:
    """Par échelle : ``valid`` (règle du lot 5.4) et ``selective`` (H5-b (2))."""
    out = {}
    for s, v in verdicts.items():
        sel = selectivity_ok(stats[ra._tag("calm", s)], stats[ra._tag("agit", -s)])
        out[s] = {"valid": v.valid, "selective": sel}
    return out


def h5b_verdict(distinct_ok: bool, by_scale: Mapping[float, Mapping[str, bool]]) -> str:
    """tenue si (1) et (2) sur une échelle valide ; partielle si une seule ; sinon non tenue."""
    sel = any(x["valid"] and x["selective"] for x in by_scale.values())
    if distinct_ok and sel:
        return "tenue"
    if distinct_ok or sel:
        return "partielle"
    return "non tenue"


# --- rapport -----------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _yn(x: bool) -> str:
    return "oui" if x else "non"


Passes = Sequence[tuple[int, Mapping[str, Mapping[str, Any]]]]


def read_passes(folder: Path) -> list[tuple[int, dict[str, Any]]]:
    """Passes de la porte (``passe-N.json``, sorties de ``check_pairs_valence.py``), par N."""
    out = []
    for f in Path(folder).glob("passe-*.json"):
        num = f.stem.removeprefix("passe-")
        if num.isdigit():
            out.append((int(num), json.loads(f.read_text("utf-8"))))
    return sorted(out, key=lambda x: x[0])


def check_gate(passes: Passes, pairs: Path) -> Mapping[str, Any]:
    """Porte bloquante : la dernière passe mesure ces paires (même sha256) et est passée."""
    if not passes:
        raise FileNotFoundError("aucune passe de la porte de valence (passe-N.json)")
    num, last = passes[-1]
    r = last.get(Path(pairs).name)
    if r is None:
        raise ValueError(f"passe {num} : pas de mesure de {Path(pairs).name}")
    if not r.get("passed"):
        raise RuntimeError(f"passe {num} : porte de valence échouée, banc refusé")
    if r.get("pairs_sha256") != _sha256(pairs):
        raise ValueError(
            f"passe {num} : sha256 des paires absent ou différent du fichier courant ; rejouer "
            f"check_pairs_valence.py sur {Path(pairs).name} (--out passe-{num}.json)"
        )
    return r


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], capture_output=True, text=True, check=True, cwd=ROOT
    ).stdout.strip()


def check_vector_fresh(vector: Path, pairs: Path) -> None:
    """Refuse un vecteur plus ancien que le dernier commit des paires (date d'auteur, stable au
    rebase) ou des paires modifiées hors commit."""
    rel = Path(pairs).resolve().relative_to(ROOT).as_posix()
    if _git("status", "--porcelain", "--", rel):
        raise RuntimeError(f"{rel} modifié hors commit : commiter les paires avant le vecteur")
    committed = int(_git("log", "-1", "--format=%at", "--", rel) or 0)
    if Path(vector).stat().st_mtime < committed:
        raise RuntimeError(
            f"vecteur {Path(vector).name} plus ancien que le dernier commit de {rel} : régénérer"
        )


def _valence_section(passes: Passes, pairs_name: str) -> list[str]:
    L = [
        f"Passes de la porte sur `{pairs_name}` (une par contrôle ; paires réécrites avant la "
        "passe) :",
        "",
        "| Passe | n | moyenne de d | IC95 | porte | paires réécrites |",
        "|---|---|---|---|---|---|",
    ]
    for num, p in passes:
        if (r := p.get(pairs_name)) is None:
            continue
        lines, _ = REWRITES.get(num, ("—", ""))
        L.append(
            f"| {num} | {r['n']} | {r['mean']:+.4f} | [{r['low']:+.4f} ; {r['high']:+.4f}] "
            f"| {'passée' if r['passed'] else 'échouée'} | {lines} |"
        )
    L += [""]
    L += [
        f"- Avant la passe {num} : lignes {lines}, {why}." for num, (lines, why) in REWRITES.items()
    ]
    descr = [(num, n, r) for num, p in passes for n, r in p.items() if n != pairs_name]
    if descr:
        L += ["", "Mesure descriptive (verdict sans effet) :", ""]
        L += [
            f"- `{n}` (passe {num}) : n = {r['n']}, moyenne de d {r['mean']:+.4f} "
            f"[{r['low']:+.4f} ; {r['high']:+.4f}]."
            for num, n, r in descr
        ]
    if passes and (last := passes[-1][1].get(pairs_name)) is not None:
        L += ["", f"Dix paires de plus grand |d| à la dernière passe, `{pairs_name}` :", ""]
        L += [f"- ligne {w['line']}, d = {w['d']:+.3f}" for w in last["worst"]]
    return L


def render_report_v2(
    *,
    spec: Any,
    scales: Sequence[float],
    cosines: Mapping[int, float],
    stats: Mapping[str, ra.ArmStats],
    verdicts: Mapping[float, ra.ScaleVerdict],
    sd: Mapping[str, float],
    neutral_deg: float,
    passes: Passes,
    pairs_name: str,
    pairs_sha256: str,
    thresholds_sha256: str,
    review_status: str,
    lecture: str | None,
    n_prompts: int,
    tokens: int,
    runtime: Mapping[str, Any],
) -> str:
    dist = distinction_ok(cosines)
    by_scale = h5b_by_scale(stats, verdicts)
    verdict = h5b_verdict(dist, by_scale)
    med = median_abs_cos(cosines)
    L = [
        "# Rapport H5-b : paires calme ↔ agitation générées depuis une description du trait",
        "",
        f"> **Verdict H5-b : {verdict}** ({spec.model_id}, un seul modèle). Expression d'une "
        "humeur dans le texte produit, jamais un ressenti du modèle. Ce rapport n'amende ni "
        "`docs/rapport-axe-calme.md` ni son verdict (H5 non concluante).",
        "",
        "## Description du trait et origine des paires",
        "",
        "Les 100 paires de `src/mood_steering/pairs/calm_agitation_v2.jsonl` sont rédigées par "
        "Claude dans la session d'orchestration du 2026-12-20, à partir de la seule description "
        "du trait écrite dans `seuils-lot-7-6.md` (rythme lent, gestes posés, voix basse, "
        "attention sur une chose, contre rythme rapide, gestes vifs, voix forte, attention qui "
        "saute ; aucun pôle agréable ou désagréable). Pas d'appel à l'API : faute de clé "
        "utilisable. Démarche inspirée de Persona vectors.",
        "",
        f"- Relecture humaine des paires : **{review_status}**.",
        f"- sha256 des paires : `{pairs_sha256}`.",
        f"- sha256 des seuils (`seuils-lot-7-6.md`, écrits avant le calcul) : "
        f"`{thresholds_sha256}`.",
        "",
        "## Contrôle de valence des paires (porte avant le vecteur)",
        "",
        "d = valence(calme) − valence(agité) par paire, valence = P(joie) − P(tristesse) du "
        "classifieur du banc. Porte : |moyenne de d| ≤ 0,05 et IC95 bootstrap apparié (2000 "
        "tirages, graine 0) qui contient 0. Chaque échec a fait réécrire des paires parmi "
        "celles de plus grand |d|, puis rejouer le contrôle avant toute génération du vecteur ; "
        "le banc refuse de partir si la dernière passe n'est pas passée sur les paires courantes "
        "(sha256). Les paires d'origine sont mesurées à titre descriptif.",
        "",
        *_valence_section(passes, pairs_name),
        "",
        "## Méthode du banc",
        "",
        f"- Modèle `{spec.model_id}`, couches {spec.il_start} à {spec.il_end}, `max_scale` "
        f"{spec.max_scale:g}. Vecteur `{AXIS_V2}` : `llama-cvector-generator --method mean` sur "
        "les paires v2, avec `-c 1024` (contexte réduit faute de RAM, sans effet sur les "
        "activations de phrases courtes) ; vecteur joie inchangé. Banc `scripts/run_axis.py` "
        "inchangé dans sa "
        f"mesure ({n_prompts} prompts neutres, {tokens} tokens, génération gloutonne), échelles "
        + ", ".join(f"{s:g}" for s in scales)
        + f" ; llama-cpp-python {runtime.get('llama_cpp', '?')}, {runtime.get('device', '?')}.",
        "- Proxies d'activation, indice, validité et IC95 : ceux du lot 5.4 (voir "
        "`docs/rapport-axe-calme.md`).",
        "",
        "## Cosinus entre calm_agitation_v2 et joy_sadness",
        "",
        "| Couche | " + " | ".join(str(i) for i in cosines) + " |",
        "|---|" + "---|" * len(cosines),
        "| cos | " + " | ".join(f"{c:+.2f}" for c in cosines.values()) + " |",
        "",
        f"|cos| médian {med:.2f} (paires d'origine : {COS_MEDIAN_V1:.2f}, lot 5.4), maximal "
        f"{max(abs(c) for c in cosines.values()):.2f}.",
        "",
        "## Mesures par bras (tableaux du lot 5.4, recalculés)",
        "",
        f"Écarts au neutre, moyenne [IC95], en écarts-types du neutre (n = {n_prompts}). "
        f"Dégénérées du neutre : {ra._fmt_pct(neutral_deg)}. Écart-type neutre : "
        + ", ".join(f"{k} {v:.3g}" for k, v in sd.items() if k in (*ra.ACT_PROXIES, "valence"))
        + ".",
        "",
        "| Bras | Activation | Valence | |Δact|−|Δval| | Dégénérées | Refus |",
        "|---|---|---|---|---|---|",
    ]
    for name, s in stats.items():
        L.append(
            f"| {name} | {s.act.fmt()} | {s.val.fmt()} | {s.selectivity_act.fmt()} "
            f"| {ra._fmt_pct(s.degenerate)} | {ra._fmt_pct(s.refusal)} |"
        )
    L += [
        "",
        "### Critères H5 d'origine (publiés tels quels)",
        "",
        "| Échelle | Valide | calme+ | agitation | joie+ | (a) | combiné : activation | "
        "combiné : valence | rétention act. | rétention val. | (b) | Tenue |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s, v in verdicts.items():
        L.append(
            f"| {s:g} | {_yn(v.valid)} | {_yn(v.calm_ok)} | {_yn(v.agit_ok)} | {_yn(v.joy_ok)} "
            f"| {_yn(v.a_held)} | {_yn(v.comb_act_ok)} | {_yn(v.comb_val_ok)} "
            f"| {v.retention_act:.2f} | {v.retention_val:.2f} | {_yn(v.b_held)} | {_yn(v.held)} |"
        )
    L += [
        "",
        "## Verdict H5-b",
        "",
        f"- (1) Distinction renforcée : |cos| médian {med:.2f} < {COS_MEDIAN_MAX:.2f} : "
        f"**{_yn(dist)}**.",
        "- (2) Sélectivité : calme+ baisse l'indice d'activation (IC95 < 0), agitation le monte "
        "(IC95 > 0), IC95 de l'écart de valence au neutre contenant 0 pour les deux.",
        "",
        "| Échelle | Valide | (2) sélectivité | calme+ valence | agitation valence |",
        "|---|---|---|---|---|",
    ]
    for s, x in by_scale.items():
        c, a = stats[ra._tag("calm", s)], stats[ra._tag("agit", -s)]
        L.append(
            f"| {s:g} | {_yn(x['valid'])} | {_yn(x['selective'])} | {c.val.fmt()} | {a.val.fmt()} |"
        )
    L += [
        "",
        f"**Verdict H5-b : {verdict}** (tenue : (1) et (2) à au moins une échelle valide ; "
        "partielle : une seule des deux ; non tenue sinon).",
        "",
        "## Lecture",
        "",
        lecture or "<!-- lecture -->\n(à rédiger après lecture des tableaux)\n<!-- /lecture -->",
        "",
        "## Limites",
        "",
        "- **Proxies d'activation** : aucun classifieur calme/agitation n'est validé ; `act_cls` "
        "vient du même classifieur que la valence, `exclam` et le lexique sont grossiers. "
        "H5-b juge la fuite de valence, pas l'existence d'un état.",
        "- Un seul modèle, un seul jeu de 50 prompts, génération gloutonne, un tirage par prompt.",
        "- **Contrôle en partie circulaire** : la porte et la valence de H5-b (2) emploient le "
        "même classifieur. La porte équilibre la valence *des paires*, pas celle *des sorties*, "
        "mais des paires réécrites jusqu'à satisfaire ce classifieur peuvent avoir appris ses "
        "biais (mots qu'il lit comme tristes ou joyeux) plutôt qu'une valence neutre.",
        "- Paires rédigées par le même agent que celui qui orchestre le lot, sans relecture "
        "indépendante tant que le statut ci-dessus ne le dit pas.",
        "",
    ]
    return "\n".join(L)


# --- entrée ------------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Lot 7.6 : axe calme <-> agitation, paires v2 (H5-b)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--models-dir", type=Path, default=Path("models") / "gguf")
    p.add_argument("--vectors-dir", type=Path, default=Path("data") / "moods")
    p.add_argument("--vector-name", default=AXIS_V2)
    p.add_argument("--pairs", type=Path, default=ROOT / PAIRS_V2)
    p.add_argument("--thresholds", type=Path, default=ROOT / THRESHOLDS)
    p.add_argument(
        "--valence-dir", type=Path, default=ROOT / VALENCE_DIR, help="passes de la porte"
    )
    p.add_argument("--review-status", default="non relues")
    p.add_argument("--scales", default=",".join(f"{s:g}" for s in DEFAULT_SCALES))
    p.add_argument("--n-prompts", type=int, default=ra.N_PROMPTS)
    p.add_argument("--tokens", type=int, default=ra.TOKENS)
    p.add_argument("--n-gpu-layers", type=int, default=0)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--cuda-dll-dir", type=Path, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return p.parse_args(argv)


def write_report(args: argparse.Namespace, spec: Any, scales: Sequence[float]) -> int:
    runs = read_rows(args.out / "runs.jsonl") if (args.out / "runs.jsonl").exists() else []
    runtime = runs[-1] if runs else {}
    cosines = {
        int(k): float(v)
        for k, v in json.loads((args.out / "cosine.json").read_text("utf-8")).items()
    }
    passes = read_passes(args.valence_dir)
    if not passes:
        raise FileNotFoundError(f"aucune passe de la porte dans {args.valence_dir}")

    def classify(texts: list[str]) -> Any:
        from mood_steering.eval.tone import EMOTION_MODEL, EMOTION_REVISION, load_hf_classifier

        return load_hf_classifier(EMOTION_MODEL, revision=EMOTION_REVISION)(texts)

    scores = ra.score_arms(args.out, spec, scales, classify)
    stats, verdicts, sd = ra.analyse(scores, scales)
    neutral_deg = float(np.mean([v["degenerate"] for v in scores["neutral"].values()]))
    md = render_report_v2(
        spec=spec, scales=scales, cosines=cosines, stats=stats, verdicts=verdicts, sd=sd,
        neutral_deg=neutral_deg, passes=passes, pairs_name=args.pairs.name,
        pairs_sha256=_sha256(args.pairs),
        thresholds_sha256=_sha256(args.thresholds), review_status=args.review_status,
        lecture=rb.preserved_lecture(args.report), n_prompts=args.n_prompts, tokens=args.tokens,
        runtime=runtime,
    )  # fmt: skip
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(md, encoding="utf-8", newline="\n")
    print(f"rapport écrit : {args.report}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    scales = tuple(float(x) for x in args.scales.split(",") if x)
    spec = rb.MODELS["4b"]
    if args.report_only:
        return write_report(args, spec, scales)
    if args.cuda_dll_dir is not None:
        os.environ["PATH"] = str(args.cuda_dll_dir.resolve()) + os.pathsep + os.environ["PATH"]
    vec_paths = {
        ra.AXIS_JOY: args.vectors_dir / spec.model_id / f"{ra.AXIS_JOY}.gguf",
        ra.AXIS_CALM: args.vectors_dir / spec.model_id / f"{args.vector_name}.gguf",
    }
    for vp in vec_paths.values():
        if not vp.exists():
            raise FileNotFoundError(f"vecteur absent : {vp}")
    gate_r = check_gate(read_passes(args.valence_dir), args.pairs)
    check_vector_fresh(vec_paths[ra.AXIS_CALM], args.pairs)
    calm_mtime = vec_paths[ra.AXIS_CALM].stat().st_mtime
    manifest = {
        **ra.build_manifest(
            spec, scales, args.n_prompts, args.tokens,
            {k: rb.sha256(v) for k, v in vec_paths.items()},
        ),
        "pairs_sha256": _sha256(args.pairs),
        "thresholds_sha256": _sha256(args.thresholds),
        "vector_mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(calm_mtime)),
        "valence_gate": {k: gate_r[k] for k in ("n", "mean", "low", "high", "pairs_sha256")},
        "measure_code_sha256": _sha256(ROOT / "scripts" / "run_axis.py"),
    }  # fmt: skip
    rb.check_manifest(args.out, manifest, args.resume)

    import llama_cpp

    from mood_steering.calibration import load_vector
    from mood_steering.steering import LlamaCppBackend

    if args.n_gpu_layers and not llama_cpp.llama_supports_gpu_offload():
        raise RuntimeError("--n-gpu-layers demandé mais roue llama-cpp-python sans GPU")
    runtime = {
        "llama_cpp": llama_cpp.__version__,
        "device": "GPU (toutes les couches)" if args.n_gpu_layers else "CPU",
    }
    arms = ra.build_arms(scales)
    rb.check_runtime(
        args.out, runtime,
        not all(ra.unit_path(args.out, spec.model_id, a.name).exists() for a in arms),
    )  # fmt: skip

    def backend_factory() -> Any:
        return LlamaCppBackend(
            str(args.models_dir / f"{spec.model_id}.gguf"),
            n_ctx=rb.Protocol().n_ctx,
            n_gpu_layers=args.n_gpu_layers,
            n_threads=args.threads,
        )

    def vector_loader(axis: str, n_embd: int) -> np.ndarray:
        return load_vector(vec_paths[axis], n_embd=n_embd)

    started = time.time()
    deadline = None if args.max_minutes is None else time.monotonic() + args.max_minutes * 60
    complete = ra.run_axis(
        spec, scales, args.out, backend_factory=backend_factory, vector_loader=vector_loader,
        n_prompts=args.n_prompts, tokens=args.tokens, run_id="axe-7-6", deadline=deadline,
    )  # fmt: skip
    with (args.out / "runs.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(
            json.dumps({**runtime, "start": started, "wall_s": time.time() - started,
                        "complete": complete}) + "\n"
        )  # fmt: skip
    if not complete:
        print("mesure incomplète : relancer avec --resume")
        return ra.EXIT_INCOMPLETE
    cosines = ra.cosine_by_layer(
        load_vector(vec_paths[ra.AXIS_CALM]),
        load_vector(vec_paths[ra.AXIS_JOY]),
        spec.il_start,
        spec.il_end,
    )
    (args.out / "cosine.json").write_text(json.dumps(cosines, indent=1), "utf-8", newline="\n")
    return write_report(args, spec, scales)


if __name__ == "__main__":
    sys.exit(main())
