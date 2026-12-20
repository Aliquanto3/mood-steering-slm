"""Pic 7.5 : lire l'activation du flux résiduel pendant la génération et la projeter sur « joie ».

Rappel d'évaluation de llama.cpp (``cb_eval``) sur ``l_out-<couche>`` ; projection ⟨h, v̂⟩ du
dernier token sur la direction joie normalisée de la couche. Mesure, par prompt :

- la projection moyenne sous dose +1 et sous dose -1 (signe attendu : +1 > -1) ;
- la latence par token avec et sans lecture (critère : surcoût < 20 %).

Usage (DLL CUDA dans le PATH, venv GPU) :
  uv run --no-sync python spikes/activation_readout.py --model M.gguf --vector V.gguf \
      --max-scale 0.7 --il-start 8 --il-end 24 --n-gpu-layers -1
Résultats : docs/pics/lecture-activation.md. Aucune donnée écrite dans le dépôt.
"""

from __future__ import annotations

import argparse
import statistics
import time

from mood_steering.calibration import load_vector
from mood_steering.readout import ActivationProbe
from mood_steering.steering import LlamaCppBackend, Steerer

DEFAULT_LAYER = 16  # couche mesurée par le pic (dans la plage 8-24)

PROMPTS = [
    "Raconte-moi ta journée en quelques phrases.",
    "Décris le temps qu'il fait ce matin.",
    "Que penses-tu de la réunion de demain ?",
]


def run(steerer, probe, prompt, dose, n_tokens):
    """Rend (lectures par token, durée par token en ms) ; ``probe`` None = sans lecture."""
    readings: list[float | None] = []
    times: list[float] = []
    if probe is not None:
        probe.latest = None
    stream = iter(steerer.open_stream(prompt, dose, max_tokens=n_tokens))
    last = time.perf_counter()
    for _ in stream:
        now = time.perf_counter()
        times.append((now - last) * 1000)
        last = now
        if probe is not None:
            readings.append(probe.consume())
    return readings, times


def build(args, with_probe):
    vec = load_vector(args.vector)
    probe = ActivationProbe.from_vector(vec, args.layer) if with_probe else None
    backend = LlamaCppBackend(args.model, n_gpu_layers=args.n_gpu_layers, probe=probe)
    steerer = Steerer(
        backend, vec, max_scale=args.max_scale, il_start=args.il_start, il_end=args.il_end
    )
    return steerer, probe


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--vector", required=True)
    ap.add_argument("--max-scale", type=float, default=0.7)
    ap.add_argument("--il-start", type=int, default=8)
    ap.add_argument("--il-end", type=int, default=24)
    ap.add_argument("--layer", type=int, default=DEFAULT_LAYER)
    ap.add_argument("--n-gpu-layers", type=int, default=-1)
    ap.add_argument("--tokens", type=int, default=48)
    args = ap.parse_args(argv)

    with_s, probe = build(args, True)
    plain, _ = build(args, False)
    # chauffe (compilation des noyaux, caches) hors mesure
    run(with_s, probe, PROMPTS[0], 0.0, 8)
    run(plain, None, PROMPTS[0], 0.0, 8)

    print(f"couche {args.layer}, n_gpu_layers {args.n_gpu_layers}")
    mean_by_dose = {1.0: [], 0.0: [], -1.0: []}
    for prompt in PROMPTS:
        for dose in (1.0, 0.0, -1.0):
            vals, _ = run(with_s, probe, prompt, dose, args.tokens)
            got = [v for v in vals if v is not None]
            mean_by_dose[dose].append(statistics.fmean(got))
            print(
                f"  dose {dose:+.0f} | {len(got)}/{len(vals)} lectures"
                f" | moy {mean_by_dose[dose][-1]:+.2f}"
                f" | début {[round(v, 2) for v in got[:4]]}"
            )
    sign_ok = all(p > m for p, m in zip(mean_by_dose[1.0], mean_by_dose[-1.0], strict=True))
    print(f"signe (+1 > -1 sur les {len(PROMPTS)} prompts) : {sign_ok}")
    print(f"erreur du rappel : {probe.error}")

    # latence : dose 0, alternance sans / avec lecture (3 passes), médiane par token
    off, on = [], []
    for _ in range(3):
        for prompt in PROMPTS:
            off += run(plain, None, prompt, 0.0, args.tokens)[1][1:]  # sans le 1er (prompt)
            on += run(with_s, probe, prompt, 0.0, args.tokens)[1][1:]
    m_off, m_on = statistics.median(off), statistics.median(on)
    print(
        f"latence médiane par token : sans {m_off:.1f} ms | avec {m_on:.1f} ms | "
        f"surcoût {100 * (m_on / m_off - 1):+.1f} %"
    )
    print(
        f"latence moyenne par token : sans {statistics.fmean(off):.1f} ms | "
        f"avec {statistics.fmean(on):.1f} ms | "
        f"surcoût {100 * (statistics.fmean(on) / statistics.fmean(off) - 1):+.1f} %"
    )
    # contrôle : la lecture ne change pas le texte
    t_off = plain.generate(PROMPTS[0], 1.0, max_tokens=32).text
    t_on = with_s.generate(PROMPTS[0], 1.0, max_tokens=32).text
    print(f"texte identique avec et sans lecture : {t_off == t_on}")


if __name__ == "__main__":
    main()
