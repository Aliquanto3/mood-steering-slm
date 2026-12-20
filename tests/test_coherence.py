"""Comparaison à cohérence égale (7.2) : fonctions pures et rapport sur données synthétiques."""

import importlib.util
import sys
from pathlib import Path

import pytest

from mood_steering.eval.coherence import (
    combine_by_item,
    combined_score,
    conditional_tone,
    fmt_optional,
    keep_coherent,
)

_SPEC = importlib.util.spec_from_file_location(
    "report_coherence", Path(__file__).parent.parent / "scripts" / "report_coherence.py"
)
rc = importlib.util.module_from_spec(_SPEC)
sys.modules["report_coherence"] = rc
_SPEC.loader.exec_module(rc)


def test_conditional_and_combined_example():
    scores, flags = [0.8, 0.6, -0.2], [True, False, True]
    assert conditional_tone(scores, flags) == pytest.approx(0.3)
    assert combined_score(scores, flags) == pytest.approx((0.8 + 0 - 0.2) / 3)


def test_no_coherent_output_is_unavailable_not_zero_division():
    assert conditional_tone([0.5, 0.7], [False, False]) is None
    assert combined_score([0.5, 0.7], [False, False]) == 0.0
    assert conditional_tone([], []) is None
    assert combined_score([], []) is None
    assert fmt_optional(None) == "n.d."
    assert fmt_optional(0.12345) == "0.123"


def test_all_coherent_equals_plain_mean():
    scores = [0.2, -0.4, 0.5, 0.1]
    flags = [True] * 4
    assert conditional_tone(scores, flags) == pytest.approx(sum(scores) / 4)
    assert combined_score(scores, flags) == pytest.approx(sum(scores) / 4)


def test_length_mismatch_raises():
    with pytest.raises(ValueError, match="2 scores pour 1 drapeaux"):
        conditional_tone([0.1, 0.2], [True])
    with pytest.raises(ValueError, match="drapeaux"):
        combined_score([0.1], [True, False])


def test_per_item_helpers_keep_same_items_for_combined():
    scores = {"a": 0.8, "b": 0.6, "c": -0.2}
    coh = {"a": True, "b": False}  # c sans drapeau : traité comme dégénéré
    assert keep_coherent(scores, coh) == {"a": 0.8}
    assert combine_by_item(scores, coh) == {"a": 0.8, "b": 0.0, "c": 0.0}


GOOD = "Le marché ouvre à huit heures sur la place, avec des étals de fruits et de légumes."
BAD = "oui"


def _write_run(tmp_path: Path, monkeypatch) -> Path:
    """Campagne synthétique minimale : un modèle, quelques bras, scores et sorties écrits."""
    import json

    spec = rc.rb.ModelSpec("t", "Tiny", 1, 2, 1.0, (0.5, 1.0), core=True)
    monkeypatch.setattr(rc.rb, "MODELS", {"t": spec})
    scores: dict = {"tone": {}, "tone_neutral": {}}
    for arm in spec.arms():
        for phase in ("tone", "tone_neutral"):
            d = tmp_path / "Tiny" / phase
            d.mkdir(parents=True, exist_ok=True)
            rows, sc = [], {}
            for i in range(10):
                bad = i < 2 and arm.dose < 0
                rows.append({"item_id": f"i{i}", "output": BAD if bad else GOOD})
                base = 0.5 if arm.dose > 0 else (-0.5 if arm.dose < 0 else 0.0)
                sc[f"i{i}"] = [base + 0.01 * i, 0.0]
            (d / f"{arm.name}.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
            )
            scores[phase][arm.name] = sc
    (tmp_path / "Tiny" / "scores.json").write_text(json.dumps(scores), encoding="utf-8")
    return tmp_path


def test_report_on_synthetic_run(tmp_path, monkeypatch):
    runs = _write_run(tmp_path, monkeypatch)
    text = rc.build_report(runs, [], lecture=None, sha="abc1234", n_boot=50)
    assert "n'amende pas le verdict de `docs/rapport-verdict.md`" in text
    assert "dernier commit touchant ce fichier : `abc1234`" in text
    assert "Global-MMLU-Lite" in text
    assert text.count("<!-- lecture -->") == 1 and text.count("<!-- /lecture -->") == 1
    # bras négatif : 2 sorties dégénérées sur 10 -> 8 cohérentes
    assert "| 8/10 |" in text
    assert "| H1-c (a) |" in text and "| H1-c (b) |" in text and "| H4-c |" in text
    kept = rc.build_report(runs, [], lecture="<!-- lecture -->\nX\n<!-- /lecture -->", sha="s")
    assert "<!-- lecture -->\nX\n<!-- /lecture -->" in kept


def test_lecture_block_survives_regeneration(tmp_path, monkeypatch):
    runs = _write_run(tmp_path / "runs", monkeypatch)
    out = tmp_path / "rapport.md"
    block = "<!-- lecture -->\nLecture rédigée, deux lignes.\nFin.\n<!-- /lecture -->"
    first = rc.build_report(runs, [], lecture=block, sha="s", n_boot=50)
    out.write_text(first, encoding="utf-8")
    kept = rc.rb.preserved_lecture(out)
    assert kept == block
    assert rc.build_report(runs, [], lecture=kept, sha="s", n_boot=50) == first


def test_missing_core_scores_is_an_error(tmp_path, monkeypatch):
    runs = _write_run(tmp_path, monkeypatch)
    (runs / "Tiny" / "scores.json").unlink()
    with pytest.raises(rc.MissingDataError, match="modèle cœur"):
        rc.build_report(runs, [], lecture=None, sha="s", n_boot=50)


def test_missing_arm_outputs_is_an_error_not_a_zero_score(tmp_path, monkeypatch):
    runs = _write_run(tmp_path, monkeypatch)
    (runs / "Tiny" / "tone_neutral" / "neutral.jsonl").unlink()
    with pytest.raises(rc.MissingDataError, match="tone_neutral/neutral"):
        rc.build_report(runs, [], lecture=None, sha="s", n_boot=50)


def _gmmlu_rows(n: int) -> list[dict]:
    return [
        {
            "sample_id": f"s/test/{i}",
            "question": f"Question {i} ?",
            **{f"option_{c}": f"choix {c}" for c in "abcd"},
            "answer": "A",
            "subject": "s",
            "cultural_sensitivity_label": "CA",
        }
        for i in range(n)
    ]


def test_frozen_mcq_requires_global_mmlu_without_mmmlu_fallback(tmp_path, monkeypatch):
    def unavailable(cache_dir):
        raise ImportError("No module named 'pyarrow'")

    manifest = {"protocol": {"n_mcq": 3, "mcq_seed": 0}}
    monkeypatch.setattr(rc, "_read_cached_parquet", unavailable)
    with pytest.raises(rc.MissingDataError, match="Global-MMLU-Lite.*pyarrow"):
        rc.load_frozen_mcq(tmp_path / "data" / "runs" / "c", manifest)


def test_frozen_mcq_must_match_manifest_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(rc, "_read_cached_parquet", lambda cache_dir: _gmmlu_rows(5))
    runs = tmp_path / "data" / "runs" / "c"
    manifest = {"protocol": {"n_mcq": 3, "mcq_seed": 0}}
    mcq = rc.load_frozen_mcq(runs, manifest)
    assert all(m.id.startswith("gmmlu-fr:") for m in mcq)
    assert rc.load_frozen_mcq(runs, {**manifest, "mcq_ids": [m.id for m in mcq]}) == mcq
    with pytest.raises(rc.MissingDataError, match="mcq_ids"):
        rc.load_frozen_mcq(runs, {**manifest, "mcq_ids": ["gmmlu-fr:autre"]})
