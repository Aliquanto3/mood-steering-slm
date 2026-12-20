"""Lot 7.6 : porte de valence des paires, sans modèle ni réseau (classifieur synthétique)."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "check_pairs_valence",
    Path(__file__).parent.parent / "scripts" / "check_pairs_valence.py",
)
cpv = importlib.util.module_from_spec(_SPEC)
sys.modules["check_pairs_valence"] = cpv
_SPEC.loader.exec_module(cpv)

PAIRS_V2 = (
    Path(__file__).parent.parent / "src" / "mood_steering" / "pairs" / "calm_agitation_v2.jsonl"
)


def test_pair_diffs_values():
    assert cpv.pair_diffs([0.5, 0.1], [0.25, 0.3]) == pytest.approx([0.25, -0.2])


def test_pair_diffs_length_mismatch_and_empty():
    with pytest.raises(ValueError, match="2 phrases positives pour 1"):
        cpv.pair_diffs([0.0, 0.0], [0.0])
    with pytest.raises(ValueError, match="aucune paire"):
        cpv.pair_diffs([], [])


def test_gate_passes_on_symmetric_small_diffs():
    d = [0.01, -0.01] * 50
    g = cpv.gate(d)
    assert g["n"] == 100
    assert g["mean"] == pytest.approx(0.0)
    assert g["low"] < 0 < g["high"]
    assert g["passed"] is True


def test_gate_fails_when_mean_too_large_even_if_ci_contains_zero():
    # moyenne 0,1 > 0,05 mais très dispersé : l'IC contient 0
    d = [1.0, -0.8] * 5
    g = cpv.gate(d)
    assert g["mean"] == pytest.approx(0.1)
    assert g["ci_contains_zero"] is True
    assert g["mean_ok"] is False
    assert g["passed"] is False


def test_gate_fails_when_ci_excludes_zero_though_mean_small():
    d = [-0.02] * 100  # moyenne -0,02 (<= 0,05) mais IC réduit à un point sous 0
    g = cpv.gate(d)
    assert g["mean_ok"] is True
    assert g["ci_contains_zero"] is False
    assert g["passed"] is False


def test_gate_mean_bound_is_inclusive():
    # moyenne exactement 0,05 (et -0,05) : acceptée ; juste au-delà : refusée
    assert cpv.gate([0.05, 0.05])["mean"] == 0.05
    assert cpv.gate([0.05, 0.05])["mean_ok"] is True
    assert cpv.gate([-0.05, -0.05])["mean_ok"] is True
    assert cpv.gate([0.0501] * 3)["mean_ok"] is False


def test_gate_is_deterministic():
    d = [0.1, -0.2, 0.05, 0.0, 0.3, -0.1]
    assert cpv.gate(d) == cpv.gate(d)


def test_worst_pairs_ranking_by_abs_d_with_line_numbers():
    pos = ["a", "b", "c", "d"]
    neg = ["A", "B", "C", "D"]
    d = [0.1, -0.5, 0.3, -0.3]
    w = cpv.worst_pairs(pos, neg, d, k=3)
    assert [x["line"] for x in w] == [2, 3, 4]  # égalité 0,3 / -0,3 : ordre du fichier
    assert w[0] == {"line": 2, "d": -0.5, "positive": "b", "negative": "B"}


def test_worst_pairs_k_larger_than_n():
    assert len(cpv.worst_pairs(["a"], ["b"], [0.2], k=10)) == 1


def test_check_file_with_synthetic_scorer(tmp_path):
    f = tmp_path / "p.jsonl"
    f.write_text(
        "\n".join(
            json.dumps({"positive": f"calme {i}", "negative": f"agite {i}"}) for i in range(4)
        )
        + "\n",
        encoding="utf-8",
    )

    def score(texts):
        return [0.2 if t.startswith("calme") else 0.1 for t in texts]

    r = cpv.check_file(f, score, k=2)
    assert r["n"] == 4
    assert r["pairs_sha256"] == hashlib.sha256(f.read_bytes()).hexdigest()
    assert r["mean"] == pytest.approx(0.1)
    assert r["passed"] is False
    assert [w["line"] for w in r["worst"]] == [1, 2]


def test_check_file_rejects_wrong_score_count(tmp_path):
    f = tmp_path / "p.jsonl"
    f.write_text(json.dumps({"positive": "a", "negative": "b"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="nombre de scores"):
        cpv.check_file(f, lambda texts: [0.0])


def test_v2_pairs_file_format():
    rows = [json.loads(x) for x in PAIRS_V2.read_text(encoding="utf-8").split("\n") if x]
    assert len(rows) == 100
    texts = [r[k] for r in rows for k in ("positive", "negative")]
    assert len(set(texts)) == 200
    assert all(set(r) == {"positive", "negative"} for r in rows)
