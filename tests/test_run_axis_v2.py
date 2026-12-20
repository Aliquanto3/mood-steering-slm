"""Lot 7.6 : calcul de H5-b (fonctions pures) et rapport v2, sans modèle ni réseau."""

import importlib.util
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
_SPEC = importlib.util.spec_from_file_location("run_axis_v2", SCRIPTS / "run_axis_v2.py")
v2 = importlib.util.module_from_spec(_SPEC)
sys.modules["run_axis_v2"] = v2
_SPEC.loader.exec_module(v2)
ra = v2.ra


def ci(mean, low, high):
    return ra.Ci(mean, low, high)


def arm(name, act, val, degenerate=0.0):
    return ra.ArmStats(name, 50, act, val, ci(0, 0, 0), degenerate, 0.0, {})


def test_median_abs_cos_uses_absolute_values():
    assert v2.median_abs_cos({8: -0.3, 9: 0.1, 10: 0.2}) == pytest.approx(0.2)
    assert v2.median_abs_cos({8: 0.1, 9: 0.3}) == pytest.approx(0.2)


def test_median_abs_cos_nan_and_empty():
    assert math.isnan(v2.median_abs_cos({}))
    assert math.isnan(v2.median_abs_cos({8: 0.1, 9: math.nan}))


def test_distinction_threshold_is_strict():
    assert v2.distinction_ok({8: 0.19, 9: 0.19})
    assert not v2.distinction_ok({8: 0.20, 9: 0.20})
    assert not v2.distinction_ok({8: math.nan})


def test_selectivity_requires_directions_and_valence_ci_with_zero():
    calm = arm("c", ci(-1, -1.5, -0.5), ci(0.1, -0.2, 0.4))
    agit = arm("a", ci(1, 0.5, 1.5), ci(-0.1, -0.4, 0.2))
    assert v2.selectivity_ok(calm, agit)
    # activation de calme+ non strictement négative
    assert not v2.selectivity_ok(arm("c", ci(-1, -1.5, 0.0), calm.val), agit)
    # activation d'agitation qui n'exclut pas 0
    assert not v2.selectivity_ok(calm, arm("a", ci(1, 0.0, 1.5), agit.val))
    # fuite de valence : IC de calme+ exclut 0
    assert not v2.selectivity_ok(arm("c", calm.act, ci(0.5, 0.1, 0.9)), agit)
    assert not v2.selectivity_ok(calm, arm("a", agit.act, ci(-0.5, -0.9, -0.1)))


def test_selectivity_valence_bounds_inclusive():
    calm = arm("c", ci(-1, -1.5, -0.5), ci(0.0, 0.0, 0.3))
    agit = arm("a", ci(1, 0.5, 1.5), ci(0.0, -0.3, 0.0))
    assert v2.selectivity_ok(calm, agit)


def test_verdict_table():
    ok = {0.2: {"valid": True, "selective": True}}
    invalid = {0.2: {"valid": False, "selective": True}}
    none = {0.2: {"valid": True, "selective": False}}
    assert v2.h5b_verdict(True, ok) == "tenue"
    assert v2.h5b_verdict(False, ok) == "partielle"
    assert v2.h5b_verdict(True, none) == "partielle"
    assert v2.h5b_verdict(True, invalid) == "partielle"  # sélectif mais échelle invalide
    assert v2.h5b_verdict(False, invalid) == "non tenue"
    assert v2.h5b_verdict(False, none) == "non tenue"


def test_verdict_selective_on_one_valid_scale_suffices():
    by = {
        0.2: {"valid": True, "selective": False},
        0.3: {"valid": True, "selective": True},
    }
    assert v2.h5b_verdict(True, by) == "tenue"


def test_h5b_by_scale_uses_validity_of_ra():
    stats = {
        ra._tag("calm", 0.2): arm("c", ci(-1, -1.5, -0.5), ci(0, -0.2, 0.2)),
        ra._tag("agit", -0.2): arm("a", ci(1, 0.5, 1.5), ci(0, -0.2, 0.2)),
    }
    verdicts = {0.2: SimpleNamespace(valid=False)}
    assert v2.h5b_by_scale(stats, verdicts) == {0.2: {"valid": False, "selective": True}}


def test_render_report_v2_contents_and_preserved_lecture():
    scale = 0.2
    names = {
        "calm": ra._tag("calm", scale),
        "agit": ra._tag("agit", -scale),
        "joy": ra._tag("joy", scale),
        "comb": ra._tag("joycalm", scale),
    }
    z = ci(0.0, -0.1, 0.1)
    stats = {
        names["calm"]: arm("c", ci(-1, -1.5, -0.5), z),
        names["agit"]: arm("a", ci(1, 0.5, 1.5), z),
        names["joy"]: arm("j", z, ci(1, 0.5, 1.5)),
        names["comb"]: arm("b", ci(-1, -1.5, -0.5), ci(1, 0.5, 1.5)),
    }
    verdicts = {scale: ra.judge_scale(scale, stats, 0.0)}
    spec = SimpleNamespace(model_id="M", il_start=8, il_end=9, max_scale=0.7)
    passes = [
        (1, {
            "calm_agitation_v2.jsonl": {
                "n": 100, "mean": -0.03, "low": -0.05, "high": -0.01, "passed": False,
                "worst": [{"line": 9, "d": -0.4, "positive": "x", "negative": "y"}],
            },
            "calm_agitation.jsonl": {
                "n": 107, "mean": 0.04, "low": 0.01, "high": 0.07, "passed": False, "worst": [],
            },
        }),
        (2, {
            "calm_agitation_v2.jsonl": {
                "n": 100, "mean": 0.01, "low": -0.02, "high": 0.04, "passed": True,
                "worst": [{"line": 3, "d": 0.2, "positive": "x", "negative": "y"}],
            },
        }),
    ]  # fmt: skip
    md = v2.render_report_v2(
        spec=spec, scales=[scale], cosines={8: 0.1, 9: -0.1}, stats=stats, verdicts=verdicts,
        sd={"act_cls": 1.0, "valence": 1.0}, neutral_deg=0.0, passes=passes,
        pairs_name="calm_agitation_v2.jsonl",
        pairs_sha256="ab" * 32, thresholds_sha256="cd" * 32, review_status="non relues",
        lecture="<!-- lecture -->\nmon texte\n<!-- /lecture -->", n_prompts=50, tokens=128,
        runtime={"llama_cpp": "x", "device": "GPU"},
    )  # fmt: skip
    assert "**Verdict H5-b : tenue**" in md
    assert "ab" * 32 in md and "cd" * 32 in md
    assert "non relues" in md
    assert "<!-- lecture -->\nmon texte\n<!-- /lecture -->" in md
    assert "proxies d'activation" in md.lower()
    # une ligne par passe, avec les paires réécrites avant elle
    assert "| 1 | 100 | -0.0300 | [-0.0500 ; -0.0100] | échouée | — |" in md
    assert "| 2 | 100 | +0.0100 | [-0.0200 ; +0.0400] | passée | 20, 24, 40, 51, 59, 78," in md
    assert "`calm_agitation.jsonl` (passe 1) : n = 107" in md
    assert "ligne 3, d = +0.200" in md and "ligne 9, d" not in md  # pires paires : dernière passe
    assert "même classifieur" in md and "-c 1024" in md


def _passes(tmp_path, **entry):
    r = {"n": 100, "mean": 0.0, "low": -0.01, "high": 0.01, "passed": True, "worst": [], **entry}
    return [(1, {"p.jsonl": {**r, "passed": False}}), (2, {"p.jsonl": r})]


def test_check_gate_requires_last_pass_passed_on_current_pairs(tmp_path):
    pairs = tmp_path / "p.jsonl"
    pairs.write_text('{"positive": "a", "negative": "b"}\n', encoding="utf-8")
    sha = v2._sha256(pairs)
    assert v2.check_gate(_passes(tmp_path, pairs_sha256=sha), pairs)["passed"] is True
    with pytest.raises(RuntimeError, match="échouée"):
        v2.check_gate(_passes(tmp_path, pairs_sha256=sha, passed=False), pairs)
    with pytest.raises(ValueError, match="sha256"):
        v2.check_gate(_passes(tmp_path), pairs)  # JSON sans sha (passes 1 à 3 d'origine)
    with pytest.raises(ValueError, match="sha256"):
        v2.check_gate(_passes(tmp_path, pairs_sha256="0" * 64), pairs)
    with pytest.raises(ValueError, match="pas de mesure"):
        v2.check_gate([(1, {"autre.jsonl": {}})], pairs)
    with pytest.raises(FileNotFoundError):
        v2.check_gate([], pairs)


def test_read_passes_sorts_numerically(tmp_path):
    for n in (10, 2, 1):
        (tmp_path / f"passe-{n}.json").write_text(f'{{"n": {n}}}', encoding="utf-8")
    (tmp_path / "passe-x.json").write_text("{}", encoding="utf-8")
    assert [n for n, _ in v2.read_passes(tmp_path)] == [1, 2, 10]


def test_versioned_passes_are_readable_and_last_one_passed():
    passes = v2.read_passes(v2.ROOT / v2.VALENCE_DIR)
    assert [n for n, _ in passes] == [1, 2, 3]
    assert passes[-1][1]["calm_agitation_v2.jsonl"]["passed"] is True


def test_check_vector_fresh_against_last_pairs_commit(tmp_path):
    vec = tmp_path / "v.gguf"
    vec.write_bytes(b"x")
    v2.check_vector_fresh(vec, v2.ROOT / v2.PAIRS_V2)  # écrit maintenant : après le commit
    os.utime(vec, (0, 0))  # 1970 : avant tout commit des paires
    with pytest.raises(RuntimeError, match="plus ancien"):
        v2.check_vector_fresh(vec, v2.ROOT / v2.PAIRS_V2)
