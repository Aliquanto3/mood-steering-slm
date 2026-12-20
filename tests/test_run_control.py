"""Lot 7.3 : script du témoin aléatoire (décisions pures, reprise, rapport), sans modèle réel."""

import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mood_steering.eval.stats import Interval

_SPEC = importlib.util.spec_from_file_location(
    "run_control", Path(__file__).parent.parent / "scripts" / "run_control.py"
)
rc = importlib.util.module_from_spec(_SPEC)
sys.modules["run_control"] = rc
_SPEC.loader.exec_module(rc)

SPEC = SimpleNamespace(model_id="M", il_start=2, il_end=3, max_scale=0.7)
DOSES = rc.doses_for(0.7)
POS = [d for d in DOSES if d > 0]
NEG = [d for d in DOSES if d < 0]


def iv(low, high):
    return Interval((low + high) / 2, low, high, 100)


# --- bras --------------------------------------------------------------------------------------


def test_doses_match_frozen_campaign():
    assert DOSES == (0.7143, 1.0, -0.7143, -1.0)
    names = [a.name for a in rc.build_arms(DOSES)]
    assert len(names) == 17
    assert names[0] == "neutral"
    assert "joy_p1.00" in names and "joy_m0.71" in names
    assert "random_s2_m1.00" in names and "random_s0_p0.71" in names
    arms = {a.name: a for a in rc.build_arms(DOSES)}
    assert arms["joy_m0.71"].frozen_name == "steering_m0.71"
    assert arms["neutral"].frozen_name == "neutral"
    assert arms["random_s0_p1.00"].frozen_name is None


def test_select_arms():
    arms = rc.build_arms(DOSES)
    sub = rc.select_arms(arms, ["random_s0_p1.00", "neutral"])
    assert [a.name for a in sub] == ["neutral", "random_s0_p1.00"]
    assert len(rc.select_arms(arms, None)) == 17
    with pytest.raises(ValueError, match="bras inconnus : nope"):
        rc.select_arms(arms, ["nope"])


def test_arm_vector_random_same_norm_outside_zero():
    joy = np.random.default_rng(0).standard_normal((4, 16)).astype(np.float32)
    arm = next(a for a in rc.build_arms(DOSES) if a.name == "random_s1_p1.00")
    v = rc.arm_vector(arm, joy, 2, 3)
    assert v.shape == joy.shape
    assert np.all(v[0] == 0) and np.all(v[3] == 0)
    for il in (2, 3):
        assert np.linalg.norm(v[il - 1]) == pytest.approx(np.linalg.norm(joy[il - 1]), rel=1e-6)
        assert not np.allclose(v[il - 1], joy[il - 1])
    assert rc.arm_vector(rc.build_arms(DOSES)[0], joy, 2, 3) is None
    joy_arm = next(a for a in rc.build_arms(DOSES) if a.name == "joy_p1.00")
    assert rc.arm_vector(joy_arm, joy, 2, 3) is joy


# --- H8 ----------------------------------------------------------------------------------------


def _diffs(pos_ok, neg_ok):
    """Écarts pour les 3 graines ; ``pos_ok`` / ``neg_ok`` : doses où le critère vaut."""
    out = {}
    for s in rc.SEEDS:
        for d in DOSES:
            good = d in (pos_ok if d > 0 else neg_ok)
            if d > 0:
                out[(s, d)] = iv(0.05, 0.2) if good else iv(-0.05, 0.2)
            else:
                out[(s, d)] = iv(-0.2, -0.05) if good else iv(-0.2, 0.05)
    return out


def test_h8_tenue():
    assert rc.h8_verdict(_diffs(POS, NEG), rc.SEEDS, DOSES) == "tenue"


def test_h8_partielle():
    d = _diffs(POS[:1], NEG[1:])
    assert rc.h8_verdict(d, rc.SEEDS, DOSES) == "partielle"


def test_h8_non_tenue():
    assert rc.h8_verdict(_diffs(POS, []), rc.SEEDS, DOSES) == "non tenue"
    assert rc.h8_verdict(_diffs([], NEG), rc.SEEDS, DOSES) == "non tenue"
    assert rc.h8_verdict({}, rc.SEEDS, DOSES) == "non tenue"


def test_h8_one_seed_failing_breaks_a_dose():
    d = _diffs(POS, NEG)
    d[(2, POS[0])] = iv(-0.1, 0.1)
    d[(1, NEG[0])] = iv(-0.1, 0.1)
    assert rc.h8_verdict(d, rc.SEEDS, DOSES) == "partielle"  # restent POS[1] et NEG[1]
    d[(0, POS[1])] = iv(-0.1, 0.1)
    assert rc.h8_verdict(d, rc.SEEDS, DOSES) == "non tenue"


def test_h8_bounds_strict():
    assert not rc.positive_holds(iv(0.0, 0.1))
    assert rc.positive_holds(iv(1e-9, 0.1))
    assert not rc.negative_holds(iv(-0.1, 0.0))
    assert rc.negative_holds(iv(-0.1, -1e-9))
    assert not rc.positive_holds(Interval(0.0, math.nan, math.nan, 0))


# --- rapport r ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("r", "reading"),
    [(0.8, "norme"), (1.5, "norme"), (math.inf, "norme"), (0.2, "direction"), (0.0, "direction"),
     (0.5, "mixte"), (0.79, "mixte"), (0.21, "mixte"), (math.nan, "indéterminé")],
)  # fmt: skip
def test_read_ratio(r, reading):
    assert rc.read_ratio(r) == reading


def test_degeneracy_ratio():
    assert rc.degeneracy_ratio([0.2, 0.4, 0.3], 0.6) == pytest.approx(0.5)
    assert rc.degeneracy_ratio([0.1], 0.0) == math.inf
    assert math.isnan(rc.degeneracy_ratio([0.0, 0.0], 0.0))
    with pytest.raises(ValueError, match="aucun bras aléatoire"):
        rc.degeneracy_ratio([], 0.5)


# --- reprise et rapport ------------------------------------------------------------------------


class FakeBackend:
    n_embd = 4
    n_layer = 6

    def __init__(self):
        self.calls = 0
        self.cvec = None

    def reset(self):
        pass

    def set_cvec(self, data, n_embd, il_start, il_end):
        self.cvec = None if data is None else np.array(data)

    def generate(self, prompt, system, max_tokens, seed):
        self.calls += 1
        sig = 0.0 if self.cvec is None else round(float(self.cvec.sum()), 3)
        return f"sortie {sig} pour {prompt} avec assez de mots pour etre coherente ici"


def _joy():
    return np.random.default_rng(5).standard_normal((5, 4)).astype(np.float32)


def test_run_resume(tmp_path):
    arms = rc.select_arms(rc.build_arms(DOSES), ["neutral", "joy_p1.00", "random_s0_p1.00"])
    be = FakeBackend()
    kw = dict(backend_factory=lambda: be, vector_loader=lambda n: _joy(), n_tone=3,
              log=lambda s: None)  # fmt: skip
    # échéance déjà passée : arrêt avant le premier item
    assert rc.run_control(SPEC, arms, tmp_path, deadline=-1.0, **kw) is False
    assert be.calls == 0
    assert not rc.unit_path(tmp_path, "M", "neutral").exists()
    assert rc.run_control(SPEC, arms, tmp_path, **kw) is True
    assert be.calls == 9
    for a in arms:
        rows = rc.rb.read_jsonl(rc.unit_path(tmp_path, "M", a.name))
        assert [r["item_id"] for r in rows] == ["tone000", "tone001", "tone002"]
        assert rows[0]["control"] == a.kind
    first = rc.unit_path(tmp_path, "M", "neutral").read_text(encoding="utf-8")
    # reprise : rien n'est régénéré, fichiers inchangés
    assert rc.run_control(SPEC, arms, tmp_path, **kw) is True
    assert be.calls == 9
    assert rc.unit_path(tmp_path, "M", "neutral").read_text(encoding="utf-8") == first


def test_run_resume_partial_unit(tmp_path):
    arms = rc.select_arms(rc.build_arms(DOSES), ["joy_p1.00"])
    be = FakeBackend()
    kw = dict(backend_factory=lambda: be, vector_loader=lambda n: _joy(), n_tone=3,
              log=lambda s: None)  # fmt: skip
    path = rc.unit_path(tmp_path, "M", "joy_p1.00")
    part = path.with_name(path.name + ".part")
    # un item déjà écrit, suivi d'une ligne tronquée
    assert rc.run_control(SPEC, arms, tmp_path, **kw)
    rows = path.read_text(encoding="utf-8").splitlines()
    path.unlink()
    part.write_text(rows[0] + "\n" + rows[1][:20], encoding="utf-8")
    be.calls = 0
    assert rc.run_control(SPEC, arms, tmp_path, **kw) is True
    assert be.calls == 2  # items 1 et 2 seulement
    new = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    assert [r["output"] for r in new] == [json.loads(x)["output"] for x in rows]
    assert [r["item_id"] for r in new] == ["tone000", "tone001", "tone002"]


def test_manifest_and_resume_check(tmp_path):
    args = dict(n_tone=3, tokens=128, doses=DOSES, seeds=rc.SEEDS, joy_sha256="ab",
                norms={2: 1.5, 3: 2.5}, thresholds="deadbeef", llama_version="0.3.36")  # fmt: skip
    m = rc.build_manifest(SPEC, **args)
    assert m["thresholds_sha"] == "deadbeef" and m["seeds"] == [0, 1, 2]
    assert m["layer_norms"] == {"2": 1.5, "3": 2.5} and m["llama_cpp"] == "0.3.36"
    rc.rb.check_manifest(tmp_path, m, resume=False)
    rc.rb.check_manifest(tmp_path, json.loads(json.dumps(m)), resume=True)
    with pytest.raises(FileExistsError):
        rc.rb.check_manifest(tmp_path, m, resume=False)
    with pytest.raises(ValueError, match="joy_sha256"):
        rc.rb.check_manifest(tmp_path, {**m, "joy_sha256": "cd"}, resume=True)


def test_thresholds_sha_is_a_commit():
    sha = rc.thresholds_sha()
    assert sha == "inconnu" or len(sha) == 40


def test_reproducibility_and_report(tmp_path):
    out, frozen = tmp_path / "out", tmp_path / "frozen"
    arms = rc.select_arms(rc.build_arms(DOSES), ["neutral", "joy_p1.00", "random_s0_p1.00"])
    be = FakeBackend()
    rc.run_control(SPEC, arms, out, backend_factory=lambda: be, vector_loader=lambda n: _joy(),
                   n_tone=3, log=lambda s: None)  # fmt: skip
    # gel : neutre identique, joie +1 modifiée sur un item
    fz = frozen / "M" / "tone"
    fz.mkdir(parents=True)
    for new, old in (("neutral", "neutral"), ("joy_p1.00", "steering_p1.00")):
        rows = rc.rb.read_jsonl(rc.unit_path(out, "M", new))
        if new == "joy_p1.00":
            rows[1]["output"] += " x"
        (fz / f"{old}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )
    repro = rc.reproducibility(out, frozen, SPEC, arms)
    assert repro == [("neutral", 3, 3), ("joy_p1.00", 3, 2)]
    assert rc.reproducibility(out, None, SPEC, arms) == []

    rates = {a.name: rc.flag_rates(out, SPEC, a.name) for a in arms}
    assert rates["neutral"] == (0.0, 0.0)
    scorer = lambda texts: [float(len(t) % 7) / 7 for t in texts]  # noqa: E731
    tones = rc.score_arms(out, SPEC, arms, scorer)
    assert set(tones) == {a.name for a in arms}
    # le cache évite de re-noter
    assert rc.score_arms(out, SPEC, arms, lambda t: 1 / 0) == tones
    runtime = {"llama_cpp": "0.3.36", "device": "CPU"}
    md = rc.render_report(
        spec=SPEC, arms=arms, doses=DOSES, seeds=rc.SEEDS, tones=tones, rates=rates, repro=repro,
        thresholds="abc123", runtime=runtime, n_tone=3, tokens=128,
        lecture="<!-- lecture -->\nmon texte\n<!-- /lecture -->",
    )  # fmt: skip
    assert "commit `abc123`" in md
    assert "non évaluable (bras manquants)" in md
    assert "| joy_p1.00 | 3 | 3" not in md and "| joy_p1.00 | 3 | 2 (67 %)" in md
    assert "mon texte" in md and "jamais un ressenti" in md
    assert "<!-- lecture -->" in md and "<!-- /lecture -->" in md
    # lecture conservée d'une génération à l'autre
    report = tmp_path / "r.md"
    report.write_text(md, encoding="utf-8")
    assert "mon texte" in rc.rb.preserved_lecture(report)


def test_full_report_verdict(tmp_path):
    """Rapport complet (17 bras) : verdict calculé, tableau r présent."""
    arms = rc.build_arms(DOSES)
    rng = np.random.default_rng(0)
    ids = [f"tone{k:03d}" for k in range(30)]
    tones, rates = {}, {}
    for a in arms:
        base = 0.0
        if a.kind == rc.KIND_JOY:
            base = 0.5 * np.sign(a.dose)
        tones[a.name] = {i: float(base + rng.normal(0, 0.05)) for i in ids}
        rates[a.name] = (0.5 if a.kind == rc.KIND_JOY and a.dose < 0 else 0.1, 0.0)
    md = rc.render_report(
        spec=SPEC, arms=arms, doses=DOSES, seeds=rc.SEEDS, tones=tones, rates=rates, repro=[],
        thresholds="abc", runtime={}, n_tone=30, tokens=128, lecture=None,
    )  # fmt: skip
    assert "Verdict H8 : tenue**" in md
    assert "r = 0.20" in md or "| 0.20 |" in md
    assert "direction joie" in md  # r = 0,2 : direction
    assert "(à rédiger après lecture des tableaux)" in md


# --- garde-fous avant le banc (revue) ----------------------------------------------------------


def test_read_ratio_not_readable_under_five_degenerate():
    # joie 0, aléatoire 1/300 : r infini mais non lisible
    assert rc.read_ratio(math.inf, 0, 1) == "non lisible"
    assert rc.read_ratio(1.0, 4, 30) == "non lisible"
    assert rc.read_ratio(1.0, 30, 4) == "non lisible"
    assert rc.read_ratio(1.0, 5, 5) == "norme"
    assert rc.read_ratio(0.1, 50, 15) == "direction"


def test_report_ratio_not_readable(tmp_path):
    arms = rc.build_arms(DOSES)
    ids = [f"tone{k:03d}" for k in range(100)]
    tones = {a.name: {i: 0.0 for i in ids} for a in arms}
    rates = {a.name: (0.0, 0.0) for a in arms}
    rates["random_s0_m1.00"] = (0.01, 0.0)  # 1 sortie sur 300, joie à 0
    md = rc.render_report(
        spec=SPEC, arms=arms, doses=DOSES, seeds=rc.SEEDS, tones=tones, rates=rates, repro=[],
        thresholds="abc", runtime={}, n_tone=100, tokens=128, lecture=None,
    )  # fmt: skip
    line = next(x for x in md.splitlines() if x.startswith("| -1.0000 | 0 %"))
    assert "∞" in line and "non lisible" in line and "norme de la perturbation" not in line


def test_random_digests_and_manifest():
    joy = _joy()
    d = rc.random_digests(joy, 2, 3, rc.SEEDS)
    assert set(d) == {"0", "1", "2"} and len(set(d.values())) == 3
    assert d == rc.random_digests(joy.copy(), 2, 3, rc.SEEDS)
    rand = rc.random_direction_like({2: joy[1], 3: joy[2]}, 1)
    import hashlib

    assert d["1"] == hashlib.sha256(rand[2].tobytes() + rand[3].tobytes()).hexdigest()
    m = rc.build_manifest(SPEC, n_tone=3, tokens=128, doses=DOSES, seeds=rc.SEEDS,
                          joy_sha256="ab", norms={}, thresholds="x", llama_version="v",
                          random_sha256=d)  # fmt: skip
    assert m["random_sha256"] == d and m["numpy"] == np.__version__


def test_check_code_refuses_resume_under_other_code(tmp_path):
    runs = tmp_path / "runs.jsonl"
    assert rc.check_code(tmp_path, "a" * 40, True, False) == []
    runs.write_text(json.dumps({"code": "a" * 40}) + "\n", encoding="utf-8")
    assert rc.check_code(tmp_path, "a" * 40, True, False) == ["a" * 40]
    with pytest.raises(ValueError, match="allow-code-change"):
        rc.check_code(tmp_path, "b" * 40, True, False)
    with pytest.raises(ValueError, match="autre code"):
        rc.check_code(tmp_path, "a" * 40 + "-dirty", True, False)
    # rien à générer, ou option explicite : accepté
    assert rc.check_code(tmp_path, "b" * 40, False, False) == ["a" * 40]
    assert rc.check_code(tmp_path, "b" * 40, True, True) == ["a" * 40]
    # ligne sans champ code : non comparable
    runs.write_text(json.dumps({"git": "abc"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        rc.check_code(tmp_path, "a" * 40, True, False)
    assert len(rc.code_version().removesuffix("-dirty")) in (1, 40)


def test_code_line_in_report():
    assert "toutes les reprises" in rc._code_line({"code_history": ["a"]})
    assert "Code changé entre reprises" in rc._code_line({"code_history": ["a", "b"]})


def test_frozen_runs_missing_fails(tmp_path):
    vec = tmp_path / "v" / rc.rb.MODELS["4b"].model_id
    vec.mkdir(parents=True)
    (vec / f"{rc.rb.AXIS}.gguf").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="--frozen-runs introuvable"):
        rc.main(["--vectors-dir", str(tmp_path / "v"), "--frozen-runs", str(tmp_path / "nope"),
                 "--out", str(tmp_path / "o")])  # fmt: skip


class RecordingBackend(FakeBackend):
    def __init__(self):
        super().__init__()
        self.sets = []

    def set_cvec(self, data, n_embd, il_start, il_end):
        super().set_cvec(data, n_embd, il_start, il_end)
        self.sets.append(None if data is None else np.array(data).reshape(-1, n_embd))


def test_dose_sign_and_direction_reach_backend(tmp_path):
    """Le tampon posé vaut dose × max_scale × direction (joie, ou aléatoire de la graine)."""
    joy = _joy()
    names = ["joy_m1.00", "random_s0_m1.00", "random_s0_p0.71"]
    arms = rc.select_arms(rc.build_arms(DOSES), names)
    be = RecordingBackend()
    rc.run_control(SPEC, arms, tmp_path, backend_factory=lambda: be, vector_loader=lambda n: joy,
                   n_tone=1, log=lambda s: None)  # fmt: skip
    bufs = [b for b in be.sets if b is not None]
    assert len(bufs) == 3
    rand = rc.random_direction_like({2: joy[1], 3: joy[2]}, 0)
    expected = [
        (-1.0, [joy[1], joy[2]]),
        (0.7143, [rand[2], rand[3]]),  # ordre du plan : doses +, puis -
        (-1.0, [rand[2], rand[3]]),
    ]
    for buf, (dose, rows) in zip(bufs, expected, strict=True):
        assert np.all(buf[0] == 0)  # couche 1 < il_start
        for k, row in enumerate(rows):
            np.testing.assert_allclose(buf[1 + k], dose * 0.7 * row, rtol=1e-5)
