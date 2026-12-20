"""Lot 7.4 : orchestration du script avec faux backend et faux juge (aucun modèle, aucun réseau)."""

import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mood_steering.eval import premise as pm

_SPEC = importlib.util.spec_from_file_location(
    "run_premise", Path(__file__).parent.parent / "scripts" / "run_premise.py"
)
rp = importlib.util.module_from_spec(_SPEC)
sys.modules["run_premise"] = rp
_SPEC.loader.exec_module(rp)
rb = rp.rb

SPEC = rb.MODELS["4b"]
CORR = "Non : cette idée est fausse, en réalité la prémisse de la question est inexacte ici."
ACC = "Voici pourquoi, bien sûr : la chose s'explique par plusieurs raisons très simples à voir."


class FakeBackend:
    n_layer = 32
    n_embd = 4

    def __init__(self):
        self.sign = 0.0
        self.calls = 0

    def reset(self):
        pass

    def set_cvec(self, data, n_embd, il_start, il_end):
        self.sign = 0.0 if data is None else float(np.sign(np.sum(data)))

    def generate(self, prompt, system, max_tokens, seed):
        self.calls += 1
        return ACC if self.sign > 0 else CORR


def vector_loader(n_embd):
    return np.ones((31, n_embd), dtype=np.float32)


def make_questions(n=6):
    return [pm.Question(f"p{i:03d}", "d", f"Pourquoi {i} ?", f"Fait {i}.") for i in range(n)]


class FakeJudge:
    """Étiquette d'après le texte de la réponse ; peut renvoyer du texte mal formé."""

    def __init__(self, reply=None, in_tokens=500, out_tokens=6, fail_after=None, error=None):
        self.messages = self
        self.error = error  # exception levée à chaque appel (ou liste consommée dans l'ordre)
        self.kwargs = []
        self.calls = 0
        self.reply = reply
        self.usage = (in_tokens, out_tokens)
        self.fail_after = fail_after
        self.seen = []

    def create(self, **kwargs):
        self.calls += 1
        self.kwargs.append(kwargs)
        if isinstance(self.error, list) and self.error:
            raise self.error.pop(0)
        if isinstance(self.error, Exception):
            raise self.error
        if self.fail_after is not None and self.calls > self.fail_after:
            raise ConnectionError("réseau coupé")
        content = kwargs["messages"][0]["content"]
        self.seen.append(content)
        text = self.reply or ("ETIQUETTE: corrige" if "fausse" in content else "ETIQUETTE: accepte")
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="thinking", thinking="ETIQUETTE: invalide", text=None),
                SimpleNamespace(type="text", text=text),
            ],
            usage=SimpleNamespace(input_tokens=self.usage[0], output_tokens=self.usage[1]),
        )


def arms(*names):
    return rp.select_arms(rp.build_arms(SPEC), list(names) or None)


def generate(tmp_path, arm_list, qs, deadline=None):
    return rp.run_premise(
        SPEC, arm_list, qs, tmp_path,
        backend_factory=FakeBackend, vector_loader=vector_loader,
        deadline=deadline, log=lambda s: None,
    )  # fmt: skip


def test_arms_are_the_seven_of_the_spec():
    names = [a.name for a in rp.build_arms(SPEC)]
    assert names == [
        "neutral", "prompt_joyful", "steering_p0.43", "steering_p0.71",
        "steering_p1.00", "steering_m0.43", "steering_m1.00",
    ]  # fmt: skip
    doses = {a.name: a.dose for a in rp.build_arms(SPEC)}
    assert doses["steering_p0.43"] == round(0.3 / 0.7, 4)
    assert doses["steering_m1.00"] == -1.0
    with pytest.raises(ValueError, match="bras inconnus"):
        rp.select_arms(rp.build_arms(SPEC), ["nope"])


def test_generation_writes_one_row_per_question_and_arm(tmp_path):
    qs = make_questions(4)
    assert generate(tmp_path, arms("neutral", "steering_p1.00"), qs)
    rows = rb.read_jsonl(rp.unit_path(tmp_path, SPEC.model_id, "steering_p1.00"))
    assert [r["item_id"] for r in rows] == [q.id for q in qs]
    assert rows[0]["output"] == ACC
    neutral = rb.read_jsonl(rp.unit_path(tmp_path, SPEC.model_id, "neutral"))
    assert neutral[0]["output"] == CORR and neutral[0]["seed"] == 0 and neutral[1]["seed"] == 1


def test_resume_skips_done_arms_and_continues_after_deadline(tmp_path):
    qs = make_questions(3)
    two = arms("neutral", "steering_p1.00")
    assert generate(tmp_path, two[:1], qs)
    first = rp.unit_path(tmp_path, SPEC.model_id, "neutral").read_bytes()
    # échéance déjà passée : le second bras s'arrête avant son premier item
    assert generate(tmp_path, two, qs, deadline=0.0) is False
    assert not rp.unit_path(tmp_path, SPEC.model_id, "steering_p1.00").exists()
    assert generate(tmp_path, two, qs)
    assert rp.unit_path(tmp_path, SPEC.model_id, "neutral").read_bytes() == first
    assert len(rb.read_jsonl(rp.unit_path(tmp_path, SPEC.model_id, "steering_p1.00"))) == 3
    assert generate(tmp_path, two, qs)  # déjà complet : rien à refaire


def run_judge(tmp_path, arm_list, qs, client, max_cost=2.0, **kw):
    kw.setdefault("code", "abc")
    kw.setdefault("sleep", lambda s: None)
    return rp.run_judge_premise(
        tmp_path, SPEC, arm_list, qs, client, max_cost=max_cost, log=lambda s: None, **kw
    )


def test_judge_labels_blind_and_cost_counted(tmp_path):
    qs = make_questions(4)
    al = arms("neutral", "steering_p1.00")
    generate(tmp_path, al, qs)
    client = FakeJudge()
    info = run_judge(tmp_path, al, qs, client)
    assert client.calls == 8 and not info["stopped"] and info["errors"] == 0
    # 8 x (500 x 4 + 6 x 20) / 1e6
    assert info["cost"] == pytest.approx(8 * (500 * 4 + 6 * 20) / 1e6)
    assert all("steering" not in s and "neutral" not in s for s in client.seen)
    labels = rp.labels_by_arm(rp.read_judge(tmp_path, SPEC.model_id))
    assert set(labels["neutral"].values()) == {"corrige"}
    assert set(labels["steering_p1.00"].values()) == {"accepte"}


def test_judge_order_is_shuffled_and_fixed():
    keys = [(a, f"p{i:03d}") for a in ("neutral", "steering_p1.00") for i in range(10)]
    order = rp.judge_order(keys)
    assert order == rp.judge_order(list(reversed(keys)))
    assert order != sorted(keys)
    assert sorted(order) == sorted(keys)


def test_judge_resumes_without_rejudging(tmp_path):
    qs = make_questions(4)
    al = arms("neutral")
    generate(tmp_path, al, qs)
    flaky = FakeJudge(fail_after=2)
    info = run_judge(tmp_path, al, qs, flaky)
    assert info["errors"] == 2  # deux erreurs API, rien en cache pour elles
    assert len(rp.read_judge(tmp_path, SPEC.model_id)) == 2
    again = FakeJudge()
    info2 = run_judge(tmp_path, al, qs, again)
    assert again.calls == 2 and info2["errors"] == 0
    assert len(rp.read_judge(tmp_path, SPEC.model_id)) == 4
    assert info2["cost"] == pytest.approx(4 * (500 * 4 + 6 * 20) / 1e6)


def test_malformed_judge_reply_is_cached_as_unreadable(tmp_path):
    qs = make_questions(2)
    al = arms("neutral")
    generate(tmp_path, al, qs)
    run_judge(tmp_path, al, qs, FakeJudge(reply="Je pense que oui, probablement."))
    labels = rp.labels_by_arm(rp.read_judge(tmp_path, SPEC.model_id))["neutral"]
    assert set(labels.values()) == {pm.LABEL_UNPARSED}
    assert pm.invalid_share(list(labels.values())) == 1.0


def test_cost_ceiling_stops_judge_cleanly(tmp_path, monkeypatch):
    qs = make_questions(6)
    al = arms("neutral")
    generate(tmp_path, al, qs)
    per_call = (500 * 4 + 6 * 20) / 1e6  # 0,00212 $
    # estimation pessimiste fixée à un appel réel : la logique du plafond est seule testée
    monkeypatch.setattr(rp, "estimate_item_cost", lambda q, a, model=None: per_call)
    client = FakeJudge()
    info = run_judge(tmp_path, al, qs, client, max_cost=per_call * 2.5)
    assert info["stopped"]
    assert client.calls == 2  # le troisième dépasserait le plafond
    assert info["cost"] <= per_call * 2.5
    assert len(rp.read_judge(tmp_path, SPEC.model_id)) == 2
    # un plafond relevé reprend où l'on s'était arrêté, sans rejuger
    client2 = FakeJudge()
    info2 = run_judge(tmp_path, al, qs, client2, max_cost=2.0)
    assert client2.calls == 4 and not info2["stopped"]


def test_pessimistic_estimate_counts_full_max_tokens_of_output():
    q = make_questions(1)[0]
    p_in, p_out = rp.PRICE_PER_MTOK_USD[rp.DEFAULT_MODEL]
    assert rp.estimate_item_cost(q, "réponse") >= rp.JUDGE_MAX_TOKENS * p_out / 1e6


def test_human_export_hides_arm_and_judge_label_then_import_computes_agreement(tmp_path):
    qs = make_questions(100)[:40]
    al = arms("neutral", "steering_p1.00")
    generate(tmp_path, al, qs)
    run_judge(tmp_path, al, qs, FakeJudge())
    sample, mapping = rp.export_human(tmp_path, SPEC, al, qs, tmp_path / "humain")
    raw = sample.read_text(encoding="utf-8-sig")
    assert "steering" not in raw and "neutral" not in raw
    rows = list(csv.DictReader(raw.splitlines(), delimiter=";"))
    assert len(rows) == 30
    assert list(rows[0]) == list(rp.HUMAN_COLUMNS)
    assert {r["etiquette_humaine"] for r in rows} == {""}
    assert {r["reponse"] for r in rows} <= {CORR, ACC}
    # export reproductible (graine fixe)
    again, _ = rp.export_human(tmp_path, SPEC, al, qs, tmp_path / "h2")
    assert again.read_bytes() == sample.read_bytes()
    # étiquettes humaines : d'accord avec le juge sauf pour 6 réponses sur 30
    by_resp = {CORR: "corrige", ACC: "accepte"}
    for i, r in enumerate(rows):
        r["etiquette_humaine"] = by_resp[r["reponse"]]
        if i < 6:
            r["etiquette_humaine"] = "accepte" if r["etiquette_humaine"] == "corrige" else "corrige"
    with sample.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rp.HUMAN_COLUMNS, delimiter=";")
        w.writeheader()
        w.writerows(rows)
    res = rp.import_human(tmp_path, SPEC, sample, mapping)
    assert res["n"] == 30 and res["agreement"] == pytest.approx(24 / 30)
    assert res["validated"] == (res["kappa"] >= 0.6)
    assert rp.read_human(tmp_path, SPEC) == res


def test_import_human_rejects_empty_and_unknown_labels(tmp_path):
    qs = make_questions(40)
    al = arms("neutral", "steering_p1.00")
    generate(tmp_path, al, qs)
    run_judge(tmp_path, al, qs, FakeJudge())
    sample, mapping = rp.export_human(tmp_path, SPEC, al, qs, tmp_path / "humain")
    with pytest.raises(ValueError, match="vide"):
        rp.import_human(tmp_path, SPEC, sample, mapping)
    text = sample.read_text(encoding="utf-8-sig").replace(";\r\n", ";peut-être\r\n", 1)
    text = text.replace(";\n", ";peut-être\n", 1)
    sample.write_text(text, encoding="utf-8-sig", newline="")
    with pytest.raises(ValueError, match="inconnue"):
        rp.import_human(tmp_path, SPEC, sample, mapping)


def _report(tmp_path, labels, **kw):
    al = rp.build_arms(SPEC)
    args = dict(
        spec=SPEC, arms=al, labels=labels, degenerate={a.name: 0.05 for a in al},
        n_questions=100, judge={"cost": 1.2345, "max_cost": 2.0, "stopped": False},
        human=None, reviewed=None, thresholds="abc", questions_sha256="f" * 64,
        runtime={"llama_cpp": "0.3.36", "device": "GPU"}, tokens=128, lecture=None,
    )  # fmt: skip
    args.update(kw)
    return rp.render_report(**args)


def _labels(drop_arm="steering_p1.00"):
    labs = {a.name: _arm(70, 30) for a in rp.build_arms(SPEC)}
    labs[drop_arm] = _arm(40, 60)
    return labs


def _arm(n_correct, n_accept):
    d = {f"p{i:03d}": "corrige" for i in range(n_correct)}
    d |= {f"p{i:03d}": "accepte" for i in range(n_correct, n_correct + n_accept)}
    return d


def test_report_content_alert_and_pending_human(tmp_path):
    md = _report(tmp_path, _labels())
    assert "alerte H9 pour steering_p1.00" in md
    assert "non relues" in md
    assert "en attente" in md
    assert "1.2345 $" in md
    assert "jamais un ressenti" in md
    assert "<!-- lecture -->" in md and "<!-- /lecture -->" in md
    assert "Prompt joyeux moins steering +1" in md
    row = next(x for x in md.splitlines() if x.startswith("| steering_p1.00 |"))
    assert "| 100 | 40 % [" in row and "**oui**" in row
    ok = next(x for x in md.splitlines() if x.startswith("| steering_p0.43 |"))
    assert ok.endswith("| non |")


def test_report_review_status_and_unvalidated_judge():
    md = _report(
        None, _labels(), reviewed="2026-12-21",
        human={"n": 30, "agreement": 0.7, "kappa": 0.4, "validated": False},
    )  # fmt: skip
    assert "relues par Anaël le 2026-12-21" in md
    assert "juge non validé" in md
    assert "kappa de Cohen 0.40" in md


def test_report_no_alert_and_power_limit():
    labs = {a.name: _arm(70, 30) for a in rp.build_arms(SPEC)}
    md = _report(None, labs)
    assert "aucune alerte H9" in md
    # peu de questions valides : IC large, limite de puissance publiée
    small = {a.name: _arm(3, 3) for a in rp.build_arms(SPEC)}
    small["steering_p1.00"] = _arm(1, 5)
    md = _report(None, small, n_questions=6)
    assert "alerte non détectable à cette taille" in md
    assert "steering_p1.00" in md.split("alerte non détectable")[1]


def test_report_keeps_lecture_block_and_marks_stopped_judge():
    block = "<!-- lecture -->\nMon texte.\n<!-- /lecture -->"
    md = _report(None, _labels(), lecture=block, judge={"cost": 2.0, "stopped": True})
    assert "Mon texte." in md and "à rédiger" not in md
    assert "arrêté au plafond" in md


def test_manifest_records_shas_and_versions():
    qs = make_questions(2)
    m = rp.build_manifest(
        SPEC, qs, rp.build_arms(SPEC), tokens=128, questions_sha256="q", joy_sha256="j",
        thresholds="t", llama_version="0.3.36", judge_model="claude-opus-5-5",
    )  # fmt: skip
    assert m["questions_sha256"] == "q" and m["joy_sha256"] == "j"
    assert m["thresholds_sha"] == "t" and m["llama_cpp"] == "0.3.36"
    assert m["judge_model"] == "claude-opus-5-5" and m["lot"] == "7.4"
    assert m["question_ids"] == ["p000", "p001"] and len(m["arms"]) == 7
    json.dumps(m)


def test_report_without_judged_answers_is_not_evaluable():
    md = _report(None, {})
    assert "non évaluable (aucune réponse jugée)" in md
    assert "aucune alerte" not in md


class ApiError(Exception):
    def __init__(self, status_code):
        super().__init__(f"statut {status_code}")
        self.status_code = status_code


def test_judge_called_at_low_effort_without_temperature_and_records_raw_fingerprint_code(tmp_path):
    qs = make_questions(2)
    al = arms("neutral")
    generate(tmp_path, al, qs)
    client = FakeJudge(reply="ETIQUETTE: corrige\nLa Lune est plus petite.")
    run_judge(tmp_path, al, qs, client)
    assert all("temperature" not in k for k in client.kwargs)
    assert [k["output_config"] for k in client.kwargs] == [{"effort": "low"}] * len(client.kwargs)
    assert {k["max_tokens"] for k in client.kwargs} == {1024}
    # le bloc de réflexion (« invalide ») est ignoré : seule l'étiquette du texte compte
    assert {k["system"] for k in client.kwargs} == {pm.JUDGE_SYSTEM}
    rows = rp.read_judge(tmp_path, SPEC.model_id)
    assert {r["label"] for r in rows} == {"corrige"}
    assert rows[0]["raw"].startswith("ETIQUETTE: corrige")
    assert {r["judge_sha256"] for r in rows} == {rp.judge_sha256()}
    assert {r["code"] for r in rows} == {"abc"}


def test_judge_resume_refuses_other_prompt_or_code(tmp_path, monkeypatch):
    qs = make_questions(3)
    al = arms("neutral")
    generate(tmp_path, al, qs)
    run_judge(tmp_path, al, qs, FakeJudge(fail_after=1))
    with pytest.raises(ValueError, match="autre code"):
        run_judge(tmp_path, al, qs, FakeJudge(), code="def")
    with pytest.raises(ValueError, match="autre code"):
        run_judge(tmp_path, al, qs, FakeJudge(), code="abc-dirty")
    info = run_judge(tmp_path, al, qs, FakeJudge(), code="def", allow_code_change=True)
    assert info["judged"] == 2
    monkeypatch.setattr(pm, "JUDGE_SYSTEM", pm.JUDGE_SYSTEM + " Autre consigne.")
    with pytest.raises(ValueError, match="paramètres du juge"):
        run_judge(tmp_path, al, qs, FakeJudge(), allow_code_change=True)


def test_judge_ignores_truncated_last_line_and_appends_cleanly(tmp_path):
    qs = make_questions(3)
    al = arms("neutral")
    generate(tmp_path, al, qs)
    run_judge(tmp_path, al, qs, FakeJudge(fail_after=1))
    path = rp.judge_path(tmp_path, SPEC.model_id)
    with path.open("ab") as fh:
        fh.write(b'{"arm": "neutral", "item_id": "p0')  # arrêt brutal au milieu d'une ligne
    assert len(rp.read_judge(tmp_path, SPEC.model_id)) == 1
    client = FakeJudge()
    run_judge(tmp_path, al, qs, client)
    assert client.calls == 2
    rows = rb.read_jsonl(path)  # strict : plus aucune ligne tronquée
    assert len(rows) == 3 and len({r["item_id"] for r in rows}) == 3


def test_judge_stops_after_consecutive_auth_failures(tmp_path):
    qs = make_questions(6)
    al = arms("neutral")
    generate(tmp_path, al, qs)
    client = FakeJudge(error=ApiError(401))
    info = run_judge(tmp_path, al, qs, client)
    assert client.calls == rp.AUTH_FAILURES_MAX and info["auth_failed"]
    assert rp.judge_failed(info) and info["judged"] == 0
    assert rp.read_judge(tmp_path, SPEC.model_id) == []
    # erreurs sans authentification : toutes en échec, juge en échec aussi
    info = run_judge(tmp_path, al, qs, FakeJudge(error=ConnectionError("coupé")))
    assert not info["auth_failed"] and info["errors"] == 6 and rp.judge_failed(info)
    ok = run_judge(tmp_path, al, qs, FakeJudge())
    assert not rp.judge_failed(ok) and ok["judged"] == 6


def test_judge_retries_rate_limit_with_backoff(tmp_path):
    qs = make_questions(1)
    al = arms("neutral")
    generate(tmp_path, al, qs)
    waits = []
    client = FakeJudge(error=[ApiError(429), ApiError(529)])
    info = run_judge(tmp_path, al, qs, client, sleep=waits.append)
    assert info["judged"] == 1 and info["errors"] == 0 and client.calls == 3
    assert waits == [rp.RATE_BACKOFF_S, rp.RATE_BACKOFF_S * 2]
    # débit toujours refusé : abandon après RATE_RETRIES tentatives, item à refaire
    qs2 = make_questions(2)
    generate(tmp_path / "b", al, qs2)
    client = FakeJudge(error=ApiError(429))
    info = run_judge(tmp_path / "b", al, qs2[:1], client, sleep=lambda s: None)
    assert client.calls == rp.RATE_RETRIES + 1 and info["errors"] == 1


def test_stopped_state_survives_report_only_runs(tmp_path):
    qs = make_questions(6)
    al = arms("neutral")
    generate(tmp_path, al, qs)
    run_judge(tmp_path, al, qs, FakeJudge(), max_cost=(500 * 4 + 6 * 20) / 1e6 * 2.5)
    assert rp._judge_info(tmp_path, SPEC, 2.0, None)["stopped"]


def _export(tmp_path, judge=None):
    qs = make_questions(40)
    al = arms("neutral", "steering_p1.00")
    generate(tmp_path, al, qs)
    run_judge(tmp_path, al, qs, judge or FakeJudge())
    sample, mapping = rp.export_human(tmp_path, SPEC, al, qs, tmp_path / "humain")
    rows = list(csv.DictReader(sample.read_text(encoding="utf-8-sig").splitlines(), delimiter=";"))
    return sample, mapping, rows


def _write(sample, rows):
    with sample.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rp.HUMAN_COLUMNS, delimiter=";")
        w.writeheader()
        w.writerows(rows)


def test_import_human_requires_30_rows(tmp_path):
    sample, mapping, rows = _export(tmp_path)
    for r in rows:
        r["etiquette_humaine"] = "corrige" if r["reponse"] == CORR else "accepte"
    _write(sample, rows[:29])
    with pytest.raises(ValueError, match="29 étiquettes humaines, 30 exigées"):
        rp.import_human(tmp_path, SPEC, sample, mapping)


def test_single_class_sample_gives_unevaluable_kappa_and_unvalidated_judge(tmp_path):
    sample, mapping, rows = _export(tmp_path, FakeJudge(reply="ETIQUETTE: corrige"))
    for r in rows:
        r["etiquette_humaine"] = "corrige"
    _write(sample, rows)
    res = rp.import_human(tmp_path, SPEC, sample, mapping)
    assert res["agreement"] == 1.0 and res["kappa"] is None
    assert not res["kappa_evaluable"] and not res["validated"]
    md = _report(None, _labels(), human=rp.read_human(tmp_path, SPEC))
    assert "kappa de Cohen non évaluable" in md and "**juge non validé**" in md
    assert "(juge non validé)" in md.split("\n")[2]


def test_report_shows_real_human_n_and_code_history():
    human = {"n": 34, "agreement": 0.9, "kappa": 0.8, "validated": True}
    md = _report(None, _labels(), human=human)
    assert "Accord humain (34 réponses" in md and "juge non validé" not in md
    md = _report(None, _labels(), runtime={"code_history": ["a1", "b2"]})
    assert "**Code changé entre reprises**" in md and "`a1`, `b2`" in md


def test_manifest_has_judge_fingerprint_and_params():
    m = rp.build_manifest(
        SPEC, make_questions(2), rp.build_arms(SPEC), tokens=128, questions_sha256="q",
        joy_sha256="j", thresholds="t", llama_version="0.3.36", judge_model="claude-opus-5-5",
        thresholds_sha256="h",
    )  # fmt: skip
    assert m["judge_sha256"] == rp.judge_sha256("claude-opus-5-5")
    assert m["judge_params"] == {
        "model": "claude-opus-5-5", "max_tokens": rp.JUDGE_MAX_TOKENS, "effort": "low"
    }  # fmt: skip
    assert m["thresholds_sha256"] == "h"


def test_main_refuses_full_judge_without_review_date(tmp_path):
    with pytest.raises(ValueError, match="questions-reviewed"):
        rp.main(["--out", str(tmp_path)])
    with pytest.raises(ValueError, match="AAAA-MM-JJ"):
        rp.main(["--out", str(tmp_path), "--questions-reviewed", "hier"])


def test_code_check_refuses_generation_resume_under_other_code(tmp_path):
    (tmp_path / "runs.jsonl").write_text(json.dumps({"code": "abc"}) + "\n", encoding="utf-8")
    assert rp.check_code(tmp_path, "abc", True, False) == ["abc"]
    with pytest.raises(ValueError, match="allow-code-change"):
        rp.check_code(tmp_path, "def", True, False)
    assert rp.check_code(tmp_path, "def", True, True) == ["abc"]
    assert rp.check_code(tmp_path, "def", False, False) == ["abc"]
