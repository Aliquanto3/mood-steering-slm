"""Tests de la lecture d'humeur : projection, ton du texte, rappel d'évaluation simulé."""

import ctypes

import numpy as np
import pytest

from mood_steering import readout as R


def test_unit_direction_normalise_la_ligne_couche_moins_un():
    vec = np.array([[3.0, 4.0], [0.0, 2.0]], dtype=np.float32)
    assert R.unit_direction(vec, 1).tolist() == pytest.approx([0.6, 0.8])
    assert R.unit_direction(vec, 2).tolist() == pytest.approx([0.0, 1.0])


@pytest.mark.parametrize("layer", [0, 3])
def test_unit_direction_couche_hors_plage(layer):
    with pytest.raises(ValueError, match="hors de 1..2"):
        R.unit_direction(np.ones((2, 2)), layer)


def test_unit_direction_refuse_direction_nulle_et_forme():
    with pytest.raises(ValueError, match="nulle ou non finie"):
        R.unit_direction(np.zeros((2, 2)), 1)
    with pytest.raises(ValueError, match="forme"):
        R.unit_direction(np.ones(4), 1)


def test_project_est_le_produit_scalaire():
    unit = np.array([0.6, 0.8], dtype=np.float32)
    assert R.project(np.array([5.0, 5.0]), unit) == pytest.approx(7.0)
    assert R.project(np.array([-0.8, 0.6]), unit) == pytest.approx(0.0, abs=1e-6)


def test_text_tone_recalcule_toutes_les_n_tokens_et_garde_la_valeur():
    calls = []

    def score(texts):
        calls.append(texts[0])
        return [0.1 * len(calls)]

    r = R.TextToneReadout(score, every=3)
    got = [r.update(p) for p in "abcdefgh"]
    assert got[:2] == [None, None]
    assert got[2:5] == [pytest.approx(0.1)] * 3  # tokens 3, 4, 5
    assert got[5:8] == [pytest.approx(0.2)] * 3  # token 6 recalcule, 7 et 8 gardent
    assert calls == ["abc", "abcdef"]  # texte cumulé


def test_text_tone_start_repart_de_zero():
    r = R.TextToneReadout(lambda t: [float(len(t[0]))], every=2)
    assert [r.update("x") for _ in range(2)] == [None, 2.0]
    r.start()
    assert r.update("y") is None
    assert r.update("y") == 2.0  # texte cumulé repart de zéro


def test_text_tone_every_invalide():
    with pytest.raises(ValueError, match="every"):
        R.TextToneReadout(lambda t: [0.0], every=0)


def test_probe_readout_rend_puis_efface_la_derniere_projection():
    probe = R.ActivationProbe(2, np.array([1.0, 0.0], dtype=np.float32))
    ro = R.ProbeReadout(probe)
    probe.latest = 1.5
    assert ro.update("a") == 1.5
    assert ro.update("b") is None  # rien de nouveau depuis la dernière lecture
    probe.latest = 9.0
    ro.start()
    assert ro.update("c") is None


def _tensor(name: bytes, rows: np.ndarray, ttype: int = R.GGML_TYPE_F32):
    """Faux ``ggml_tensor`` en mémoire : ne = (n_embd, n_tokens), nb = pas en octets."""
    t = R._GgmlTensor()
    t.type = ttype
    t.ne[0], t.ne[1], t.ne[2], t.ne[3] = rows.shape[1], rows.shape[0], 1, 1
    t.nb[0], t.nb[1] = 4, 4 * rows.shape[1]
    t.name = name
    t.data = rows.ctypes.data
    return t


def _fake_get(tensor, dst, offset, size):
    t = R._GgmlTensor.from_address(tensor)
    ctypes.memmove(dst, t.data + offset, size)


def _probe(unit):
    probe = R.ActivationProbe(16, np.asarray(unit, dtype=np.float32))
    probe._get = _fake_get  # frontière externe : copie device -> hôte de ggml
    return probe


def test_rappel_lit_le_dernier_token_du_tenseur_de_la_couche():
    probe = _probe([1.0, 0.0])
    rows = np.array([[9.0, 9.0], [2.0, 5.0], [3.0, 7.0]], dtype=np.float32)  # 3 tokens
    t = _tensor(b"l_out-16", rows)
    addr = ctypes.addressof(t)
    assert probe._on_eval(addr, True, 0) is True  # demandé
    assert probe.latest is None
    assert probe._on_eval(addr, False, 0) is True
    assert probe.latest == pytest.approx(3.0)  # dernier token, projeté sur (1, 0)
    assert probe.calls == 1 and probe.error is None


def test_rappel_ignore_les_autres_tenseurs():
    probe = _probe([1.0, 0.0])
    rows = np.ones((1, 2), dtype=np.float32)
    for name in (b"l_out-1", b"l_out-160", b"ffn_out-16", b"l_out-16x"):
        t = _tensor(name, rows)
        assert probe._on_eval(ctypes.addressof(t), True, 0) is False
    assert probe.latest is None


def test_rappel_signale_un_type_inattendu_sans_lever():
    probe = _probe([1.0, 0.0])
    t = _tensor(b"l_out-16", np.ones((1, 2), dtype=np.float32), ttype=1)  # F16
    assert probe._on_eval(ctypes.addressof(t), False, 0) is True
    assert probe.latest is None
    assert "type 1" in (probe.error or "")


def test_installed_pose_le_rappel_et_restaure_les_parametres_par_defaut():
    try:  # extra optionnel : absent, ou bibliothèque native introuvable (DLL CUDA hors PATH)
        import llama_cpp.llama_cpp as low
    except (ImportError, RuntimeError) as exc:
        pytest.skip(f"llama-cpp-python inutilisable : {exc}")
    probe = _probe([1.0, 0.0])
    before = low.llama_context_default_params
    with probe.installed():
        assert low.llama_context_default_params is not before
        assert low.llama_context_default_params().cb_eval
    assert low.llama_context_default_params is before
    assert not before().cb_eval


# --- revue 7.5 : valeurs non finies, couche lue, garde du layout ---


def test_valeurs_non_finies_rendues_en_none():
    assert R.finite_or_none(float("nan")) is None
    assert R.finite_or_none(float("inf")) is None
    assert R.finite_or_none(None) is None
    assert R.finite_or_none(np.float32(1.5)) == 1.5
    probe = R.ActivationProbe(2, np.array([1.0, 0.0], dtype=np.float32))
    probe.latest = float("nan")
    assert R.ProbeReadout(probe).update("a") is None
    r = R.TextToneReadout(lambda t: [float("nan")], every=1)
    assert r.update("x") is None


def test_couche_lue_par_defaut_juste_apres_la_plage():
    # Qwen3.5-4B : 32 couches, vecteur de 31 lignes, plage 8-24 de la doc -> couche 25
    layer, note = R.resolve_layer(32, 8, 24, 31)
    assert layer == 25
    assert "après la plage injectée (8-24)" in note and "se propage" in note


def test_plage_jusqu_a_la_derniere_couche_lit_la_derniere():
    layer, note = R.resolve_layer(32, 8, None, 31)  # il_end par défaut : min(31, 31)
    assert layer == 31
    assert "la dernière" in note and "inclut donc la dose" in note


def test_couche_par_defaut_absente_du_vecteur():
    with pytest.raises(ValueError, match="absente du vecteur"):
        R.resolve_layer(32, 8, 20, 20)


def test_couche_explicite_dans_la_plage_avertit(caplog):
    with caplog.at_level("WARNING", logger="mood_steering.readout"):
        layer, note = R.resolve_layer(32, 8, 24, 31, requested=16)
    assert layer == 16 and "inclut la dose" in note
    assert "dans la plage injectée 8-24" in caplog.text
    caplog.clear()
    with caplog.at_level("WARNING", logger="mood_steering.readout"):
        assert R.resolve_layer(32, 8, 24, 31, requested=28)[0] == 28
    assert caplog.text == ""


@pytest.mark.parametrize("requested", [0, 32, 40])
def test_couche_explicite_hors_bornes_refusee(requested):
    with pytest.raises(ValueError, match="hors de 1..31"):
        R.resolve_layer(32, 8, 24, 31, requested=requested)


def test_gguf_n_layer_lit_l_en_tete(tmp_path):
    from gguf import GGUFWriter

    path = tmp_path / "m.gguf"
    w = GGUFWriter(str(path), "qwen35")
    w.add_block_count(7)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.close()
    assert R.gguf_n_layer(path) == 7


def test_layout_verifie_seulement_pour_la_version_connue():
    assert R.layout_check("0.3.36") is None
    assert "0.4.0 non vérifié" in (R.layout_check("0.4.0") or "")


def test_rappel_desactive_si_le_nom_est_illisible():
    probe = _probe([1.0, 0.0])
    t = _tensor(b"\x01\x02garbage", np.ones((1, 2), dtype=np.float32))
    assert probe._on_eval(ctypes.addressof(t), True, 0) is False
    assert probe.disabled and "illisible" in probe.error
    ok = _tensor(b"l_out-16", np.ones((1, 2), dtype=np.float32))
    assert probe._on_eval(ctypes.addressof(ok), True, 0) is False  # plus rien demandé


def test_rappel_desactive_apres_trop_de_noeuds_sans_nom():
    probe = _probe([1.0, 0.0])
    t = _tensor(b"", np.ones((1, 2), dtype=np.float32))
    for _ in range(probe.MAX_UNNAMED):
        probe._on_eval(ctypes.addressof(t), True, 0)
    assert probe.disabled and "sans nom" in probe.error


def test_rappel_desactive_si_la_forme_est_implausible():
    probe = _probe([1.0, 0.0])
    t = _tensor(b"l_out-16", np.ones((2, 2), dtype=np.float32))
    t.ne[2] = 5
    assert probe._on_eval(ctypes.addressof(t), False, 0) is True
    assert probe.latest is None and probe.disabled and "implausible" in probe.error


def test_probe_readout_journalise_erreur_et_tenseur_jamais_vu(caplog):
    probe = R.ActivationProbe(40, np.array([1.0, 0.0], dtype=np.float32))
    ro = R.ProbeReadout(probe)
    with caplog.at_level("ERROR", logger="mood_steering.readout"):
        for _ in range(R.ProbeReadout.MISSING_AFTER):
            assert ro.update("x") is None
    assert "l_out-40 jamais vu" in caplog.text
    caplog.clear()
    probe.error = "tenseur inattendu : type 1, ne0 2"
    with caplog.at_level("ERROR", logger="mood_steering.readout"):
        ro.update("x")
        ro.update("x")  # même message : une seule ligne
    assert caplog.text.count("type 1") == 1
