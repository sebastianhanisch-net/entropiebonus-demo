"""Presets und ihre Aussagen: Werte liegen in den Auswahllisten, und jede Verdikt-Kategorie, die die Hilfetexte versprechen, kommt heraus."""

import pytest

import ebo_constants as C
import ebo_evaluation as ev
import ebo_formel as F
import ebo_presets as P
import ebo_tabelle as T
import ebo_welt as w


def test_jedes_preset_setzt_nur_erlaubte_werte_und_hat_einen_hilfetext():
    assert set(C.PRESET_HELP) == set(C.PRESETS)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS)
        for key, wert in preset.items():
            assert wert in P.SETTING_SPECS[P.PRESET_KEYS[key]].options, (name, key)


def test_presets_sind_verschieden():
    assert len({tuple(sorted(p.items())) for p in C.PRESETS.values()}) == len(C.PRESETS)


def test_standardwerte_stehen_im_ersten_preset():
    erstes = C.PRESETS[next(iter(C.PRESETS))]
    for key, state_key in P.PRESET_KEYS.items():
        assert erstes[key] == P.SETTING_SPECS[state_key].default


def _e1(preset):
    st = w.skalar(s=C.STOERUNG_STANDARD["skalar"] * preset["s_faktor"]) if preset["strecke"] == "skalar" else w.wagen(s=C.STOERUNG_STANDARD["wagen"] * preset["s_faktor"])
    stern = F.sigma_opt(st, preset["tau"])
    return ev.verdict_e1(preset["tau"], stern, w.kosten(st, w.riccati(st)[1], stern), w.kosten_optimal(st), preset["s_faktor"])


def _e2(preset):
    name, tau, s0, E = preset["strecke"], preset["tau"], preset["sig0"], preset["E"]
    return ev.kategorie_e2(tau, T.e2(name, tau, s0, E)["ende"], T.e2(name, tau, s0, E)["viertel3"], T.e2(name, tau, s0, E)["viertel4"],
                           T.e2(name, tau, s0, E)["stern_T"])


def test_standardfall_zeile():
    p = C.PRESETS["Standardfall: τ = 0,3"]
    kind, text = _e1(p)
    assert kind == "success" and "0,239" in text
    assert _e2(p) in ("angekommen", "darueber")          # der Hilfetext sagt: das Lernen kommt in die Nähe


def test_ohne_bonus_zeile():
    p = C.PRESETS["Ohne Bonus (τ = 0)"]
    assert "null" in _e1(p)[1] and _e2(p) == "kein_ziel"
    z = T.e2("skalar", 0.0, p["sig0"], p["E"])
    assert z["ende"] < p["sig0"]                          # der Hilfetext sagt: die Streuung sinkt


def test_zu_kleiner_start_zeile():
    p = C.PRESETS["Zu kleiner Start (Wagen)"]
    zelle = T.e3(p["strecke"], p["sig0"], p["regel"])
    assert ev.verdict_e3(zelle, "64000")[0] == "success"
    assert ev.kategorie_e3(zelle["gelernt"]["punkte"]["64000"]["median"],
                           [zelle[f"bonus_{t}"]["punkte"]["64000"]["median"] for t in (0.03, 0.3, 1.0)]) in ("rettet", "hilft")


@pytest.mark.parametrize("name,kategorie", [("An der Grenze: Klemme", ("kein", "oertlich")), ("An der Grenze: tanh", ("minimum",))])
def test_grenz_presets_zeile(name, kategorie):
    p = C.PRESETS[name]
    kurve = T.e4(p["u_max"], p["art"])
    assert ev.kategorie_e4(p["tau"], p["art"], [z["wert"] for z in kurve["zeilen"][str(p["tau"])]]) in kategorie
