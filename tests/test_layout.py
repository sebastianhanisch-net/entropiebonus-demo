"""Layout: fester Kopf, Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben; jede Änderung eines Reglers hebt die Markierung auf."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import ebo_constants as C
import ebo_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "radio", "toggle", "checkbox", "text_input")


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _typen(at) -> dict:
    return {b.label: b.proto.type for b in at.sidebar.button if b.label in C.PRESETS}


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(f"Regler {key} steht nicht in der Seitenleiste")


def _anderer(spec, wert):
    return spec.options[-1] if wert != spec.options[-1] else spec.options[0]


def test_presets_stehen_in_der_seitenleiste_und_nicht_im_hauptbereich():
    at = _app()
    assert [b.label for b in at.sidebar.button][: len(C.PRESETS)] == list(C.PRESETS)
    assert not [b for b in at.main.button if b.label in C.PRESETS]


def test_titel_steht_im_festen_kopf():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))
    assert at.title[0].value


def test_beim_start_ist_genau_das_standard_preset_hervorgehoben():
    assert [name for name, typ in _typen(_app()).items() if typ == "primary"] == [next(iter(C.PRESETS))]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_angeklicktes_preset_ist_hervorgehoben_und_bleibt_es(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]
    at.run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]


def test_jeder_regler_der_seitenleiste_steht_in_setting_specs():
    at = _app()
    schluessel = {w.key for art in REGLER_ARTEN for w in getattr(at.sidebar, art) if w.key}
    fehlt = schluessel - set(P.SETTING_SPECS)
    assert not fehlt, f"Regler {sorted(fehlt)} fehlen in SETTING_SPECS"
    assert schluessel == set(P.SETTING_SPECS)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_ein_preset_setzt_jeden_regler(name):
    at = _app()
    for state_key, spec in P.SETTING_SPECS.items():
        regler = _regler(at, state_key)
        regler.set_value(_anderer(spec, regler.value))
    at.run()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception
    preset_key_of = {state_key: key for key, state_key in P.PRESET_KEYS.items()}
    for state_key, spec in P.SETTING_SPECS.items():
        erwartet = C.PRESETS[name].get(preset_key_of.get(state_key), spec.default)
        assert _regler(at, state_key).value == erwartet, (name, state_key)
    assert _typen(at)[name] == "primary"


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_jede_aenderung_eines_reglers_hebt_die_hervorhebung_auf(state_key):
    at = _app()
    spec = P.SETTING_SPECS[state_key]
    regler = _regler(at, state_key)
    regler.set_value(_anderer(spec, regler.value)).run()
    assert not at.exception
    name = next(iter(C.PRESETS))
    assert _typen(at)[name] == "secondary"
    # Hervorgehoben ist höchstens ein Preset, und nur eines, das genau den aktuellen Einstellungen entspricht (u_max 0,75 ergibt „An der Grenze: Klemme“).
    preset_key_of = {s: k for k, s in P.PRESET_KEYS.items()}
    for aktiv in [n for n, typ in _typen(at).items() if typ == "primary"]:
        for s, sp in P.SETTING_SPECS.items():
            assert _regler(at, s).value == C.PRESETS[aktiv].get(preset_key_of.get(s), sp.default), (aktiv, s)
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert _typen(at)[name] == "primary"
