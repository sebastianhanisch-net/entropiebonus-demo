"""App-Rauchtests mit Streamlits AppTest: Standard, jedes Preset, Permalink, Auswahlgrenzen aller Regler, Eckfälle und PDF."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import ebo_constants as C
import ebo_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = 300


def _app(params=None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    for k, val in (params or {}).items():
        at.query_params[k] = val
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _regler(at, key):
    for art in ("select_slider", "selectbox"):
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(key)


def test_app_laedt_ohne_fehler():
    at = _app()
    assert at.title[0].value.startswith("🎲 Welche Streuung")
    assert any("**Ergebnis:**" in m.value and "σ\\*²" in m.value for m in at.markdown)
    assert any("Kernfrage" in m.value for m in at.markdown)
    assert len(at.subheader) >= 6                   # Beispiel, vier Experimente, Grenzen


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset_laeuft(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]


def test_permalink_uebernimmt_gueltige_werte_und_verwirft_andere():
    at = _app({"strecke": "wagen", "tau": "1.0", "s0": "0.03", "e": "64", "regel": "fest", "umax": "0.75", "art": "tanh", "s": "6.0"})
    assert _regler(at, "strecke_wahl").value == "wagen" and _regler(at, "tau_wahl").value == 1.0 and _regler(at, "e_wahl").value == 64
    assert _regler(at, "regel_wahl").value == "fest" and _regler(at, "art_wahl").value == "tanh" and _regler(at, "stoer_wahl").value == 6.0
    at2 = _app({"strecke": "kran", "tau": "0.5", "e": "abc"})
    assert _regler(at2, "strecke_wahl").value == C.DEFAULT_STRECKE and _regler(at2, "tau_wahl").value == C.DEFAULT_TAU and _regler(at2, "e_wahl").value == C.DEFAULT_E


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_jeder_regler_an_allen_werten(state_key):
    at = _app()
    for wert in P.SETTING_SPECS[state_key].options:
        _regler(at, state_key).set_value(wert).run()
        assert not at.exception, (state_key, wert, [str(e) for e in at.exception])


@pytest.mark.parametrize("ende", [0, -1])
def test_alle_regler_gleichzeitig_am_rand(ende):
    at = _app()
    for state_key, spec in P.SETTING_SPECS.items():
        _regler(at, state_key).set_value(spec.options[ende])
    at.run()
    assert not at.exception, [str(e) for e in at.exception]


def test_alle_vier_beispielschritte():
    at = _app()
    for s in (1, 2, 3, 4):
        at.radio(key="schritt_wahl").set_value(s).run()
        assert not at.exception, (s, [str(e) for e in at.exception])


def test_pdf_erst_auf_klick():
    at = _app()
    assert not at.download_button
    at.button(key="pdf_knopf").click().run()
    assert not at.exception and len(at.download_button) == 1
