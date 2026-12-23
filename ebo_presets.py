"""Permalink (Prüfen gegen die Auswahlwerte), Presets und Hervorhebung des aktiven Presets (Standardmuster des Portfolios)."""

from dataclasses import dataclass

import streamlit as st

import ebo_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    options: tuple


SETTING_SPECS = {
    "strecke_wahl": SettingSpec("strecke", str, C.DEFAULT_STRECKE, C.STRECKEN),
    "tau_wahl": SettingSpec("tau", float, C.DEFAULT_TAU, C.TAUS),
    "stoer_wahl": SettingSpec("s", float, C.DEFAULT_S_FAKTOR, C.S_FAKTOREN),
    "sig0_wahl": SettingSpec("s0", float, C.DEFAULT_SIG0, C.SIG0),
    "e_wahl": SettingSpec("e", int, C.DEFAULT_E, C.E_WERTE),
    "regel_wahl": SettingSpec("regel", str, C.DEFAULT_REGEL, C.REGELN),
    "umax_wahl": SettingSpec("umax", float, C.DEFAULT_UMAX, C.U_MAX_WERTE),
    "art_wahl": SettingSpec("art", str, C.DEFAULT_ART, C.ARTEN),
}
PRESET_KEYS = {"strecke": "strecke_wahl", "tau": "tau_wahl", "s_faktor": "stoer_wahl", "sig0": "sig0_wahl", "E": "e_wahl", "regel": "regel_wahl",
               "u_max": "umax_wahl", "art": "art_wahl"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen; nur Werte aus der Auswahlliste des Reglers zählen."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            treffer = [o for o in spec.options if o == value]
            if treffer:
                st.session_state[state_key] = treffer[0]
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler: ein Preset ohne Eintrag für einen Regler meint dessen Standardwert (wie `aktives_preset`)."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None (zustandslos)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
               for state_key, spec in SETTING_SPECS.items()):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
                  type="primary" if aktiv == name else "secondary")
