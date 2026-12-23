"""Bausteine der Messreihen: Einstellungen, Kennzahlen, Gitter und die Wahl auf Zufalls-Seed 500."""

import numpy as np
import pytest

import ebo_constants as C
import ebo_messung as M
import ebo_tabelle as T
import ebo_verfahren as v
import ebo_welt as w


def test_startregel_und_strecken():
    for name in C.STRECKEN:
        st = M.strecke(name)
        assert st.name == name and st.s == C.STOERUNG_STANDARD[name]
        assert M.start_regel(st) == pytest.approx(0.6 * w.riccati(st)[1])
    assert M.strecke("skalar", 0.25).u_max == 0.25


def test_seeds_trennen_abstimmung_und_messung():
    assert len({M.SEED_ABSTIMMUNG, M.SEED_MESSUNG, M.SEED_SIM}) == 3


def test_cfg_normierte_regel_ohne_deckel():
    assert M.cfg_pg(0.1, "norm", 0.1)["dmax"] is None and M.cfg_pg(0.1, "natur", 0.1)["dmax"] == M.DMAX
    assert M.e3_cfg("fest", "natur", 0.03, 0.1)["sigma_lernen"] == 0.0
    assert M.e3_cfg("gelernt", "natur", 0.03, 0.1)["tau"] == 0.0
    assert M.e3_cfg("bonus_0.3", "natur", 0.03, 0.1)["tau"] == 0.3


def test_sigma_bei_nimmt_den_letzten_passenden_schritt():
    verlauf = [(80, np.array([1.0])), (160, np.array([0.5])), (240, np.array([0.25]))]
    assert M.sigma_bei(verlauf, 200)[0] == 0.5 and M.sigma_bei(verlauf, 240)[0] == 0.25
    assert np.isnan(M.sigma_bei(verlauf, 10))[0]


def test_instabil_zaehlt_als_unendlich_und_steht_als_null():
    assert M.zahl(float("inf")) is None and M.zahl(float("nan")) is None and M.zahl(1) == 1.0
    z = M.kz(np.array([1.0, 1.1, np.inf]))
    assert z["median"] == 1.1 and z["q90"] is None and z["instabil"] == pytest.approx(1 / 3)
    assert M.endlich_median(np.array([1.0, np.nan, 3.0])) == 3.0


def test_reihenfolge_der_wahl():
    """Erst höchstens 20 % instabil, dann Median, dann 90-%-Wert."""
    stabil = M.schluessel(np.array([1.2] * 16))
    halb = M.schluessel(np.array([1.0] * 8 + [np.inf] * 8))
    assert stabil < halb
    assert M.schluessel(np.array([1.1] * 16)) < stabil


def test_gitter_der_grenz_einstellungen():
    g = M.gl_varianten(0.25)
    assert len(g["fest"]) == 24 and len(g["gelernt"]) == 24 and len(g["bonus"]) == 72
    assert all(c["sigma_lernen"] == 0 for c in g["fest"]) and all(c["tau"] == 0 for c in g["gelernt"]) and all(c["tau"] > 0 for c in g["bonus"])


def test_gewaehlte_einstellung_stammt_aus_dem_gitter():
    for name in C.STRECKEN:
        g = M.gl_varianten(M.GL_FAELLE[0 if name == "skalar" else 1][1])
        for va, d in T.grenze(name)["zelle"].items():
            for eintrag in d.values():
                assert eintrag["cfg"] in g[va], (name, va)


def test_budgets_sind_schritte_in_der_umgebung():
    """Ein Lernschritt verbraucht T * E Schritte; bei E = 4 und T = 20 sind 4 000 Schritte 50 Lernschritte."""
    st = M.strecke("skalar")
    verlauf: list = []
    M.lauf(st, M.cfg_pg(0.1, "natur", 0.01), [4000], 2, 1000, verlauf)
    assert len(verlauf) == 50 and verlauf[-1][0] == 4000
    assert v.kosten_verhaeltnis(st, M.start_regel(st)[None])[0] > 1
