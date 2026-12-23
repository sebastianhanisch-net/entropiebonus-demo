"""Die vorgerechnete Datei `ebo_tabelle.json`: vollständig, und einzelne Zellen lassen sich mit dem Code der Demo nachrechnen (Bänder, weil die
kleinsten Quadrate und Gleichungssysteme über die lineare Algebra der Plattform laufen)."""

import json
import math

import numpy as np
import pytest

import ebo_constants as C
import ebo_grenze as G
import ebo_messung as M
import ebo_tabelle as T
import ebo_welt as w


def test_datei_ist_vollstaendig():
    d = T.laden()
    assert set(d) == {"vergleichswert", "basis", "e4", "e2", "e3", "grenze", "lang"}
    assert len(d["e2"]) == 2 * len(C.TAUS) * len(C.SIG0) and len(d["e3"]) == 2 * len(C.SIG0) * len(C.REGELN)
    assert set(d["e4"]) == {f"{u}|{a}" for u in C.U_MAX_WERTE for a in C.ARTEN}
    for name in C.STRECKEN:
        for tau in C.TAUS:
            for s0 in C.SIG0:
                for E in C.E_WERTE:
                    z = T.e2(name, tau, s0, E)
                    assert len(z["punkte"]) == len(z["median"]) == len(z["q10"]) == len(z["q90"]) and z["schritte"] == M.E2_IT * M.T_EPISODE * E
        for s0 in C.SIG0:
            for regel in C.REGELN:
                zelle = T.e3(name, s0, regel)
                assert list(zelle) == list(M.E3_VARIANTEN)
                assert all(set(d_["punkte"]) == {str(b) for b in M.E3_BUDGETS} and d_["alpha"] in M.E3_ALPHAS[regel] for d_ in zelle.values())
    for u in C.U_MAX_WERTE:
        for art in C.ARTEN:
            kurve = T.e4(u, art)
            assert set(kurve["zeilen"]) == {str(float(t)) for t in M.E4_TAUS}
            assert all([z["sigma"] for z in zz] == list(M.E4_SIGMAS) for zz in kurve["zeilen"].values())


def test_schrittweiten_liegen_nicht_am_rand_des_gitters():
    """Ein Wert am Rand des Suchgitters wäre kein Ergebnis: in Experiment 3 liegt jede gewählte Schrittweite im Inneren."""
    for name in C.STRECKEN:
        for s0 in C.SIG0:
            for regel in C.REGELN:
                for va, d in T.e3(name, s0, regel).items():
                    gitter = M.E3_ALPHAS[regel]
                    assert len(d["abstimmung"]) == len(gitter)
                    assert d["alpha"] not in (gitter[0], gitter[-1]), (name, s0, regel, va)


def test_vergleichswerte_stehen_als_konstanten():
    for name, u_max in M.GL_FAELLE:
        assert T.laden()["vergleichswert"][name]["j"] == pytest.approx(C.J_STERN_GRENZE[(name, u_max)], abs=1e-4)


def test_vergleichswert_skalar_nachgerechnet():
    j = w.vergleichswert_grenze(M.strecke("skalar", 0.25))
    assert j == pytest.approx(C.J_STERN_GRENZE[("skalar", 0.25)], rel=0.002)


def test_e2_zelle_nachgerechnet():
    cfg = T.e2_cfg("skalar", 0.3, 0.1)
    neu = M.e2_messen("skalar", 0.3, 0.1, cfg, 4)
    alt = T.e2("skalar", 0.3, 0.1, 4)
    assert neu["ende"] == pytest.approx(alt["ende"], rel=0.02) and neu["stern_T"] == pytest.approx(alt["stern_T"], rel=0.005)
    assert neu["jj"]["median"] == pytest.approx(alt["jj"]["median"], rel=0.005)


@pytest.mark.parametrize("variante", ["gelernt", "bonus_0.3"])
def test_e3_messung_nachgerechnet(variante):
    """Messung mit der gespeicherten Schrittweite (die Wahl der Schrittweite selbst prüft `tools/ebo_erzeugen.py --check`)."""
    alt = T.e3("wagen", 0.03, "natur")[variante]
    st = M.strecke("wagen")
    K = M.lauf(st, M.e3_cfg(variante, "natur", alt["alpha"], 0.03), [64000], 32, M.SEED_MESSUNG)[64000]
    neu = M.kz(__import__("ebo_verfahren").kosten_verhaeltnis(st, K))
    assert neu["median"] == pytest.approx(alt["punkte"]["64000"]["median"], rel=0.01)
    assert neu["q90"] == pytest.approx(alt["punkte"]["64000"]["q90"], rel=0.02)


@pytest.mark.parametrize("u_max,art,sigma,tau", [(0.75, "klemme", 1.0, 0.3), (0.75, "tanh", 0.3, 0.3)])
def test_e4_punkt_nachgerechnet(u_max, art, sigma, tau):
    kurve = M.e4_kurve(u_max, art, sigmas=(sigma,), taus=(tau,))
    neu = kurve["zeilen"][str(tau)][0]
    alt = next(z for z in T.e4(u_max, art)["zeilen"][str(tau)] if z["sigma"] == sigma)
    for k in ("J", "H", "wert", "guete"):
        assert neu[k] == pytest.approx(alt[k], rel=1e-3, abs=1e-4), k
    assert neu["zweipunkt"] is alt["zweipunkt"]


def test_e2_ende_ist_der_letzte_lernschritt():
    """„σ am Ende“ ist wirklich am Ende gemessen: gleich dem letzten Punkt des Verlaufs, nicht einem Mittel über die zweite Hälfte."""
    for name in C.STRECKEN:
        for tau in C.TAUS:
            for s0 in C.SIG0:
                for E in C.E_WERTE:
                    z = T.e2(name, tau, s0, E)
                    assert z["punkte"][-1] == M.E2_IT and z["ende"] == z["median"][-1]


def test_grenze_referenzen_und_eine_messung_nachgerechnet():
    g = T.grenze("skalar")
    j = C.J_STERN_GRENZE[("skalar", 0.25)]
    ref = M.gl_referenzen("skalar", 0.25, j)
    assert ref["lqr"] == pytest.approx(g["referenz"]["lqr"], rel=1e-3) and ref["start"] == pytest.approx(g["referenz"]["start"], rel=1e-3)
    zeile = g["zelle"]["gelernt"]["4000"]
    st = M.strecke("skalar", 0.25)
    K = M.lauf(st, zeile["cfg"], [4000], 32, M.SEED_MESSUNG)[4000]
    neu = M.kz(M.kosten_stapel(st, K) / j)
    assert neu["median"] == pytest.approx(zeile["median"], rel=0.005) and neu["q90"] == pytest.approx(zeile["q90"], rel=0.01)


def test_json_ohne_unendlich():
    """Instabil steht als null in der Datei, nie als große Zahl."""
    text = (T.DATEI).read_text(encoding="utf-8")
    assert "Infinity" not in text and "NaN" not in text
    json.loads(text)
