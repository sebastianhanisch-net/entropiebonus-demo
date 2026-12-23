"""Verdikte an von Hand gesetzten Werten: jede Kategorie, jede Schwelle und die Zahlen im Text."""

import math

import pytest

import ebo_evaluation as ev


def test_formatierung():
    assert ev.komma(0.239361, 3) == "0,239" and ev.komma(None) == "instabil" and ev.komma(math.inf) == "instabil"
    assert ev.ganz(1024000) == "1 024 000" and ev.prozent(0.0471) == "4,7 %"
    assert ev.klein(0.028) == "0,0280" and ev.klein(0.239) == "0,239"


def test_innere_minima():
    assert ev.innere_minima([3, 1, 2, 0, 1]) == [1, 3]
    assert ev.innere_minima([3, 2, 1]) == [] and ev.argmin([2, 1, 1]) == 1


def test_e1():
    kind, text = ev.verdict_e1(0.0, 0.0, 0.4, 0.4, 1.0)
    assert kind == "info" and "null" in text
    kind, text = ev.verdict_e1(0.3, 0.2394, 0.5545, 0.4045, 1.0)
    assert kind == "success" and "0,239" in text and "0,150" in text and "0,5545" in text and "0,4045" in text and "verschiebt" not in text
    assert "verschiebt σ* nicht" in ev.verdict_e1(0.3, 0.2394, 0.5545, 0.4045, 2.0)[1]


def test_e2_kategorien_an_den_schwellen():
    k = ev.kategorie_e2
    assert k(0.0, 0.05, 0.06, 0.05, 0.0) == "kein_ziel"
    assert k(0.3, 0.2, 0.19, 0.201, 0.244) == "unterwegs"          # Trend 5,8 %
    assert k(0.3, 0.2, 0.2, 0.2099, 0.21) == "angekommen"          # Trend 4,95 %, Abstand 4,8 %
    assert k(0.3, 0.262, 0.262, 0.262, 0.2438) == "darueber"       # +7,5 %
    assert k(0.3, 0.21, 0.21, 0.21, 0.2) == "angekommen"           # genau +5,0 %
    assert k(0.3, 0.2, 0.2, 0.2, 0.2438) == "darunter"


def _zelle(ende, stern, v3=None, v4=None, jj=1.0016):
    return dict(ende=ende, stern_T=stern, viertel3=v3 or ende, viertel4=v4 or ende, jj=dict(median=jj), schritte=128000)


def test_e2_texte():
    assert "kein Ziel" in ev.verdict_e2("Eine Zahl", 0.0, 4, _zelle(0.04, 0.0, 0.05, 0.04), 0.1)[1]
    assert "sinkt noch" in ev.verdict_e2("Eine Zahl", 0.0, 4, _zelle(0.04, 0.0, 0.05, 0.04), 0.1)[1]
    assert "sinkt nicht mehr" in ev.verdict_e2("Eine Zahl", 0.0, 4, _zelle(0.04, 0.0, 0.04, 0.04), 0.1)[1]
    assert "kaum vom Start" in ev.verdict_e2("Eine Zahl", 0.0, 4, _zelle(0.03, 0.0, 0.031, 0.03), 0.03)[1]
    kind, text = ev.verdict_e2("Eine Zahl", 0.3, 4, _zelle(0.262, 0.2438), 0.1)
    assert kind == "warning" and "liegt darüber" in text and "0,262" in text and "0,244" in text and "Mehr Episoden" in text and "1,0016" in text
    assert "Mehr Episoden" not in ev.verdict_e2("Eine Zahl", 0.3, 64, _zelle(0.262, 0.2438), 0.1)[1]
    assert ev.verdict_e2("Eine Zahl", 0.3, 4, _zelle(0.245, 0.2438), 0.1)[0] == "success"
    assert "noch unterwegs" in ev.verdict_e2("Eine Zahl", 0.3, 4, _zelle(0.2, 0.2438, 0.17, 0.2), 0.1)[1]
    assert "liegt darunter" in ev.verdict_e2("Eine Zahl", 0.3, 4, _zelle(0.2, 0.2438), 0.1)[1]
    assert "J/J*" not in ev.verdict_e2("Eine Zahl", 0.3, 4, _zelle(0.245, 0.2438, jj=None), 0.1)[1]


def test_e3_kategorien():
    k = ev.kategorie_e3
    assert k(1.003, [1.004, 1.001, 1.002]) == "kein_unterschied"
    assert k(1.188, [1.02, 1.002, 1.005]) == "rettet"
    assert k(1.03, [1.02, 1.02, 1.022]) == "hilft"
    assert k(1.002, [1.02, 1.03, 1.04]) == "schadet"
    assert k(1.03, [1.001, 1.05, 1.03]) == "gemischt"
    assert k(None, [1.01, 1.01, 1.01]) == "rettet"              # ohne Bonus instabil


def test_e2_hinweis_bei_kleinem_tau():
    zelle = _zelle(0.094, 0.077)
    assert "noch nicht fertig gelernt" in ev.verdict_e2("Eine Zahl", 0.03, 4, zelle, 0.1)[1]
    assert "noch nicht fertig gelernt" in ev.verdict_e2("Eine Zahl", 0.03, 64, zelle, 0.1)[1]
    assert "noch nicht fertig gelernt" not in ev.verdict_e2("Eine Zahl", 0.3, 4, zelle, 0.1)[1]


def test_e3_schwelle_0005():
    """Bis 0,005 im Median zählt als kein Unterschied, darüber als besser bzw. schlechter."""
    k = ev.kategorie_e3
    assert ev.TOL_GUETE == 0.005
    assert k(1.0300, [1.0251, 1.0251, 1.0251]) == "kein_unterschied"
    assert k(1.0300, [1.0249, 1.0249, 1.0249]) == "hilft"
    assert k(1.0300, [1.0349, 1.0349, 1.0349]) == "kein_unterschied"
    assert k(1.0300, [1.0351, 1.0351, 1.0351]) == "schadet"


def test_grenze_schwelle_002():
    def z(ohne, mit):
        f = lambda x: {b: dict(median=x) for b in ("4000", "16000", "64000")}
        return dict(gelernt=f(ohne), bonus=f(mit), fest=f(ohne))

    assert ev.TOL_GRENZE == 0.02
    assert ev.verdict_grenze(z(1.0, 1.0199))[0] == "info"
    assert "schadet" in ev.verdict_grenze(z(1.0, 1.0201))[1]


def _e3zelle(ohne, mit):
    def punkte(x):
        return {"64000": dict(median=x, q90=x, instabil=0.0)}
    z = {"fest": dict(punkte=punkte(1.0)), "gelernt": dict(punkte=punkte(ohne))}
    for t, x in zip((0.03, 0.3, 1.0), mit):
        z[f"bonus_{t}"] = dict(punkte=punkte(x))
    return z


def test_e3_texte_und_zaehlung():
    kind, text = ev.verdict_e3(_e3zelle(1.188, [1.02, 1.002, 1.005]), "64000")
    assert kind == "success" and "doppelt so nah" in text and "1,188" in text and "τ = 0,30: 1,002" in text and "64 000" in text
    assert ev.verdict_e3(_e3zelle(1.003, [1.003, 1.003, 1.003]), "64000")[0] == "info"
    assert "hilft" in ev.verdict_e3(_e3zelle(1.03, [1.02, 1.02, 1.022]), "64000")[1]
    assert "schadet" in ev.verdict_e3(_e3zelle(1.002, [1.02, 1.03, 1.04]), "64000")[1]
    assert "Gemischt" in ev.verdict_e3(_e3zelle(1.03, [1.001, 1.05, 1.03]), "64000")[1]
    z = ev.zaehle_e3([_e3zelle(1.188, [1.02, 1.002, 1.005]), _e3zelle(1.003, [1.003] * 3), _e3zelle(1.003, [1.003] * 3)], "64000")
    assert z == dict(rettet=1, hilft=0, kein_unterschied=2, schadet=0, gemischt=0)


def test_kernfrage():
    leer = dict(rettet=0, hilft=0, kein_unterschied=0, schadet=0, gemischt=0)
    g = dict(leer, kein_unterschied=3)
    kl = dict(leer, rettet=4, kein_unterschied=2)
    kind, text = ev.verdict_kernfrage(g, kl, "Wagen", 0.0)
    assert kind == "info" and "0 von 3" in text and "4 von 6" in text and "Bei großem Start ist hier kein Nutzen" in text
    assert "nicht besser." in ev.verdict_kernfrage(g, dict(leer, kein_unterschied=6), "Wagen", 0.0)[1]
    kind, text = ev.verdict_kernfrage(dict(leer, hilft=1, kein_unterschied=2), kl, "Wagen", 0.0136)
    assert kind == "warning" and "nicht nur bei kleinem Start" in text and "0,014" in text


def test_groesster_gewinn():
    zellen = [_e3zelle(1.015, [1.005, 1.002, 1.002]), _e3zelle(1.001, [1.002, 1.003, 1.004])]
    assert ev.groesster_gewinn(zellen, "64000") == pytest.approx(0.013)
    assert ev.groesster_gewinn(zellen[1:], "64000") == 0.0


def _zeilen(werte, guete=None):
    guete = guete or [1.0] * len(werte)
    return [dict(sigma=s, k=1.0, wert=x, guete=g) for s, x, g in zip((0.1, 0.3, 1.0, 3.0), werte, guete)]


def test_e4_kategorien():
    k = ev.kategorie_e4
    assert k(0.0, "klemme", [1, 2, 3, 4]) == "null"
    assert k(0.0, "klemme", [3, 1, 2, 4]) == "minimum"
    assert k(0.3, "klemme", [4, 3, 2, 1]) == "kein"
    assert k(0.3, "klemme", [4, 2, 3, 1]) == "oertlich"
    assert k(0.3, "tanh", [4, 2, 3, 9]) == "minimum"
    assert k(0.3, "tanh", [1, 2, 3, 9]) == "minimum"
    assert k(0.3, "tanh", [4, 3, 2, 1]) == "kein"


def test_e4_texte():
    a = dict(J=1.0166, H=15.2, sigma=1e6)
    kind, text = ev.verdict_e4(0.3, "klemme", _zeilen([4, 3, 2, 1], [1.0, 1.5, 2.3, 2.3]), a, 0.75)
    assert kind == "warning" and "Kein Minimum" in text and "1,017" in text and "2,30-mal" in text and "ab σ ≈ 1,00" in text
    assert "örtliches" in ev.verdict_e4(0.03, "klemme", _zeilen([4, 2, 3, 1]), a, 0.75)[1]
    assert "Es gibt ein Minimum" in ev.verdict_e4(0.3, "tanh", _zeilen([4, 2, 3, 9]), None, 0.75)[1]
    assert "σ = 0,10" in ev.verdict_e4(0.0, "klemme", _zeilen([1, 2, 3, 4]), a, 0.75)[1]
    assert "fast so gut" in ev.verdict_e4(0.3, "tanh", _zeilen([4, 2, 3, 9]), None, 0.75)[1]


def test_e4_zweipunktregler_wird_genannt():
    zeilen = _zeilen([4, 3, 2, 1], [1.0, 2.48, 2.49, 2.49])
    zeilen[-1]["zweipunkt"] = True
    text = ev.verdict_e4(0.3, "klemme", zeilen, dict(J=1.014, H=15.2, sigma=1e6), 0.75)[1]
    assert "Zweipunktregler" in text and "ab σ ≈ 0,30" in text
    assert "Zweipunktregler" not in ev.verdict_e4(0.3, "tanh", _zeilen([4, 2, 3, 9]), None, 0.75)[1]
    assert "bei σ ≈ 0,10" in ev.verdict_e4(0.3, "tanh", _zeilen([4, 2, 3, 9], [1.5, 1.4, 1.2, 1.1]), None, 0.75)[1]


def test_zehnerpotenz():
    assert ev.zehnerpotenz(2.7e7) == "3 · 10⁷" and ev.zehnerpotenz(9.8e9) == "1 · 10¹⁰" and ev.zehnerpotenz(42.0) == "42,0"


def test_schnittpunkt_sigma():
    """Bei diesem sigma ist J - tau H genau gleich dem örtlichen Tiefpunkt."""
    s = ev.schnittpunkt_sigma(0.03, 1.0166, 0.46)
    assert 1.0166 - 0.03 * 0.5 * math.log(2 * math.pi * math.e * s * s) == pytest.approx(0.46, abs=1e-9)


def test_grenze_verdikt():
    def z(ohne, mit):
        f = lambda x: {b: dict(median=m) for b, m in zip(("4000", "16000", "64000"), x)}
        return dict(gelernt=f(ohne), bonus=f(mit), fest=f(ohne))

    kind, text = ev.verdict_grenze(z([1.02, 1.03, 1.1], [1.021, 1.028, 1.119]))
    assert kind == "info" and "0,019" in text and "4 000" in text and "1,119" in text
    assert "hilft" in ev.verdict_grenze(z([1.1, 1.1, 1.1], [1.0, 1.0, 1.0]))[1]
    assert "schadet" in ev.verdict_grenze(z([1.0, 1.0, 1.0], [1.1, 1.1, 1.1]))[1]
    assert "kein einheitliches Bild" in ev.verdict_grenze(z([1.1, 1.0, 1.0], [1.0, 1.1, 1.0]))[1]
    assert "kein einheitliches Bild" in ev.verdict_grenze(z([1.01, 1.06, 1.02], [1.0, 1.02, 1.018]))[1]          # nur eine Schrittzahl über der Schwelle
