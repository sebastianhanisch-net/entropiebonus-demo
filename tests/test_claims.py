"""Die Zahlen der README: nachgerechnet (Formeln, Handbeispiel) oder gegen die vorgerechnete Tabelle geprüft. Die Zahlen stehen auf die Stellen der README gerundet."""

import math

import pytest

import ebo_constants as C
import ebo_evaluation as ev
import ebo_formel as F
import ebo_grenze as G
import ebo_messung as M
import ebo_tabelle as T
import ebo_welt as w

BONUS = ("bonus_0.03", "bonus_0.3", "bonus_1.0")
B = "64000"


def med(z, variante, budget=B):
    return z[variante]["punkte"][budget]["median"]


def r(x, n=3):
    return round(x, n)


def faelle(starts, budget=B):
    for name in C.STRECKEN:
        for s0 in starts:
            for regel in C.REGELN:
                z = T.e3(name, s0, regel)
                kat = ev.kategorie_e3(med(z, "gelernt", budget), [med(z, v, budget) for v in BONUS])
                yield name, s0, regel, z, kat


# ------------------------------------------------------------------ Kernfrage

def test_zaehlungen_der_kernfrage():
    klein = [k for *_, k in faelle((0.03, 0.1))]
    gross = [k for *_, k in faelle((1.0,))]
    assert len(klein) == 12 and sum(k in ("rettet", "hilft") for k in klein) == 8
    assert len(gross) == 6 and sum(k in ("rettet", "hilft") for k in gross) == 2
    for name, erwartet in (("skalar", 3), ("wagen", 5)):
        assert sum(k in ("rettet", "hilft") for n, *_, k in faelle((0.03, 0.1)) if n == name) == erwartet


def test_groesster_gewinn_wagen_kleiner_start():
    z = T.e3("wagen", 0.03, "fest")
    assert r(med(z, "gelernt")) == 1.021
    assert [r(med(z, v)) for v in BONUS] == [1.006, 1.002, 1.003]
    alle = [z for *_, z, _ in faelle((0.03, 0.1, 1.0))]
    assert r(ev.groesster_gewinn(alle, B)) == 0.019 == r(ev.groesster_gewinn([z], B))


def test_grosser_start_die_zwei_faelle():
    helfen = [(n, regel) for n, _, regel, _, k in faelle((1.0,)) if k in ("rettet", "hilft")]
    assert helfen == [("wagen", "fest"), ("wagen", "norm")]
    for regel, ohne in (("fest", 1.014), ("norm", 1.011)):
        z = T.e3("wagen", 1.0, regel)
        mit = [med(z, v) for v in BONUS]
        assert r(med(z, "gelernt")) == ohne and (r(min(mit)), r(max(mit))) == ({"fest": 1.002, "norm": 1.003}[regel], 1.006)


def test_schrittweite_ohne_bonus_bei_kleinem_start():
    z = T.e3("wagen", 0.03, "natur")
    assert (z["gelernt"]["alpha"], z["bonus_1.0"]["alpha"]) == (1.0, 0.01)


def test_gelernte_streuung_sinkt_ohne_bonus():
    p = T.e3("skalar", 1.0, "natur")["gelernt"]["punkte"]
    assert (r(p["4000"]["sigma"]), r(p["64000"]["sigma"])) == (0.163, 0.040)


def test_ohne_bonus_sinkt_die_streuung_bei_grossem_start_in_allen_sechs_faellen():
    for *_, z, _ in faelle((1.0,)):
        sig = [z["gelernt"]["punkte"][b]["sigma"] for b in ("4000", "16000", "64000")]
        assert sig[0] > sig[1] > sig[2]


def test_bonus_schadet_bei_64000_nirgends():
    for *_, z, _ in faelle((0.03, 0.1, 1.0)):
        assert max(med(z, v) - med(z, "gelernt") for v in BONUS) <= ev.TOL_GUETE


def test_feste_streuung():
    gut = [med(z, "fest") for *_, z, _ in faelle((0.1, 1.0))]
    klein = [med(z, "fest") for *_, z, _ in faelle((0.03,))]
    assert (r(min(gut)), r(max(gut))) == (1.001, 1.005)
    assert r(max(klein)) == 1.017


# ------------------------------------------------------------------ Formeltabelle und Handbeispiel

@pytest.mark.parametrize("st,empf,j,sig", [(w.skalar(), 2.618, 0.4045, (0.0757, 0.239, 0.437)), (w.wagen(), 5.613, 0.1845, (0.0517, 0.163, 0.298))],
                         ids=["zahl", "wagen"])
def test_formeltabelle(st, empf, j, sig):
    assert r(F.empfindlichkeit(st)) == empf and r(w.kosten_optimal(st), 4) == j
    werte = [F.sigma_opt(st, t) for t in (0.03, 0.3, 1.0)]
    assert [r(werte[0], 4), r(werte[1]), r(werte[2])] == list(sig)


def test_handbeispiel():
    st = w.skalar(s=0.5, r=2.0)
    K = w.riccati(st)[1]
    assert F.empfindlichkeit(st) == pytest.approx(4.0) and F.sigma_opt(st, 2.0) ** 2 == pytest.approx(0.25)
    assert [r(F.ziel(st, K, s, 2.0)) for s in (0.25, 0.5, 1.0)] == [0.685, 0.048, 1.662]


# ------------------------------------------------------------------ Lernen: gelernte Streuung

def test_e2_tabelle():
    assert [r(F.sigma_horizont(st, w.riccati(st)[1], 0.3, 20)) for st in (w.skalar(), w.wagen())] == [0.244, 0.170]
    for name, gelernt, stern in (("skalar", (0.259, 0.248, 0.245), 0.244), ("wagen", (0.187, 0.173, 0.170), 0.170)):
        werte = [T.e2(name, 0.3, 0.1, E) for E in (4, 16, 64)]
        assert tuple(r(z["ende"]) for z in werte) == gelernt and r(werte[0]["stern_T"]) == stern
        abstand4, abstand64 = [z["ende"] / z["stern_T"] - 1 for z in (werte[0], werte[2])]
        assert round(100 * abstand4) == {"skalar": 6, "wagen": 10}[name] and abs(abstand64) < 0.01


def test_basislinien_faktoren():
    bas = {n: T.basis(n) for n in C.STRECKEN}
    assert [r(bas[n]["eigene"]["c"], 2) for n in C.STRECKEN] == [0.84, 0.80]
    assert [r(bas[n]["eigene"]["vorhersage"], 2) for n in C.STRECKEN] == [1.09, 1.12]
    assert all(r(bas[n]["fremde"]["c"], 2) == 0.99 for n in C.STRECKEN) and bas["skalar"]["stapel"] == 40000


def test_e2_ohne_bonus():
    assert r(T.e2("skalar", 0.0, 0.1, 4)["ende"]) == 0.032 and T.e2("skalar", 0.0, 0.1, 4)["schritte"] == 128000
    assert r(T.e2("skalar", 0.0, 0.03, 4)["ende"]) == 0.030 and T.e2_cfg("skalar", 0.0, 0.03)["sigma_lernen"] == 0.01
    assert T.e2("skalar", 0.0, 0.1, 64)["schritte"] == 16 * T.e2("skalar", 0.0, 0.1, 4)["schritte"]


# ------------------------------------------------------------------ Stellgrenze

def test_klemme_asymptote_und_guete():
    a, b = T.e4(0.25, "klemme"), T.e4(0.75, "klemme")
    assert r(a["asymptote"]["J"], 2) == 0.75 and r(b["asymptote"]["J"], 2) == 1.01
    assert r(max(z["guete"] for z in b["zeilen"]["0.3"]), 1) == 2.5 and r(max(z["guete"] for z in a["zeilen"]["0.3"]), 2) == 1.05
    # "bei großem sigma praktisch ein Zweipunktregler": die Zeilen am großen Ende sind so markiert, und ihre Güte ist die des Grenzfalls
    for kurve, u_max in ((a, 0.25), (b, 0.75)):
        letzte = kurve["zeilen"]["0.3"][-1]
        assert letzte["zweipunkt"] and letzte["guete"] == pytest.approx(G.guete_ohne_wuerfeln(1e9, u_max, "klemme") / kurve["J_det"], rel=1e-3)


def test_klemme_oertliches_minimum_und_monotonie():
    b = T.e4(0.75, "klemme")["zeilen"]
    for tau, ort in (("0.03", 0.1), ("0.3", 0.3)):
        werte = [z["wert"] for z in b[tau]]
        innen = ev.innere_minima(werte)
        assert len(innen) == 1 and b[tau][innen[0]]["sigma"] == ort
    assert next(z["wert"] for z in b["0.3"] if z["sigma"] == 1.0) < min(z["wert"] for z in b["0.3"][:6])
    assert next(z["wert"] for z in b["0.03"] if z["sigma"] == 30.0) > min(z["wert"] for z in b["0.03"][:8])
    quer = ev.schnittpunkt_sigma(0.03, T.e4(0.75, "klemme")["asymptote"]["J"], min(z["wert"] for z in b["0.03"][:8]))
    assert ev.zehnerpotenz(quer) == "3 · 10⁷"
    for tau in ("0.03", "0.3", "1.0"):
        werte = [z["wert"] for z in T.e4(0.25, "klemme")["zeilen"][tau]]
        assert all(x > y for x, y in zip(werte, werte[1:]))


def test_tanh_minimum_und_guete():
    for u, ort in ((0.25, 0.5), (0.75, 0.3)):
        zeilen = T.e4(u, "tanh")["zeilen"]["0.3"]
        werte = [z["wert"] for z in zeilen]
        assert zeilen[ev.argmin(werte)]["sigma"] == ort and ev.innere_minima(werte)
    assert r(max(z["guete"] for z in T.e4(0.25, "tanh")["zeilen"]["0.3"]), 2) == 1.22


# ------------------------------------------------------------------ Lernen an der Grenze

def test_grenze_wagen_tabelle():
    g = T.grenze("wagen")
    z = g["zelle"]
    for va, werte in (("fest", [1.013, 1.025, 1.020]), ("gelernt", [1.029, 1.062, 1.016]), ("bonus", [1.020, 1.027, 1.014])):
        assert [r(z[va][b]["median"]) for b in ("4000", "16000", "64000")] == werte, va
    assert [r(g["referenz"][k]) for k in ("lqr", "start")] == [1.049, 1.299]
    weniger = [z["gelernt"][b]["median"] - z["bonus"][b]["median"] for b in ("4000", "16000", "64000")]
    assert (r(min(weniger)), r(max(weniger))) == (0.002, 0.035)
    assert [d > ev.TOL_GRENZE for d in weniger] == [False, True, False]
    assert ev.verdict_grenze(z)[0] == "info"
    # "einige gewaehlte Einstellungen liegen am Rand": z. B. die kleinste Schrittweite der natuerlichen Regel
    assert z["bonus"]["64000"]["cfg"]["alpha"] == min(a for s, a in M.GL_SCHRITTE if s == "natur")


def test_grenze_eine_zahl():
    g = T.grenze("skalar")
    assert max(z["median"] for d in g["zelle"].values() for z in d.values()) <= 1.0025 and r(g["referenz"]["lqr"]) == 1.003
    assert g["u_max"] == 0.25 and T.grenze("wagen")["u_max"] == 0.3
    assert [r(C.J_STERN_GRENZE[k], 3) for k in (("skalar", 0.25), ("wagen", 0.3))] == [0.709, 0.280]


def test_lange_laeufe_am_wagen():
    lang = T.lang("wagen")
    fest = lang["fest"]
    assert [z["budget"] for z in fest] == [64000, 256000, 1024000]
    assert [r(z["median"], 2) for z in fest] == [1.02, 1.09, 1.22]
    assert [r(k, 2) for k in fest[0]["K"]] == [0.30, 1.29] and [r(k, 2) for k in fest[-1]["K"]] == [0.58, 2.43]
    assert [r(z["mit_wuerfeln"], 2) for z in (fest[0], fest[-1])] == [3.24, 2.01]
    gelernt, bonus = lang["gelernt"], lang["bonus"]
    assert r(gelernt[-1]["sigma"], 3) == 0.004 and [r(min(z["median"] for z in gelernt), 2), r(max(z["median"] for z in gelernt), 2)] == [1.02, 1.03]
    assert r(bonus[-1]["sigma"], 1) == 5.8 and r(bonus[-1]["median"], 2) == 1.84
    assert T.grenze("wagen")["zelle"]["bonus"]["64000"]["cfg"]["tau"] == 1.0


def test_formel_in_der_readme_passt_zum_text():
    assert math.isclose(F.sigma_opt(w.skalar(s=3.0), 0.3), F.sigma_opt(w.skalar(), 0.3), rel_tol=1e-9)
