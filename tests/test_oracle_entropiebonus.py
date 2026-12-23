"""Orakel mit anderem Rechenweg: Handrechnung in Brüchen, numerisches Minimieren, direkte Fortschreibung der Erwartung, Würfel-Simulation,
Quadratur der Dichte, Nachsimulation der Gitterrechnung und ein Schritt des Lerners gegen die nachgebaute Basislinie."""

import math
from fractions import Fraction as F

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

import ebo_basis
import ebo_formel as formel
import ebo_grenze as G
import ebo_messung as M
import ebo_rng as rng
import ebo_verfahren as v
import ebo_welt as w


# ------------------------------------------------------------------ Handbeispiel

def test_handbeispiel_mit_bruechen():
    """x' = x + u + 0,5 w, Kosten x² + 2 u²: P = 2, K* = 1/2, R + B'PB = 4, bei tau = 2 ist sigma*² = 1/4."""
    P, R, tau = F(2), F(2), F(2)
    assert P == 1 + P - P * P / (R + P)
    assert P / (R + P) == F(1, 2)
    s2 = tau / 2 / (R + P)
    assert s2 == F(1, 4) and s2 * (R + P) == tau / 2
    st = w.skalar(s=0.5, r=2.0)
    Pn, Kn = w.riccati(st)
    assert Pn[0, 0] == pytest.approx(2.0, abs=1e-9) and Kn[0, 0] == pytest.approx(0.5, abs=1e-9)
    assert formel.empfindlichkeit(st) == pytest.approx(4.0, abs=1e-8)
    assert formel.sigma_opt(st, 2.0) == pytest.approx(0.5, abs=1e-9)
    assert [w.kosten(st, Kn, s) for s in (0.0, 0.5, 1.0)] == pytest.approx([0.5, 1.5, 4.5], abs=1e-9)
    werte = [formel.ziel(st, Kn, s, 2.0) for s in (0.25, 0.5, 1.0)]
    erwartet = [0.75 - math.log(2 * math.pi * math.e / 16), 1.5 - math.log(2 * math.pi * math.e / 4), 4.5 - math.log(2 * math.pi * math.e)]
    assert werte == pytest.approx(erwartet, abs=1e-9)
    assert [f"{x:.3f}" for x in werte] == ["0.685", "0.048", "1.662"]


# ------------------------------------------------------------------ Formel gegen numerisches Minimum

FAELLE = [(w.skalar(), 1.0), (w.skalar(s=2.0), 1.0), (w.skalar(r=2.0), 1.0), (w.wagen(), 1.0), (w.wagen(s=0.6), 0.6)]


@pytest.mark.parametrize("strecke,faktor", FAELLE, ids=["skalar", "skalar_laut", "skalar_r2", "wagen", "wagen_K06"])
@pytest.mark.parametrize("tau", [0.03, 0.3, 1.0])
def test_sigma_stern_ist_das_numerische_minimum(strecke, faktor, tau):
    K = faktor * w.riccati(strecke)[1]
    num = minimize_scalar(lambda ls: formel.ziel(strecke, K, math.exp(ls), tau), bounds=(math.log(1e-3), math.log(10)), method="bounded",
                          options={"xatol": 1e-10})
    assert math.exp(num.x) == pytest.approx(formel.sigma_opt(strecke, tau, K), rel=1e-5)


def test_stoerung_aendert_die_beste_streuung_nicht():
    werte = [formel.sigma_opt(w.skalar(s=s), 0.3) for s in (0.1, 0.5, 1.0, 3.0)]
    assert max(werte) - min(werte) < 1e-9
    assert werte[0] == pytest.approx(math.sqrt(0.3 / (2 * (1 + (1 + 5 ** 0.5) / 2))), abs=1e-9)   # R + B'PB = 1 + Goldener Schnitt


def test_mehrkosten_bei_sigma_stern_sind_tau_halbe():
    for strecke in (w.skalar(), w.wagen()):
        K = w.riccati(strecke)[1]
        for tau in (0.03, 0.3, 1.0):
            assert w.kosten(strecke, K, formel.sigma_opt(strecke, tau)) - w.kosten(strecke, K) == pytest.approx(tau / 2, rel=1e-8)


def test_kurven_passen_zum_ziel():
    st = w.wagen()
    K = w.riccati(st)[1]
    k = formel.kurven(st, 0.3, [0.05, 0.2, 0.7])
    assert k["J0"] == pytest.approx(w.kosten(st, K))
    assert k["J"] == pytest.approx([w.kosten(st, K, s) for s in (0.05, 0.2, 0.7)], rel=1e-9)
    assert k["summe"] == pytest.approx([formel.ziel(st, K, s, 0.3) for s in (0.05, 0.2, 0.7)], rel=1e-9)


@pytest.mark.parametrize("strecke", [w.skalar(), w.wagen()], ids=lambda s: s.name)
def test_horizontformel_gegen_fortgeschriebene_erwartung(strecke):
    """Die Erwartung der Kosten über T Schritte wird direkt fortgeschrieben (Kovarianz), dann numerisch minimiert."""
    K = 0.9 * w.riccati(strecke)[1]
    M_ = strecke.A - strecke.B @ K
    for T in (20, 50):
        def mittel(sig2, T=T):
            S = np.eye(strecke.n) * strecke.s_start ** 2
            tot = 0.0
            for _ in range(T):
                tot += float(np.trace((strecke.Q + K.T @ strecke.R @ K) @ S)) + sig2 * float(strecke.R[0, 0])
                S = M_ @ S @ M_.T + strecke.B @ strecke.B.T * (sig2 + strecke.s ** 2)
            return tot / T

        num = minimize_scalar(lambda ls: mittel(math.exp(2 * ls)) - 0.3 * formel.entropie(math.exp(ls)), bounds=(math.log(1e-3), math.log(10)),
                              method="bounded", options={"xatol": 1e-10})
        assert math.exp(num.x) == pytest.approx(formel.sigma_horizont(strecke, K, 0.3, T), rel=1e-5)


def test_minimum_auch_in_der_wuerfelsimulation():
    """J - tau H aus gewürfelten Läufen ist bei sigma* am kleinsten (gleiche Würfe für alle sigma)."""
    for name, st in (("skalar", w.skalar()), ("wagen", w.wagen())):
        K = w.riccati(st)[1]
        stern = formel.sigma_opt(st, 0.3)
        lauf = np.arange(500)
        werte = {}
        for c in (0.5, 1.0, 2.0):
            x = w.start(st, 4001, lauf, 0)
            summe = np.zeros(len(lauf))
            for t in range(600):
                u = w.linear(K, x)
                u[:, 0] += c * stern * rng.normal(4001, rng.STROM_POLITIK, lauf, t)
                x, cost = w.schritt(st, x, u, 4001, lauf, t)
                if t >= 100:
                    summe += cost
            werte[c] = float(np.mean(summe / 500)) - 0.3 * formel.entropie(c * stern)
        assert min(werte, key=werte.get) == 1.0, (name, werte)


# ------------------------------------------------------------------ Gitterrechnung mit Stellgrenze

def test_gitter_ohne_wirksame_grenze_trifft_die_formel():
    """Grenze weit außen (6): feine Aktionszellen, weil die Zellen sonst wie zusätzliches Rauschen wirken."""
    st = w.skalar()
    for k, sig in ((0.618, 0.3), (0.4, 1.0)):
        J, _ = G.kosten(k, sig, 6.0, nz=241)
        assert J == pytest.approx(w.kosten(st, [[k]], sig), rel=0.01)


def _sim(k, sigma, u_max, art, laeufe=600, T=800, einlauf=200, seed=4001):
    st = w.skalar(u_max=u_max)
    lauf = np.arange(laeufe)
    x = w.start(st, seed, lauf, 0)
    summe = np.zeros(laeufe)
    for t in range(T):
        z = -k * x[:, 0] + sigma * rng.normal(seed, rng.STROM_POLITIK, lauf, t)
        u = np.clip(z, -u_max, u_max) if art == "klemme" else u_max * np.tanh(z)
        cost = x[:, 0] ** 2 + u ** 2
        x = x + (u + st.s * rng.normal(seed, rng.STROM_STOERUNG, lauf, t))[:, None]
        if t >= einlauf:
            summe += cost
    return float(np.mean(summe / (T - einlauf)))


@pytest.mark.parametrize("art,k,sigma,u_max", [("klemme", 1.0, 0.3, 0.25), ("klemme", 1.0, 0.5, 0.75), ("klemme", 160.0, 10.0, 0.75),
                                               ("tanh", 1.0, 0.3, 0.75)])
def test_gitter_gegen_simulation(art, k, sigma, u_max):
    J, _ = G.kosten(k, sigma, u_max, art)
    assert J == pytest.approx(_sim(k, sigma, u_max, art), rel=0.02)


@pytest.mark.parametrize("art,k,u_max", [("klemme", 375.0, 0.25), ("klemme", 5000.0, 0.75), ("tanh", 166.0, 0.75)])
def test_steile_regel_ohne_wuerfeln_gegen_simulation(art, k, u_max):
    """Fast ein Zweipunktregler: die Aktion springt bei x = 0. Ein Gitter mit einem Zustand genau dort unterschätzt die Kosten deutlich."""
    assert G.guete_ohne_wuerfeln(k, u_max, art) == pytest.approx(_sim(k, 0.0, u_max, art, laeufe=2000), rel=0.01)


@pytest.mark.parametrize("k,sigma,u_max", [(8000.0, 2.0, 0.25), (40000.0, 30.0, 0.75)])
def test_steile_regel_mit_wuerfeln_gegen_simulation(k, sigma, u_max):
    J, _ = G.kosten(k, sigma, u_max, "klemme")
    assert J == pytest.approx(_sim(k, sigma, u_max, "klemme", laeufe=2000), rel=0.01)


def test_zweipunktregler_ist_nur_bei_grossem_sigma_so_gut_wie_das_gefundene_k():
    for sigma, erwartet in ((0.1, False), (30.0, True)):
        k, wert, _, _ = G.beste_regel(sigma, 0.75, "klemme", 0.3)
        assert G.ist_zweipunkt(k, sigma, 0.75, "klemme", wert, 0.3) is erwartet


@pytest.mark.parametrize("art,k,sigma,u_max", [("klemme", 1.3, 0.1, 0.25), ("tanh", 0.9, 0.5, 0.75)])
def test_gitter_ist_bei_feinerem_raster_stabil(art, k, sigma, u_max):
    grob = G.kosten(k, sigma, u_max, art)[0]
    fein = G.kosten(k, sigma, u_max, art, nx=401, nz=121, halb=12.0)[0]
    assert grob == pytest.approx(fein, rel=0.006)


@pytest.mark.parametrize("mu,sigma,u_max", [(0.0, 0.5, 0.75), (1.2, 0.3, 0.25), (-2.0, 1.0, 0.75)])
def test_entropie_der_gestauchten_aktion_gegen_quadratur_der_dichte(mu, sigma, u_max):
    """H(u) = -Integral p(u) ln p(u) du mit p(u) aus der Transformationsformel; anderer Weg als H(z) + E[ln(u_max (1 - tanh² z))]."""
    def dichte(u):
        z = math.atanh(u / u_max)
        return math.exp(-0.5 * ((z - mu) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi)) / (u_max * (1 - (u / u_max) ** 2))

    def integrand(z):                                   # Substitution u = u_max tanh z (glatt, ohne Randsingularität)
        u = u_max * math.tanh(z)
        du = u_max * (1 - math.tanh(z) ** 2)
        p = dichte(u) if abs(u) < u_max else 0.0
        return -p * math.log(p) * du if p > 0 else 0.0

    H_ref = quad(integrand, mu - 12 * sigma, mu + 12 * sigma, limit=200)[0]
    # ein Zustand x mit -k x = mu
    x = np.array([-mu])
    H = G._entropie_tanh(x, np.array([1.0]), 1.0, sigma, u_max)
    assert H == pytest.approx(H_ref, abs=1e-6)


def test_bestes_k_liegt_beim_minimum_eines_dichten_rasters():
    for sigma in (0.1, 1.0):
        k, _, J, _ = G.beste_regel(sigma, 0.75, "klemme", 0.0)
        raster = np.linspace(0.5 * k, 2 * k, 61)
        J_raster = min(G.kosten(float(x), sigma, 0.75, "klemme", mit_entropie=False)[0] for x in raster)
        assert J <= J_raster + 1e-4 * J_raster


# ------------------------------------------------------------------ Basislinie und Werkzeuge

@pytest.mark.parametrize("name", ["skalar", "wagen"])
def test_nachgebaute_basislinie_ergibt_den_schritt_des_lerners(name):
    """Ein einziger Lernschritt von reinforce verschiebt log sigma um -beta (Mittel (eps² - 1) A - tau); A aus der nachgebauten Basislinie."""
    st = M.strecke(name)
    K0 = M.start_regel(st)
    sigma, tau, beta, T, E, L = 0.4, 0.3, 0.05, 20, 4, 3
    verlauf = []
    v.reinforce(st, K0, [T * E], np.arange(L), 1000, sigma=sigma, alpha=0.01, T=T, E=E, sigma_lernen=beta, tau=tau, verlauf=verlauf)
    X, U, Eps, C = w.episode(st, np.repeat(K0[None], L * E, axis=0), sigma, T, 1000, v.welt_ids(np.arange(L), E), 0)
    X, C, eps = X[:, :T].reshape(L, E, T, st.n), C.reshape(L, E, T), Eps.reshape(L, E, T, st.m)
    ggt = np.cumsum(C[:, :, ::-1], axis=2)[:, :, ::-1]
    A = np.zeros_like(C)
    for lauf in range(L):                                   # einfache kleinste Quadrate je Lauf (anderer Weg als die Normalgleichungen)
        xs = X[lauf].reshape(E * T, st.n)
        rest = np.tile(np.arange(T, 0, -1) / T, E)[:, None]
        quad_ = np.stack([xs[:, i] * xs[:, j] for i in range(st.n) for j in range(i, st.n)], axis=1)
        Fm = np.concatenate([np.ones((E * T, 1)), rest, quad_, quad_ * rest], axis=1)
        koef = np.linalg.lstsq(Fm, ggt[lauf].reshape(-1), rcond=None)[0]
        A[lauf] = ggt[lauf] - (Fm @ koef).reshape(E, T)
    gs = (eps[..., 0] ** 2 - 1.0) * A
    erwartet = np.log(sigma) - np.clip(beta * (gs.mean(axis=(1, 2)) - tau), -0.1, 0.1)
    assert np.log(verlauf[0][1]) == pytest.approx(erwartet, rel=1e-4)


def test_streuungs_gradient_eigene_fremde():
    """Bei sigma = sigma*(T) und K* sollte E[(eps² - 1) A] = tau sein; die fremde Basislinie trifft das, die eigene liegt darunter."""
    aus = ebo_basis.faktoren(M.strecke("skalar"), 0.3, seed=7, bloecke=3, stapel=2000)
    assert aus["fremde"]["c"] == pytest.approx(1.0, abs=0.04)
    assert 0.78 < aus["eigene"]["c"] < 0.9


def test_stapelrechnung_ist_bitgleich_mit_der_einzelrechnung():
    st = w.wagen(u_max=0.3)
    K = w.riccati(w.wagen())[1]
    Ks = np.stack([0.5 * K, K, 1.3 * K])
    stapel = M.kosten_viele(st, Ks, laeufe=50, T=60, einlauf=10)
    einzeln = [w.kosten_simuliert(st, lambda x, k=k: w.linear(k, x), seed=9001, laeufe=50, T=60, einlauf=10) for k in Ks]
    assert np.array_equal(stapel, np.array(einzeln))
    assert np.array_equal(M.kosten_stapel(st, Ks, block=2, laeufe=50, T=60, einlauf=10), stapel)


def test_wuerfeln_in_der_stapelrechnung_erhoeht_die_kosten():
    st = w.wagen(u_max=0.3)
    K = w.riccati(w.wagen())[1][None]
    ohne = M.kosten_viele(st, K, laeufe=200, T=200)
    mit = M.kosten_viele(st, K, laeufe=200, T=200, sigma=0.3)
    assert mit[0] > ohne[0]
