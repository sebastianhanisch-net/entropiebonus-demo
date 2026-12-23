"""Die Messreihen der Demo: welche Läufe gerechnet, wie die Einstellungen gewählt und was gemessen wird.

Regeln für alle Reihen: Startregel 0,6 · K*; Abstimmung auf Zufalls-Seed 500, Messung auf Zufalls-Seed 1000; instabile Läufe zählen als unendlich,
nie als große Zahl in einem Mittel. Zähleinheit sind Schritte in der Umgebung je Lauf.

`tools/ebo_erzeugen.py` ruft diese Funktionen auf und schreibt `ebo_tabelle.json`; die Tests rechnen einzelne Zellen davon nach."""

import math

import numpy as np

import ebo_basis
import ebo_formel as F
import ebo_grenze as G
import ebo_rng as rng
import ebo_verfahren as v
import ebo_welt as w

SEED_ABSTIMMUNG, SEED_MESSUNG, SEED_SIM = 500, 1000, 9001
LAEUFE_AB = 16
T_EPISODE = 20
DMAX = 0.1


def strecke(name: str, u_max: float | None = None) -> w.Strecke:
    return {"skalar": w.skalar, "wagen": w.wagen}[name](u_max=u_max)


def start_regel(st: w.Strecke) -> np.ndarray:
    return 0.6 * w.riccati(st)[1]


def lauf(st: w.Strecke, cfg: dict, budgets, laeufe: int, seed: int, verlauf: list | None = None) -> dict:
    """`ebo_verfahren.reinforce` ab der Startregel; instabile Läufe laufen weiter (Überlauf wird im Kern begrenzt)."""
    with np.errstate(over="ignore", invalid="ignore"):
        return v.reinforce(st, start_regel(st), list(budgets), np.arange(laeufe), seed, verlauf=verlauf, **cfg)


def cfg_pg(sigma: float, schritt: str, alpha: float, beta: float = 0.0, tau: float = 0.0, E: int = 4, T: int = T_EPISODE) -> dict:
    return dict(sigma=sigma, alpha=alpha, schritt=schritt, dmax=None if schritt == "norm" else DMAX, T=T, E=E, sigma_lernen=beta, tau=tau)


def sigma_bei(verlauf: list, schritte: int) -> np.ndarray:
    """Streuung je Lauf nach der letzten Iteration, die in das Budget passt."""
    passend = [sig for s, sig in verlauf if s <= schritte]
    return passend[-1] if passend else np.full(len(verlauf[0][1]), np.nan)


def endlich_median(werte) -> float:
    s = np.where(np.isfinite(werte), werte, np.inf)
    return float(np.median(s))


def zahl(x):
    """JSON kennt kein unendlich: None heißt instabil."""
    x = float(x)
    return x if math.isfinite(x) else None


def kz(werte) -> dict:
    return {a: zahl(b) for a, b in v.kennzahlen(np.asarray(werte)).items()}


# ------------------------------------------------------------------ E2: findet das Lernen sigma*?

E2_KANDIDATEN = tuple((beta, schritt, alpha) for beta in (0.01, 0.1) for schritt, alpha in (("norm", 0.01), ("natur", 0.01), ("natur", 0.03)))
E2_IT_AB, E2_IT = 800, 1600                     # Lernschritte (Iterationen) bei Abstimmung und Messung
E2_PUNKTE = tuple(sorted({int(round(x)) for x in np.concatenate([np.linspace(1, 50, 25), np.linspace(60, E2_IT, 36)])}))


def e2_abstimmen(name: str, tau: float, sig0: float) -> dict:
    """Die Einstellung mit dem kleinsten Median von J(K, sigma) - tau H(sigma) auf Zufalls-Seed 500 (E = 4; bei tau = 0 nur J)."""
    st = strecke(name)
    budget = E2_IT_AB * T_EPISODE * 4
    best = None
    for beta, schritt, alpha in E2_KANDIDATEN:
        cfg = cfg_pg(sig0, schritt, alpha, beta, tau)
        verlauf: list = []
        K = lauf(st, cfg, [budget], LAEUFE_AB, SEED_ABSTIMMUNG, verlauf)[budget]
        sig = sigma_bei(verlauf, budget)
        werte = [F.ziel(st, K[i], float(sig[i]), tau) for i in range(LAEUFE_AB)]
        med = endlich_median(werte)
        if best is None or med < best[0]:
            best = (med, cfg)
    return best[1]


def e2_messen(name: str, tau: float, sig0: float, cfg: dict, E: int, iterationen: int = E2_IT, laeufe: int = LAEUFE_AB) -> dict:
    """Verlauf der Streuung (Median und 10/90-%-Band über die Läufe), Endwert (nach dem letzten Lernschritt), Trend (4. gegen 3. Viertel), sigma*(T)."""
    st = strecke(name)
    cfg = dict(cfg, E=E)
    budget = iterationen * T_EPISODE * E
    verlauf: list = []
    K = lauf(st, cfg, [budget], laeufe, SEED_MESSUNG, verlauf)[budget]
    S = np.stack([sig for _, sig in verlauf])                       # (Iterationen, Läufe)
    punkte = [p for p in E2_PUNKTE if p <= iterationen]
    halb, drei = len(S) // 2, 3 * len(S) // 4
    stern = [F.sigma_horizont(st, K[i], tau, T_EPISODE) for i in range(laeufe) if np.all(np.isfinite(K[i])) and w.spektralradius(st, K[i]) < 1]
    jj = v.kosten_verhaeltnis(st, K)
    return dict(punkte=punkte,
                median=[float(np.median(S[p - 1])) for p in punkte],
                q10=[float(np.quantile(S[p - 1], 0.1)) for p in punkte],
                q90=[float(np.quantile(S[p - 1], 0.9)) for p in punkte],
                ende=float(np.median(S[-1])),
                viertel3=float(np.median(S[halb:drei].mean(axis=0))),
                viertel4=float(np.median(S[drei:].mean(axis=0))),
                stern_T=float(np.median(stern)) if tau > 0 else 0.0,
                jj=kz(jj), schritte=budget)


# ------------------------------------------------------------------ E3: brauche ich den Bonus?

E3_BUDGETS = (4000, 16000, 64000)
E3_TAUS_BONUS = (0.03, 0.3, 1.0)
E3_VARIANTEN = ("fest", "gelernt") + tuple(f"bonus_{t}" for t in E3_TAUS_BONUS)
E3_ALPHAS = {"natur": (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0),
             "fest": (0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1),
             "norm": (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3)}
E3_BETA = 0.1


def e3_cfg(variante: str, regel: str, alpha: float, sig0: float) -> dict:
    if variante == "fest":
        return cfg_pg(sig0, regel, alpha)
    tau = 0.0 if variante == "gelernt" else float(variante.split("_")[1])
    return cfg_pg(sig0, regel, alpha, E3_BETA, tau)


def e3_zelle(name: str, sig0: float, regel: str, varianten=E3_VARIANTEN, laeufe: int = 32, budgets=E3_BUDGETS) -> dict:
    """Je Variante: Schrittweite auf Zufalls-Seed 500 (Median J/J* bei 64 000 Schritten) wählen, auf Zufalls-Seed 1000 messen."""
    st = strecke(name)
    aus = {}
    for variante in varianten:
        werte = []
        for alpha in E3_ALPHAS[regel]:
            K = lauf(st, e3_cfg(variante, regel, alpha, sig0), [budgets[-1]], LAEUFE_AB, SEED_ABSTIMMUNG)[budgets[-1]]
            k = v.kennzahlen(v.kosten_verhaeltnis(st, K))
            werte.append((k["instabil"] > 0.2, k["median"] if math.isfinite(k["median"]) else 1e300))
        alpha = E3_ALPHAS[regel][min(range(len(werte)), key=lambda i: werte[i])]
        verlauf: list = []
        K = lauf(st, e3_cfg(variante, regel, alpha, sig0), budgets, laeufe, SEED_MESSUNG, verlauf)
        aus[variante] = dict(alpha=alpha, abstimmung=[zahl(math.inf if instabil else m) for instabil, m in werte],
                             punkte={str(b): dict(kz(v.kosten_verhaeltnis(st, K[b])), sigma=float(np.median(sigma_bei(verlauf, b))))
                                     for b in budgets})
    return aus


# ------------------------------------------------------------------ E4: Stellgrenze, Gitterrechnung

E4_SIGMAS = (0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0)
E4_TAUS = (0.0, 0.03, 0.3, 1.0)
E4_UMAX = (0.25, 0.75)
E4_ASYMPTOTE_SIGMA = 1e6


def e4_kurve(u_max: float, art: str, sigmas=E4_SIGMAS, taus=E4_TAUS) -> dict:
    """Je sigma die beste Regel (kleinstes J - tau H), ihre Werte und ihre Güte ohne Würfeln, geteilt durch die beste Regel dieser Form ohne Würfeln."""
    k_best, J_det = G.beste_ohne_wuerfeln(u_max, art)
    zeilen = {str(t): [] for t in taus}
    for sigma in sigmas:
        gemeinsam = None
        for tau in taus:
            if art == "klemme" or tau == 0:
                if gemeinsam is None:
                    k, _, J, H = G.beste_regel(sigma, u_max, art, 0.0)
                    gemeinsam = (k, J, H, G.guete_ohne_wuerfeln(k, u_max, art))
                k, J, H, det = gemeinsam
            else:
                k, _, J, H = G.beste_regel(sigma, u_max, art, tau)
                det = G.guete_ohne_wuerfeln(k, u_max, art)
            zeilen[str(tau)].append(dict(sigma=sigma, k=k, J=J, H=H, wert=J - tau * H, guete=det / J_det,
                                         zweipunkt=G.ist_zweipunkt(k, sigma, u_max, art, J - tau * H, tau)))
    aus = dict(k_det=k_best, J_det=J_det, zeilen=zeilen)
    if art == "klemme":
        k, _, J, H = G.beste_regel(E4_ASYMPTOTE_SIGMA, u_max, art, 0.0)
        aus["asymptote"] = dict(sigma=E4_ASYMPTOTE_SIGMA, J=J, H=H)
    return aus


# ------------------------------------------------------------------ Lernen an der Stellgrenze

GL_FAELLE = (("skalar", 0.25), ("wagen", 0.3))
GL_BUDGETS = (4000, 16000, 64000)
GL_LANG = (64000, 256000, 1024000)
GL_SCHRITTE = (("natur", 0.001), ("natur", 0.003), ("natur", 0.01), ("natur", 0.03), ("norm", 0.03), ("norm", 0.1))
GL_VARIANTEN = ("fest", "gelernt", "bonus")


def gl_varianten(u_max: float) -> dict:
    """Die Einstellungsgitter: feste Streuung in Vielfachen von u_max, gelernte mit Start u_max oder 3 u_max, Bonus zusätzlich mit drei tau."""
    fest = [cfg_pg(f * u_max, s, a) for f in (0.3, 1.0, 3.0, 10.0) for s, a in GL_SCHRITTE]
    gelernt = [cfg_pg(f * u_max, s, a, beta) for f in (1.0, 3.0) for s, a in GL_SCHRITTE for beta in (0.01, 0.1)]
    bonus = [cfg_pg(f * u_max, s, a, beta, tau) for f in (1.0, 3.0) for s, a in GL_SCHRITTE for beta in (0.01, 0.1) for tau in (0.03, 0.3, 1.0)]
    return dict(fest=fest, gelernt=gelernt, bonus=bonus)


def kosten_viele(st: w.Strecke, Ks: np.ndarray, seed: int = SEED_SIM, laeufe: int = 4000, T: int = 600, einlauf: int = 100,
                 sigma: float = 0.0) -> np.ndarray:
    """Wie `ebo_welt.kosten_simuliert` (dieselben Würfe), aber viele Regeln Ks (G, m, n) auf einmal; sigma > 0 würfelt die Aktion zusätzlich."""
    Ks = np.asarray(Ks, dtype=np.float64)
    G_ = len(Ks)
    nr = np.tile(np.arange(laeufe), G_)
    x = w.start(st, seed, nr, 0)
    KK = np.repeat(Ks, laeufe, axis=0)
    summe = np.zeros(G_ * laeufe)
    with np.errstate(over="ignore", invalid="ignore"):
        for t in range(T):
            u = w.linear(KK, x)
            if sigma > 0:
                for j in range(st.m):
                    u[:, j] += sigma * rng.normal(seed, rng.STROM_POLITIK, nr, t * st.m + j)
            x, c = w.schritt(st, x, u, seed, nr, t)
            if t >= einlauf:
                summe = summe + c
    aus = (summe / (T - einlauf)).reshape(G_, laeufe).mean(axis=1)
    return np.where(np.isfinite(aus), aus, np.inf)


def kosten_stapel(st: w.Strecke, Ks: np.ndarray, block: int = 8, **kw) -> np.ndarray:
    """`kosten_viele` in Blöcken (Speicher)."""
    return np.concatenate([kosten_viele(st, Ks[i:i + block], **kw) for i in range(0, len(Ks), block)])


def gl_abstimm_werte(st: w.Strecke, Ks: np.ndarray, j_stern: float) -> np.ndarray:
    """Werte für die Abstimmung: kurze Simulation auf Zufalls-Seed 500 (200 Läufe, 400 Schritte), nur zum Ordnen."""
    return kosten_stapel(st, Ks, block=48, seed=SEED_ABSTIMMUNG, laeufe=200, T=400, einlauf=100) / j_stern


def schluessel(werte) -> tuple:
    k = v.kennzahlen(werte)
    f = lambda x: x if math.isfinite(x) else 1e300
    return (k["instabil"] > 0.2, f(k["median"]), f(k["q90"]))


def gl_zelle(name: str, u_max: float, j_stern: float, varianten=GL_VARIANTEN, budgets=GL_BUDGETS, gitter: dict | None = None) -> dict:
    """Jede Variante: aus ihrem Gitter je Budget die beste Einstellung (Zufalls-Seed 500, 16 Läufe), Messung mit 32 Läufen (Zufalls-Seed 1000),
    J/J* = simulierte Kosten durch die der Gitterregel mit denselben Würfen (`j_stern`)."""
    st = strecke(name, u_max)
    gitter = gitter or gl_varianten(u_max)
    aus = {}
    for variante in varianten:
        cfgs = gitter[variante]
        werte = []
        for cfg in cfgs:
            K = lauf(st, cfg, budgets, LAEUFE_AB, SEED_ABSTIMMUNG)
            alle = np.concatenate([K[b] for b in budgets])
            werte.append(gl_abstimm_werte(st, alle, j_stern).reshape(len(budgets), LAEUFE_AB))
        werte = np.stack(werte)
        aus[variante] = {}
        for j, b in enumerate(budgets):
            cfg = cfgs[min(range(len(cfgs)), key=lambda i: schluessel(werte[i, j]))]
            verlauf: list = []
            K = lauf(st, cfg, [b], 32, SEED_MESSUNG, verlauf)[b]
            aus[variante][str(b)] = dict(kz(kosten_stapel(st, K) / j_stern), sigma=float(np.median(sigma_bei(verlauf, b))), cfg=cfg)
    return aus


def gl_referenzen(name: str, u_max: float, j_stern: float) -> dict:
    """Geklemmte LQR-Regel und Startregel, gleiche Würfe wie der Vergleichswert."""
    st = strecke(name, u_max)
    K = w.riccati(strecke(name))[1]
    w_ = kosten_viele(st, np.stack([K, 0.6 * K]))
    return dict(lqr=float(w_[0] / j_stern), start=float(w_[1] / j_stern))


def gl_lang(name: str, u_max: float, j_stern: float, cfgs: dict, budgets=GL_LANG, laeufe: int = 16) -> dict:
    """Lange Läufe mit den beim größten Budget gewählten Einstellungen. Zusätzlich die Kosten derselben Regel **mit** der Start-Streuung
    als Würfeln (nur sinnvoll, wenn die Streuung fest ist)."""
    st = strecke(name, u_max)
    aus = {}
    for variante, cfg in cfgs.items():
        verlauf: list = []
        K = lauf(st, cfg, budgets, laeufe, SEED_MESSUNG, verlauf)
        zeilen = []
        for b in budgets:
            sig = float(np.median(sigma_bei(verlauf, b)))
            zeile = dict(budget=b, **kz(kosten_stapel(st, K[b]) / j_stern), sigma=sig, K=[float(x) for x in np.median(K[b], axis=0).ravel()])
            if variante == "fest":
                zeile["mit_wuerfeln"] = float(np.median(kosten_stapel(st, K[b], sigma=cfg["sigma"]) / j_stern))
            zeilen.append(zeile)
        aus[variante] = zeilen
    return aus


# ------------------------------------------------------------------ warum liegt die gelernte Streuung darüber?

def basis_faktoren(tau: float = 0.3) -> dict:
    return {name: ebo_basis.faktoren(strecke(name), tau, seed=SEED_MESSUNG) for name in ("skalar", "wagen")}
