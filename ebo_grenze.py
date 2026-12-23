"""Gitterrechnung mit Stellgrenze für die eindimensionale Strecke x' = x + u + s w, Kosten x² + u² (stationär, ohne Würfelzahlen).

Zwei Arten, die Grenze einzuhalten, jeweils aus z ~ N(-k x, sigma²):
* ``klemme``: u = z, auf [-u_max, u_max] abgeschnitten. Die Entropie, die belohnt wird, ist die der Aktion **vor** dem Klemmen (so belohnt sie
  die gewöhnliche Gauß-Politik); sie hängt nur an sigma.
* ``tanh``: u = u_max tanh(z). Belohnt wird die Entropie der gestauchten Aktion (die Idee hinter SAC).

Zustände liegen auf einem Gitter, die Aktion wird in Zellen zerlegt; die Übergangsmatrix folgt aus der Normalverteilung der Störung.

Das Gitter hat eine **gerade** Zahl von Zuständen: bei sehr steilen Regeln (großes k) springt die Aktion bei x = 0, und dieser Sprung liegt dann auf
einer Zellgrenze statt mitten in einer Zelle. Ohne Würfeln wird die Aktion ohne Zellen und auf einem feineren Gitter gerechnet."""

import functools
import math

import numpy as np
from scipy.special import ndtr

ARTEN = ("klemme", "tanh")
STOERUNG = 0.5
HALB, NX, NZ = 12.0, 480, 61
HALB_OHNE, NX_OHNE = 8.0, 1600            # Gitter für die Regel ohne Würfeln
K_UNTEN, K_OBEN = 0.02, 5000.0


@functools.lru_cache(maxsize=8)
def _netz(u_max: float, art: str, s: float, nx: int, nz: int, halb: float):
    """Alles, was nicht von k und sigma abhängt: Zustände, Aktionswerte, Aktionsgrenzen und die Übergänge G[i, j, i'] ab Zustand i mit Aktion j."""
    x = np.linspace(-halb, halb, nx)
    dx = x[1] - x[0]
    kanten_x = np.concatenate([x - dx / 2, [x[-1] + dx / 2]])
    kanten_u = np.linspace(-u_max, u_max, nz + 1)
    mitten = 0.5 * (kanten_u[:-1] + kanten_u[1:])
    if art == "klemme":
        u = np.concatenate([[-u_max], mitten, [u_max]])                       # die Klemme macht aus den Rändern Punktmassen
        grenzen_z = kanten_u
    else:
        u = mitten
        with np.errstate(divide="ignore"):
            grenzen_z = np.arctanh(np.clip(kanten_u / u_max, -1.0, 1.0))
    F = ndtr((kanten_x[None, None, :] - (x[:, None] + u[None, :])[:, :, None]) / s)
    F[:, :, 0] = 0.0                                                          # alles außerhalb des Gitters gehört zur äußeren Zelle
    F[:, :, -1] = 1.0
    return x, u, grenzen_z, np.diff(F, axis=2)


def _wahrscheinlichkeiten(x, grenzen_z, k: float, sigma: float, art: str):
    """P(Aktion in Zelle j | Zustand i)."""
    F = ndtr((grenzen_z[None, :] + k * x[:, None]) / sigma)
    if art == "klemme":
        return np.concatenate([F[:, :1], np.diff(F, axis=1), 1.0 - F[:, -1:]], axis=1)
    return np.diff(F, axis=1)


_XI = np.linspace(-9.0, 9.0, 2401)                   # Trapezregel; der Integrand ist glatt (Breite in z rund 1), auch bei sigma = 30 genau genug
_XI_GEWICHT = np.exp(-0.5 * _XI ** 2)
_XI_GEWICHT = _XI_GEWICHT / _XI_GEWICHT.sum()


def _entropie_tanh(x, pi, k: float, sigma: float, u_max: float) -> float:
    """H(u | x) = H(z) + E[ln(u_max (1 - tanh² z))], gemittelt über die stationäre Verteilung pi.

    E[ln(1 - tanh² z)] wird auf einem feinen Raster der Standardnormalen ausgewertet (für jeden Zustand mit merklichem Gewicht)."""
    Hz = 0.5 * math.log(2.0 * math.pi * math.e * sigma * sigma)
    wichtig = pi > 1e-10
    z = (-k * x[wichtig])[:, None] + sigma * _XI[None, :]
    # ln(1 - tanh² z) = 2 (ln 2 - |z| - ln(1 + e^{-2|z|})), ohne Auslöschung
    betrag = np.abs(z)
    Eln = (2.0 * (math.log(2.0) - betrag - np.log1p(np.exp(-2.0 * betrag)))) @ _XI_GEWICHT
    return Hz + math.log(u_max) + float(pi[wichtig] @ Eln) / float(pi[wichtig].sum())


def kosten(k: float, sigma: float, u_max: float, art: str = "klemme", *, s: float = STOERUNG, nx: int = NX, nz: int = NZ, halb: float = HALB,
           mit_entropie: bool = True):
    """(mittlere Kosten je Schritt, mittlere Entropie) der Politik z ~ N(-k x, sigma²) mit Stellgrenze."""
    assert art in ARTEN
    x, u, grenzen_z, G = _netz(float(u_max), art, float(s), nx, nz, float(halb))
    p = _wahrscheinlichkeiten(x, grenzen_z, k, sigma, art)
    P = np.einsum("ij,ijk->ik", p, G)
    A = P.T - np.eye(nx)
    A[-1, :] = 1.0
    b = np.zeros(nx)
    b[-1] = 1.0
    pi = np.linalg.solve(A, b)
    c = x * x + p @ (u * u)
    J = float(pi @ c)
    if not mit_entropie:
        return J, 0.0
    if art == "klemme":
        return J, 0.5 * math.log(2.0 * math.pi * math.e * sigma * sigma)
    return J, _entropie_tanh(x, pi, k, sigma, u_max)


def minimiere_k(f, unten: float = K_UNTEN, oben: float = K_OBEN, punkte: int = 25, schritte: int = 18):
    """Minimum von f(k) über k > 0: erst ein grobes logarithmisches Raster, dann Goldener Schnitt zwischen den Nachbarn des besten Punktes."""
    raster = np.exp(np.linspace(math.log(unten), math.log(oben), punkte))
    werte = [f(float(k)) for k in raster]
    i = int(np.argmin(werte))
    a, b = math.log(raster[max(i - 1, 0)]), math.log(raster[min(i + 1, punkte - 1)])
    g = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(math.exp(c)), f(math.exp(d))
    for _ in range(schritte):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(math.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(math.exp(d))
    k, wert = (math.exp(c), fc) if fc < fd else (math.exp(d), fd)
    if werte[i] < wert:
        k, wert = float(raster[i]), werte[i]
    return k, wert


def k_oben(sigma: float, u_max: float) -> float:
    """Obere Grenze der Suche nach k: bei großem sigma wächst das beste k mit sigma / u_max (sonst würde die Regel zur reinen Münze)."""
    return max(K_OBEN, 100.0 * sigma / u_max)


def beste_regel(sigma: float, u_max: float, art: str, tau: float, **kw):
    """Bestes k für gegebenes sigma -> (k, J - tau H, J, H). Bei der Klemme hängt die Entropie nicht an k, also ist das beste k für jedes tau gleich."""
    oben = k_oben(sigma, u_max)
    punkte = int(round(math.log(oben / K_UNTEN) / math.log(K_OBEN / K_UNTEN) * 25)) if oben > K_OBEN else 25
    if art == "klemme" or tau == 0:
        k, J = minimiere_k(lambda k_: kosten(k_, sigma, u_max, art, mit_entropie=False, **kw)[0], oben=oben, punkte=punkte)
        H = kosten(k, sigma, u_max, art, **kw)[1]
    else:
        def f(k_):
            J_, H_ = kosten(k_, sigma, u_max, art, **kw)
            return J_ - tau * H_

        k, _ = minimiere_k(f, oben=oben, punkte=punkte)
        J, H = kosten(k, sigma, u_max, art, **kw)
    return k, J - tau * H, J, H


def guete_ohne_wuerfeln(k: float, u_max: float, art: str, *, s: float = STOERUNG, nx: int = NX_OHNE, halb: float = HALB_OHNE) -> float:
    """Kosten der Regel u = clip(-k x) bzw. u_max tanh(-k x) ohne Würfeln: die Aktion je Zustand ist fest, gewürfelt wird nur die Störung."""
    assert art in ARTEN
    x = np.linspace(-halb, halb, nx)
    dx = x[1] - x[0]
    u = np.clip(-k * x, -u_max, u_max) if art == "klemme" else u_max * np.tanh(-k * x)
    kanten = np.concatenate([x - dx / 2, [x[-1] + dx / 2]])
    F = ndtr((kanten[None, :] - (x + u)[:, None]) / s)
    F[:, 0] = 0.0
    F[:, -1] = 1.0
    A = np.diff(F, axis=1).T - np.eye(nx)
    A[-1, :] = 1.0
    b = np.zeros(nx)
    b[-1] = 1.0
    pi = np.linalg.solve(A, b)
    return float(pi @ (x * x + u * u))


def beste_ohne_wuerfeln(u_max: float, art: str, **kw):
    """(k, Kosten) der besten Regel dieser Form ohne Würfeln."""
    k, J = minimiere_k(lambda k_: guete_ohne_wuerfeln(k_, u_max, art, **kw))
    return k, J


ZWEIPUNKT_TOL = 5e-4


def ist_zweipunkt(k: float, sigma: float, u_max: float, art: str, wert: float, tau: float, **kw) -> bool:
    """Ist die gefundene Regel nicht besser als der Zweipunktregler u = -u_max sign(x) (Grenzfall k -> unendlich)? Dann ist das gefundene k nur
    ein Punkt am Rand bzw. auf einer flachen Ebene der Suche und kein Ergebnis: die Kosten fallen bis zum Grenzfall."""
    oben = k_oben(sigma, u_max) * 100.0
    J, H = kosten(oben, sigma, u_max, art, mit_entropie=tau > 0 and art == "tanh", **kw)
    if art == "klemme":
        H = kosten(k, sigma, u_max, art, **kw)[1]          # die Entropie der Klemme hängt nicht an k
    return bool(J - tau * H <= wert + ZWEIPUNKT_TOL * J)
