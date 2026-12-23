"""Die ausrechenbare beste Streuung ohne Stellgrenze (Zusatzmodul; die Kern-Kopien bleiben unverändert).

Politik u = -K x + sigma * eps mit zustandsunabhängigem sigma. Ziel: mittlere Kosten je Schritt minus tau mal Entropie der Aktion. Weil Würfeln und
Störung unabhängig sind und die Kosten quadratisch (lineare Strecke), gilt für festes, stabiles K:

    J(K, sigma) = J(K, 0) + sigma² (spur R + spur B'P_K B)

Damit ist die beste Streuung bei festem K: sigma² = tau / (2 (R + B'P_K B)) (eine Stellgröße). Das hängt von K, nicht aber von der Störung s ab."""

import math

import numpy as np

import ebo_welt as w


def entropie(sigma: float, m: int = 1) -> float:
    """Differentielle Entropie von N(., sigma² I) in m Dimensionen."""
    return m * 0.5 * math.log(2.0 * math.pi * math.e * sigma * sigma)


def empfindlichkeit(strecke: w.Strecke, K=None) -> float:
    """R + B'P_K B (eine Stellgröße): um so viel mal sigma² steigen die Kosten durch das Würfeln. K = None: die beste Regel K*."""
    assert strecke.m == 1
    P = w.riccati(strecke)[0] if K is None else w.p_von(strecke, K)
    return float((strecke.R + strecke.B.T @ P @ strecke.B)[0, 0])


def sigma_opt(strecke: w.Strecke, tau: float, K=None) -> float:
    """Beste Streuung sigma* = sqrt(tau / (2 (R + B'P B))) für die Regel K (ohne Angabe K*)."""
    return math.sqrt(tau / (2.0 * empfindlichkeit(strecke, K)))


def ziel(strecke: w.Strecke, K, sigma: float, tau: float) -> float:
    """Mittlere Kosten je Schritt minus tau mal Entropie der (ungeklemmten) Aktion; tau = 0 braucht keine Entropie (auch bei sigma = 0)."""
    bonus = tau * entropie(sigma, strecke.m) if tau > 0 else 0.0
    return w.kosten(strecke, K, sigma) - bonus


def sigma_horizont(strecke: w.Strecke, K, tau: float, T: int) -> float:
    """Beste Streuung für das Ziel, das REINFORCE mit Episoden der Länge T sieht (eine Stellgröße, K fest):

    sigma² = tau T / (2 Summe über t von (R + B' V_{t+1} B)),  V_T = 0,  V_t = Q + K'RK + M'V_{t+1}M,  M = A - BK."""
    assert strecke.m == 1
    K = np.asarray(K, dtype=np.float64)
    M = strecke.A - strecke.B @ K
    H = strecke.Q + K.T @ strecke.R @ K
    V = np.zeros_like(strecke.Q)
    summe = 0.0
    for _ in range(T):
        summe += float((strecke.R + strecke.B.T @ V @ strecke.B)[0, 0])
        V = H + M.T @ V @ M
    return math.sqrt(tau * T / (2.0 * summe))


def kurven(strecke: w.Strecke, tau: float, sigmas, K=None) -> dict:
    """Für die Anzeige: Kosten J(sigma), Bonus -tau H(sigma) und ihre Summe bei fester Regel K (ohne Angabe K*)."""
    K = w.riccati(strecke)[1] if K is None else K
    J0 = w.kosten(strecke, K)
    S = empfindlichkeit(strecke, K)
    s = np.asarray(sigmas, dtype=np.float64)
    J = J0 + S * s * s
    bonus = -tau * 0.5 * np.log(2.0 * math.pi * math.e * s * s)
    return dict(sigma=s, J0=J0, J=J, bonus=bonus, summe=J + bonus)
