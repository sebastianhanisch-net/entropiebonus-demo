"""Woher die gelernte Streuung über der besten liegt: die Basislinie aus demselben Stapel.

`reinforce` zieht von den Restkosten eine Basislinie ab, die es aus den **eigenen** Episoden schätzt (kleinste Quadrate in x_i x_j und Restdauer).
Hier wird genau dieselbe Basislinie nachgebaut (Test: die Änderung von log sigma eines Schritts stimmt mit `ebo_verfahren.reinforce` überein) und
daneben eine aus einem anderen Stapel. E[(eps² - 1) A] sollte beim besten sigma gleich tau sein; das Verhältnis c = E/tau zeigt, um wie viel die
Basislinie den Entropie-Gegendruck verkleinert. Daraus folgt gelernt/sigma* ungefähr 1/sqrt(c)."""

import numpy as np

import ebo_verfahren as v
import ebo_welt as w


def streuungs_gradient(strecke: w.Strecke, K, sigma: float, T: int, E: int, seed: int, nr: int, stapel: int):
    """(eigene, fremde): je Stapel das Mittel von (eps² - 1) A über E Episoden und T Schritte; A = Restkosten minus Basislinie.

    'eigene' passt die Basislinie an denselben Stapel an (wie `reinforce`), 'fremde' an den Nachbarstapel."""
    X, _, Eps, C = w.episode(strecke, K, sigma, T, seed, np.arange(stapel * E), nr)
    X, C, eps = X[:, :T].reshape(stapel, E, T, strecke.n), C.reshape(stapel, E, T), Eps.reshape(stapel, E, T, strecke.m)
    G = np.cumsum(C[:, :, ::-1], axis=2)[:, :, ::-1]
    anteil = np.broadcast_to((np.arange(T, 0, -1) / T)[None, None, :, None], (stapel, E, T, 1))
    F = np.concatenate([np.ones((stapel, E, T, 1)), anteil, v._quad(X), v._quad(X) * anteil], axis=3).reshape(stapel, E * T, -1)
    skala = np.sqrt((F ** 2).mean(axis=1)) + 1e-12
    Fs = F / skala[:, None, :]
    M = Fs.transpose(0, 2, 1) @ Fs + 1e-6 * E * T * np.eye(F.shape[2])
    koef = np.linalg.solve(M, Fs.transpose(0, 2, 1) @ G.reshape(stapel, E * T, 1))
    aus = []
    for kf in (koef, np.roll(koef / skala[:, :, None], 1, axis=0) * skala[:, :, None]):
        A = G - (Fs @ kf).reshape(stapel, E, T)
        aus.append(np.einsum("letm,let->l", eps ** 2 - 1.0, A) / (E * T))
    return aus[0], aus[1]


def faktoren(strecke: w.Strecke, tau: float, *, T: int = 20, E: int = 4, seed: int = 1000, bloecke: int = 20, stapel: int = 2000) -> dict:
    """Mittel und Standardfehler über bloecke·stapel Stapel, ausgewertet bei sigma = sigma*(T) und K = K*."""
    from ebo_formel import sigma_horizont

    K = w.riccati(strecke)[1]
    sig = sigma_horizont(strecke, K, tau, T)
    werte = {"eigene": [], "fremde": []}
    for nr in range(bloecke):
        eigene, fremde = streuungs_gradient(strecke, K, sig, T, E, seed, nr, stapel)
        werte["eigene"].append(eigene)
        werte["fremde"].append(fremde)
    aus = {"sigma_stern": sig, "stapel": bloecke * stapel}
    for name, teile in werte.items():
        x = np.concatenate(teile)
        c = float(x.mean()) / tau
        aus[name] = dict(c=c, se=float(x.std() / np.sqrt(len(x)) / tau), vorhersage=float(1.0 / np.sqrt(c)))
    return aus
