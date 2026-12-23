"""Plotly-Abbildungen. Alle Achsen sind fest (`fixedrange`), damit Touch-Scrollen nicht am Diagramm hängen bleibt."""

import math

import numpy as np
import plotly.graph_objects as go

import ebo_constants as C

_LAYOUT = dict(margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), height=380)


def _fest(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _tick_log(werte):
    return dict(type="log", tickvals=list(werte), ticktext=[f"{v:g}".replace(".", ",") for v in werte])


def figur_kurven(kurven: dict, sigma_stern: float, schritt: int = 4) -> go.Figure:
    """Kosten J(sigma), Bonus -tau H und Summe. schritt 1: nur Kosten ohne Würfeln als Linie; 2: Kosten mit Würfeln; 3: dazu Bonus; 4: Summe und sigma*."""
    s = kurven["sigma"]
    fig = go.Figure()
    if schritt == 1:
        fig.add_trace(go.Scatter(x=s, y=np.full(len(s), kurven["J0"]), name="Kosten ohne Würfeln", line=dict(color=C.FARBE_GRAU, dash="dash")))
    else:
        fig.add_trace(go.Scatter(x=s, y=kurven["J"], name="Kosten J (mit Würfeln)", line=dict(color=C.FARBE_KOSTEN)))
    if schritt >= 3:
        fig.add_trace(go.Scatter(x=s, y=kurven["bonus"], name="Bonus −τ·H (Entropie abgezogen)", line=dict(color=C.FARBE_BONUS)))
    if schritt >= 4:
        fig.add_trace(go.Scatter(x=s, y=kurven["summe"], name="Summe J − τ·H", line=dict(color=C.FARBE_SUMME, width=3)))
        if sigma_stern > 0:
            fig.add_vline(x=sigma_stern, line=dict(color=C.FARBE_STERN, dash="dot"))
            i = int(np.argmin(np.abs(s - sigma_stern)))
            fig.add_annotation(x=math.log10(sigma_stern), y=float(kurven["summe"][i]), text="σ*", showarrow=True, arrowhead=2, ay=-40)
    fig.update_layout(**_LAYOUT, xaxis_title="Streuung σ (logarithmisch)", yaxis_title="Kosten je Schritt")
    fig.update_xaxes(**_tick_log((0.03, 0.1, 0.3, 1, 3)))
    return _fest(fig)


def figur_sigma(zellen: dict, stern: dict, sig0: float) -> go.Figure:
    """Verlauf der gelernten Streuung: je Strecke Median (Linie) und 10- bis 90-%-Band, dazu sigma*(T) gestrichelt."""
    fig = go.Figure()
    farben = {"skalar": ("#4c78a8", "rgba(76,120,168,0.18)"), "wagen": ("#f58518", "rgba(245,133,24,0.18)")}
    namen = {"skalar": "Eine Zahl", "wagen": "Wagen"}
    for name, z in zellen.items():
        linie, band = farben[name]
        x = z["punkte"]
        fig.add_trace(go.Scatter(x=x + x[::-1], y=z["q90"] + z["q10"][::-1], fill="toself", fillcolor=band, line=dict(width=0), showlegend=False,
                                 hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=z["median"], name=f"{namen[name]}: gelernt (Median)", line=dict(color=linie)))
        if stern[name] > 0:
            fig.add_trace(go.Scatter(x=[x[0], x[-1]], y=[stern[name], stern[name]], name=f"{namen[name]}: σ*(T)", line=dict(color=linie, dash="dash")))
    fig.update_layout(**_LAYOUT, xaxis_title="Lernschritt", yaxis_title="Streuung σ (logarithmisch)")
    fig.update_yaxes(type="log", tickvals=[0.01, 0.03, 0.1, 0.3, 1], ticktext=["0,01", "0,03", "0,1", "0,3", "1"])
    return _fest(fig)


def figur_e3(zelle: dict, budgets) -> go.Figure:
    """Median J/J* je Variante über den Budgets; die senkrechten Striche reichen bis zum 90-%-Quantil."""
    fig = go.Figure()
    for va, d in zelle.items():
        med = [d["punkte"][str(b)]["median"] for b in budgets]
        q90 = [d["punkte"][str(b)]["q90"] for b in budgets]
        oben = [None if q is None or m is None else q - m for m, q in zip(med, q90)]
        fig.add_trace(go.Scatter(x=list(budgets), y=med, name=C.VARIANTEN_NAMEN[va], mode="lines+markers", line=dict(color=C.VARIANTEN_FARBEN[va]),
                                 error_y=dict(type="data", array=[o or 0 for o in oben], arrayminus=[0] * len(oben), thickness=1)))
    fig.update_layout(**_LAYOUT, xaxis_title="Schritte in der Umgebung je Lauf (logarithmisch)", yaxis_title="J/J* (Median, Strich bis 90 %)")
    fig.update_xaxes(type="log", tickvals=list(budgets), ticktext=[f"{b:,}".replace(",", " ") for b in budgets])
    return _fest(fig)


def figur_e4_wert(zeilen_je_tau: dict, tau: float) -> go.Figure:
    """J - tau H der besten Regel je sigma, für alle tau; das gewählte hervorgehoben."""
    fig = go.Figure()
    farben = {0.0: "#999999", 0.03: "#e45756", 0.3: "#2F6B65", 1.0: "#b279a2"}
    for t, zeilen in zeilen_je_tau.items():
        t = float(t)
        breit = 3 if t == tau else 1
        fig.add_trace(go.Scatter(x=[z["sigma"] for z in zeilen], y=[z["wert"] for z in zeilen], name=f"τ = {str(t).rstrip('0').rstrip('.').replace('.', ',') or '0'}",
                                 mode="lines+markers", line=dict(color=farben[t], width=breit)))
    fig.update_layout(**_LAYOUT, xaxis_title="Streuung σ (logarithmisch)", yaxis_title="J − τ·H der besten Regel")
    fig.update_xaxes(**_tick_log((0.03, 0.1, 0.3, 1, 3, 10, 30)))
    return _fest(fig)


def figur_e4_guete(zeilen: list) -> go.Figure:
    """Wie teuer ist die bei Streuung sigma beste Regel, wenn man sie ohne Würfeln benutzt (Verhältnis zur besten)."""
    fig = go.Figure(go.Scatter(x=[z["sigma"] for z in zeilen], y=[z["guete"] for z in zeilen], mode="lines+markers", line=dict(color=C.FARBE_KOSTEN),
                               name="ohne Würfeln / beste Regel"))
    fig.update_layout(margin=dict(l=10, r=10, t=20, b=10), height=300, showlegend=False, xaxis_title="Streuung σ, für die die Regel die beste ist",
                      yaxis_title="Kosten ohne Würfeln / beste")
    fig.update_xaxes(**_tick_log((0.03, 0.1, 0.3, 1, 3, 10, 30)))
    fig.update_yaxes(rangemode="tozero")
    return _fest(fig)
