"""Konstanten: Auswahlwerte der Regler, feste Annahmen, Farben, Presets."""

STRECKEN = ("skalar", "wagen")
STRECKEN_NAMEN = {"skalar": "Eine Zahl (skalar)", "wagen": "Wagen (Ort und Geschwindigkeit)"}
STOERUNG_STANDARD = {"skalar": 0.5, "wagen": 0.2}

TAUS = (0.0, 0.03, 0.3, 1.0)                  # Gewicht des Entropiebonus
S_FAKTOREN = (0.2, 0.5, 1.0, 2.0, 6.0)        # Vielfache der Standardstörung (nur Experiment 1)
SIG0 = (0.03, 0.1, 1.0)                       # Start-Streuung
E_WERTE = (4, 16, 64)                         # Episoden je Lernschritt
REGELN = ("natur", "fest", "norm")
REGEL_NAMEN = {"natur": "natürlich (mit Faktor sigma²)", "fest": "fest (ohne Umrechnung)", "norm": "normiert (nur die Richtung)"}
U_MAX_WERTE = (0.25, 0.75)
ARTEN = ("klemme", "tanh")
ART_NAMEN = {"klemme": "Klemme (abschneiden)", "tanh": "tanh (stauchen)"}

# Vergleichswert mit Stellgrenze: simulierte Gitterregel, ebo_welt.vergleichswert_grenze (Zufalls-Seed 9001, 4 000 Läufe, 600 Schritte)
J_STERN_GRENZE = {("skalar", 0.25): 0.7090, ("wagen", 0.3): 0.2803}

# Standard
DEFAULT_STRECKE, DEFAULT_TAU, DEFAULT_S_FAKTOR, DEFAULT_SIG0, DEFAULT_E, DEFAULT_REGEL, DEFAULT_UMAX, DEFAULT_ART = (
    "skalar", 0.3, 1.0, 0.1, 4, "natur", 0.25, "klemme")

FARBE_KOSTEN = "#4c78a8"
FARBE_BONUS = "#f58518"
FARBE_SUMME = "#2F6B65"
FARBE_STERN = "#b279a2"
FARBE_GRAU = "rgba(128,128,128,0.8)"
FARBE_BAND = "rgba(76,120,168,0.18)"
VARIANTEN_NAMEN = {"fest": "Streuung fest", "gelernt": "gelernt, ohne Bonus", "bonus_0.03": "gelernt, τ = 0,03", "bonus_0.3": "gelernt, τ = 0,3",
                   "bonus_1.0": "gelernt, τ = 1"}
VARIANTEN_FARBEN = {"fest": "#999999", "gelernt": "#4c78a8", "bonus_0.03": "#e45756", "bonus_0.3": "#f58518", "bonus_1.0": "#54a24b"}


def _preset(strecke=DEFAULT_STRECKE, tau=DEFAULT_TAU, s_faktor=DEFAULT_S_FAKTOR, sig0=DEFAULT_SIG0, E=DEFAULT_E, regel=DEFAULT_REGEL,
            u_max=DEFAULT_UMAX, art=DEFAULT_ART) -> dict:
    return {"strecke": strecke, "tau": tau, "s_faktor": s_faktor, "sig0": sig0, "E": E, "regel": regel, "u_max": u_max, "art": art}


PRESETS = {
    "Standardfall: τ = 0,3": _preset(),
    "Ohne Bonus (τ = 0)": _preset(tau=0.0),
    "Zu kleiner Start (Wagen)": _preset(strecke="wagen", sig0=0.03),
    "An der Grenze: Klemme": _preset(u_max=0.75, art="klemme"),
    "An der Grenze: tanh": _preset(u_max=0.75, art="tanh"),
}
PRESET_HELP = {
    "Standardfall: τ = 0,3": "Eine Zahl, Bonusgewicht 0,3: die beste Streuung liegt bei 0,239, das Lernen landet mit 4 Episoden etwas darüber.",
    "Ohne Bonus (τ = 0)": "Ohne Bonus ist die beste Streuung null. Das Lernen lässt sie sinken.",
    "Zu kleiner Start (Wagen)": "Start-Streuung 0,03 am Wagen: mit Bonus wird die gelernte Regel hier etwas besser (Experiment 3).",
    "An der Grenze: Klemme": "Stellgrenze 0,75 und abschneiden: die Strafe für viel Streuung ist gedeckelt.",
    "An der Grenze: tanh": "Stellgrenze 0,75 und stauchen: es gibt wieder ein Minimum.",
}
