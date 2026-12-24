"""Welche Streuung ist die beste? – interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Eine Gauß-Politik würfelt ihre Aktion um eine lineare Regel herum. Ein Entropiebonus belohnt breites Würfeln. Welche Streuung ist dann die beste,
findet das Lernen sie, und wann braucht man den Bonus? Die Lernläufe und die Gitterrechnung sind vorgerechnet (`ebo_tabelle.json`, Erzeuger
`tools/ebo_erzeugen.py`); live gerechnet werden nur die Formeln.

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # ein BLAS-Thread vor dem ersten numpy-Import
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import numpy as np
import streamlit as st

import ebo_constants as C
import ebo_evaluation as ev
import ebo_formel as F
import ebo_tabelle as T
import ebo_welt as w
from ebo_evaluation import ganz, klein, komma
from ebo_layout import dunkles_design, kopf_css
from ebo_messung import E3_BUDGETS, GL_BUDGETS
from ebo_pdf_export import bericht
from ebo_presets import init_session_state_defaults, load_permalink_settings, sidebar_presets, sync_query_params
from ebo_visualization import figur_e3, figur_e4_guete, figur_e4_wert, figur_kurven, figur_sigma

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Welche Streuung ist die beste? – Sebastian Hanisch", layout="wide")

SIGMA_RASTER = np.exp(np.linspace(np.log(0.02), np.log(3.0), 160))
SCHRITTE_NAMEN = {1: "1 · Ohne Würfeln", 2: "2 · Mit Würfeln", 3: "3 · Bonus abziehen", 4: "4 · Minimum"}


def strecke(name: str, s_faktor: float = 1.0) -> w.Strecke:
    s = C.STOERUNG_STANDARD[name] * s_faktor
    return w.skalar(s=s) if name == "skalar" else w.wagen(s=s)


def tau_text(tau: float) -> str:
    return komma(tau, 2).rstrip("0").rstrip(",") if tau else "0"


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in ebo_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🎲 Welche Streuung ist die beste?")

st.markdown(
    """
Wer eine Zahl als Aktion wählen lernt, **würfelt** dabei um seine Regel herum. Wie breit er würfelt, heißt **Streuung σ**. Ein **Entropiebonus** belohnt breites Würfeln. Diese Demo fragt, welche
Streuung dann die beste ist, ob das Lernen sie findet und wann der Bonus überhaupt etwas nützt.

**Ergebnis:** Bei linearer Strecke mit quadratischen Kosten und ohne Stellgrenze lässt sich die beste Streuung ausrechnen, σ\\*² = τ / (2(R + B'PB)). Sie ist die beste für **Kosten minus τ mal Entropie** mit einem von Hand gewählten τ;
für die Kosten allein ist die beste Streuung null. Der Bonus stellt die Streuung ein; die gelernte Regel macht er hier nur wenig besser, öfter dann, wenn das Lernen mit kleiner Streuung beginnt.

Weiter unten: **das Beispiel in vier Schritten**, vier **Experimente**, **Wo die Annahmen enden** und die **Mathematische Formulierung**.
"""
)

with st.expander("So funktioniert Welche Streuung ist die beste?", expanded=True):
    st.markdown(
        """
1. **Stetige Aktion:** Die Aktion ist nicht eine von wenigen Möglichkeiten, sondern eine Zahl, zum Beispiel wie stark beschleunigt wird.
2. **Regel und Gewichte:** Der Lerner rechnet die Aktion mit einer **linearen Regel** u = −K·x aus dem Zustand x. Die Zahlen in K heißen **Gewichte**.
3. **Würfeln:** Beim Lernen kommt Zufall dazu: u = −K·x + σ·ε mit normalverteiltem ε. So probiert der Lerner Aktionen neben seiner Regel aus.
4. **Gütemaß J/J\\*:** J ist der mittlere Kostenwert je Schritt der gelernten Regel **ohne** Würfeln, J\\* der Wert der besten Regel. 1 wäre perfekt, 1,05 heißt 5 % teurer.
5. **Entropiebonus:** Gelernt wird auf „Kosten minus τ mal Entropie“. Die Entropie ist ein Maß für die Breite des Würfelns, τ legt fest, wie viel diese Breite wert ist. Bei τ = 0 gibt es keinen Bonus.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Strecke und Bonus")
    name = st.selectbox("Strecke", options=C.STRECKEN, key="strecke_wahl", format_func=C.STRECKEN_NAMEN.get,
                        help="Eine Zahl: Abweichung vom Ziel, eine Korrektur. Wagen: Ort und Geschwindigkeit, gesteuert wird die Beschleunigung.")
    tau = st.select_slider("Gewicht des Bonus τ", options=C.TAUS, key="tau_wahl", format_func=tau_text,
                           help="Wie viel eine Einheit Entropie wert ist. Experimente 1, 2 und 4; in Experiment 3 sind alle Stärken zu sehen.")
    s_faktor = st.select_slider("Störung (Vielfaches der Standardstörung)", options=C.S_FAKTOREN, key="stoer_wahl",
                                format_func=lambda x: komma(x, 1).rstrip("0").rstrip(",") + " ×", help="Wirkt auf „Ergebnis“, PDF und Experiment 1. Standard: 0,5 (eine Zahl) bzw. 0,2 (Wagen).")
    st.header("⚙️ Lernen")
    sig0 = st.select_slider("Start-Streuung σ₀", options=C.SIG0, key="sig0_wahl", format_func=lambda x: komma(x, 2).rstrip("0").rstrip(","),
                            help="Streuung, mit der das Lernen beginnt (Experimente 2 und 3).")
    E = st.select_slider("Episoden je Lernschritt E", options=C.E_WERTE, key="e_wahl", help="Nur Experiment 2.")
    regel = st.selectbox("Schrittregel", options=C.REGELN, key="regel_wahl", format_func=C.REGEL_NAMEN.get,
                         help="Nur Experiment 3: wie aus der geschätzten Richtung ein Schritt für die Gewichte wird.")
    st.header("⚙️ Stellgrenze")
    u_max = st.select_slider("Größte Aktion u_max", options=C.U_MAX_WERTE, key="umax_wahl", format_func=lambda x: komma(x, 2), help="Nur Experiment 4.")
    art = st.selectbox("Wie die Grenze eingehalten wird", options=C.ARTEN, key="art_wahl", format_func=C.ART_NAMEN.get, help="Nur Experiment 4.")

sync_query_params({"strecke_wahl": name, "tau_wahl": tau, "stoer_wahl": s_faktor, "sig0_wahl": sig0, "e_wahl": E, "regel_wahl": regel,
                   "umax_wahl": u_max, "art_wahl": art})

st_ref = strecke(name)
st_e1 = strecke(name, s_faktor)
K_stern = w.riccati(st_e1)[1]
empf = F.empfindlichkeit(st_e1)
sigma_stern = F.sigma_opt(st_e1, tau)
j_opt = w.kosten_optimal(st_e1)

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
m1, m2, m3 = st.columns(3)
m1.metric("Beste Streuung σ*", klein(sigma_stern), delta="ohne Grenze, Regel K*", delta_color="off")
m2.metric("Mehrkosten durch Würfeln bei σ*", komma(tau / 2, 3), delta="je Schritt, genau τ/2", delta_color="off")
m3.metric("Kosten der besten Regel J*", komma(j_opt, 4), delta="ohne Würfeln, je Schritt", delta_color="off")
st.caption(f"{C.STRECKEN_NAMEN[name]}, τ = {tau_text(tau)}, Störung {komma(st_e1.s, 2)}. R + B'PB = {komma(empf, 3)}: um diesen Faktor mal σ² steigen die Kosten durch das Würfeln.")

# --- Kernfrage ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfrage: Macht der Bonus die gelernte Regel besser?")
zellen_gross = [T.e3(name, 1.0, r) for r in C.REGELN]
zellen_klein = [T.e3(name, s0, r) for s0 in C.SIG0 if s0 < 1.0 for r in C.REGELN]
gross = ev.zaehle_e3(zellen_gross, str(E3_BUDGETS[-1]))
klein_start = ev.zaehle_e3(zellen_klein, str(E3_BUDGETS[-1]))
kind, kern_text = ev.verdict_kernfrage(gross, klein_start, C.STRECKEN_NAMEN[name], ev.groesster_gewinn(zellen_gross + zellen_klein, str(E3_BUDGETS[-1])))
getattr(st, kind)(kern_text)
st.caption("Vorgerechnet (Experiment 3 unten): 32 Läufe je Fall, Schrittweite auf Zufalls-Seed 500 abgestimmt, gemessen auf Zufalls-Seed 1000. "
           "Die Zählung hängt am Zufalls-Seed: mit einem anderen verschieben sich einzelne Fälle.")

e1_kind, e1_text = ev.verdict_e1(tau, sigma_stern, w.kosten(st_e1, K_stern, sigma_stern), j_opt, s_faktor)
pdf_zeilen = [("Strecke", C.STRECKEN_NAMEN[name]), ("tau", tau_text(tau)), ("Beste Streuung sigma*", klein(sigma_stern)),
              ("Mehrkosten bei sigma*", komma(tau / 2, 3)), ("Kosten der besten Regel J*", komma(j_opt, 4))]
if st.button("📄 PDF erstellen", key="pdf_knopf"):
    st.session_state["pdf"] = (bericht("Welche Streuung ist die beste?", pdf_zeilen, [e1_text, kern_text]), (name, tau, s_faktor))
if st.session_state.get("pdf", (None, None))[1] == (name, tau, s_faktor):
    st.download_button("📥 PDF herunterladen", st.session_state["pdf"][0], file_name="streuung.pdf", mime="application/pdf", key="pdf_laden")

st.markdown("---")

# --- Wachsendes Beispiel --------------------------------------------------------------------------------------------------------------------

st.subheader("🧩 Das Beispiel in vier Schritten")
schritt = st.radio("Schritt", options=list(SCHRITTE_NAMEN), format_func=SCHRITTE_NAMEN.get, horizontal=True, key="schritt_wahl", index=3)
kurven = F.kurven(st_ref, tau, SIGMA_RASTER)
S_ref = F.empfindlichkeit(st_ref)
sig_ref = F.sigma_opt(st_ref, tau)
erklaerung = {
    1: f"**Ohne Würfeln** kostet die beste Regel K\\* je Schritt {komma(kurven['J0'], 4)}. Störung: {komma(st_ref.s, 2)}.",
    2: f"**Mit Würfeln** kommt {komma(S_ref, 3)} · σ² dazu (R + B'PB = {komma(S_ref, 3)}). Die Kosten allein sind am kleinsten bei σ = 0.",
    3: f"**Der Bonus −τ·H** wird abgezogen. H wächst wie der Logarithmus von σ: breit würfeln wird belohnt, mit dem Gewicht τ = {tau_text(tau)}.",
    4: (f"**Summe:** am kleinsten bei σ\\* = {klein(sig_ref)}; dort kostet das Würfeln genau τ/2 = {komma(tau / 2, 3)}." if tau > 0 else
        "**Summe bei τ = 0:** ohne Bonus ist die Summe gleich den Kosten und am kleinsten bei σ = 0."),
}
st.markdown(erklaerung[schritt])
st.plotly_chart(figur_kurven(kurven, sig_ref, schritt), width="stretch", key="bild_beispiel")
with st.expander("Von Hand nachgerechnet (eine Zahl, x' = x + u + 0,5·w, Kosten x² + 2u²)"):
    st.markdown(
        """
Mit R = 2 löst P = 2 die Riccati-Gleichung (P = 1 + P − P²/(2 + P)), also K\\* = 1/2 und R + B'PB = 4. Mit τ = 2 ist σ\\*² = τ / (2·4) = 1/4, und das Würfeln kostet dort 4 · 1/4 = 1 = τ/2.
Die Summe J − τ·H bei σ = 1/4, 1/2, 1 ist 0,685, 0,048 und 1,662: der kleinste Wert liegt bei σ = 1/2.
        """
    )

st.markdown("---")

# --- Experiment 1 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Welche Streuung ist die beste?")
st.caption("Regler: Strecke, τ, Störung. Die Regel ist fest die beste (K\\*), es wird nur gerechnet, nicht gelernt.")
st.plotly_chart(figur_kurven(F.kurven(st_e1, tau, SIGMA_RASTER), sigma_stern, 4), width="stretch", key="bild_e1")
getattr(st, e1_kind)(e1_text)
if tau > 0:
    st.table([{"Streuung": label, "Kosten J": komma(w.kosten(st_e1, K_stern, x), 4), "J − τ·H": komma(F.ziel(st_e1, K_stern, x, tau), 4)}
              for label, x in (("σ*/2", sigma_stern / 2), ("σ*", sigma_stern), ("2 σ*", 2 * sigma_stern))])
st.caption("Die Formel gilt für jede Störung: Würfeln und Störung sind unabhängig und die Kosten quadratisch, deshalb verschiebt die Störung die Kosten, aber nicht den Punkt, an dem sich Würfeln und Bonus aufheben.")

st.markdown("---")

# --- Experiment 2 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Findet das Lernen σ*?")
st.caption("Regler: τ, Start-Streuung, Episoden E. Beide Strecken werden gezeigt. Der Lerner (REINFORCE, der Gradientenlerner mit Basislinie) verändert Gewichte **und** σ; "
           "Schrittweite und Lernrate für σ sind je Fall auf Zufalls-Seed 500 gewählt, gemessen ist mit Zufalls-Seed 1000 und 16 Läufen. Verglichen wird mit σ\\*(T), "
           "der besten Streuung für Episoden der Länge T = 20 (etwas größer als σ\\*).")
zellen = {n: T.e2(n, tau, sig0, E) for n in C.STRECKEN}
sterne = {n: zellen[n]["stern_T"] for n in C.STRECKEN}
st.plotly_chart(figur_sigma(zellen, sterne, sig0), width="stretch", key="bild_e2")
for n in C.STRECKEN:
    kind, text = ev.verdict_e2(C.STRECKEN_NAMEN[n], tau, E, zellen[n], sig0)
    getattr(st, kind)(text)
st.table([{"Strecke": C.STRECKEN_NAMEN[n], "Schritte in der Umgebung": ganz(zellen[n]["schritte"]), "σ am Ende (Median)": klein(zellen[n]["ende"]),
           "σ*(T = 20)": klein(zellen[n]["stern_T"]) if tau > 0 else "0", "J/J* (Median)": komma(zellen[n]["jj"]["median"], 4)} for n in C.STRECKEN])
st.caption("Gleich viele Lernschritte (1 600), nicht gleich viele Daten: ein Lernschritt braucht E Episoden mit je 20 Schritten.")
with st.expander("Warum liegt die gelernte Streuung darüber? (Basislinie aus denselben Daten)"):
    bas = {n: T.basis(n) for n in C.STRECKEN}
    st.markdown(
        "Der Lerner zieht von den Kosten eine **Basislinie** ab, die er aus denselben Episoden schätzt. Das verkleinert die Größe, die den Entropiebonus aufwiegen soll, um einen Faktor c. "
        "Aus c folgt gelernt/σ\\*(T) ≈ 1/√c. Nachgerechnet bei τ = 0,3, K\\* und σ\\*(T), 40 000 Stapel mit E = 4:"
    )
    st.table([{"Strecke": C.STRECKEN_NAMEN[n], "c mit eigener Basislinie": komma(bas[n]["eigene"]["c"], 2), "daraus 1/√c": komma(bas[n]["eigene"]["vorhersage"], 2),
               "c mit fremder Basislinie": komma(bas[n]["fremde"]["c"], 2)} for n in C.STRECKEN])
    st.caption("Fremd heißt: die Basislinie stammt aus einem anderen Stapel. Dann ist c = 1 und die Verzerrung verschwindet. Mit mehr Episoden wird die eigene Basislinie genauer (Auswahl E).")

st.markdown("---")

# --- Experiment 3 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Brauche ich den Bonus?")
st.caption("Regler: Strecke, Start-Streuung, Schrittregel. Fünf Fälle: Streuung fest, Streuung gelernt ohne Bonus, gelernt mit τ = 0,03, 0,3 und 1. Je Fall ist die Schrittweite "
           "auf Zufalls-Seed 500 gewählt, gemessen mit Zufalls-Seed 1000 und 32 Läufen. Es geht um J/J* **ohne** Würfeln.")
zelle = T.e3(name, sig0, regel)
st.plotly_chart(figur_e3(zelle, E3_BUDGETS), width="stretch", key="bild_e3")
kind, text = ev.verdict_e3(zelle, str(E3_BUDGETS[-1]))
getattr(st, kind)(text)
st.table([{"Fall": C.VARIANTEN_NAMEN[va], **{f"{ganz(b)} Schritte: J/J* (Median / 90 %)": f"{komma(d['punkte'][str(b)]['median'], 3)} / {komma(d['punkte'][str(b)]['q90'], 3)}"
                                             for b in E3_BUDGETS},
           "σ am Ende": klein(d["punkte"][str(E3_BUDGETS[-1])]["sigma"]), "Schrittweite": f"{d['alpha']:g}".replace(".", ",")} for va, d in zelle.items()])
st.caption(f"Die Schrittweite ist für {ganz(E3_BUDGETS[-1])} Schritte gewählt und je Fall verschieden. Ein Vergleich nach nur {ganz(E3_BUDGETS[0])} Schritten "
           "mischt deshalb die Wirkung des Bonus mit der Schrittweite.")
if regel == "norm" and name == "skalar":
    st.caption("Hinweis: bei nur einem Gewicht macht die normierte Regel immer genau einen Schritt der Länge α nach oben oder unten.")
st.caption(f"Schrittregel „{C.REGEL_NAMEN[regel]}“. Die natürliche Regel trägt den Faktor σ²: bei kleinem σ sind ihre Schritte klein. Eine größere Schrittweite kann das ausgleichen.")

st.markdown("---")

# --- Experiment 4 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Was macht die Stellgrenze?")
st.caption("Regler: u_max, τ, Grenzart. Nur die Strecke mit einer Zahl (Störung 0,5), auf einem Gitter ausgerechnet, nicht gelernt: je σ wird das beste Gewicht k gesucht. "
           "Bei „Klemme“ belohnt der Bonus die Streuung **vor** dem Abschneiden; bei „tanh“ die Streuung der gestauchten Aktion (die Idee hinter SAC).")
kurve = T.e4(u_max, art)
zeilen = kurve["zeilen"][str(float(tau))]
st.plotly_chart(figur_e4_wert(kurve["zeilen"], float(tau)), width="stretch", key="bild_e4")
kind, text = ev.verdict_e4(float(tau), art, zeilen, kurve.get("asymptote"), u_max)
getattr(st, kind)(text)
lokal = ev.innere_minima([z["wert"] for z in zeilen])
if art == "klemme" and tau > 0 and lokal:
    sig_quer = ev.schnittpunkt_sigma(float(tau), kurve["asymptote"]["J"], zeilen[lokal[0]]["wert"])
    st.caption(f"Spätestens ab σ ≈ {ev.zehnerpotenz(sig_quer)} liegt J − τ·H unter dem örtlichen Tiefpunkt: die Kosten bleiben unter J = {komma(kurve['asymptote']['J'], 3)} "
               "(Gitterrechnung bei σ = 1 000 000), der Bonus wächst weiter.")
st.plotly_chart(figur_e4_guete(zeilen), width="stretch", key="bild_e4_guete")
st.table([{"σ": komma(z["sigma"], 2), "bestes k": "Zweipunktregler" if z["zweipunkt"] else komma(z["k"], 2 if z["k"] < 100 else 0),
           "Kosten J": komma(z["J"], 3), "J − τ·H": komma(z["wert"], 3), "ohne Würfeln / beste": komma(z["guete"], 3)} for z in zeilen])
if any(z["zweipunkt"] for z in zeilen):
    st.caption("„Zweipunktregler“: die Kosten fallen bis zum Grenzfall k → ∞ (die Aktion ist immer ±u_max, je nach Vorzeichen von x); ein bestimmtes bestes k gibt es dort nicht.")

st.markdown("**Und wenn an der Grenze gelernt wird?** (vorgerechnet, Klemme, eine Zahl mit u_max = 0,25 und Wagen mit u_max = 0,3; unabhängig von den Reglern)")
for n in C.STRECKEN:
    g = T.grenze(n)
    kind, text = ev.verdict_grenze(g["zelle"], tuple(str(b) for b in GL_BUDGETS))
    getattr(st, kind)(f"{C.STRECKEN_NAMEN[n]}, u_max = {komma(g['u_max'], 2)}. " + text)
    st.table([{"Fall": {"fest": "Streuung fest", "gelernt": "gelernt, ohne Bonus", "bonus": "gelernt, mit Bonus"}[va],
               **{f"{ganz(b)} Schritte: J/J* (Median / 90 %)": f"{komma(d[str(b)]['median'], 3)} / {komma(d[str(b)]['q90'], 3)}" for b in GL_BUDGETS}}
              for va, d in g["zelle"].items()])
    st.caption("Je Schrittzahl ist eine eigene Einstellung gewählt: die Spalten zeigen nicht, wie sich ein einzelner Lauf mit der Zeit entwickelt. "
               "Einige gewählte Einstellungen liegen am Rand des Suchgitters; die Werte sind das Beste aus dieser Suche, nicht das Beste überhaupt.")
    st.caption(f"Zum Vergleich: die geklemmte beste Regel ohne Grenze J/J* = {komma(g['referenz']['lqr'], 3)}, die Startregel {komma(g['referenz']['start'], 3)}. "
               "J\\* ist hier die simulierte Gitterregel mit denselben Würfen. Die Einstellungen sind je Fall auf Zufalls-Seed 500 aus einem Gitter gewählt (16 Läufe), gemessen mit 32 Läufen.")
st.markdown("**Lange Läufe am Wagen** (u_max = 0,3, Einstellungen aus dem größten Budget oben, 16 Läufe):")
lang = T.lang("wagen")
st.table([{"Fall": {"fest": "Streuung fest", "gelernt": "gelernt, ohne Bonus", "bonus": "gelernt, mit Bonus"}[va], "Schritte": ganz(z["budget"]),
           "J/J* ohne Würfeln (Median)": komma(z["median"], 3), "σ (Median)": klein(z["sigma"]), "Gewichte K (Median)": " / ".join(komma(k, 2) for k in z["K"]),
           "J mit Würfeln / J*": komma(z["mit_wuerfeln"], 3) if "mit_wuerfeln" in z else "–"} for va, zz in lang.items() for z in zz])

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist |
|---|---|
| **Keine Stellgrenze** | Die Formel für σ\\* gilt nicht mehr. Bei der Strecke mit einer Zahl gibt es mit Klemme und Entropie vor dem Klemmen bei τ > 0 keinen kleinsten Wert von J − τ·H, und die beste Regel hängt von σ ab (Experiment 4). |
| **Lineare Strecke und Regel, quadratische Kosten** | Die Formel benutzt, dass die Kosten bei fester, stabiler Regel wie σ² wachsen. Für andere Aufgaben ist nichts davon nachgewiesen. |
| **σ hängt nicht am Zustand** | Eine Streuung, die vom Zustand abhängt, ist hier nicht untersucht. |
| **τ von Hand** | Die Wahl von τ legt das Ziel fest; eine automatische Anpassung von τ (wie bei manchen Verfahren) ist hier nicht gemessen. |
| **Basislinie aus denselben Daten** | Sie zieht die gelernte Streuung nach oben (Experiment 2, E = 4). |
| **Gitterrechnung** | Experiment 4 rechnet nur für die Strecke mit einer Zahl; für den Wagen gibt es die Gitterrechnung mit Würfeln nicht. |
"""
)

st.markdown("---")

# --- Mathematik -----------------------------------------------------------------------------------------------------------------------------

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Lesehilfe.** Gegeben: eine Strecke $x' = Ax + B(u + w)$ mit Störung $w \sim \mathcal N(0, s^2 I)$, Kosten $x^\top Q x + u^\top R u$ je Schritt, eine Gauß-Politik und ein Gewicht $\tau \ge 0$.
Gesucht: die Streuung $\sigma$, bei der „mittlere Kosten minus $\tau$ mal Entropie“ am kleinsten ist.

| Symbol | Bedeutung |
|---|---|
| $x$ | Zustand |
| $u$ | Aktion (eine Zahl) |
| $K$ | Gewichte der linearen Regel $u = -Kx$ |
| $\sigma$ | Streuung des Würfelns |
| $\varepsilon$ | standardnormalverteilter Würfel |
| $\tau$ | Gewicht des Entropiebonus |
| $H(\sigma)$ | Entropie der Aktion, $\tfrac12 \ln(2\pi e\,\sigma^2)$ |
| $J(K,\sigma)$ | mittlere Kosten je Schritt im eingeschwungenen Zustand |
| $P_K$ | Wertmatrix der Regel: $P_K = Q + K^\top R K + M^\top P_K M$ mit $M = A - BK$ |
| $P$ | Lösung der Riccati-Gleichung (beste Regel $K^\ast$) |

**Politik.** $u = -Kx + \sigma\varepsilon$, $\sigma$ hängt nicht am Zustand.

**Ziel.** $J(K,\sigma) - \tau H(\sigma)$.

**Zerlegung.** Würfeln und Störung sind unabhängig, und die Kosten sind quadratisch: für stabiles $K$ und eine Stellgröße gilt
$$J(K,\sigma) = J(K,0) + \sigma^2\,(R + B^\top P_K B).$$
Ableiten und null setzen ergibt
$$\sigma^{\ast 2} = \frac{\tau}{2\,(R + B^\top P_K B)},$$
und die Mehrkosten dort sind $\sigma^{\ast 2}(R + B^\top P_K B) = \tau/2$. Die Störung $s$ kommt in der Formel nicht vor.

**Endliche Episoden (T Schritte).** Der Lerner sieht nur T Schritte je Episode. Mit $V_T = 0$ und $V_t = Q + K^\top R K + M^\top V_{t+1} M$ ist die beste Streuung dafür
$$\sigma_T^{\ast 2} = \frac{\tau\,T}{2\sum_{t=0}^{T-1} (R + B^\top V_{t+1} B)}.$$

**Stellgrenze.** Klemme: $u = \mathrm{clip}(z, -u_{\max}, u_{\max})$, $z \sim \mathcal N(-kx, \sigma^2)$, belohnt wird die Entropie von $z$. Die Kosten bleiben für große $\sigma$ beschränkt, wenn $k$ mit $\sigma$ mitwächst, die Entropie wächst unbegrenzt.
tanh: $u = u_{\max}\tanh(z)$, belohnt wird die Entropie von $u$: $H(u) = H(z) + \mathbb E[\ln(u_{\max}(1-\tanh^2 z))]$.

**Lernen.** Ein Verfahren in Anlehnung an REINFORCE (Restkosten je Schritt, Basislinie aus demselben Stapel, natürliche, normierte oder gekappte Schritte; die Sätze der Arbeit werden nicht in Anspruch genommen) verschiebt $K$ und $\ln\sigma$; für $\ln\sigma$ ist die Schätzung $\overline{(\varepsilon^2-1)\,A} - \tau$ (A: Restkosten minus Basislinie, gemittelt über Episoden und Schritte).

**Literatur.** T. Haarnoja, A. Zhou, P. Abbeel, S. Levine: *Soft Actor-Critic*, 2018, arXiv 1801.01290 (in Teilen gelesen): die Entropie im Ziel. H. Wang, T. Zariphopoulou, X. Y. Zhou: *Reinforcement Learning in Continuous Time and Space: A Stochastic Control Approach*, JMLR 21, 2020
(in Teilen gelesen): im linear-quadratischen Fall in stetiger Zeit mit Diskont hängt der beste Mittelwert nicht an der Temperatur, die Varianz wächst linear mit ihr. R. J. Williams, *Machine Learning* 8, 1992 (in Teilen gelesen): REINFORCE mit Gauß-Einheit.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
