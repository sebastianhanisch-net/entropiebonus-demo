"""Verdikte als reine Funktionen (Art, Text): sie bekommen Zahlen und Zeilen, keine Zufalls-Seeds. Dazu die Formatfunktionen."""

import math

TOL_ANGEKOMMEN = 0.05          # E2: gelernte Streuung höchstens 5 % neben sigma*(T)
TOL_TREND = 0.05               # E2: ändert sich das letzte Viertel gegen das dritte um mehr als 5 %, ist das Lernen noch unterwegs
TOL_GUETE = 0.005              # E3: Unterschiede im Median J/J* bis 0,005 zählen als keiner
TOL_GRENZE = 0.02              # Lernen an der Grenze: Unterschiede bis 0,02 zählen als klein
TAU_KLEIN = 0.03               # E2: bei so kleinem tau kommt die Streuung nur langsam an


def komma(x, stellen: int = 3) -> str:
    if x is None or not math.isfinite(x):
        return "instabil"
    return f"{x:.{stellen}f}".replace(".", ",")


def ganz(n) -> str:
    return f"{int(round(n)):,}".replace(",", " ")


def prozent(x, stellen: int = 1) -> str:
    return komma(100.0 * x, stellen) + " %"


def klein(x) -> str:
    """Zwei bis drei gültige Stellen für kleine Größen."""
    return komma(x, 4 if abs(x) < 0.1 else 3)


def argmin(werte) -> int:
    return min(range(len(werte)), key=lambda i: (werte[i], i))


def innere_minima(werte) -> list:
    """Indizes der Punkte, die kleiner als beide Nachbarn sind."""
    return [i for i in range(1, len(werte) - 1) if werte[i] < werte[i - 1] and werte[i] < werte[i + 1]]


# ------------------------------------------------------------------ Experiment 1

def verdict_e1(tau: float, sigma_stern: float, kosten_stern: float, j_optimal: float, s_vielfaches: float):
    """Ohne Grenze, Regel K*. kosten_stern: J(K*, sigma*)."""
    if tau == 0:
        return "info", ("**τ = 0: die beste Streuung ist null.** Ohne Bonus kostet jedes Würfeln etwas (die Kosten steigen mit σ²) und bringt für die Kosten "
                        "nichts (zum Lernen braucht REINFORCE das Würfeln trotzdem).")
    stoerung = "" if s_vielfaches == 1 else " Auch die hier geänderte Störung verschiebt σ* nicht."
    return "success", (f"**Minimum bei σ\\* = {klein(sigma_stern)}.** Dort kostet das Würfeln genau τ/2 = {komma(tau / 2, 3)} je Schritt mehr als "
                       f"die beste Regel ohne Würfeln ({komma(kosten_stern, 4)} statt {komma(j_optimal, 4)}). Die Störung ändert σ\\* nicht.{stoerung}")


# ------------------------------------------------------------------ Experiment 2

def kategorie_e2(tau: float, ende: float, viertel3: float, viertel4: float, stern_T: float) -> str:
    if tau == 0:
        return "kein_ziel"
    if abs(viertel4 / viertel3 - 1.0) > TOL_TREND:
        return "unterwegs"
    if abs(ende / stern_T - 1.0) <= TOL_ANGEKOMMEN:
        return "angekommen"
    return "darueber" if ende > stern_T else "darunter"


def verdict_e2(name: str, tau: float, E: int, zelle: dict, sig0: float):
    kat = kategorie_e2(tau, zelle["ende"], zelle["viertel3"], zelle["viertel4"], zelle["stern_T"])
    jj = zelle["jj"]["median"]
    guete = "" if jj is None else f" Die gelernte Regel ohne Würfeln liegt bei J/J* = {komma(jj, 4)} (Median)."
    if kat == "kein_ziel":
        if zelle["ende"] >= 0.9 * sig0:
            verlauf = "ist kaum vom Start weggekommen"
        elif zelle["viertel4"] < zelle["viertel3"]:
            verlauf = "sinkt noch"
        else:
            verlauf = "sinkt nicht mehr"
        return "info", (f"**{name}: kein Ziel (τ = 0).** Die beste Streuung ist null; nach {ganz(zelle['schritte'])} Schritten ist die gelernte bei {klein(zelle['ende'])} "
                        f"(Start {klein(sig0)}) und {verlauf}.{guete}")
    abstand = zelle["ende"] / zelle["stern_T"] - 1.0
    if kat == "unterwegs":
        return "warning", (f"**{name}: noch unterwegs.** Die Streuung ändert sich im letzten Viertel noch um {prozent(abs(zelle['viertel4'] / zelle['viertel3'] - 1))} "
                           f"gegenüber dem dritten (Ende {klein(zelle['ende'])}, σ\\*(T) = {klein(zelle['stern_T'])}).{guete}")
    if kat == "angekommen":
        return "success", (f"**{name}: angekommen.** Gelernt {klein(zelle['ende'])}, σ\\*(T) = {klein(zelle['stern_T'])}, "
                           f"Abstand {prozent(abstand)} (höchstens {prozent(TOL_ANGEKOMMEN, 0)}).{guete}")
    wort = "liegt darüber" if kat == "darueber" else "liegt darunter"
    zusatz = " Mehr Episoden je Schritt verkleinern den Abstand (Auswahl E)." if kat == "darueber" and E < 64 else ""
    if kat == "darueber" and tau <= TAU_KLEIN:
        zusatz += " Bei so kleinem τ kann die Streuung auch noch nicht fertig gelernt sein."
    return "warning", (f"**{name}: {wort}.** Gelernt {klein(zelle['ende'])}, σ\\*(T) = {klein(zelle['stern_T'])}, "
                       f"Abstand {prozent(abstand)}.{zusatz}{guete}")


# ------------------------------------------------------------------ Experiment 3

def kategorie_e3(ohne: float, mit: list) -> str:
    """ohne: Median J/J* der gelernten Streuung ohne Bonus; mit: Mediane der drei Bonus-Gewichte (None = instabil)."""
    o = math.inf if ohne is None else ohne
    m = [math.inf if x is None else x for x in mit]
    besser = [o - x > TOL_GUETE for x in m]
    schlechter = [x - o > TOL_GUETE for x in m]
    if not any(besser) and not any(schlechter):
        return "kein_unterschied"
    if all(besser):
        return "rettet" if all(o - 1 >= 2 * (x - 1) for x in m) else "hilft"
    if all(schlechter):
        return "schadet"
    return "gemischt"


def verdict_e3(zelle: dict, budget: str):
    """zelle: {variante: {'punkte': {budget: {median, q90, instabil}}}} wie in der Tabelle."""
    ohne = zelle["gelernt"]["punkte"][budget]["median"]
    mit = {v: zelle[v]["punkte"][budget]["median"] for v in zelle if v.startswith("bonus")}
    kat = kategorie_e3(ohne, list(mit.values()))
    liste = ", ".join(f"τ = {komma(float(v.split('_')[1]), 2)}: {komma(x, 3)}" for v, x in mit.items())
    basis = f"Median J/J* nach {ganz(int(budget))} Schritten: ohne Bonus {komma(ohne, 3)}; mit Bonus {liste}."
    if kat == "kein_unterschied":
        return "info", f"**Kein Unterschied.** Keine der drei Bonus-Stärken ändert den Median um mehr als {komma(TOL_GUETE, 3)}. {basis}"
    if kat == "rettet":
        return "success", f"**Der Bonus hilft hier.** Alle drei Stärken liegen mindestens doppelt so nah am Optimum wie ohne Bonus. {basis}"
    if kat == "hilft":
        return "success", f"**Der Bonus hilft hier.** Alle drei Stärken senken den Median um mehr als {komma(TOL_GUETE, 3)}, aber nicht alle halbieren den Abstand zum Optimum. {basis}"
    if kat == "schadet":
        return "warning", f"**Der Bonus schadet hier.** Alle drei Stärken erhöhen den Median um mehr als {komma(TOL_GUETE, 3)}. {basis}"
    return "warning", f"**Gemischt:** je nach Stärke hilft, schadet oder ändert der Bonus nichts. {basis}"


def zaehle_e3(zellen: list, budget: str) -> dict:
    """Anzahl der Fälle je Kategorie über eine Liste von E3-Zellen."""
    aus = {k: 0 for k in ("rettet", "hilft", "kein_unterschied", "schadet", "gemischt")}
    for z in zellen:
        mit = [z[v]["punkte"][budget]["median"] for v in z if v.startswith("bonus")]
        aus[kategorie_e3(z["gelernt"]["punkte"][budget]["median"], mit)] += 1
    return aus


def groesster_gewinn(zellen: list, budget: str) -> float:
    """Größter Abstand „gelernt ohne Bonus“ minus „bestes Bonus-Gewicht“ im Median J/J* über die Zellen (0, wenn der Bonus nirgends besser ist)."""
    gewinn = 0.0
    for z in zellen:
        o = z["gelernt"]["punkte"][budget]["median"]
        m = [z[v]["punkte"][budget]["median"] for v in z if v.startswith("bonus")]
        m = [x for x in m if x is not None]
        if o is not None and m:
            gewinn = max(gewinn, o - min(m))
    return gewinn


def verdict_kernfrage(zaehlung_gross: dict, zaehlung_klein: dict, strecke_name: str, gewinn: float):
    """zaehlung_gross: Fälle mit Start-Streuung 1 (groß), zaehlung_klein: mit 0,03 und 0,1; beide für eine Strecke.
    gewinn: `groesster_gewinn` über alle diese Fälle."""
    n_g, n_k = sum(zaehlung_gross.values()), sum(zaehlung_klein.values())
    gut_g = zaehlung_gross["rettet"] + zaehlung_gross["hilft"]
    gut_k = zaehlung_klein["rettet"] + zaehlung_klein["hilft"]
    kopf = (f"**{strecke_name}:** Bei Start-Streuung 1 hilft der Bonus in {gut_g} von {n_g} Schrittregeln, bei 0,03 und 0,1 in {gut_k} von {n_k} Fällen "
            "(alle drei Bonus-Stärken, Median J/J* nach 64 000 Schritten).")
    groesse = f" Der größte Gewinn ist {komma(gewinn, 3)} im Median J/J\\*."
    if gut_g == 0 and gut_k > 0:
        return "info", kopf + " **Bei großem Start ist hier kein Nutzen mit allen drei Stärken gemessen.**" + groesse
    if gut_g == 0 and gut_k == 0:
        return "info", kopf + " **Er macht die gelernte Regel hier nicht besser.**"
    return "warning", kopf + " **Er hilft also nicht nur bei kleinem Start, aber wenig.**" + groesse


# ------------------------------------------------------------------ Experiment 4

def kategorie_e4(tau: float, art: str, werte: list) -> str:
    """werte: J - tau H über den aufsteigenden sigma des Rasters."""
    if tau == 0:
        return "null" if argmin(werte) == 0 else "minimum"
    innen = innere_minima(werte)
    if art == "klemme":                    # ohne kleinsten Wert: die Entropie wächst, die Kosten bleiben beschränkt (E4, Asymptote)
        return "oertlich" if innen else "kein"
    return "minimum" if innen or argmin(werte) == 0 else "kein"


def verdict_e4(tau: float, art: str, zeilen: list, asymptote: dict | None, u_max: float):
    """zeilen: je sigma dict(sigma, k, wert, guete) der besten Regel; asymptote (nur Klemme): J und H bei sehr großem sigma."""
    werte = [z["wert"] for z in zeilen]
    sigmas = [z["sigma"] for z in zeilen]
    kat = kategorie_e4(tau, art, werte)
    breit = max(z["guete"] for z in zeilen)
    steigt = zeilen[-1]["guete"] >= 0.99 * breit                      # bleibt der Höchstwert bis zum größten sigma, heißt es „ab“, sonst „bei“
    breit_sigma = next(z["sigma"] for z in zeilen if z["guete"] >= (0.99 * breit if steigt else breit))
    regel = (f" Die bei Streuung σ für J − τ·H beste Regel, ohne Würfeln benutzt, kostet bis zu {komma(breit, 2)}-mal so viel wie die beste "
             f"({'ab' if steigt else 'bei'} σ ≈ {komma(breit_sigma, 2)})."
             if breit > 1.005 else " Die bei Streuung σ für J − τ·H beste Regel ist ohne Würfeln fast so gut wie die beste (höchstens 0,5 % teurer).")
    if any(z.get("zweipunkt") for z in zeilen):
        regel += " Bei großem σ ist diese Regel praktisch ein Zweipunktregler (immer ±u_max)."
    if kat == "null":
        return "info", f"**τ = 0: die beste Streuung ist null** (im Raster die kleinste, σ = {komma(sigmas[0], 2)}).{regel}"
    if kat == "minimum":
        i = innere_minima(werte)[0] if innere_minima(werte) else argmin(werte)
        return "success", f"**Es gibt ein Minimum** (bei σ ≈ {komma(sigmas[i], 2)}); mehr Streuung lohnt nicht.{regel}"
    asym = "" if asymptote is None else (f" Auch bei σ = 1 000 000 kostet die Regel nur J = {komma(asymptote['J'], 3)}, "
                                         "während der Bonus mit σ unbegrenzt wächst.")
    if kat == "oertlich":
        i = innere_minima(werte)[0]
        return "warning", (f"**Nur ein örtliches Minimum** (bei σ ≈ {komma(sigmas[i], 2)}). Wer weit genug geht, findet kleinere Werte.{asym}{regel}")
    return "warning", f"**Kein Minimum:** J − τH sinkt über das ganze Raster bis σ = {komma(sigmas[-1], 0)}.{asym}{regel}"


_HOCH = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def zehnerpotenz(x: float) -> str:
    """Große Zahl als „3 · 10⁷“ (eine Stelle); Zahlen unter 1 000 ausgeschrieben."""
    if x < 1000:
        return komma(x, 1)
    e = int(math.floor(math.log10(x)))
    m = round(x / 10 ** e)
    if m == 10:
        m, e = 1, e + 1
    return f"{m} · 10{str(e).translate(_HOCH)}"


def schnittpunkt_sigma(tau: float, j_asym: float, wert_lokal: float) -> float:
    """Ab welcher Streuung J_asym - tau H(sigma) unter den örtlichen Tiefpunkt fällt (Kosten beschränkt, H = ln(2 pi e)/2 + ln sigma)."""
    return math.exp((j_asym - wert_lokal) / tau) / math.sqrt(2.0 * math.pi * math.e)


# ------------------------------------------------------------------ Lernen an der Stellgrenze

def verdict_grenze(zelle: dict, budgets=("4000", "16000", "64000")):
    """zelle: {'fest'|'gelernt'|'bonus': {budget: {median, ...}}}. Verglichen wird der Bonus mit der gelernten Streuung ohne Bonus.
    „Hilft“ oder „schadet“ heißt es nur, wenn das bei jeder Schrittzahl um mehr als TOL_GRENZE so ist."""
    diff = [zelle["bonus"][b]["median"] - zelle["gelernt"][b]["median"] for b in budgets]
    groesste = max(abs(d) for d in diff)
    teile = ", ".join(f"{ganz(int(b))}: ohne {komma(zelle['gelernt'][b]['median'], 3)}, mit {komma(zelle['bonus'][b]['median'], 3)}" for b in budgets)
    if groesste <= TOL_GRENZE:
        return "info", f"**An der Grenze ändert der Bonus den Median um höchstens {komma(groesste, 3)}.** Median J/J* bei {teile}."
    if all(d < -TOL_GRENZE for d in diff):
        return "success", f"**An der Grenze hilft der Bonus** (größter Unterschied {komma(groesste, 3)}). Median J/J* bei {teile}."
    if all(d > TOL_GRENZE for d in diff):
        return "warning", f"**An der Grenze schadet der Bonus** (größter Unterschied {komma(groesste, 3)}). Median J/J* bei {teile}."
    return "info", (f"**An der Grenze kein einheitliches Bild:** mit und ohne Bonus unterscheidet sich der Median je nach Schrittzahl um bis zu {komma(groesste, 3)}. "
                    f"Median J/J* bei {teile}.")
