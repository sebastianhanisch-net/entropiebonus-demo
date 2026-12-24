# Welche Streuung ist die beste? – Streamlit-Demo

Demo der Reihe „Stetige Aktionen“ in den Konzepte-Demos für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Wer eine Zahl als Aktion lernt, würfelt beim Lernen um seine Regel herum.
Diese Demo fragt, **wie breit** er dabei würfeln soll, ob das Lernen diese Breite findet und wann ein **Entropiebonus** (eine Belohnung für breites Würfeln) die gelernte Regel besser macht.

Zwei Strecken: **eine Zahl** (x' = x + u + w, Störung 0,5, Kosten x² + u²) und ein **Wagen** (Ort und Geschwindigkeit, gesteuert wird die Beschleunigung, Störung 0,2). Die Regel ist linear, u = −K·x,
dazu kommt beim Lernen σ·ε mit normalverteiltem ε. Gelernt wird in Anlehnung an REINFORCE (Gradientenlerner mit Basislinie, Näheres unter „Literatur“), ab der Regel 0,6·K\*.

## Die Kernfrage

Gemessen nach 64 000 Schritten in der Umgebung, Median von J/J\* (Kosten der gelernten Regel **ohne** Würfeln, geteilt durch die der besten Regel) über 32 Läufe. „Der Bonus hilft“ heißt hier:
alle drei Bonus-Stärken (τ = 0,03, 0,3 und 1) senken den Median um mehr als 0,005 gegenüber „gelernt ohne Bonus“. Die Schrittweite wird je Fall aus einem weiten Gitter gewählt (natürliche Regel 0,001 bis 10,
feste 0,00003 bis 0,1, normierte 0,0003 bis 0,3); keine Wahl liegt am Rand.

- **Start-Streuung 0,03 oder 0,1:** der Bonus hilft in 8 von 12 Fällen (eine Zahl 3 von 6, Wagen 5 von 6). Größter Gewinn: Wagen, Start 0,03, feste Regel, ohne Bonus 1,021, mit Bonus 1,006 (τ = 0,03), 1,002 (τ = 0,3) und 1,003 (τ = 1).
- **Start-Streuung 1:** er hilft in 2 von 6 Fällen, beide am Wagen: feste Regel 1,014 ohne und 1,002 bis 1,006 mit Bonus, normierte Regel 1,011 ohne und 1,003 bis 1,006 mit Bonus. Bei der einen Zahl hängt es dort am Zufalls-Seed.
  Ohne Bonus sinkt die gelernte Streuung bei diesem Start in allen sechs Fällen beim Lernen weiter, bis 64 000 Schritte (eine Zahl, natürliche Regel: 0,163 nach 4 000, 0,040 nach 64 000 Schritten).
- In **keinem** der 18 Fälle schadet der Bonus bei 64 000 Schritten um mehr als 0,005.
- Eine **feste**, nicht gelernte Streuung von 0,1 oder 1 kommt bei 64 000 Schritten auf 1,001 bis 1,005, eine von 0,03 auf höchstens 1,017.

Die Zählungen hängen am Zufalls-Seed: mit Seed 2000 und denselben Schrittweiten sind es 9 von 12 und 3 von 6, der größte Gewinn ist dann 0,038 (Messung dieser README, nicht im Test).

Der Bonus macht die gelernte Regel hier also nur wenig besser (im Median J/J\* bei beiden Seeds um höchstens 0,04), öfter bei kleinem Start. Die ursprüngliche Vermutung „nicht besser, außer die Streuung startet zu klein“ hielt so nicht ganz: am Wagen hilft er auch bei Start 1.

## Die beste Streuung (ohne Stellgrenze)

Gelernt wird auf „mittlere Kosten minus τ mal Entropie“. Würfeln und Störung sind unabhängig, und die Kosten sind quadratisch: bei fester, stabiler Regel kostet das Würfeln genau σ²·(R + B'P_K B) zusätzlich
(P_K: Wertmatrix dieser Regel). Für die beste Regel (P_K = P) folgt daraus

σ\*² = τ / (2·(R + B'PB)), mit Mehrkosten von genau τ/2 je Schritt.

Die Störung kommt darin nicht vor. Diese Streuung ist die beste für das Ziel mit dem von Hand gewählten τ; für die Kosten allein ist die beste Streuung null.

| Strecke | R + B'PB | J\* | σ\* (τ = 0,03) | σ\* (τ = 0,3) | σ\* (τ = 1) |
|---|---|---|---|---|---|
| eine Zahl | 2,618 | 0,4045 | 0,0757 | 0,239 | 0,437 |
| Wagen | 5,613 | 0,1845 | 0,0517 | 0,163 | 0,298 |

Handbeispiel (x' = x + u + 0,5·w, Kosten x² + 2u²): P = 2, K\* = 1/2, R + B'PB = 4. Bei τ = 2 ist σ\*² = 1/4, die Mehrkosten sind 1 = τ/2. Die Summe J − τ·H bei σ = 1/4, 1/2, 1 ist 0,685, 0,048, 1,662.

## Findet das Lernen σ\*?

Der Lerner verändert Gewichte und Streuung. Verglichen wird mit σ\*(T), der besten Streuung für Episoden der Länge T = 20 (bei τ = 0,3: 0,244 eine Zahl, 0,170 Wagen). Gemessen nach dem letzten von 1 600 Lernschritten, Median über 16 Läufe, Start 0,1.

| τ = 0,3 | 4 Episoden je Schritt | 16 | 64 |
|---|---|---|---|
| eine Zahl, gelernt (σ\*(T) = 0,244) | 0,259 | 0,248 | 0,245 |
| Wagen, gelernt (σ\*(T) = 0,170) | 0,187 | 0,173 | 0,170 |

Mit 4 Episoden je Schritt liegt die gelernte Streuung darüber (6 % bei der einen Zahl, 10 % beim Wagen), mit 64 ist sie nahe dran (unter 1 %). Das passt zur Erklärung: Die Basislinie wird aus denselben Episoden
geschätzt und verkleinert den Anteil, der den Bonus aufwiegen soll, auf c = 0,84 (eine Zahl) bzw. 0,80 (Wagen), gemessen an 40 000 Stapeln bei K\* und σ\*(T). Daraus folgt gelernt/σ\*(T) ≈ 1/√c = 1,09 bzw. 1,12.
Mit einer Basislinie aus einem anderen Stapel ist c = 0,99.

Bei τ = 0 gibt es kein Ziel: die gelernte Streuung sinkt (eine Zahl, Start 0,1: 0,032 nach 128 000 Schritten) oder rührt sich kaum (eine Zahl, Start 0,03: 0,030 bei der gewählten Lernrate 0,01 für σ).

Gleich viele Lernschritte bedeuten nicht gleich viele Daten: 64 Episoden je Schritt kosten 16-mal so viele Schritte in der Umgebung wie 4.

## Was macht die Stellgrenze?

Gitterrechnung für die Strecke mit einer Zahl (Störung 0,5), je σ das beste Gewicht k: die Aktion wird auf [−u_max, u_max] **geklemmt** (Bonus auf die Streuung **vor** dem Klemmen, wie bei der gewöhnlichen Gauß-Politik)
oder mit **tanh** gestaucht (Bonus auf die gestauchte Aktion; die Idee hinter SAC).

- **Klemme:** Die Kosten bleiben auch bei σ = 1 000 000 beschränkt (J ≈ 0,75 bei u_max = 0,25, 1,01 bei u_max = 0,75; Gitterrechnung), die Entropie wächst unbegrenzt: Bei τ > 0 gibt es kein kleinstes J − τ·H. Bei u_max = 0,75 gibt es bei τ = 0,03 und 0,3 noch ein **örtliches** Minimum
  (σ ≈ 0,1 bzw. 0,3); bei größerem σ liegt der Wert darunter (bei τ = 0,3 schon bei σ = 1, bei τ = 0,03 erst bei σ rund 3·10⁷). Bei u_max = 0,25 sinkt J − τ·H für τ = 0,03, 0,3 und 1 im ganzen Raster bis σ = 30.
- **Die beste Regel hängt von σ ab:** die bei Streuung σ beste Regel, ohne Würfeln benutzt, kostet bei u_max = 0,75 bis zum rund 2,5-fachen der besten, bei u_max = 0,25 rund das 1,05-fache. Bei großem σ ist diese Regel praktisch ein Zweipunktregler (immer ±u_max).
- **tanh:** es gibt ein Minimum (τ = 0,3: σ ≈ 0,5 bei u_max = 0,25, σ ≈ 0,3 bei u_max = 0,75). Weil die Entropie dort an der Regel hängt, verändert der Bonus auch die beste Regel selbst: bei u_max = 0,25 und τ = 0,3 kostet sie ohne Würfeln bis zum 1,22-fachen der besten.

### Und wenn an der Grenze gelernt wird?

Gelernt wird mit Klemme (Bonus auf die Streuung vor dem Klemmen): eine Zahl mit u_max = 0,25 und Wagen mit u_max = 0,3. J\* ist hier die simulierte Gitterregel mit denselben Würfen (0,709 bzw. 0,280). Je Fall und Schrittzahl wird die Einstellung
(Start-Streuung, Schrittregel, Schrittweite, Lernrate für σ, τ) auf Zufalls-Seed 500 mit 16 Läufen aus einem Gitter gewählt und mit 32 Läufen auf Zufalls-Seed 1000 gemessen.

| Wagen, Median J/J\* | 4 000 | 16 000 | 64 000 Schritte |
|---|---|---|---|
| Streuung fest | 1,013 | 1,025 | 1,020 |
| gelernt, ohne Bonus | 1,029 | 1,062 | 1,016 |
| gelernt, mit Bonus | 1,020 | 1,027 | 1,014 |

Zum Vergleich: die beste Regel ohne Grenze, geklemmt, kommt auf 1,049, die Startregel auf 1,299.

Je Schrittzahl ist eine eigene Einstellung gewählt: die Spalten zeigen nicht, wie sich ein einzelner Lauf mit der Zeit entwickelt. Einige gewählte Einstellungen liegen am Rand des Suchgitters; die Werte sind also das Beste aus dieser Suche, nicht das Beste überhaupt.

- **Eine Zahl:** der Median liegt in allen drei Fällen bei 4 000, 16 000 und 64 000 Schritten bei höchstens 1,002.
- **Wagen, Bonus:** kein einheitliches Bild. Gegenüber „gelernt ohne Bonus“ liegt der Median mit Bonus um 0,002 bis 0,035 niedriger, mehr als 0,02 nur bei 16 000 Schritten.
- **Lange Läufe** (16 Läufe, Einstellung von 64 000 Schritten): mit fester Streuung steigt J/J\* von 1,02 (64 000) auf 1,09 (256 000) und 1,22 (1 024 000 Schritte), die Gewichte wachsen von (0,30; 1,29) auf (0,58; 2,43). Dabei sinken die Kosten **mit** Würfeln (J mit Würfeln / J\* von 3,24 auf 2,01).
  Das passt dazu, dass der Lerner verbessert, was er beim Lernen sieht, und das ist nicht die Regel ohne Würfeln. Mit gelernter Streuung ohne Bonus fällt σ fast auf null (0,004) und J/J\* bleibt bei 1,02 bis 1,03. Mit Bonus (τ = 1) wächst σ auf 5,8 und J/J\* auf 1,84.

## Befunde und Korrekturen

- Die Vermutung „nicht besser, außer die Streuung startet zu klein“ hielt so nicht ganz: am Wagen hilft der Bonus auch bei Start 1, wenn auch wenig.
- Die Schrittweite zählt mehr als gedacht: bei kleinem Start braucht die natürliche Regel ohne Bonus eine viel größere (Wagen, Start 0,03: 1,0 ohne Bonus, 0,01 mit τ = 1). Mit zu engem Gitter sieht der Bonus deshalb stärker aus, als er ist.
- Bei tanh verschiebt der Bonus nicht nur die beste Streuung, sondern auch die beste Regel; die Formel für σ\* gilt an der Grenze ohnehin nicht.
- Die gelernte Streuung liegt nicht genau bei σ\*(T): bei τ = 0,3 und Start 0,1 mit 4 Episoden je Schritt 6 bis 10 % darüber, weil die Basislinie aus denselben Episoden kommt.
- An der Grenze wird die Regel am Wagen mit längerem Lernen schlechter, wenn die Streuung fest ist oder der Bonus sie hochtreibt (τ = 1); mit gelernter Streuung ohne Bonus kaum. Mit zu engem Schrittweiten-Gitter sah es so aus, als werde sie in allen Fällen schon bis 64 000 Schritte schlechter.

## Wo die Annahmen enden

- Die Formel für σ\* setzt eine lineare Strecke, eine lineare und stabile Regel, eine Stellgröße ohne Grenze, quadratische Kosten und eine vom Zustand unabhängige Streuung voraus.
- τ ist von Hand gewählt. Eine automatische Anpassung von τ ist hier nicht gemessen; sie wäre ein anderer Weg, σ einzustellen (Überlegung).
- Gelernt wird nur auf zwei kleinen linearen Strecken und mit REINFORCE; über neuronale Netze, DDPG, TD3 oder SAC sagt die Demo nichts.
- Die Gitterrechnung mit Würfeln gibt es nur für die Strecke mit einer Zahl.
- J/J\* an der Grenze ist ein Verhältnis zur simulierten Gitterregel (mit denselben Würfen).

## Messung

- Zufallsquelle: SplitMix64 mit Zufalls-Seed; Einstellungen (Schrittweite, in Experiment 2 und an der Grenze auch die Lernrate für σ) auf Zufalls-Seed 500 gewählt, gemessen auf Zufalls-Seed 1000; instabile Läufe zählen als unendlich. In Experiment 3 ist die Lernrate für σ fest 0,1.
- Lernläufe und Gitterrechnung sind vorgerechnet (`ebo_tabelle.json`, `python tools/ebo_erzeugen.py`, gut zwei Stunden auf einem Kern; Prüfen mit `--check`). Die App rechnet nur die Formeln live.
- Der Schätzer benutzt die ungeklemmte Aktion. Sieht die Umgebung nur die geklemmte, ist dieser Umgang mit der Klemme nach Fujita und Maeda (2018, in Teilen gelesen) erwartungstreu (die Basislinie aus demselben Stapel verzerrt die Streuung trotzdem, siehe oben).

## Bewusst nicht enthalten

- Von Zustand abhängige Streuung, automatische Anpassung von τ, neuronale Netze.
- DDPG, TD3 und SAC als Verfahren; nur die Idee „Entropie im Ziel“ und die tanh-Stauchung.
- Lernen mit tanh an der Grenze (nur die Gitterrechnung).

## Abgrenzung

- `actor-critic-demo`: Kritiker und Politik; SAC ist dort ausgeschlossen.
- `monte-carlo-gradient-demo`: die Schätzer für Gradienten, darunter das Rauschen mit 1/σ.
- `policy-gradient-demo`: Politikgradient für eine Auswahl aus wenigen Aktionen, nicht die Streuung einer Zahl als Aktion.
- `cma-es-demo`: Suche mit sich anpassender Streuung bei einer Standortwahl, nicht die Streuung einer Aktion.
- In der Reihe: „Die Zahl direkt lernen“ führt die Gauß-Politik ein, „Die Regel nutzt den Kritiker aus“ die Lage, in der die Regel die Fehler eines Kritikers ausnutzt.

## Literatur

- T. Haarnoja, A. Zhou, P. Abbeel, S. Levine: *Soft Actor-Critic*, 2018, arXiv 1801.01290 (in Teilen gelesen): Entropie im Ziel, tanh-Stauchung.
- H. Wang, T. Zariphopoulou, X. Y. Zhou: *Reinforcement Learning in Continuous Time and Space*, JMLR 21, 2020 (in Teilen gelesen): im linear-quadratischen Fall in stetiger Zeit mit Diskont hängt der beste Mittelwert nicht an der Temperatur, die Varianz ist linear in ihr. Hier: diskrete Zeit und mittlere Kosten, eigene Herleitung.
- Z. Ahmed, N. Le Roux, M. Norouzi, D. Schuurmans: *Understanding the Impact of Entropy on Policy Optimization*, 2019, arXiv 1811.11214 (in Teilen gelesen): Entropie kann die Landschaft bei Aufgaben mit mehreren Optima glätten; ohne Stellgrenze sind die linear-quadratischen Strecken hier keine solche Aufgabe.
- Y. Fujita, S. Maeda: *Clipped Action Policy Gradient*, 2018, arXiv 1802.07564 (in Teilen gelesen).
- R. J. Williams: *Simple statistical gradient-following algorithms for connectionist reinforcement learning*, Machine Learning 8, 1992 (in Teilen gelesen). „REINFORCE“ steht hier für ein Verfahren in Anlehnung an Williams (1992, Machine Learning 8, 229–256, Abschnitte 4 bis 6), nicht für dessen Verfahren unverändert: Die Demo verrechnet je Schritt die Restkosten der Episode (in der Arbeit: eine Bewertung am Episodenende, den Fall je Schritt deutet sie nur an) und schätzt die Basislinie aus demselben Stapel (dort darf die Basislinie nicht von den Ausgaben der Politik abhängen). Auch natürliche, normierte oder gekappte Schritte gehen über ihre Form hinaus (dort hängt die Schrittweite höchstens von den Gewichten und der Zeit ab). Die Sätze der Arbeit nimmt die Demo deshalb nicht in Anspruch. Der Entropiebonus kommt hier hinzu.
- R. S. Sutton, A. G. Barto: *Reinforcement Learning*, 2. Aufl., 2018, Abschnitt 13.7 (in Teilen gelesen): Gauß-Politik für stetige Aktionen.

## Tests

190 Tests (`pytest tests`).

- **Orakel (anderer Rechenweg):** Handbeispiel in Brüchen, σ\* gegen numerisches Minimieren von J − τ·H (auch die Formel für 20 Schritte gegen eine fortgeschriebene Erwartung), das Minimum in einer Würfelsimulation, die Gitterrechnung gegen Nachsimulation und feineres Gitter, die Entropie der gestauchten Aktion gegen eine Quadratur der Dichte, ein Lernschritt des Lerners gegen die nachgebaute Basislinie.
- **Verdikte, Presets, Layout, AppTest:** jede Kategorie an ihren Schwellen, jedes Preset, jeder Regler an jedem Wert, Permalink, PDF.
- **Zahlen:** Die Ergebniszahlen dieser README werden nachgerechnet oder gegen die vorgerechnete Tabelle geprüft, sofern nichts anderes dabeisteht (Laufzeiten nicht). Die Tests rechnen die Tabelle nur in Teilen neu, `python tools/ebo_erzeugen.py --check` vollständig.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `ebo_welt.py`, `ebo_verfahren.py`, `ebo_rng.py` | Strecken, REINFORCE, SplitMix64 (Kopien aus dem gemeinsamen Messkern der Reihe) |
| `ebo_formel.py` | σ\*, Zielfunktion, Kurven |
| `ebo_grenze.py` | Gitterrechnung mit Klemme und tanh |
| `ebo_basis.py` | Basislinie nachgebaut, Faktor c |
| `ebo_messung.py`, `tools/ebo_erzeugen.py` | Messreihen und Erzeuger |
| `ebo_tabelle.py`, `ebo_tabelle.json` | vorgerechnete Zahlen |
| `ebo_evaluation.py` | Verdikte und Formate |
| `ebo_constants.py`, `ebo_presets.py`, `ebo_layout.py`, `ebo_visualization.py`, `ebo_pdf_export.py` | Regler, Presets, Kopf, Diagramme, PDF |
| `modul_frisch.py` | lädt geänderte Hilfsmodule nach einem Update neu |
| `tests/` | Kern, Handwerte, Orakel, Verdikte, Presets, Layout, AppTest, Zahlen der README |

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py --server.port 12808
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy, SciPy und fpdf2.

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
