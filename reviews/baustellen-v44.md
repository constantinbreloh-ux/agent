# Baustellen nach Lauf v44 (Stand F76)

Grundlage: `runs/44` (`sheet.json`, Events), WORKGRAPH F58, F73 und F76, die Videoauswertung der Bau-Session.
Keine Lösungen, nur eine Zeile Richtung. Unsicheres ist als **unsicher** markiert.

## Teil 1: Wozu der Cache da war

Bei jedem Zug schickt der Spieler etwa **3 500 Tokens** an das Modell: Regeln (System-Prompt, ~1 000), Spielnotiz und
Verlauf, dazu den Screenshot (~360). Bevor das Modell antworten kann, muss der Server alle diese Tokens einlesen
(„Prefill“, gemessen 87 ms je 1 000 Tokens). Der größte Teil davon ist **derselbe Text wie beim vorigen Zug**.

**Das Ziel:** Der Server merkt sich den schon eingelesenen, gleichen Anfang und liest nur den neuen Teil (neues Bild,
letzte Zeilen). Dann antwortet der Spieler schneller und reagiert in Echtzeitspielen (off_line, asteroid) früher.

| | Tokens aus dem Cache | Ersparnis je Zug |
|---|---|---|
| Ideal (alles außer Bild und letzter Zeile) | ~3 000 von 3 500 | ~0,15 s von ~0,7–1,0 s |
| v43 (vorher) | 768–1 280 | – |
| v44 (64 Plätze + Primer) | 1 088–1 664 | +20–30 ms |

**Warum nicht mehr:** Der Text vor dem Bild ist in 62–95 % der Züge gleich, der Server nutzt ihn trotzdem nicht. Das
Modell ist ein Hybrid (Mamba-Schichten). Diese können nur an gespeicherten Zwischenständen weiterrechnen, und SGLang
speichert offenbar keinen Zwischenstand an der Stelle, wo das Bild beginnt (**unsicher**). Mit Einstellungen ist
hier kaum noch etwas zu holen. Die Baustelle ist damit geschlossen (siehe Punkt 10).

## Teil 2: Offene Baustellen, nach Einfluss auf den Score

Der Score je Spiel ist „gelesener Wert ÷ Referenz“ (0–1). Die Referenzen habe ich aus der Schätzung zurückgerechnet:
asteroid ~5 750 $, off_line ~780, cavebots 600 s, blarglike ~2 000 (**unsicher**, weil die Schätzung auf 0,001 gerundet ist).

| # | Baustelle (einfach gesagt) | Beleg | Einfluss auf den Score | Aufwand | Sicherheit | Richtung (1 Zeile) |
|---|---|---|---|---|---|---|
| 1 | **Nur 4 Spiele getestet.** Gewertet wird auf unbekannten Spielen. Seit v40 laufen nur asteroid, blarglike, cavebots, off_line. | Letzter breiter Lauf v27 (20 Spiele, F58): super_section und terraform kamen nicht ins Spiel, sopwith 0, glitched niedrig. Die Änderungen F59–F75 sind auf keinem anderen Spiel geprüft. | **groß, Höhe unbekannt**: Ein Startfehler kostet ein ganzes Spiel. | 1 breiter Lauf (Kontingent), Auswertung | mittel: dass es ungeprüft ist, steht fest; ob etwas kaputt ist, ist **unsicher** | ein breiter Lauf vor weiteren Spielweise-Arbeiten |
| 2 | **Messung zu dünn.** Ein Versuch je Spiel und Runde, dadurch sind Unterschiede Zufall. | off_line default 0,111 / primer 0,059 und cavebots 0,361 / 0,496 bei fast gleichem Code; die Bau-Session wertet beides als Rauschen. | indirekt groß: Man kann nicht sehen, ob ein Fix hilft. | mehr Versuche = mehr Kontingent | hoch | 2–3 Versuche je Spiel oder Rundenvergleich auf demselben Spiel |
| 3 | **blarglike kommt nicht voran.** Etage 2, Score 2. Nährstoffe werden nicht gesammelt, der Spieler bleibt an Wänden hängen. | Score 2 ≈ 0,001. 72 % der Zeit ohne Aktion, 68 s „eingefroren“, erster Zug 17 s nach dem Bildwechsel. 83 Spieler-Aufrufe zu je 1,5 s in 300 s. Etage 2 nach 52–53 s, Etage 3 nie. Batterie leer bei 140 s. Lektion: „stuck in a wall“. | groß für dieses Spiel (Abstand ~1,0) | mittel–groß | mittel. Ob die Batterie mit der Zeit oder mit den Zügen sinkt, ist **unsicher**. | Weg zum Ziel planen statt Zug für Zug raten |
| 4 | **off_line: Leben zu kurz.** Der Agent bleibt unten auf der Linie und wird von Orange getroffen. | 31 bzw. 43 Leben, je 2–15 s. Score 46–87 bei Referenz ~780. Controller stoppen bei jedem Tod (42× „start screen shows again“, 10,6 Stopps/min). In primer werden 25 % der Spieler-Antworten verworfen. | mittel–groß (0,06–0,11, Luft bis 1) | mittel | hoch für die Zahlen, Ursache **unsicher** (Reaktionszeit oder falsche Strategie) | Controller über den Neustart hinweg weiterlaufen lassen; Ausweichen im Code statt per Modell |
| 5 | **Aus Leben wird kaum gelernt.** Die Lektion nach einem Tod wiederholt sich, das Verhalten ändert sich wenig. | off_line: 31 Lektionen, davon 12 verschieden, fast alle „stay on the green line“. Die Lebensdauer steigt nur von Ø 6,9 auf 10,4 s (default) bzw. 4,7 auf 6,2 s (primer), jeweils erste gegen zweite Hälfte. asteroid: „dodge asteroids“ dreimal, danach „previous advice failed“. | mittel, wirkt auf alle Spiele mit vielen Leben | mittel | mittel: die Wiederholung ist belegt; ob die Lektion beim Controller ankommt, ist **unsicher** | prüfen, ob die Lektion den nächsten Controller wirklich ändert |
| 6 | **asteroid: wenig Geld je Leben.** Controller schießen jetzt, sterben aber an Asteroiden. | 620 / 870 $ bei Referenz ~5 750 (0,11 / 0,15). Leben 70–155 s. Controller-Anteil 60–91 %, der Spieler nur 14–24 Aufrufe. Neue Ablehnungen: 11 / 4 („MouseLeft“ als Taste, `hold_keys` ohne Taste). | mittel | mittel | hoch für die Zahlen | Ausweichen und Zielen trennen; die übrigen Formatfehler reparieren (siehe 9) |
| 7 | **cavebots: Bauen klappt nicht.** Q wird hundertfach gedrückt, aber kein Generator bestätigt. | `q` 182× bzw. 644×. Stopp-Gründe: „could not confirm generator built“, „pressed Q many times“. Die Stufe „erster Generator“ erreicht nur primer, bei 146 s. In default fällt der Kern bei 219 s. Das Modell nennt „Energy“ als Messgröße. | mittel. Achtung: Im 300-s-Test ist bei Referenz 600 s höchstens 0,5 möglich, primer hat das fast erreicht. | mittel | hoch für die Zahlen; warum das Bauen scheitert (Mausposition beim Drücken), ist **unsicher** | ein Bild nach dem Bauen prüfen lassen |
| 8 | **Viel Rechenzeit verpufft.** Viele Jeff-Aufrufe, langsamer Schreiber, verworfene Antworten. | Jeff 789–1 260 Aufrufe je Spiel (0,2 s). Schreiber 6–12,6 s je Aufruf, ohne Cache. Spieler-Antworten verworfen: 17–29 % (asteroid, off_line primer). | klein–mittel: Echtzeitspiele reagieren später | klein–mittel | mittel. Wie viel davon den Score kostet, ist **unsicher**. | Jeff seltener, wenn ein Controller ohnehin läuft |
| 9 | **Rest-Formatfehler der Controller.** Das Modell schreibt Aktionen oft im falschen Format. | 243 / 1 031 Reparaturen in asteroid. 2 neue Ablehnungsformen (siehe 6), jede stoppt den Controller. | klein | klein | hoch | dieselbe Reparatur auch für diese zwei Formen |
| 10 | **Cache** (Teil 1): geschlossen | +200–300 Tokens, 20–30 ms je Zug | klein | – | mittel | nicht weiter verfolgen |

**Nebenbefunde (ohne Einfluss auf den Rang):** relook löste nie aus (v43). Der Analyst antwortet auf die
Kontrollprüfung manchmal nur mit XML (v43).

**Meine Empfehlung zur Reihenfolge:** zuerst 1 und 2 klären. Ohne breiten Lauf und ohne mehr Versuche ist jede
Spielweise-Arbeit an 3–7 nur auf 4 Spielen und im Rauschen messbar.
