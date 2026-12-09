# Richter-Rolle (F78): Prüfung von Lauf v30 und der vier Vorschläge

**Daten.** gga-learn v30 (Phase J): 12 Läufe à ~30 s (6 Spiele × 2), alle 604 Dateien seitenweise geholt. Ausgewertet:
- `learn.json` mit 562 Urteilen und Messwerten
- `events.jsonl`
- Richterbilder (gespeichert in 320×200)
- Videos falling_down 7, hyperspace 2
- `serve.log`
- den Laufcode `runs/gga-learn-30/autopilot.py` (`_judge_tick`, `_measure_agrees`)

**Grenzen.** Nur 6 Spiele, 30 s je Lauf. Wie der Richter mit Neustarts nach dem Tod umgeht, ist kaum geprüft.

## Kurzfassung

| Frage | Antwort |
|---|---|
| Ist die Rolle der richtige Weg? | **Ja, behalten.** Zentral, billig (134 ms je Aufruf), in 4 von 6 Fällen richtig, Widersprüche werden protokolliert. |
| Wo liegt das eigentliche Problem? | **Bei den Messwerten, nicht beim Richter.** Der Zähler war in keinem der 562 Urteile ein Beleg. „Antwort auf Eingabe“ wird zu früh gemessen. Der Abstand zum Startbild trennt ein wartendes Bild mit Hintergrund-Animation nicht von einem laufenden Spiel mit kleinen Figuren. |
| Vorschlag 1 (Eigenbewegung) | **Verwerfen** als globale Sperre: Nachgerechnet würden pulse und hyperspace nie „läuft“ (beide laufen). Die Idee steckt in E2 (lokal und verzögert). |
| Vorschlag 2 (kein Wechsel nur wegen p) | **Abändern**: nicht beim Eintritt sperren, sondern „läuft“ muss sich in einer Probezeit belegen (E4). Sonst wird glitched um 7,6–15 s verzögert oder nie bestätigt. |
| Vorschlag 3 (Hysterese) | **Ja, als Glättung über 3 Blicke** (E3): hyperspace 7 → 3 Wechsel, sonst 0,4–1,4 s später. |
| Vorschlag 4 (Dauer erfassen) | **Ja.** Aus `serve.log` geschätzt: Median 134 ms, p90 257 ms. |

## 1. Was die Daten zeigen

**a) Der Zähler funktioniert als Beleg nicht.** In allen 562 Urteilen ist `counter` = false, auch bei goblin mit Rohwert
110 / 240. Ursache im Code: `counter` stützt sich auf `memory['numbers']`, also auf Zahlen, die das Modell vorliest. Die kommen
nur mit Spieler-Antworten und ändern sich selten. Bei falling_down zeigt das Video „POINTS: 0“ unten links (Lauf 7 bei
36 s Videozeit), bei 30 s „POINTS: 33“. Ein Zähler aus den Pixeln wäre hier der eindeutige Beleg gewesen.

**b) Der Blick nach einer Eingabe kommt zu früh.** `_judge_tick` fragt beim ersten Schritt nach der Eingabe. Dadurch
sieht er die Antwort des Spiels oft noch nicht.

| Lauf | Änderung nach Eingabe (Median) | Änderung ohne Eingabe (Median) |
|---|---|---|
| goblin 4 / 10 (läuft sicher) | 0,000 / 0,002 | 0,040 / 0,038 |
| pulse 5 / 11 (läuft laut Bau-Session) | 0,000 / 0,001 | 0,025 / 0,007 |
| falling_down 1 / 7 (wartet) | 0,005 / 0,007 | 0,015 / 0,015 |

Nach einer Eingabe ist die gemessene Änderung also auch in **laufenden** Spielen kleiner als ohne Eingabe. Dass der
frühe Blick die Ursache ist, folgt aus dem Code und ist wahrscheinlich, aber **unsicher**.

**c) Der Abstand zum Startbild trennt nicht.**

| Situation | Abstand zum Startbild |
|---|---|
| falling_down, wartend (Blasen bewegen sich) | 0,02–0,09 |
| hyperspace, läuft (kleine Punkte) | 0,033 |
| pulse, läuft | 0,044–0,057 |
| glitched, läuft (Puzzle) | 0,0–0,08 |

Die Schwellen START_MATCH 0,03 und START_LEFT 0,10 liegen mitten in diesen Bereichen. Bei Spielen ohne Menü
(glitched, hyperspace) ist das „Startbild“ schon das Spielbild.

**d) falling_down: Das Modell ist sich sicher und liegt falsch.** Es sagt mit p 0,96–1,00 „playing“. Auf den Richterbildern
und im Video steht das Ausgangsbild mit Plattformen an derselben Stelle, und nur die Blasen bewegen sich. Der Held ist ein
winziger weißer Punkt (Video Lauf 7 bei 30 s), bei 512 px kaum sichtbar. Ein besseres Modell-Urteil ist hier nicht zu
erwarten, der Beleg muss aus der Messung kommen. Ein Hinweis liegt schon vor: In Lauf 7 meldet die Totpunkt-Prüfung 7×
„the input at 460 600 … nothing change after it“. Die meldet sonst in keinem Lauf.

**e) hyperspace: Game Over mit Animation.** Ab 17,6 s steht „GAME OVER“ und ein blinkendes „GO“ auf dem Bild
(Richterbilder 17,6–22,6 s), ab 23,0 s läuft ein neues Spiel. Dazwischen urteilt der Richter 6× game_over und 5× playing.

| Urteil | p |
|---|---|
| playing (falsch) | 0,41–0,62 |
| game_over (richtig) | 0,55–0,90 |

Die Wechsel zurück auf „playing“ erlaubte `answered` (Eingabe + Änderung ≥ 0,005), weil sich das Overlay ohnehin
bewegt. Der Abstand zum Game-Over-Bild (0,008–0,03) trennt wegen des Blinkens ebenfalls nicht.

**f) Kosten.** 34–66 Aufrufe je ~30 s, also 1,1–2,2 je Sekunde, meist nach Eingaben. Im `serve.log` gibt es 528 Anfragen
mit 750–1 000 Tokens und 1 Ausgabetoken: Median 134 ms, p90 257 ms, Cache 64 Tokens. Das belegt etwa 15–30 % eines der 4
Plätze. Die Zuordnung dieser Anfragen zum Richter ist aus der Länge geschlossen und **unsicher**.

## 2. Die vier Vorschläge, nachgerechnet

| # | Vorschlag | Nachgerechnet auf 12 Läufen | Wirkung auf die 6 Fälle | Risiko | Urteil |
|---|---|---|---|---|---|
| 1 | „answered“ = Änderung nach Eingabe deutlich über der Eigenbewegung | Ohne Ruhe-Grundlinie ändert sich nichts: Die Eingaben kommen ab 0,2 s, eine Grundlinie fehlt. Mit Grundlinie (≥ 2 Blicke ohne Eingabe; k = 2 oder 3, Marge 0,01 oder 0,02): falling_down wird richtig nie „läuft“. Aber **pulse 5/11 und hyperspace 2/8 werden nie „läuft“**, glitched erst nach 7,6–15 s oder nie. falling_down 7 wird nach dem echten Spielstart nicht erkannt. | 2 richtig dazu, 3 neu falsch | hoch: Echtzeitspiele mit kleinen Figuren und Puzzles | **verwerfen** als globale Sperre |
| 2 | Wechsel auf „playing“ nur mit Beleg | Belege gibt es heute praktisch nur über den Startbild-Abstand ≥ 0,10 (goblin, sopwith), weil der Zähler nie greift. | pulse, hyperspace, glitched hängen fest | hoch, solange E1/E2 fehlen | **abändern** zu E4 |
| 3 | Hysterese | Als Glättung (Summe der p über die letzten 3 Blicke, Wechsel erst beim 2. gleichen Ergebnis): hyperspace 2 hat 7 → 3 Wechsel, Game Over von 18,8 bis 21,2 s (das echte Ende des Game-Over-Bilds liegt bei ~22,6 s). sopwith 8 → 5. Die anderen wechseln 0,4–1,4 s später. | hyperspace besser, nicht gelöst | gering | **ja** (E3) |
| 4 | Dauer je Aufruf erfassen | aus `serve.log` geschätzt (siehe 1f) | – | keins | **ja** |

## 3. Meine Vorschläge (E1–E6)

| # | Vorschlag | Konkret | Warum (Beleg) | Wirkung auf die 6 Fälle | Risiko | Kosten |
|---|---|---|---|---|---|---|
| E1 | **Zähler aus Pixeln** statt aus vorgelesenen Zahlen | Pixeländerung im `Progress display`-Kasten der Notiz (z. B. falling_down 300,850,400,880), seit dem letzten Blick > NOVEL_PIXEL auf > 2 % der Kastenfläche | Heute nie wahr (0 von 562). Das Video zeigt „POINTS: 0“ und später „POINTS: 33“. | falling_down: bleibt bei 0, also kein Beleg für „läuft“. goblin und hyperspace (Zahlen ändern sich): Beleg. | Kasten falsch (v43 blarglike), Uhren und Timer zählen auch im Menü | keine Modellkosten |
| E2 | **Antwort auf Eingabe verzögert und lokal messen** | Bild 0,6–1,0 s nach der Eingabe gegen das Bild direkt davor, im Fenster um den Klickpunkt bzw. um das gefundene „Selbst“; davon die Eigenbewegung ohne Eingabe im gleichen Zeitraum abziehen. Die Totpunkt-Prüfung macht das schon für Klicks. | 1b: Der frühe Blick sieht die Antwort nicht. falling_down 7: 7 Totpunkt-Meldungen, sonst keine. | falling_down: Klick unbeantwortet = Gegenbeleg. glitched: Kachel bewegt sich lokal = Beleg (Änderung nach Eingabe bis 0,045). | Tasten ohne bekanntes Selbst: keine Ortsangabe, darum dort nur global (**unsicher**) | gering |
| E3 | **Glätten** statt Einzelurteil | Summe der p je Zustand über die letzten 3 Blicke; Wechsel beim 2. gleichen Ergebnis | hyperspace 7 → 3 Wechsel (nachgerechnet) | hyperspace besser; Rest 0,4–1,4 s später | Zustandswechsel kommen später | keine |
| E4 | **Probezeit für „läuft“** statt Sperre beim Eintritt | Das Modell darf „playing“ setzen (schnell, wie heute). Innerhalb von 10–15 s muss ein Beleg kommen: E1-Zähler, E2-Antwort oder Startbild-Abstand ≥ 0,10. Sonst Rückfall auf „unclear“, und der Start-Helfer arbeitet weiter. | falling_down galt ohne Beleg als „läuft“: v29 3 × 120 s, v30 Lauf 1 die ganzen 30 s. Eine Sperre beim Eintritt bremst die echten Spiele (Tabelle 2). | falling_down richtig (nach ~15 s); pulse, hyperspace, glitched, goblin, sopwith bleiben richtig, **falls** E1/E2 bei ihnen greifen (**unsicher**, mit v30-Daten nicht nachrechenbar) | Ein laufendes Spiel ohne Punkte und ohne sichtbare Antwort (pulse in 30 s: Rohwert 0) fällt zurück, und der Start-Helfer drückt mitten im Spiel. Darum zuerst E5. | gering |
| E5 | **Erst protokollieren, dann handeln** | E1/E2/E4 einen Lauf lang nur berechnen und loggen („würde zurückfallen bei X s“), ohne zu handeln | Die Schwellen lassen sich aus v30 nicht ableiten, weil Zähler-Pixel und lokale Antwort nicht gemessen wurden. | – | keins | ein Lauf |
| E6 | **Takt** | nach einer Eingabe erst 0,6 s später fragen; höchstens 1 Anfrage je Sekunde | 1,1–2,2 Aufrufe/s heute, die frühen bringen laut 1b wenig | – | Game Over wird bis zu ~1 s später erkannt | spart geschätzt ~30–50 % der Aufrufe (**unsicher**) |

**Reihenfolge:** E1, E2 und E3 bauen, dazu E6 und Vorschlag 4. E4 bei einem Lauf zunächst nur protokollieren (E5), erst
danach scharf schalten.

**Zur Form der Rolle:** Takt (mit E6), Bilder und Zentralisierung passen. Der Richter muss aber Messung und Modell
gewichten, statt die Messung nur als Bremse einzusetzen. Das Modell ist schnell und fast immer richtig, die Messung sichert
die seltenen, sicher vorgetragenen Fehlurteile ab (falling_down).
