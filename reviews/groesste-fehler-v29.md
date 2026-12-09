# Größte Fehler des Agenten (Lernlauf v29 + Beispielspiele v42–v44)

- **Daten**: `runs/gga-learn-29` (60 Versuche = 20 Spiele × 3 × 2 min; `learn.json` mit F77-Diagnose, `events.jsonl`,
  `replies.txt`, `templates*.json`), dazu `runs/latest` = v44 mit Videos der 4 Beispielspiele.
- **Videos**: Der Lernlauf hat keine Videos. Mit Video belegt ist nur off_line (v44, Bilder bei 100 s und 186 s).
  Alles andere beruht auf Messwerten, Ereignissen und Modellantworten und ist so markiert.
- **Vergleich mit v27**: Die Daten von v27 liegen hier nicht vor, denn `k.fetch(27, k.LEARN)` liefert die Ausgabe von v29.
  Die v27-Zahlen stammen aus dem Bericht der Bau-Session oder aus dem WORKGRAPH.

## 0. Vorab: zwei Messfehler, die den Schluss verfälschen

| | Befund | Beleg | Folge |
|---|---|---|---|
| M1 | Der Lern-Score sättigt bei 1,0. | 31 von 60 Versuchen stehen auf 1,0, verteilt auf 13 Spiele, darunter petty mit Rohwert 1 und blast mit 5. | Das Mittel von 0,793 kommt zum großen Teil aus gesättigten Spielen. Fortschritt und Rückschritt sind dort unsichtbar. |
| M2 | **off_line: Das Modell liest die angezeigte Zahl, gewertet wird aber ein etwa zehnmal größerer Zähler.** | Im selben Versuch: Spielzähler 829 / 363 / 976 (normiert 1,0), Modell-Lesung 58 / 36 / 94. Video v44 bei 186 s: Anzeige „43“. | Die v44-Schätzung für off_line (0,06–0,11) ist zu niedrig. Meine Baustelle 4 in `baustellen-v44.md` war überbewertet. |

## 1. Die größten Fehler, nach Wirkung auf den Score

| # | Fehler (einfach gesagt) | Spiele | Belege | Wirkung | Sicherheit | Richtung (1 Zeile) |
|---|---|---|---|---|---|---|
| 1 | **„Läuft“ wird geglaubt, ohne es nachzuprüfen.** Sagt der Spieler `State: playing`, hört der Start-Helfer sofort auf, auch wenn sich nichts bewegt. | falling_down (alle 3 Versuche) | Der Spieler meldet bei 0,2 s „Progress: 0, State: playing“. Bei 1,4 s steht „the player sees play: the start helper stops“ (`autopilot.py:969–972`). Danach bleibt der Spielzähler 120 s lang auf 0, in allen 3 Versuchen. Der Schreiber notiert bei 43,4 s „resulting in a static screen“, die Controller finden 5× „den Helden nicht“. Zum Vergleich v27 (F58): Das Menü wurde erst bei 43,6 / 55,6 s verlassen, danach gab es Punkte (laut Bau-Session 0,76). | ein ganzes Spiel auf 0 (−0,04 im Mittel über 20 Spiele) | mittel: kein Video, der Schluss stützt sich auf Zähler 0 und „static screen“ | „playing“ erst gelten lassen, wenn Bild oder Zahl sich ändern |
| 2 | **Game Over wird nicht beendet.** Der Prüfer sieht „Game Over“ auf dem Bild und behält den Controller trotzdem. | hyperspace Versuch 1; weniger stark auch off_line und blast | hyperspace 1: Das Leben endet bei 26 s, danach kommt kein neues Leben mehr (1 Leben in 120 s). Der Prüfer sagt 6× KEEP mit „Game Over screen visible“ (24,4 / 26,0 / 47,0 / 77,0 s …). Rohwert 7 = Leerlaufwert, also normiert 0. Vom Tod bis zum nächsten Controller vergehen 9,4–11,4 s (hyperspace 1 und 3, off_line 2). | hyperspace 0 statt ~0,5; Zeitverlust nach jedem Tod | mittel–hoch bei hyperspace (Prüfer-Text), sonst **unsicher** | „Game Over“ im Prüfer-Text als Neustart-Signal nehmen |
| 3 | **Der Prüfer widerspricht sich.** Das Urteil lautet KEEP, die eigene Begründung sagt „stuck / failing / stationary“. | goblin_tower, falling_down, petty, sopwith, dodge, hyperspace | 45–66 von 492 KEEP-Urteilen; je nach Suchmuster, darum zwei Zahlen. goblin 2: bei 45,2 s KEEP („stuck in a loop on the starting platform“), bei 105,6 s KEEP („completely stuck“). goblin 2 und 3 stehen 90 / 96 s still. | kaputte Controller laufen je Urteil 10 s länger; bei goblin unsichtbar, weil gesättigt (M1) | hoch für den Widerspruch, mittel für die Wirkung | das Urteil aus der Begründung ableiten (erst begründen, dann urteilen) |
| 4 | **Ab Versuch 2 startet das Spiel später.** Die Vorlage (Seed-Controller) startet, bevor das Spiel läuft, und hängt dann im Menü. | 15 von 40 späteren Versuchen, z. B. pulse, blast, terraform, lazer_car, off_line, super_section, goblin | Erster Spielzug: Versuch 1 im Median 4 s, Versuche 2–3 im Median 16 s. 15 Versuche beginnen erst nach mehr als 20 s. pulse 2: Seed bei 12,0 s, dann „menu unchanged“ bis 23,4 s. goblin 2: Seed bei 1,2 s, bei 22,6 s „controller stood on a menu for 2 checks and was stopped“. Insgesamt sind 11 % der Spielzeit (763 von 7 200 s) Wartezeit vor dem ersten Zug. | ~10 s je späterem Versuch (~8 % Spielzeit) | hoch für die Zahlen; warum genau 12,0 s gewartet wird, ist **unsicher** | Vorlage erst nach bestätigtem Spielbeginn starten |
| 5 | **Steuerung wird erfunden, obwohl die Notiz sie richtig kennt.** | sopwith_back; falling_down möglich | sopwith: Die Notiz nennt „Left and Right arrows rotate the plane, Down flips it, A speeds up“. Der Auftrag an den Schreiber lautet aber „press ArrowUp when nose points down, ArrowDown when nose points up“. Der Prüfer schreibt 33–112 s lang „crashing into the ground“, die beste Lesung ist −800, Rohwert 0/0/0. falling_down: Steuerung per Maus angenommen, ob sie stimmt, ist **unsicher**. | sopwith 0 in allen Versuchen | mittel–hoch bei sopwith (Notiz und Auftrag widersprechen sich belegbar) | den Schreiber-Auftrag gegen die Controls-Zeile der Notiz prüfen |
| 6 | **Lektionen helfen nicht.** Nach der ersten Lektion ist das nächste Leben genauso oft kürzer wie länger. | far, hyperspace, captain, lovely, off_line (kürzer); sopwith, super, lazer, blast (länger) | Lebensdauer vor und nach der ersten Lektion: far 126→62 s, hyperspace 66→23, captain 55→34, lovely 47→26, off_line 61→7,5; aber sopwith 33→62, super 47→66. Kürzer in 8, länger in 7 von 15 Versuchen mit mindestens 2 Leben. In v44 wiederholte asteroid dieselbe Lektion dreimal. | mittel, betrifft alle Spiele mit mehreren Leben | mittel (wenige Leben je Versuch) | prüfen, ob die Lektion den nächsten Controller überhaupt ändert |
| 7 | **Denk- und Klickspiele kommen kaum voran.** | petty (1 Region), glitched (1–3), terraform (0,4) | Stillstand („frozen“) 81–107 s von 120 s; glitched 13–15 langsame Züge. Bekannt aus F23 (petty: Schieberegler per Ziehen greifen nicht) und F59 (terraform: Restart führt ins Menü). | 3 Spiele unter 0,5 | mittel | ausführlich erst nach 1–4 |

Klein und ohne Rang: 7 Antwortfehler (WRITE/KEEP mitten in einer Befehlskette), 4 Controller-Abstürze, 55 verworfene
Spieler-Antworten. Keine Aktion wurde vom Spiel abgelehnt.

## 2. Rückschritte und sopwith_back: die Ursachen

| Spiel | Ergebnis v29 | Ursache | Beleg | Sicherheit |
|---|---|---|---|---|
| falling_down | 0 / 0 / 0 | **Fehler 1**: Das Spiel ist sehr wahrscheinlich nie gestartet. Der Start-Helfer hörte nach 1,4 s auf, weil der Spieler „playing“ meldete. | Zähler 0 über 360 s; „static screen“; die Controller suchen 120 s lang einen Helden. In v27 lief der Start-Helfer bis 43,6 / 55,6 s, danach gab es Punkte. | mittel (kein Video) |
| captain_katamov | 0,41 / 0,41 / 0,38 (Rohwert 1 300 / 1 300 / 1 200) | **Wahrscheinlich kein Rückschritt, sondern Rauschen.** Frühere Läufe: v18 3 100 (das war 0,97), v19 100, v20 1 100, v21 2 000, v22 1 100 / 1 300, v23 1 300 / 1 100. Der Agent-Fehler darin: Die Controller erkennen die infizierten Knoten nicht (Prüfer bei 26,8 s), und in Versuch 2 erwischt der Virus den Helden bei 55 und 89 s. | WORKGRAPH (Läufe v18–v23); `events.jsonl` | mittel. Ob v27 wirklich 0,97 hatte, kann ich ohne die v27-Daten nicht prüfen. |
| hyperspace | 0 / 0,44 / 0,56 | Versuch 1: **Fehler 2**, 94 s auf dem Game-Over-Bild. Versuche 2 und 3: kurze zweite Leben (66→23 s, 83→0,4 s) und 9,8 s Pause bis zum nächsten Controller. | Prüfer-KEEP mit „Game Over screen visible“; F77 „4 lives“ | mittel–hoch für Versuch 1 |
| sopwith_back | 0 / 0 / 0 | **Fehler 5**: falsche Steuerung (ArrowUp/Down statt Left/Right drehen), das Flugzeug stürzt immer wieder ab. Dazu ein Formatfehler („press A WRITE: …“ bei 10,2 s). Die Vorlage wurde richtig verworfen. | Notiz gegen Schreiber-Auftrag; Prüfer „crashing into the ground“ bei 33 / 42 / 65 / 89 s | mittel–hoch |

## 3. Gemeinsame Ursachen (die wertvollsten Fixes)

| | Gemeinsame Ursache | Fehler | Spiele | Warum am wertvollsten |
|---|---|---|---|---|
| G1 | **Behauptungen werden übernommen statt am Bild gemessen**: „playing“, „KEEP“, Seed „läuft“. | 1, 2, 3, 4 | falling_down, hyperspace, goblin, pulse, blast, terraform, lazer, off_line, super_section … | Trifft Start, Tod und Prüfung in fast allen Spielen. Der Agent misst Bildänderungen schon („menu unchanged“, „static screen“), nutzt sie aber nicht als Gegenprobe. |
| G2 | **Übergänge (Start, Game Over, Neustart) kosten Zeit oder bleiben hängen.** | 2, 4 | 15 spätere Versuche, hyperspace, off_line | 11 % der Spielzeit vor dem ersten Zug, dazu 3–11 s nach jedem Tod. |
| G3 | **Wissen kommt nicht beim Controller an**: Steuerung aus der Notiz, Lektionen. | 5, 6 | sopwith, falling_down (**unsicher**), alle Spiele mit mehreren Leben | Die Notiz ist oft richtig, der Auftrag an den Schreiber weicht davon ab. |

**Prüfung des Kurzberichts der Bau-Session**

| Aussage | Einschätzung |
|---|---|
| falling_down ist ein echter Rückschritt | ja, Ursache Fehler 1 |
| captain_katamov 0,97 → 0,41 | eher Rauschen (siehe Tabelle 2) |
| hyperspace 1,0 → 0,56 | Versuch 1 erklärt Fehler 2 |
| Mittel 0,793 | wenig aussagekräftig wegen M1 |
| off_line „wird getroffen“ | stimmt im Video, aber der Score ist nach M2 viel besser als in v44 geschätzt |
