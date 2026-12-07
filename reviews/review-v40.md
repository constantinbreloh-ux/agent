# Review v40 (Skill `review-run`)

- **Lauf**: gga-autopilot v40, Code = Commit `d0c7afa` (Plan 31 a–d; `runs/latest/autopilot.py` identisch).
  Danach kam `4159caa` (F63-Fix, im Lauf **nicht** enthalten, ungetestet).
- **Spiele**: 4 × 1 Spiel × 300 s. Geschätzter Score: asteroid_capitalist 0,09 · blarglike 0,001 ·
  cavebots 0,15 · off_line 0,1 · Mittel 0,085 (v39: 0,167).
- **Gesamte Spielzeit**: 1200 s. Codestellen beziehen sich auf den aktuellen Stand (`4159caa`).
- **Schleife**: 3 Runden (siehe unten), Schluss nach Runde 3 (kein neues belegtes Problem unter den Top 5).
- Videozeit liegt ca. 8–12 s hinter der Spielzeit (geeicht am „Defeat!“ von cavebots, 96 s Spiel ≈ 108 s Video).

## Übersicht

| Rang | Problem | Spiele | verlorene s | Beleg (Spiel, Zeit) | Codestelle | Sicherheit |
|---|---|---|---|---|---|---|
| 1 | Ergebnis-/Game-Over-Bildschirm wird nicht verlassen (falscher Klick, Wiederholung nur gewarnt, Hilfe zu spät, Ausgang nie gelernt, richtiger Klick vom Parser verworfen) | asteroid, cavebots | **≈ 218** (asteroid 29 + 121, cavebots 34 + 34) | asteroid 85,8–114,8 s und 179–300 s; cavebots 96,4–130,4 s und 223,2–257,4 s | `autopilot.py:1351`, `:1383`, `:1404`, `:526`, `:2066`; `qwen.py:387`, `:396`, `:486` | hoch |
| 2 | Gleiche erfolglose Strategie über viele Versuche, Lektionen ändern nichts | cavebots, off_line (asteroid ähnlich) | cavebots ≈ 230 s Spiel ohne Wirkung; off_line 33 Leben à 6–13 s | cavebots 30–223 s dieselbe Grabreihe y 240; off_line 54–300 s 754× ArrowUp | `qwen.py:860`, `autopilot.py:1259` | hoch (Verhalten), mittel (Ursache) |
| 3 | Fehlermeldungen im Spiel („can't dig here“, „Unreachable block“, „run into a wall“) zählen nicht als gescheiterter Zug | cavebots, blarglike | überlappt mit 2 (cavebots ≈ 190 s) | Video cavebots ≈ 85–97 s; blarglike 120 s | `autopilot.py:1351`, `:1435` | mittel |
| 4 | Denken im rundenbasierten Spiel läuft ins Token-Limit | blarglike | **144** (15 × 1700 Tokens) | blarglike 35, 67, 86, 98, 237–290 s | `qwen.py:914–916`, `:327`, `:329` | hoch |
| 5 | Nachfrage nach abgeschnittener Antwort, obwohl `trim_cut` sie gerettet hätte | cavebots, off_line | **53** (45 Nachfragen) | cavebots 35,0 s (48 Schritte nach Trim gültig) | `qwen.py:936` vs. `:943` | hoch |

---

## 1. Ergebnis-Bildschirm wird nicht verlassen (≈ 218 s, 18 % der Spielzeit)

**Belege**
- asteroid 85,8 s, Spieler: `ACTION: click 498 627 Play; wait 1500; REUSE #1` + `WHEN: … | REUSE #1` → 87,0 s
  „your last reply failed: no ACTION line“. Danach 40× `click 498 375 PLAY` (87,6–113,4 s), trotz der Meldung
  „went in 3 times on this screen and changed nothing“ (89,0 s). Der Menü-Helfer beginnt erst bei 95,8 s
  (Escape, Space, Enter, dann Klicks x 800, y 400, 425 …) und trifft bei 113,4 s (y 600) → 114,8 s
  „controller #1 plays again“.
- asteroid 179–300 s: Spieler 10× `click 498 375 PLAY`, dann Controller #2–#5 nacheinander; Prüfer sagt 6×
  „stuck on the menu screen“; `_menu_stuck` blieb aus, weil ein Controller lief.
- **Video** asteroid 95 s und 200 s: „Congratulations, you earned $490/$520“, PLAY-Knopf bei y ≈ 582–666
  (Raster 0–999); y 375 trifft den Text „$ 490“.
- cavebots 96,4–127,8 s: 26× `click 480 297 OK button`; **Video** ≈ 125 s: „Defeat! … Bots created 0, Tiles
  excavated 0“, OK bei y ≈ 610–710. Erst die erste Antwort mit `State: menu` (127,8 s) bekam C2: „PLAY button
  798,269 → 798,334“.
- cavebots 129,8 s: „game over already counted (play screen #0 gave way …)“: der Defeat-Bildschirm (Szene #0,
  33 s lang) galt als **Spielszene**; beim 2. Game Over (223,2 s) wurde daher kein gelernter Ausgang
  wiederholt, wieder 34 s bis C2 bei 254,2 s.
- Offline nachgestellt (Attrappe wie `test_agent.py`): `parse("ACTION: click 498 627 Play; wait 1500; REUSE #1")`
  → `{'reuse': 1}` (Klick still verloren); mit der WHEN-Zeile → ValueError „no ACTION line“.

**Codestellen (Ursachen)**
1. `qwen.py:957` (vor `4159caa`): C2-Menüzuschnitt nur bei `State: menu`, nicht bei `game_over`/`level_end`.
   **In `4159caa` behoben (ungetestet).**
2. `autopilot.py:1351`: `_repeat` (Wiederholung ablehnen) nur in langsamen Spielen; in Echtzeitspielen nur
   `_same_again` (`autopilot.py:1383–1392`), eine Warnung, die der Spieler ignoriert.
3. `autopilot.py:1404–1433` + `:526` (`START_YS` beginnt bei y 400, Schritt 25) + `MENU_STUCK_S = 10`: der
   Helfer braucht ~28 s bis zum Treffer und probiert nie zuerst Klicks, die in diesem Spiel schon einen
   Bildschirm verlassen haben. Unter einem Controller war er aus (**in `4159caa` behoben**).
4. `autopilot.py:2066–2069` mit `PLAY_S = 20` (`:122`): ein Menü, auf dem man ≥ 20 s hängt, gilt als
   Spielszene → sein Ausgang wird nie in `self.exits` gelernt. Gerade die Menüs, die Zeit kosten, lernt er nicht.
5. `qwen.py:387` (WHEN-Zeile hat Vorrang vor der ACTION-Zeile), `:396–399` (REUSE-Ersatz verwirft die Kette),
   `:486` (REUSE/WRITE in einer Kette = Fehler): ein richtiger Klick geht verloren.

**Gegenprüfung WORKGRAPH**: F63 (gleicher Befund), Fix `4159caa` deckt Ursachen 1 und 3 (nur „unter
Controller“) ab. Nicht abgedeckt: 2, 3 (Reihenfolge/Wartezeit), 4, 5. F57: die Helfer-Spalte verfehlte schon
damals Knöpfe. „Feedback That Backfires“ (2610.30205) steht bereits in `_repeat` – aber nur für langsame Spiele.

**Ansätze**
- **A1 Wiederholung auf Nicht-Spiel-Bildschirmen ablehnen** (alle Spieltempi): Ist der letzte State
  `menu/game_over/level_end` und derselbe Klick (gerundet) ging ohne Bildänderung schon 2× hinein, wird er
  abgelehnt und stattdessen der C2-Nachschlag oder der Helfer ausgeführt. *Wirkung*: asteroid/cavebots je
  ~20–25 s pro Ergebnis-Bildschirm. *Risiko*: Spiele, deren Knopf erst nach Verzögerung reagiert (dann
  2. Versuch nach Wartezeit erlauben).
- **A2 Ausgänge lernen und zuerst probieren**: Ein Bildschirm gilt nur als Spielszene, wenn dort ein Spieler
  `State: playing` sagte (statt „≥ 20 s“), und der Helfer probiert zuerst Klicks/Tasten, die in diesem Spiel
  schon einen Bildschirm verlassen haben (`start_exit`, `exits`), dann die Mittelspalte von y 500 aus nach
  außen; `MENU_STUCK_S` auf ~5 s, wenn ein Game Over gerade erkannt wurde. *Wirkung*: 2. Game Over in
  cavebots ~30 s, asteroid #2 ~110 s. *Risiko*: ein falsch gelernter Ausgang (Restart statt Weiter) –
  nur Aktionen speichern, nach denen der Bildschirm wirklich wechselte, inkl. Helfer-Aktionen.
- **A3 Parser: Befehle vor REUSE/KEEP/WRITE ausführen statt verwerfen**: `click …; REUSE #1` = erst die Kette
  spielen, dann REUSE; eine `WHEN: … | REUSE #n` wird als WHEN mit REUSE gespeichert. *Wirkung*: hier 28 s
  (asteroid 86–114 s), selten aber teuer. *Risiko*: gering; Test mit gespeicherten Antworten (Replay).
- Literatur: VideoGameBench-Ansatz „stuck = gleicher Bildschirm trotz Eingabe“ ist schon drin;
  2610.30205 (Feedback That Backfires: ein Fehlertext macht kleine Modelle eher wiederholungsfreudig →
  Ablehnung statt Warnung); 2611.35727 *The Cost of Failure* (Abstract gelesen: mit Qwen3-8B fällt der Erfolg
  in ALFWorld von 40,1 % auf 6,7 %, wenn ≥ 40 % des Verlaufs Fehlschläge sind; Löschen der Fehlerzüge hilft)
  → die 40 Fehlklicks nicht im Kontext stehen lassen.

**Warum Rang 1**: größter, sicher belegter Zeitverlust, tritt in zwei von vier Spielen auf (alle Spiele mit
Ergebnis-Bildschirm), und der Fix `4159caa` deckt ihn nur teilweise ab.

## 2. Gleiche erfolglose Strategie, Lektionen ändern nichts

**Belege**
- cavebots 30–223 s: fast jede Antwort `click 480 240 dig block; … click 460 240 …` (gleiche Reihe y 240);
  Defeat-Bildschirm: „Tiles excavated 0, Bots created 0“. Lektion bei 96,4 s: „failing to dig (Tiles excavated:
  0) … focus on digging blocks adjacent …“ – im 2. Leben (130–223 s) wieder dieselbe Reihe, nur leicht versetzt
  (201 s: y 255). Q/W/E/R (laut Notiz „build structures“) wurden **nie** gedrückt (`keys used`: Enter 4,
  Space 3, Escape 2).
- off_line: 33 Leben, je 6–13 s (`attempt s`); ArrowUp 754×; 31 von 32 Lektionen sagen wörtlich dasselbe („prioritize dodging
  orange hazards over collecting blue health pickups“). **Video** 200–232 s: das Startbild nennt die Regel
  „Pick up the blue squares to increase your health … Avoid the orange squares or else your health will drain
  very quickly“; das Spielerquadrat füllt sich schwarz (vermutlich Gesundheit, unsicher) und stirbt meist oben
  am Rand oder an Orange. Die Strategie der Notiz widerspricht der Regel auf dem Bildschirm.
- asteroid: zwei fast gleiche Lektionen nach beiden Toden.

**Codestelle**: Lektionen gehen nur als Text in den Kontext (`qwen.py:860`, `autopilot.py:1259`); nichts prüft,
ob der nächste Versuch sich vom letzten unterscheidet, und nichts erzwingt einen anderen Ansatz.

**Gegenprüfung WORKGRAPH**: F51 (kein In-Play-Credit-Signal wirkt; Lektionen nur im Kontext), F50 (Varianten/
Trials: 10 geschrieben, 7 Trials, 0 besser → abgeschaltet; *warum*: 1–2-min-Versuche zu kurz und zu laut für
einen Vergleich), Plan 32 (a)/(b). Neu ist hier: der Fehler ist nicht „zu wenig Wissen“ – die Lektion nennt
die Ursache richtig –, sondern dass Wissen das Verhalten nicht ändert.

**Ansätze**
- **B1 Bedingte Lektionen statt Dauerkontext** (Sentry 2610.02994, Abstract + Einleitung gelesen: Lektionen im
  Kontext „misfire when their failure is absent“; ein Wächter, der beim Erkennen eines Fehlers die passende
  Lektion holt und prüft, ob die Erholung gelang, schlägt Kontext-Playbooks um 39 %). Für uns: beim
  Game Over mit gleicher Todesursache wie zuvor (Lektion ähnlich) dem Spieler **einen** konkreten
  Gegenzug abverlangen („nenne, was du diesmal anders machst, und tu es in den ersten 5 s“) und prüfen, ob
  die ersten Züge sich von denen des letzten Lebens unterscheiden. *Wirkung*: unsicher, vermutlich groß in
  off_line/cavebots. *Risiko*: in Spielen, in denen die Strategie stimmt und nur Pech war, unnötige Wechsel
  → nur bei ≥ 2 gleichen Lektionen und gleich kurzem Leben auslösen.
- **B2 Ungenutzte Bedienelemente der Notiz ausprobieren**: Nennt die Notiz Tasten/Aktionen, die im Spiel nie
  benutzt wurden (cavebots Q/W/E/R), und gibt es seit N s keinen Fortschritt, schiebt der Dirigent einen kurzen
  Test dieser Eingaben ein (wie die Kontrollprüfung). *Wirkung*: cavebots könnte erstmals bauen. *Risiko*:
  Tasten mit Nebenwirkung (Pause, Neustart) – nur Tasten ohne Start-/Reset-Wort.
- **B3 Regeltext vom Start-/Game-Over-Bildschirm in die Notiz übernehmen** und Lektionen, die ihm
  widersprechen, verwerfen. *Risiko*: OCR-/Lese-Fehler; Text nur übernehmen, wenn er mehrfach gleich gelesen wird.
- Literatur: 2611.20922 *Experience Rot* (Abstract gelesen: Agenten kopieren frühere Aufrufe statt den
  aktuellen Zustand zu prüfen; Erfahrung schadet dann mehr als keine) – passt zum Kopieren derselben
  Grabreihe; 2610.30205 (s. o.).

## 3. Fehlermeldungen des Spiels zählen nicht als gescheiterter Zug

**Belege**: Video cavebots ≈ 85–97 s Spielzeit: nach jedem Grabklick „Error: can't dig here“ und „Unreachable
block“; Video blarglike 120 s: „Oof! You've run into a wall.“ In den Logs steht dazu nichts: der Text ändert
den Bildschirm, also gilt der Zug als „hat etwas bewirkt“.

**Codestelle**: `autopilot.py:1435–1460` (`_repeat` misst nur, ob sich Pixel änderten, und nur in langsamen
Spielen, `:1351`). Ein eingeblendeter Fehlertext zählt als Änderung.

**Gegenprüfung**: Plan 32 (a) nennt genau das für cavebots, noch nicht gebaut. Neu: auch blarglike (Wand).

**Ansätze**
- **C1 Text-Rückmeldung lesen**: Erscheint nach einem Zug neuer Text in einem kleinen Bereich (Tooltip,
  Meldungszeile), liest Jeff ihn mit einer Ja/Nein-Frage („Sagt der Text, dass die Aktion nicht ging?“) oder
  der Spieler bekommt den Zuschnitt; Ja = Zug gescheitert → wie „changed nothing“ behandeln (Ablehnung bei
  Wiederholung, Hinweis). *Wirkung*: cavebots würde nach wenigen Klicks die Reihe wechseln. *Risiko*: ein
  Jeff-Aufruf mehr pro Zug (~0,2 s); Fehlalarme bei Story-Text.
- Literatur: 2612.06972 *What Makes a Wrong Click?* (nur Titel/Kurztext gesehen, unsicher ob passend).

## 4. Denken läuft ins Token-Limit (blarglike, 144 s)

**Belege**: blarglike 15 Antworten „1700 tokens“ (9–10 s je), 12 davon ohne Befehl; jeweils danach „cut thought
carried“ (35,0; 86,4; 237,8; 249,0; 260,0 s). Modellzeit des Spielers 280 s von 300 s; ~154 Eingaben im ganzen
Spiel. Score blieb 2 (= v39).

**Codestelle**: `qwen.py:914–916` (Budget `out + SLOW_THINK_TOKENS`), `:327` (CUT_THOUGHT), `:329` (THINK_CUTS).

**Gegenprüfung**: F11, F17, Plan 30 (2), 31 (c): Weitertragen funktioniert (F63 c), kostet aber weiterhin die
vollen 9–10 s pro abgeschnittenem Gedanken. Bei blarglike begrenzt eher die Batterie (Züge) als die Zeit –
die verlorene Zeit wirkt also vor allem in 600-s-Läufen und in Spielen ohne Zugbudget (unsicher).

**Ansätze**
- **D1 Gedankenbudget an Restzeit koppeln und früher stoppen**: z. B. 800 Tokens, danach Budget-Stopp-Satz
  (wie CUT_THOUGHT, aber geplant statt nach Abbruch). *Wirkung*: ~70 s mehr Spielzeit in blarglike.
  *Risiko*: schlechtere Züge in echten Rätseln (F3: Denken war dort nötig).
- **D2 Mehrzug-Pläne**: ein Gedanke liefert 5–10 Züge (Pfad zur Treppe), nicht 2–3. *Risiko*: Pläne laufen
  in Wände; mit C1 kombinieren.

## 5. Nachfrage trotz rettbarer abgeschnittener Antwort (53 s)

**Belege**: cavebots 25 und off_line 20 Antworten „(cut, asked again)“ (27,9 s + 24,6 s). Offline: die
abgeschnittene Antwort von cavebots 35,0 s endet auf `click ` → `parse` scheitert; nach `trim_cut` ist sie
gültig (48 Schritte).

**Codestelle**: `qwen.py:936` prüft `has_action(reply)` **vor** `trim_cut` (`qwen.py:943`).

**Gegenprüfung**: F60/F61 (RE_ASK für durchgelaufene BOARD-Zeilen) – die Reihenfolge ist ein Nebeneffekt, neu.

**Ansätze**
- **E1** `has_action(trim_cut(reply)[0])` prüfen; nur nachfragen, wenn auch der getrimmte Text keinen Befehl
  hat. *Wirkung*: ~1 s je Fall, 53 s im Lauf. *Risiko*: sehr gering.
- **E2** 300-Token-Grenze für lange Klickketten: der Prompt verlangt höchstens ~12 Schritte oder `repeat`.

---

## Runden der Schleife

| Runde | Was geprüft | Ergebnis |
|---|---|---|
| 1 | Zeitleiste (`timeline.py`), Sheet, Serien gleicher Aktionen | Kandidaten: Ergebnis-Bildschirm, gleiche Strategie, Denklimit, off_line-Controller, blarglike langsam |
| 2 | Codestellen, Offline-Replay des Parsers, Videobilder | Rang 1 in 5 Ursachen zerlegt; **neu belegt**: Nachfrage-Reihenfolge (5), Fehlertext (3) |
| 3 | off_line: Controller nach 53,6 s abgelöst, Anzeigebox | nichts Neues belegt unter Top 5 → **Schluss** |

## Verworfen / unsicher

- **off_line: Controller nach 2 Versuchen abgelöst** (53,6 s „player plays better here (controller 0.00,
  player 3.57)“, danach Controller-Anteil ~0). Unsicher, ob ein Controller besser wäre: Spieler- und
  Controller-Leben sind gleich kurz (~8 s). Code: `autopilot.py:2050–2057`, `LAYER_MIN = 3` (`:100`) –
  vermutlich ein Vergleich auf sehr wenig Daten. Nicht in Top 5.
- **off_line: Anzeigebox vom Startbild** (Notiz: „Progress display: 350,370,650,480“, das ist „Score: … /
  Highscore“ des Startbilds; im Spiel steht der Score oben links). Die Progress-Werte des Spielers stimmen
  trotzdem grob (5–78). Wirkung unklar → unsicher.
- **Videoversatz** ist geschätzt (8–12 s); Zeitangaben aus dem Video daher ± einige Sekunden.

## Übersprungen und Restrisiko

- Nicht geprüft: `serve.log` (keine Server-Fehler in den Events, 0 server-down replies), Prüfer-/Analyst-
  Antworten im Detail, Lauf mit `4159caa` (es gibt noch keinen).
- Ein Spiel pro Titel und 300 s: die Schätzungen schwanken zwischen Läufen stark (F63: cavebots 0,455 → 0,15
  allein durch den Kerntod). Die Sekunden oben sind belastbar, die Score-Wirkung der Ansätze nicht.
- Paper nur im Abstract/Einleitung gelesen (Sentry 2610.02994, Experience Rot 2611.20922, Cost of Failure
  2611.35727); 2612.06972 nur Titel.
