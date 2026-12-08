# Review v41 und Bau-Session (Skill `review-run`)

- **Lauf**: gga-autopilot v41, Code = Commit `c5b3d44` (Plan 33 aus Review v40), eingereicht (Ref. 59517972).
  Danach kam `35578c2` (F65: Prüfer-Uhr bei Neustart), **nicht** in v41.
- **Spiele**: 4 × 1 × 300 s. Geschätzter Score (v40 → v41): asteroid 0,09 → **0,148** · blarglike 0,001 → 0,001 ·
  cavebots 0,15 → 0,163 · off_line 0,1 → **0,019** · Mittel 0,085 → 0,083.
- **Quellen**: Transkript der Bau-Session („GGA: F52-Stufen reparieren“, letzte 45 Ereignisse), `runs/latest` (= v41),
  Videos aller vier Spiele, Code-Stand `35578c2`. Videozeit ≈ Spielzeit + 8–12 s (wie v40).
- **Schleife**: 3 Runden, Schluss nach Runde 3.

## Teil A: Was in der Bau-Session schiefgelaufen ist

| # | Was | Beleg | Folge |
|---|---|---|---|
| A1 | Test und Abgabe liefen in einem Schritt: v41 wurde automatisch eingereicht, sobald der Lauf fertig war, ohne Vergleich mit v40 | Transkript 00:38: „submitted gga-autopilot v41 (ref 59517972)“, die Auswertung beginnt erst danach | Eingereicht ist eine Version mit off_line-Einbruch (0,1 → 0,019) |
| A2 | Nur Events ausgewertet, **keine Videos** | Transkript 00:42: „Die Videos von v41 habe ich nicht angesehen“ | Zwei Fehldeutungen, siehe A3/A4 |
| A3 | off_line: Ursache als „Prüfer-Uhr wird zurückgesetzt“ beschrieben und nur das behoben | Video (s. Problem 1): der Controller lenkt nach ~2 s von der Linie, die Leben im Ausschnitt enden alle bei Score 13 | Der Fix lässt den Prüfer wieder hinschauen; dass der nächste Controller besser ist, ist offen |
| A4 | cavebots: „zum ersten Mal Bautasten gedrückt (Q 483-mal)“ als Fortschritt gemeldet | Video 117 s: „Defeat!“, Iron 0, Stone 0, kein Bot, kein gegrabenes Feld | Ein neues wirkungsloses Muster wurde als Erfolg gelesen |
| A5 | Teile von Plan 33 nur als Prompt-Hinweis gebaut (B1 ohne Prüfung, C1 nur Hinweis, Mittelspalte nicht) | WORKGRAPH Plan 33 „Built …“ | Die Wirkungen B1/C1 sind in v41 nicht messbar |
| A6 | D1 (Denkbudget 800) nicht nachgemessen | blarglike: 24 von 61 Gedanken enden genau bei 1300 Tokens (v40: 15 von 52 bei 1700) | Kürzer gedacht, aber öfter abgeschnitten; Score unverändert |

Was funktioniert hat (belegt): Ergebnis-Bildschirme sind gelöst. asteroid ist nach jedem Rundenende in ~2 s wieder im Spiel
(C2 „Play 798,622 → 798,621“ bei 73,4 / 158,6 / 247,0 s; v40: 29 s und 121 s), cavebots verlässt „Defeat!“ nach 14 s,
beim zweiten Mal mit gelerntem Ausgang nach 3 s (v40: je 34 s). Das sind ≈ 200 s Spielzeit zurück.

## Teil B: Probleme in v41

| Rang | Problem | Spiele | verlorene s | Beleg (Spiel, Zeit) | Codestelle | Sicherheit |
|---|---|---|---|---|---|---|
| 1 | Ein Controller wird nach jedem Tod neu gestartet, obwohl die Leben gleich kurz enden (Ø 4 s, 2–15 s) | off_line | **≈ 280** (62 Leben à Ø 4,0 s) | off_line 23,4–300 s „plays again“ 60×; Video 120–136 s: drei Leben, jedes endet bei Score 13 | `autopilot.py:2141` (`_restart_controller`), Prüfer-Uhr (Fix `35578c2`) | hoch |
| 2 | Wirkungslose Aktion im Spielfeld über das ganze Spiel; Ziele im Spielfeld ~280 Rasterpunkte zu hoch, nie gemessen | cavebots | **≈ 290** | cavebots 18–300 s `move 470 248; press Q …`; Video 60/117 s: Tunnel bei y ≈ 533, Markierung bei y ≈ 222 | `autopilot.py:1351` (Wirkung nur in langsamen Spielen gemessen), `qwen.py:827` (Bild 768 px) | hoch (Verhalten), unsicher (Ursache der y-Abweichung) |
| 3 | Denken bricht bei 1300 Tokens ab, 22 Antworten ohne Befehl, 2–3 Züge je ~10 s | blarglike | **≈ 185** (24 Abbrüche) | blarglike 79, 105, 150, 160, 170, 186, 195, 213 s … | `qwen.py:933` (`out + SLOW_THINK_TOKENS`), `:333` | hoch |
| 4 | Wechsel der Messgröße löscht den besten Messwert (Schätzung „best reading None“) | off_line | 0 (nur Auswertung) | 93,8 s „now Highscore“, 155,0 s „now time spent on the line“ | `autopilot.py:1268` | hoch für die Schätzung, keine Wirkung im Spiel |

### 1. Controller-Neustart ohne Urteil (off_line, ≈ 280 s)

**Belege**
- Events: Controller #1 ab 9,8 s; Prüfer nur bei 21,8 und 23,4 s („KEEP“), danach 60× „controller #1 plays again“ bis 300 s.
  62 Leben, Ø 4,0 s (v40: Ø 8 s).
- **Video** 120–136 s (Kacheln je 0,5 s): Start bei Score 1, nach ~2 s steht das Quadrat rechts neben der Linie
  (Linie wird lila), der Score bleibt bei **13**, das Quadrat läuft schwarz voll und stirbt; Startbild „Score: 13,
  Highscore: 43“. Alle drei Leben im Ausschnitt sind gleich (der Highscore 43 stammt aus einem früheren Leben).
- Controller-Code (replies.txt 3,8 s): weicht Orange mit `ArrowRight/ArrowLeft` aus und kehrt erst zur Linie zurück,
  wenn keine Gefahr mehr nah ist; ArrowRight 306× gegen ArrowLeft 138×.

**Codestelle**: `autopilot.py:2141` startet den zuletzt guten Controller nach jedem Tod neu (F61); die Prüfer-Uhr wurde
dabei zurückgesetzt (in `35578c2` behoben). Es gibt **keine** Regel „gleiche Leben → nicht mehr neu starten“.

**Gegenprüfung WORKGRAPH**: F61/Plan 30 (5) hat den Neustart eingeführt, weil v38 den Controller nie wieder startete. F62/F63:
das Todesmuster („stirbt alle ~8 s“) ist seit drei Läufen bekannt, Plan 32 (b) „Controller je Todesursache“ nie gebaut.
Der Fix `35578c2` deckt nur „der Prüfer schaut“ ab.

**Ansätze**
- **1a Gleiche Leben erkennen**: Enden ≥ 3 Leben desselben Controllers mit ähnlicher Länge (± 20 %) und ähnlichem
  Höchstwert, wird er nicht mehr neu gestartet; der Schreiber bekommt die Lebensdauern, die letzten Bilder vor den Toden und
  schreibt **neu** (nicht editieren). *Wirkung*: off_line hätte nach ~15 s statt nie gewechselt. *Risiko*: Spiele, in denen
  jedes Leben gleich lang dauert, weil ein Timer es beendet: nur auslösen, wenn das Leben kürzer ist als das beste bisherige.
- **1b Regeltext des Startbilds von Anfang an in den Schreiber-Prompt** („Stay on the green line … Pick up the blue squares …“).
  Literatur: *Rethinking Self-Repair in Code-as-Policy Agents* (arXiv 2611.06863, gelesen S. 1–8, 11–17): frisch generieren mit
  kurzer Aufgaben-Anleitung erholt 85,3 % der Fehlschläge gegen 68,3 % bloßes Neu-Samplen; **Editieren des alten Programms
  nur 21,4 %**; feste Anleitung von Anfang an hebt den ersten Erfolg von 19,3 % auf 36,9 %. Vorsicht laut Paper: eine
  unpassende Anleitung schadet (−15 pp beim Mutter-Einsetzen) → nur Text aus dem Spiel selbst, keine erfundenen Regeln.
- **1c** Paper-Vorbild für „Programm zwischen kurzen Läufen überarbeiten“: 2611.24590 (in WORKGRAPH F52, schon bekannt).

### 2. Wirkungslose Aktion im Spielfeld, Ziel zu hoch (cavebots, ≈ 290 s)

**Belege**
- Spieler: 18–100 s `move 470 248; press Q; move 430 248; press Q …`, 163–300 s `move 480 250; press q; wait 1000 …`;
  `keys used` q 483, w 27, e 2; nur 22 Klicks im ganzen Spiel.
- **Video** 60 s und 117 s: Tunnel in der Bildmitte bei y ≈ 233/450 px (Raster ≈ 520–590), die Markierung steht bei
  y ≈ 100 px (Raster ≈ 222), weit über dem Tunnel. „Defeat!“ bei Energy 29, **Iron 0, Stone 0**, kein Bot.
- Gleiches Muster schon in v38 (F61: „player's y ~0.43× too small, cause unsicher“) und v40 (y 240, „Unreachable block“).
- Gegenprobe: Auf Menüs liegt der Spieler in v41 richtig (OK y 650, PLAY y 368) – die Abweichung betrifft das Spielfeld.

**Codestelle**: Ob eine Aktion wirkt, misst nur `_repeat` (`autopilot.py:1351`, nur in langsamen Spielen) und
`_same_again` (`:1397`, nur auf Menüs). Im Echtzeit-Spielfeld misst nichts, ob Q/Klick etwas bewirkt hat. C2 (Nachschlagen
mit Zoom) läuft im Spielfeld nur in langsamen Spielen. Das Modell sieht das Bild auf 768 px verkleinert (`qwen.py:827`).

**Gegenprüfung**: F61 (2), F64 (2)(3), Plan 32 (a), Plan 33 B2/C1. B2 hat die Tasten ins Spiel gebracht, aber ohne
Wirkungsprüfung wird jetzt Q statt Klicks wiederholt. Ursache der y-Abweichung weiter **unsicher**.

**Ansätze**
- **2a Wirkung jeder benannten Spielfeld-Aktion prüfen** (auch Echtzeit): nach `click/press … <Name>` fragt Jeff einmal
  „Hat sich an der Stelle X etwas getan / ist <Name> entstanden?“; dreimal nein → Aktion abgelehnt wie auf Menüs, mit dem
  Hinweis, wo die Markierung tatsächlich stand. Literatur: *Right Click, Wrong Box* (2610.36831, gelesen S. 1–8, 11): einen
  Klick nach seiner **Wirkung** bewerten statt nach der Box; die Ausführung wiederholbar zu messen (97,9–99,8 % gleiche
  Wirkung nach Neuladen) ist verlässlich. *Wirkung*: cavebots würde nach wenigen Sekunden die Reihe wechseln. *Risiko*:
  ein Jeff-Aufruf je benannter Aktion (~0,2 s); verzögerte Wirkungen (Bau braucht Zeit) → 1–2 s warten.
- **2b Koordinaten-Lineal ins Bild** (Ränder mit 0–999-Marken, z. B. alle 100): *Lost in the Grid* (2611.34152, gelesen
  S. 1–8, 11): Qwen3-VL-8B-Thinking trifft Positionen im Bild nur zu 23,3 %, mit aufgedrucktem Lineal zu 75,4 %, ohne
  Training; Labyrinth-Lösung 13,8 → 38,7 %. Das Problem dort ist genau „Zeilen und Spalten aus Pixeln abzählen“.
  *Wirkung*: alle Spiele mit Klickzielen (cavebots, asteroid-Zielen, Menüs). *Risiko*: Lineal verdeckt Randinhalt
  (HUD) → außen anfügen, nicht überzeichnen; C2-Ausschnitte ohne Lineal lassen.
- **2c** Den Spieler im Spielfeld eine Markierung zeigen lassen (wie C2b-Ring), bevor er 20 gleiche Aktionen schickt.

### 3. Denken bricht ab (blarglike, ≈ 185 s)

**Belege**: 24 Gedanken enden bei genau 1300 Tokens (Summe 184,7 s), 22 Antworten ohne Befehl, danach „cut thought
carried“ mit 2–3 Pfeiltasten. Score 2 wie in v39/v40. Klicks auf „player tile“ in einem Tastaturspiel (C2 verschiebt sie um
93–146 px, 99,6–124,2 s) – wirkungslos.

**Codestelle**: `qwen.py:933` (Budget 300 + 200 + 800 = 1300), `qwen.py:333`.

**Gegenprüfung**: F11, F17, F60–F64, Plan 30 (2), 31 (c), 33 D1. Jede Runde hat das Budget verschoben, das Abbrechen blieb:
das Problem ist nicht die Länge, sondern dass der Gedanke kein Ende findet (Brett aus Pixeln lesen, s. 2b).

**Ansätze**
- **3a Ein billiger Entscheider liest den abgebrochenen Gedanken**: statt der zweiten Generierung („carried“, ~2 s) wählt
  Jeff mit Ja/Nein-Wahrscheinlichkeiten unter den 4 Pfeilen anhand der letzten ~1000 Tokens. Literatur: *Truncated
  Reasoning Under a Budget* (2610.25768, gelesen S. 1–9, 13, 20, 23): ein Entscheidungsmodell, das nur die letzten ~1000
  Tokens liest, ist bei abgebrochenen Fragen **+8,6 pp** besser als die erzwungene Antwort des Denkers (auch mit Qwen3.8
  Flash als Denker). *Risiko*: Multiple-Choice-Studie; Übertragung auf Spielzüge unsicher.
- **3b Lineal/Gitter (wie 2b)**, weil laut 2611.34152 bei Qwen3-Denkmodellen das Ablesen des Gitters der Engpass ist,
  nicht die Regeln.
- **3c** Mehrzug-Pläne (Weg bis zur Treppe), aber erst nach 3b: ohne richtig gelesenes Brett laufen sie in Wände.

### 4. Messgrößen-Wechsel löscht den Bestwert (Auswertung)

**Belege**: off_line 93,8 s „metric prediction failed 2x: now Highscore“, 155,0 s „now time spent on the line“;
Sheet `best reading: None`, Schätzung 0,019. Video: Highscore auf dem Startbild 43.
**Codestelle**: `autopilot.py:1268` setzt `numbers`/`record` beim Wechsel zurück.
**Ansatz 4a**: Bestwert je Messgröße getrennt behalten und für die Schätzung den der Wettbewerbs-Messgröße nehmen. Wirkung nur
auf unsere Auswertung (nicht auf den echten Score), verhindert aber falsche Schlüsse wie „off_line 0,019“.

## Runden der Schleife

| Runde | Was geprüft | Ergebnis |
|---|---|---|
| 1 | Bau-Transkript, Zeitleiste, Sheet | Kandidaten: off_line-Neustart, cavebots ohne Wirkung, blarglike-Abbrüche, Messgrößen-Wechsel |
| 2 | Videos, Controller-Code, Codestellen | off_line-Ursache korrigiert (Controller verlässt die Linie), cavebots-y-Abweichung **neu belegt** |
| 3 | asteroid (Controller #1 „crashed“), off_line-Anzeigebox | nichts Neues unter den Top 4 → **Schluss** |

## Verworfen / unsicher

- **asteroid**: Controller #1 „crashed“, #2 läuft ab 256 s mit KEEP; ~10 s Verlust, unter den Top 4 nicht relevant.
- **Ursache der y-Abweichung in cavebots**: Bild auf 768 × 432 verkleinert, Spieler gibt y etwa im Maß dieses Bildes statt
  im Raster an – passt auf zwei Messpunkte (v40 OK 297 statt ~285 Bildpixel, v41 Tunnel 248 statt ~230), aber Menüs liegen
  richtig. **Unsicher**, nicht als Ursache behauptet.

## Übersprungen und Restrisiko

- Nur die letzten 45 Ereignisse der Bau-Session gelesen (Lauf, Abgabe, Auswertung, Fix), nicht den ganzen Bau von Plan 33.
- Einmal je Spiel, 300 s: die Schätzungen schwanken stark; die Sekunden oben sind belastbar, die Wirkung der Ansätze nicht.
- Paper: 2611.06863, 2611.34152, 2610.25768, 2610.36831 gelesen (relevante Seiten, siehe oben); die Übertragung
  (Robotik-Code, Sokoban, Multiple-Choice, Web-GUI) auf unsere Browser-Spiele ist jeweils eine Annahme.
