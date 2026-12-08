# Review v42 (Skill `review-run`, Auftrag der Bau-Session)

- **Lauf**: gga-autopilot v42 (`runs/42`), Code `cce4bb1`/`7ddcf00` (Plan 34); geprüft gegen Stand `1ae9144` (F67-Fix).
- **Zwei Runden** je 4 Spiele × 1 × 300 s: `default` (ohne Lineal, Videos `_1`) und `ruler` (Lineal im Modellbild, Videos `_2`).
- **Score (Schätzung)**: default 0,114 · ruler 0,174 · v41 0,083.
  asteroid 0,156 / 0,151 · blarglike 0,001 / 0,001 · cavebots 0,198 / **0,440** · off_line 0,102 / 0,105.
- **Ziel des Nutzers**: das bestehende System zuverlässig zum Laufen bringen – kleine, gezielte Fixes, keine großen neuen Bausteine.
  Daher ist unten nach **Wirkung pro Aufwand** geordnet.
- **Schleife**: 3 Runden, Schluss nach Runde 3. Das Hilfsskript `timeline.py` kann jetzt Läufe mit mehreren Runden.

## Übersicht (nach Wirkung pro Aufwand)

| Rang | Fix | Spiele | Beleg | Codestelle | Wirkung | Risiko | Aufwand | Sicherheit |
|---|---|---|---|---|---|---|---|---|
| 1 | Lineal als Standard einschalten | alle | cavebots 0,198 → 0,440; die anderen gleich (± 0,005) | `qwen.py:43` (`VARIANT`), `notebook/play.py:13` | groß in Spielen mit Klickzielen | Ein Lauf, cavebots-Kern evtl. mit Glück (wenig Mutanten) | 1–2 Zeilen | mittel–hoch |
| 2 | Modellcode, der eine Hilfsfunktion überschattet (`threats = threats(…)`), vor dem Start umbenennen | asteroid, off_line | 2 Abstürze `UnboundLocalError 'threats'` (asteroid 18,6 s, off_line 231,8 s) | `autopilot.py:1592` (`_new_entry`) | je Absturz ~6 s + eine Reparatur-Anfrage; Controller-Ausfall weg | gering (nur lokale Namen in `control`) | klein (AST-Prüfung) | hoch |
| 3 | Prüfer: in einer Todes-Schleife zählt der Bestwert je Leben, nicht der Anstieg im Leben | off_line (jedes Spiel mit schnellen Toden) | 7× „REPLACE overruled“ in off_line default | `autopilot.py:1171–1177` (`_got_checker`) | schlechter Controller wird früher ersetzt | ob der nächste besser ist: unsicher | klein | hoch (Ursache), unsicher (Score) |
| 4 | Nach 2 abgeschnittenen Gedanken in Folge den nächsten Zug ohne Denken | blarglike (rundenbasierte Spiele) | 16 / 17 Gedanken enden bei 1300 Tokens (≈ 130 s je Runde) | `qwen.py:968–988` (`THINK_CUTS` zählt „carried“ nicht) | ~60 s mehr Züge je Spiel | Züge ohne Denken schlechter; Score dort ohnehin 2 | klein | mittel |
| 5 | Menüwechsel nicht als Game Over zählen | cavebots | Versuche von 3, 3, 5 s (9,6 / 237,8 / 244,2 s) | `autopilot.py:2052` (`_state`), Start-Bild-Erkennung | saubere Zählung, weniger unnötige Lektionen | echtes sehr frühes Game Over übersehen | klein | hoch (Beleg), mittel (Fix) |

Geprüft und **in Ordnung**: der F67-Fix (`1ae9144`) für ein nacktes `keyup` am Kettenende. Die 18 Fehler in off_line ruler
(„not a command: keyup“) waren keine abgeschnittenen Antworten (96–100 Tokens); mit dem aktuellen Parser wird die Kette gespielt
und die Taste losgelassen (offline nachgestellt).

## 1. Lineal als Standard (größte Wirkung, kleinster Aufwand)

**Belege**
- cavebots, **Video** 200 s: ruler – der Tunnel ist verbreitert, Stone 3, zwei Bots im Tunnel; default – Markierung über dem
  Tunnel, „Error: can't dig here“, „Unreachable block“, Iron 0, Stone 0 (gleiches Bild wie in v40/v41).
- Sheet: cavebots default `effect checks 27 / none 18 / dead spot refused 12` – die Wirkungsprüfung erkennt die Fehlklicks, aber
  ohne Lineal findet der Spieler den Tunnel trotzdem nicht (228–234 s viermal abgelehnt, dann wieder y 209–270).
  ruler: `effect checks 25 / none 2`.
- Die anderen Spiele: asteroid 0,156/0,151, blarglike 0,001/0,001, off_line 0,102/0,105 – kein Schaden sichtbar.
- Literatur (schon in F66): *Lost in the Grid* (arXiv 2611.34152): aufgedrucktes Lineal hebt die Positionsgenauigkeit von
  Qwen3-VL-8B-Thinking von 23,3 % auf 75,4 %.

**Fix**: `VARIANT['ruler'] = True` als Standard; die Runde `default` in `play.py` nur noch als Gegenprobe, wenn gewünscht.
**Risiko**: ein einziger Lauf; der cavebots-Kern lebte 298 s, im Video kommen kaum Mutanten (unsicher, ob Glück).
Der Graben- und Bau-Fortschritt ist dagegen klar sichtbar.

## 2. Überschattete Hilfsfunktion im Modellcode

**Belege**: replies.txt (default, asteroid): `threats = threats(mem, horizon=1.5)` → 18,6 s „controller crashed:
UnboundLocalError("cannot access local variable 'threats' …")“. off_line default 231,8 s gleicher Fehler, „repaired #7 as #8“
bei 237,8 s. Spätere Controller schreiben `tr = threats(...)` und laufen.
**Fix**: In `_new_entry` den Code mit `ast` parsen; wird in `control` ein Name zugewiesen, der eine bereitgestellte
Hilfsfunktion ist (`threats`, `objects`, `ahead`, `best_move`, …), diese lokale Variable umbenennen (z. B. `threats_`).
Alternativ eine Zeile im Schreiber-Prompt – die Umbenennung ist zuverlässiger.
**Gegenprüfung**: F58/F60 nennen Controller-Abstürze (None subscript, UnboundLocalError); die Reparatur-Schleife fängt sie
auf, kostet aber jedes Mal einen Modellaufruf und Spielzeit.

## 3. Prüfer schützt schlechte Controller in Todes-Schleifen

**Belege**: off_line default: Prüfer sagt 12× REPLACE, davon 7× „overruled“; die Begründungen wechseln je nach Bild zwischen
„consistently dies after ~7 seconds“ und „is currently surviving and accumulating score (34)“ (55,0 / 65,2 / 76,6 s).
**Ursache**: `trend = 'rising'`, sobald die Zahl seit der letzten Prüfung gestiegen ist (`autopilot.py:1171`); in einem
7-s-Leben steigt sie immer, also wird REPLACE überstimmt (`:1176`).
**Fix**: Gab es seit dem Controller-Start ≥ 2 Game Overs, gilt als „rising“ nur ein neuer Bestwert pro Leben
(Bestwert dieses Lebens > Bestwert der früheren Leben dieses Controllers).
**Gegenprüfung**: F62 (4)/Plan 31 (b) gaben dem Prüfer die Lebensdauern als Text; die Überstimmung im Code blieb.
Plan 34 1a („gleiche Leben → neu schreiben“) griff 2× (183,8 / 224,8 s), aber erst nach 3 gleichen Leben.

## 4. Abgeschnittene Gedanken (blarglike)

**Belege**: default 16, ruler 17 Gedanken enden bei genau 1300 Tokens (128 s / 133 s), je 15 Antworten ohne Befehl,
danach „cut thought carried“ (14 / 11). Score 2 in beiden Runden wie in v39–v41.
**Ursache**: `cut_thoughts` zählt nur, wenn auch die weitergetragene Antwort keinen Befehl hat (`qwen.py:986`); weil
„carried“ fast immer einen Befehl liefert, greift `THINK_CUTS = 2` nie.
**Fix**: Nach 2 abgeschnittenen Gedanken in Folge den nächsten Zug ohne Denken spielen (dann wieder denken).
**Risiko**: schlechtere Einzelzüge; Wirkung auf den Score unsicher (Problem dort ist eher das Lesen des Bretts).

## 5. Menüwechsel als Game Over gezählt (cavebots)

**Belege**: default 9,6 s „the model saw menu and menu after play after 3 s“; 237,8 s „the start screen shows again after
3 s“; 244,2 s „… after 5 s“ – jeweils nur Menüs (Schwierigkeit/Start) nach „Defeat!“. Sheet `attempt s: [3, 101, 124, 3, 5]`.
**Fix**: Ein Game Over, dem kein „playing“ eines Spielers oder Prüfers vorausging, zählt nicht.
**Wirkung**: wenig Spielzeit, aber saubere Versuche/Lektionen und richtige `attempt s` für Auswertung und same-lives-Regel.

## Runden der Schleife

| Runde | Was geprüft | Ergebnis |
|---|---|---|
| 1 | Sheet, variants.json, Zeitleisten beider Runden | Kandidaten: Lineal, Abstürze, Überstimmung, Denk-Abbrüche, Kurzversuche, keyup-Fehler |
| 2 | Videos (cavebots, off_line), Modellcode, Codestellen, Parser offline | keyup-Fix bestätigt; Ursachen 2, 3, 4 im Code belegt |
| 3 | off_line-Strategie, asteroid-Verwerfungen, blarglike-Wände | nichts Neues unter den Top 5, das zum Ziel „kleine Fixes“ passt → **Schluss** |

## Verworfen / nicht im Ziel

- **off_line-Strategie** (Video 150–166 s): default bleibt unten auf der Linie und wird von Orange getroffen, ruler fährt nach
  oben und läuft dort leer; beide enden bei ~80. Das ist eine Strategiefrage, kein Zuverlässigkeitsfehler.
- **asteroid „player replies dropped 24 %“**: nur 4 Ereignisse bei 17 Spieler-Aufrufen; der Controller spielt 87 % – kein Verlust.
- **blarglike Wände** („Oops … ran into a wall“) und Daily Run mit gleicher Karte: das Spiel meldet Wände in Text, „changed
  nothing“ feuert 8× (default) – größere Änderung (Brett lesen), nicht im Ziel.

## Übersprungen und Restrisiko

- Videos von asteroid und blarglike nicht neu angesehen (Befunde der Bau-Session dort nur gegen Events geprüft).
- Ein Lauf je Variante; die cavebots-Verbesserung mit Lineal ist im Video klar, der lange Kern-Überlebenswert kann Glück sein.
