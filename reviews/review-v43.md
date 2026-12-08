# Review v43 (Skill `review-run`, Auftrag der Bau-Session)

- **Lauf**: gga-autopilot v43 (`runs/43`), Code `1c5cbd0` (F68–F72), keine Abgabe. Runden: `default` (Lineal + C2) und
  `no C2`, je 4 Spiele × 1 × 300 s. Schätzung default 0,182 / no C2 0,132.
- **Ziel**: das bestehende System zuverlässig machen, kleine Fixes. Geordnet nach Wirkung pro Aufwand.
- **Belege**: `sheet.json`, Events, `replies.txt`, `serve.log` (`ReqTimeStats`, Speicherzeilen), Videos (blarglike, cavebots).
- **Schleife**: 3 Runden, Schluss nach Runde 3.

## Übersicht

| Rang | Fix | Beleg | Codestelle | Wirkung | Risiko | Aufwand |
|---|---|---|---|---|---|---|
| 1 | Controller-Aktion `hold_keys` mit `buttons`/`x`/`y` in eine Sequenz umbauen (Halten + Loslassen) | asteroid: 4× „hold_keys has no parameter 'buttons'“ (default 18,0 / 25,8 s, no C2 12,0 / 247,8 s), Controller jedes Mal gestoppt | `autopilot.py:1842` (`_run_controller`, nach `to_pixels`) | Controller laufen weiter statt gestoppt zu werden | gering | klein |
| 2 | Schätzung: Überlebensspiele nach der **Wettbewerbs**-Messgröße, nicht nach der Richtung, die das Modell gewählt hat | cavebots: Modell nannte die Messgröße „Time“ bzw. „Survival Time“ mit Richtung `higher` → beste Lesung 279 / 143 statt längstes Leben 283 / 298 | `notebook/play.py:92` | Schätzung no C2 cavebots 0,238 → ≈ 0,50; nur Auswertung | keins | 1 Zeile |
| 3 | Denkspiel-Sperre nicht aus einer Notiz, die auf einem Menü/Startbild entstand | off_line default: Leben endet 24,0 s, Notiz-Überarbeitung 25,8 s (Startbild) schreibt „Waits: yes“, bei 30,8 s „thinking game locked: yes“, obwohl 9,4 s „the game looks real-time“ | `autopilot.py:1301–1309` (`_got_analyst_note`) | off_line spielt wieder in Echtzeit (default: 2,2 s je Spieler-Aufruf, 5 Züge „ohne Denken nach Abbrüchen“; no C2: 0,8 s) | ein echtes Rundenspiel, dessen erste Notiz auf einem Menü entsteht, wartet länger auf die Sperre | klein |
| 4 | Mamba-Cache vergrößern (`max_mamba_cache_size` 32 → 64) + Lead-Hash je Aufruf protokollieren | Spieler-Cache pro Spiel fest bei 768–1 280 von ~3 500 Tokens; bei vielen Jeff-Aufrufen oft 0; Jeff bei identischen Anfragen bis 704 tief; 32 Plätze = 4 Anfragen × 8 (`setup.py:60`), 6,75 GB GPU frei | `notebook/setup.py:60`, `qwen.ask` | wenn die Vermutung stimmt: ≈ 0,1 s je Spieler-Aufruf (F69) | Speicher (+1,8 GB), Vermutung **unsicher** | 1 Wert + 2 Zeilen |
| 5 | Gelesenen Wert plausibel machen: Zahl neben dem Namen der Messgröße bevorzugen, Ausreißer erst nach Bestätigung | blarglike default: „best reading 50“ = Batterie nach dem Neustart (150,6 s), Video: „Floor: 2 \| Score: 2“; der Spieler schreibt selbst „Note: … Battery 23/50 … Score 1“ und dazu „Progress: 23“ | `qwen.think` (Progress-Lesung), `autopilot._read`/`best_reading` | richtige Schätzung, und der Agent hält eine falsche Zahl nicht mehr für Fortschritt | falsche Zuordnung bei ähnlichen Namen | klein–mittel |

## 1. `hold_keys` mit Mausknöpfen (asteroid)

**Belege.** Events: default 18,0 s und 25,8 s, no C2 12,0 s und 247,8 s: „the game refused the controller's action: hold_keys
has no parameter 'buttons'; it takes keys, duration_ms“. Controller-Code (replies.txt, default asteroid):
`return {"tool": "hold_keys", "params": {"keys": [], "buttons": [P["fire"]], "x": ax, "y": ay, "duration_ms": 200}}`.
Die Werkzeugbeschreibung (`qwen.py:30–37`) erlaubt Mausknöpfe nur in `sequence`-Schritten; das Modell mischt beides.
**Ursache.** `_run_controller` (`autopilot.py:1834–1859`) wandelt Zahlen und Koordinaten um, gibt das Werkzeug aber
unverändert weiter; das Spiel lehnt ab, `step()` stoppt den Controller (`autopilot.py:941`, Status `refused`, keine Reparatur).
**Fix.** Nach `to_pixels`: ist `tool == 'hold_keys'` und hat `params` `buttons` oder `x`/`y`, daraus
`{'tool': 'sequence', 'params': {'steps': [{'keys': k, 'buttons': b, 'x': x, 'y': y, 'duration_ms': d},
{'keys': [], 'buttons': [], 'duration_ms': 50}]}}` machen (der letzte Schritt einer Sequenz bleibt gehalten, darum der
Loslass-Schritt, wie `qwen.commands` ihn anhängt). Zähler „controller actions repaired“. Test: Controller, der so ein
`hold_keys` zurückgibt → Aktion ist `sequence` mit `buttons` im ersten Schritt.

## 2. Schätzung für Überlebensspiele

**Belege.** `play.py:92`: `value = longest if (agent.metric() or {}).get('direction') == 'survive' else best`. cavebots:
`metric (games.json)` = `survival_seconds / maximize`, aber `metric (model)` = „Time“ (default) bzw. „Survival Time“ (no C2),
beide `direction: higher`. Ergebnis: beste Lesung 279 / 143 statt längstem Leben 283 / 298 → 0,465 / 0,238. Videos (Ende):
beide Runden mit lebendem Kern, no C2 mit 5 Stone und Bots – gleiches Spielniveau, die 0,238 ist eine Messgröße-Verwechslung.
**Fix.** `survive = 'survival' in specs[name]['scoring']['metric']` (oder ein Feld in games.json, falls vorhanden) und dann
`value = longest if survive or (agent.metric() or {}).get('direction') == 'survive' else best`. Nur Auswertung, kein Spielcode.

## 3. Denkspiel-Sperre aus einer Menü-Notiz (off_line)

**Belege.** off_line default: 9,4 s „the game looks real-time“; 24,0 s Game Over (Startbild „press space to start“); 25,0 s
„thinking lock put off: a menu shows“; 25,8 s Notiz-Überarbeitung mit „Waits: yes“ (das Startbild wartet tatsächlich);
30,8 s „thinking game locked: yes (Waits line)“. Folge: Spieler denkt (2,2 s je Aufruf gegen 0,8 s in no C2), 5 Züge
„ohne Denken nach Abbrüchen“ in einem Echtzeit-Ausweichspiel.
**Ursache.** `_got_analyst_note` prüft `_said_menu()` erst beim *Eintreffen* der Notiz (30,8 s), nicht beim *Start* der
Überarbeitung (25,8 s). Die Bilder der Notiz zeigten das Startbild.
**Fix.** Beim Start einer Notiz-Überarbeitung festhalten, ob ein Menü/Game-Over gesagt war (`job['menu'] = self._said_menu()`
bzw. der letzte State ≠ playing), und dann die Sperre aufschieben wie bei „a menu shows“. Zusätzlich: „Waits: yes“ nicht
übernehmen, wenn der Bildschirm im Spiel schon „real-time“ gemessen hat (`_screen_slow()` ist False) – dann gewinnt die
Messung. Test: Notiz-Job mit `menu=True` und Ergebnis „Waits: yes“ → nicht gesperrt.

## 4. Prefix-Cache: warum er nicht greift

**Belege** (`serve.log`, `ReqTimeStats`, 817 Spieler-große Anfragen ≥ 3 000 Tokens, nach Zeit den 8 Spielen zugeordnet):

| Spiel | Spieler-Anfragen | häufigste gecachte Tokens |
|---|---|---|
| asteroid default / no C2 | 17 / 18 | 0 (9×) / 0 (10×) |
| blarglike default / no C2 | 79 / 188 | 1 024 (36×) / 896 (160×) |
| cavebots default / no C2 | 22 / 142 | 0 (9×) / 1 280 (133×) |
| off_line default / no C2 | 94 / 257 | 768 (38×) / 1 216 (222×) |

- Die Tiefe ist **pro Spiel fast konstant** und liegt bei System-Prompt (Echtzeit ≈ 1 050, Denkspiel ≈ 660 Tokens) plus
  ≈ 150–350 Tokens. Über 1 300 kommen nur 3 % der Anfragen.
- In asteroid schreibt der Spieler nie eine `Note:`-Zeile und die Notiz wurde nur 2× überarbeitet – der Lead sollte dort
  zwischen den Aufrufen gleich sein, und trotzdem kein tieferer Treffer. Ein sich ändernder Lead erklärt es also nicht allein.
- Jeff trifft bei identischen Anfragen bis **704** Tokens (277×): der Cache funktioniert, wenn eine frühere Anfrage genau dort
  endete.
- In den Spielen mit > 1 200 Anfragen (viele Jeff-Aufrufe: asteroid, cavebots default) bekommt der Spieler oft **0**.
- `max_mamba_cache_size: 32` (Kommentar „8 slots per request“, `max_running_requests: 4` → 4 × 8 = 32), Strategie
  `extra_buffer`, `mamba_track_interval 64`; Speicher: Mamba 1,81 GB für 32 Plätze, nach allem **6,75 GB frei**,
  KV-Cache 984 512 Tokens (weit mehr als gebraucht).

**Deutung (unsicher).** Bei diesem Hybridmodell kann der Server einen gemeinsamen Anfang nur bis zu einem Punkt wiederverwenden,
an dem er den Zustand der linearen Attention-Schichten gespeichert hat. Mit 32 Plätzen, die schon die laufenden Anfragen
brauchen, bleiben kaum Plätze für gespeicherte Präfix-Zustände; Jeffs viele Aufrufe verdrängen sie. Das passt zu allen vier
Beobachtungen, ist aber aus den Logs allein nicht bewiesen (SGLang-Interna nicht geprüft).

**Fix (klein, messbar).**
- 4a: `MAMBA_CACHE` 32 → 64 (+≈ 1,8 GB, passt in die 6,75 GB). Im nächsten Lauf „tok cached“ des Spielers ansehen: Steigt es
  auf ≈ 2 000+, war es das.
- 4b: je Spieler-Aufruf die Länge und einen kurzen Hash von System-Prompt und Lead mitschreiben (zwei Felder in `Agent.replies`),
  damit sich „Lead ändert sich“ und „Server behält den Zustand nicht“ sauber trennen lassen.
- 4c (nur falls 4a nicht reicht): nach jeder Lead-Änderung eine 1-Token-Anfrage nur mit System + Lead senden (niedrige
  Priorität), damit dort ein Zustand entsteht – das Jeff-Muster (Treffer bis zum Ende einer früheren Anfrage) legt nahe, dass
  das wirkt.

## 5. Plausibilität des gelesenen Werts (blarglike)

**Belege.** default: 150,6 s (direkt nach dem Game Over, Antwort „cut, asked again“) „Progress: 50“ – die volle Batterie des
neuen Laufs. Davor schreibt der Spieler bei jeder Antwort „Note: Progress display: Battery 23/50, Nutrients 1, Floor 1,
Score 1“ und „Progress: 23“, also die Batterie als Fortschritt (wie F62). Video 140 s: „Battery: 3 / 50 | Nutrients: 1 |
Floor: 2 | Score: 2“. Schätzung 0,054 statt ≈ 0,001.
**Fix.** (a) Steht in der Antwort der Name der Messgröße mit einer Zahl („Score 1“, „Score: 2“), diese Zahl nehmen statt der
ersten Zahl der Progress-Zeile. (b) Eine Lesung, die den bisherigen Bestwert um mehr als das 5-Fache und um mindestens 10
übersteigt, erst zählen, wenn sie ein zweites Mal kommt. Beides allgemein, keine Spielnamen.
**Risiko.** (a) bei Messgrößen-Namen, die auch in anderen Wörtern vorkommen; (b) verzögert echte Sprünge (Bonus) um einen Zug.

## Runden der Schleife

| Runde | Was geprüft | Ergebnis |
|---|---|---|
| 1 | Befunde der Bau-Session, Sheet, Zeitleisten | Kandidaten (a)–(d) bestätigt als Fragen |
| 2 | `play.py`, `serve.log` (Zeit, Cache, Speicher), Notiz-/Lock-Ablauf, Controller-Code, Videos | Ursachen für 1, 2, 3, 5 im Code belegt; 4 mit Speicher- und Cache-Daten eingegrenzt |
| 3 | relook (0 Auslösungen), Analyst-XML in „control check“ | nichts Neues unter den Top 5 → Schluss |

## Nebenbefunde (nicht in den Top 5)

- relook löste nie aus (Wirkungsprüfung „nichts“ kam nicht vor) – nichts zu tun.
- Der Analyst antwortet bei der Kontrollprüfung manchmal nur mit `<tool_call>…left_click…` (off_line default 25,0 s); der
  tolerante Leser gilt nur für den Spieler.

## Übersprungen und Restrisiko

- Videos von asteroid und off_line nicht neu angesehen (Befunde dort über Events und Antworten).
- Punkt 4 ist eine Vermutung über SGLangs Hybrid-Cache; erst „tok cached“ nach 4a zeigt, ob sie stimmt. Mehr Mamba-Plätze
  kosten GPU-Speicher; die 6,75 GB freien Speicher sind der Stand nach dem Start, ohne Spitzen im Betrieb.
