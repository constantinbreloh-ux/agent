# Generalist Gaming Agent – Projektplan

Kaggle-Wettbewerb: ein Offline-Agent spielt 32 unbekannte Browser-Spiele in Echtzeit (je 10 min Spielzeit).
Vorlage: AutoPILOT (arXiv:2611.28202) – das Modell startet neben Einzelaktionen auch **Macros** und
**Controller** (vom Modell live geschriebener Python-Code, der selbst den Bildschirm liest).

## Rahmenbedingungen (aus Overview/Data-Tab)

- Abgabe: Notebook schreibt `/kaggle/working/agent.py` mit `class Agent` (`__init__`, `step(obs, tools) -> Action`),
  letzte Zelle startet `GGAInferenceServer().run()`. Kein Internet. RTX Pro 6000 (96 GB). ≤ 9 h Laufzeit.
- Startup (Modellserver + `Agent.__init__`) ≤ 15 min. Jede Entscheidung ≤ 90 s, sonst endet das Spiel.
- Spiel läuft mit 20 fps weiter, Entscheidungspunkt alle 200 ms. Antwort wirkt am nächsten Entscheidungspunkt.
  Jede Antwort außer `skip` ersetzt laufende Eingaben.
- Beobachtung: `obs.image` (JPEG, Pixel = Klickkoordinaten), `obs.frames`, `obs.history`, `obs.info`
  (Brief: description, controls, remaining_s, width, height), `obs.last_action`, `obs.elapsed_s`.
- 11 Tools: `click, move, drag, scroll, press_key, hold_keys, key_down, key_up, wait, sequence, skip`.
- Neues Spiel erkennbar daran, dass `obs.elapsed_s` auf ~0 zurückfällt → Spielzustand zurücksetzen.
- Bewertung: pro Spiel 0 (nichts tun) bis 1 (Mensch), gemittelt. Private LB = 16 versteckte Spiele.

## Übertragung von AutoPILOT auf diese Schnittstelle

| AutoPILOT | Hier |
|-----------|------|
| `act` | ein normales Tool (`click`, `press_key`, …) |
| `run_macro` | **gibt es schon**: Tool `sequence` (≤ 200 Schritte, läuft während das Modell denkt) |
| `python`-Controller | **selbst bauen**, im Agent-Prozess (siehe unten) |
| Wake-Events | selbst berechnen in `step()` |

**Kernarchitektur: `step()` blockiert nie auf das LLM.**

```
step(obs) ──► Frame in Puffer legen, Wake-Events prüfen
         ├─ LLM-Thread fertig? → seine Entscheidung übernehmen (Action / sequence / neuer Controller)
         ├─ Controller aktiv?  → controller(obs, mem) → Action  (reines NumPy, wenige ms)
         ├─ LLM idle + Wake-Event? → LLM-Aufruf im Hintergrund-Thread starten
         └─ sonst → skip (laufende Eingaben/sequence weiterspielen lassen)
```

- Controller-Code: Modell schreibt `def control(frame, mem) -> dict | None` (None = Handoff ans Modell).
  Ausgeführt per `exec` mit NumPy; Zeitlimit pro Aufruf messen, bei Fehler/zu langsam → abschalten + Wake.
  (Kein Docker auf Kaggle; Sandbox nur leichtgewichtig – reicht, da nur unser eigenes Modell Code schreibt.)
- Wake-Events: Controller-Handoff oder -Fehler, `sequence` fertig, Szenenwechsel (Pixeldiff), Timeout,
  abgelehnte Aktion (`obs.last_action`), neues Spiel.
- Modell: Qwen3.8-Flash-Next (125B MoE, ~6B aktiv, INT4 AutoRound, MTP-Drafter) im SGLang-Server (Pennyroyal-Fork
  0.5.19, Startcode aus dem öffentlichen Notebook „GGA LB[0.360]“). Vorher: Gemma 4 31B in vLLM 0.34.0, verworfen,
  weil Qwen deutlich schneller antwortet (siehe `research/vllm-priority.md`); der Gemma-Stand liegt in der Git-History.
- Budget: 32 × 10 min ≈ 5,3 h Spielzeit – passt in 9 h.

## Arbeitsweise

Qwen (181 GB) läuft nur auf Kaggle. Hier wird nur der modellfreie Teil getestet (`python test_agent.py`).
`python kaggle_run.py` baut `gga_autopilot.ipynb`, lädt es als neue Version des privaten Kaggle-Notebooks
`constantinbreloh/gga-autopilot` hoch (Inputs, GPU und Image kopiert von kozykappas „GGA LB[0.360]“), wartet auf den Lauf
und lädt Log + `replies.txt` nach `runs/<version>/`. Der Kaggle-Token liegt im Session-Proxy, nicht im Repo.

## Schritte

1. **Daten + lokale Schleife**: Wettbewerbs-Dataset holen, `gga/protocol.py` lesen,
   `python -m gga.game --game off_line --agent agent.py` mit Dummy-Agent laufen lassen.
2. ✅ **Async-Gerüst ohne LLM** (`autopilot.py`, Test: `python test_agent.py`): `Agent` mit Hintergrund-Thread, Frame-Puffer, Spielwechsel-Erkennung,
   Wake-Events. Fake-„LLM“, das nach 3 s eine feste Aktion liefert → prüft, dass `step()` nie blockiert.
3. 🧪 **Modell-Anbindung** (`qwen.py`, bis Dezember `gemma.py`; Notebook: `python make_notebook.py` → `gga_autopilot.ipynb`, in Kaggle testen). Ursprünglich: **Baseline-LLM**: Starter-Notebook-Modell anbinden, eine Aktion pro Aufruf (Messlatte auf den 4 Beispielspielen).
4. **`sequence` nutzen**: Modell darf Aktionsfolgen ausgeben.
5. **Controller**: Modell schreibt `control()`, Ausführung pro `step()`, Ersetzen/Stoppen, Handoff.
6. **Prompt**: Regeln aus dem Paper („Prefer sequence when it is enough“, „Test an uncertain control
   briefly before you rely on it“), Notizen pro Spiel.
7. **Kaggle-Notebook**: Abgabe, 4 Beispielspiele lokal messen, dann submitten (~6 h bis Score).

## Stand nach Lauf 8: Brainstorming-Plan, Schritte 1–4 (ungetestet auf Kaggle)

1. Spiel-Notiz: 6 Zeilen (Typ, Ziel, Steuerung, Anzeige-Box auf 0–999, was zählt, Strategie); neu geschrieben beim
   ersten Szenenwechsel und nach 20 s; Korrekturen per `Note:`-Zeile.
2. Steuerungs-Check: Gemma plant je Steuerung eine Testaktion, der Agent führt sie aus und misst, was sich ändert.
3. Bildsignale jede Sekunde (neuer Inhalt, Anzeige-Box, Wiederholung, Versuche); 15 s ohne Signal → Gemma wecken.
   Game Over = Rückkehr auf einen Bildschirm, den Gemma schon einmal verlassen hat → Bilder der letzten Sekunden + `Lesson:`.
4. Controller-Library pro Spiel; nach Game Over Replay der Ausstiegsaktionen und Neustart des besten Controllers;
   Varianten parallel, behalten nur bei > 1,2× Fortschrittssignalen/min.

## Sub-Agent-System (Stufe 0–2 eingebaut, Stufe 3 offen)

Dirigent = Python (`autopilot.Agent._step`), einziger Schreiber von Memory und Library. Rollen über denselben
SGLang-Server (`--enable-priority-scheduling --schedule-low-priority-values-first`, Spieler und Jeff priority 0,
Rest 1, `MAXREQ 4`), höchstens 2 Hintergrund-Aufrufe:
Spieler (Aktion / KEEP / REUSE / WRITE: Ziel), Schreiber, Varianten-Schreiber, Prüfer (alle 10 s KEEP/REPLACE),
Analyst (Notiz, Steuerungs-Check, Lehre). Ergebnisse tragen ihre Szene; falsche Szene → Library statt Start.
Stufe 0: neuer Bildinhalt nur gegen die letzten 30 s. Stufe 3 (Turnier) folgt im nächsten Lauf.

## Stand nach Lauf 21/22: Verbessern statt neu schreiben

Module (Lauf 20/21) holten bei asteroid ~1/10 der Punkte von Version 12 (Lauf 22). Deshalb wieder ein Controller,
der schrittweise verbessert wird: REPLACE des Prüfers → Bearbeitung mit dessen Grund (≤ ~10 Zeilen), als Probe gegen
den alten; schlechter oder Absturz → zurück zum alten. Neu geschrieben erst nach 2 solchen Fehlschlägen.
Ein abstürzender Controller wird mit der Fehlermeldung repariert (höchstens 2×). Menü/Neustart ist kein Ersatzgrund.

## Jeff: Planer + Auslöser (eingebaut, ungetestet auf Kaggle)

Der Spieler kann statt einer Aktion `WHEN: <Bedingung> | <Aktion als JSON>` antworten. Der Dirigent hält die Aktion
scharf; Jeff (`trigger()` in `qwen.py`: derselbe Server, `max_tokens 1`, priority 0) schaut sich pro Aufruf das
neueste Bild an und sagt Ja/Nein. Bei Ja spielt der Dirigent die Aktion.
Höchstens ein Jeff-Aufruf gleichzeitig; der Spieler wird nicht gefragt, solange eine Aktion scharf ist.
Verfällt nach `JEFF_S` (10 s) oder wenn der Entscheidungszähler steigt (Szenenwechsel usw.); dann wird der Spieler
gefragt. Vorbild: System 1/System 2 bei ZETA, Two-Tier-Agent (Orchestrator + Picker) im 0,360-Notebook.

- Bedingungen, die Pixel entscheiden können (Farbe, Abstand), gehören in einen Controller (`WRITE:`): der prüft jeden
  Takt in Millisekunden. Modell-Jeff nur für langsamere Entscheidungen (Menü, Kaufen, Zielwahl).
- Abkürzung: Ja/Nein als Text. Eine Schwelle über `logprobs` (SGLang hat `logprobs`/`top_logprobs` im Chat-Endpunkt)
  erst, wenn Läufe zu viele falsche Ja zeigen.
- Messen im ersten Lauf: `jeff armed / calls / fired / expired` in der Messzeile pro Spiel und die Jeff-Latenz in
  `replies.txt` (Rolle `jeff`). Zum Vergleich: der Drex-Picker im 0,360-Notebook brauchte 195–263 ms pro Bild.

## Lauf 30 (erster Qwen-Lauf) und Änderungen danach

Server nach 541 s bereit, Prioritäten aktiv; Spieler-Antwort im Median 0,4–0,5 s, allein wie neben anderen Rollen.
Geschätzte Scores (120 s): asteroid 0,054, blarglike 0,061, cavebots 0,152, off_line 0,105. Zwei Probleme:
16 % der Spielerantworten endeten an `max_tokens 200` mitten in einer `sequence` (JSONDecodeError), und `WHEN:`
kam nie vor. Danach:
1. Abgeschnittene `sequence` behalten ihre vollständigen Schritte (`action_json`); 85 der 86 Fälle aus Lauf 30 retten.
2. Spieler: Antwort nur aus den Zeilen, ohne Begründung; `max_tokens` 1000 (nur Schutz gegen Endlosschleifen).
3. `WHEN:` steht als zweite Option direkt nach der Aktion, mit einem Beispiel pro Spieltyp.
4. Jede Anfrage: aktuelles Bild zuerst und zuletzt, ältere Bilder einmal dazwischen. Kostet doppelte Bild-Tokens
   und den Prefix-Cache nach dem System-Prompt; im nächsten Lauf an Antwortzeit und Prompt-Tokens pro Rolle messen.

## Lauf 31 und danach: Token-Grenze, Jeff als Sensor, Testvarianten

Lauf 31: keine Formatfehler mehr (79 → 0), Jeff 6 Aufrufe à 0,2 s, 1× ausgelöst; doppeltes Bild ≈ +700 Prompt-Tokens
bei gleicher Antwortzeit. off_line litt unter `{"tool": "write", ...}` als JSON (69×) → wird jetzt wie `WRITE:` gelesen.
- Spieler `max_tokens` 300, aus Lauf 31 abgelesen: alle Antworten außer langen Sequenzen passen (max 189), ein
  Sequenz-Schritt kostet ~27 Tokens, Latenz ≈ 0,42 s + 4,4 ms/Token → höchstens ~1,7 s.
- Jeff als Sensor: ein Controller kann `ASK = {"name": "<Ja/Nein-Frage>"}` (≤ 3) definieren; Jeff beantwortet die
  Fragen reihum, solange er spielt, in `mem["jeff"]` (und `mem["jeff_t"]`: Spielzeit des Bildes). Der Controller
  entscheidet weiter jeden Takt mit Pixeln und nutzt Jeffs letzte Antworten, z. B. ausweichen bei danger, schießen bei
  lined_up.
- Testvarianten (`VARIANT` in `qwen.py`, die Abgabe spielt die Standardwerte): Aktions-Schnittstelle pixel / element
  (Qwen lokalisiert den Namen, Rolle `locate`) / keys; Ausgabeprotokoll json / why (Begründung + json) / line
  (`ACTION: press Space; click 412 230`) / text (freier Satz, einfache Muster); Verlauf text (Notiz + letzte 6 Antworten)
  / last3 (+ Bilder der letzten 3 s) / all (+ Bilder der letzten 12 s, letzte 20 Antworten). `notebook/play.py` spielt
  8 Runden (Basis + je ein Faktor) auf allen 4 Spielen à 60 s und schreibt `variants.json`. Ein Lauf pro Variante:
  Unterschiede zwischen Runden sind Hinweise, keine Belege.

## Lauf 32 (8 Varianten à 60 s) und danach

| Runde | Ø Score | Formatfehler | abgelehnt | Befund |
|---|---|---|---|---|
| baseline (pixel, json, text) | 0,063 | 0 | 10 | |
| act: element | 0,066 | 0 | 0 | weniger Fehlklicks; `locate` 0,2 s |
| act: keys | 0,035 | 29 | 16 | Modell versucht trotzdem die Maus |
| proto: why + json | 0,056 | 0 | 0 | |
| proto: line | 0,060 | 0 | 0 | kürzeste Antworten: blarglike 0,5 statt 1,6 s |
| proto: text | 0,048 | 3 | 107 | Fehler im Satz-Parser („a“ als Taste), nicht im Modell |
| hist: last 3 s | 0,046 | 0 | 0 | +1k Prompt-Tokens |
| hist: last 12 s | 0,019 | 0 | 1 | 6–8k Prompt-Tokens, langsamste Antworten |

Danach: `line` ist Standard; Satz-Parser nimmt nur die Tasten direkt nach dem Verb (227 von 230 Sätzen aus Lauf 32
gültig); jeder Controller muss `ASK` (≥ 1 Frage) haben und `mem["jeff"]` lesen (`JEFF_REQUIRED`), sonst bekommt der
Schreiber einen zweiten Versuch mit dem Hinweis, und der Dirigent lädt ihn nicht. Lauf 33: 4 Runden à 120 s
(json, line, element + json, text).

## Lauf 33: Kernel-Absturz nach 11 von 16 Spielen

Der Notebook-Kernel starb ohne Meldung während off_line in Runde 3 (vermutlich Speicher; ~40 s nach einem neuen
Controller; nicht belegt). Aus dem Log: json 0,022 (171× `{"tool":"REUSE #2"}` abgelehnt), line 0,049 (73×
`hold MouseLeft+…` abgelehnt), element + json 0,060 (3 Spiele). Jeff-Pflicht griff: 0 Controller abgelehnt,
270–420 Sensor-Aufrufe pro Runde. Danach: REUSE/WRITE/KEEP in jeder Schreibweise als JSON-Tool, `MouseLeft`/
`MouseRight` als Maustaste in `line`, `sheet.json` nach jedem Spiel, Notebook-Speicher alle 30 s ins Log.
Lauf 34: nur die beiden besten, line und element + json, à 120 s.

## Lernen: getestete Controller-Vorlagen mit Gate (Ansatz aus SIGame + VALVE)

Grundsatz: der Agent bewertet sich nie selbst. Einziges Signal ist der Rohwert der Score-Leser der Jam-Spiele
(`alexchilton/gga-open-jam-games-test-set`, 33 Spiele mit Leser), gelesen aus dem Spielcode. Die Normwerte des
Datasets deckeln bei 1,0 = Zufalls-Agent, darum Vergleiche über Rohwerte relativ zur eigenen Basis je Spiel.
Aufteilung fest in `learn/split.json`: train 13 / val 10 / test 10, nach Genre und trivial/nicht-trivial gemischt.
Notebook `gga-learn` (`python kaggle_run.py --learn`), nie abgegeben; Ergebnisse nach jedem Spiel in `learn.json`.

- A. Basis (gebaut): der heutige Agent auf val + test, 2 min je Spiel → Rohwert je Spiel, Vergleichsbasis.
- B. Entwickeln (gebaut, `PHASE = 'B'` in `notebook/learn.py`): je Trainingsspiel 4 Versuche à 60 s. Zwischen den
  Versuchen bekommt der Entwickler (`Agent.develop` in `qwen.py`, Denkmodus an, 2500 Denk-Tokens) je Versuch den
  Rohwert, wann er stieg, die Ereignisse, den Controller, der am längsten spielte, und Jeffs Ja-Quote je ASK-Frage
  (`jeff_yes` / `jeff_asked`); sein Controller startet im nächsten Versuch, sobald das Spiel den Startbildschirm
  verlässt (`Agent.seed`; in der Abgabe leer). Der Versuch mit dem besten Rohwert liefert die Vorlage
  (`templates.json`: Spiel, Genre, Beschreibung, Steuerung, Rohwert je Versuch, Code). ≈ 13 × 4 × 75 s + Entwickler
  ≈ 1,5 h + 9 min Serverstart.
- C. Gate (offen): der Agent mit Vorlagen (der Schreiber bekommt die Vorlage des passenden Genres) gegen den Agent
  ohne, gepaart auf val, 2 Durchgänge; übernommen nur bei mittlerem Gewinn ≥ Marge, sonst verworfen.
- D. Test (offen): einmal am Ende auf test; nur das zählt als Beleg.

## Stand 1.12. abends: Läufe 35/36, Wettbewerbsspiele, und was morgen ansteht

Lauf 35 (4 Wettbewerbsspiele × 2 Runden à 120 s, Videos): Mittel 0,068 / 0,061. Größter Verlust: dieselbe wirkungslose
Eingabe auf Menüs (cavebots: Credits 2 min, Klick knapp über OK; asteroid_capitalist: 67 Klicks neben PLAY auf dem
Endbildschirm). Controller hielt weiße Pixel für das grüne Schiff (zielte auf sich, floh an den Rand); off_line ohne
Controller, Orange nie ausgewichen.
Lauf 36 (danach: `objects()` mit self/kind/blocked/area, Klassifizierer, Gefahrenmeldung, Gleich-Eingabe-Ersatz):
asteroid_capitalist 690 / 1120 $ (vorher 470 / 260), off_line 42 / 15 (vorher 80 / 76: Klassifizierer vertauschte
Orange und Blau, der Controller wich dem Falschen aus), cavebots Runde 2 wieder in den Credits (Spieler variierte
die Klicks, der Ersatz griff nie).

Seitdem gebaut, auf Kaggle noch ungetestet:
- Priming: „Überleben zuerst“ für alle Rollen; Genre-Leitfaden und Kennzahl erst in der Notiz-Überarbeitung im Spiel,
  mit den letzten Sekunden als Bildfolge (Lauf 35: die Überarbeitung kopierte die Menü-Notiz).
- C1: Festhängen im Menü über das Bild (dieselbe Menü-Szene `MENU_STUCK_S` = 10 s trotz Eingaben, wie VideoGameBench
  „stuck“ misst), dann Escape und die Start-Kandidaten (Space, Enter, Klicks y 500…300), eine je 1,5 s.
- E3: Klassifizierer nur im Spiel, nur Dinge ≥ 15×15, ≥ 5 Aufrufe gesehen, unähnlich zum Hintergrund; Ausschnitte
  auf ≥ 128 px vergrößert, Farbe als Wort („orange“); höchstens 6 Aufrufe je Spiel; „self“ nie vom Modell;
  Gefahrenmeldung nur, wenn der Brief die Farbe nennt. Grund (See, Symbolize, Act, 2603.11601): Objektlisten helfen
  nur, wenn sie stimmen; selbst erkannte, ungenaue verschlechtern das Spiel.

Offen, Reihenfolge für morgen:
1. Lernen, Phase C (Gate) starten: Vorlagen mit gegen ohne, gepaart auf val. Voraussetzung: Vorlagen aus einem vollen
   Phase-B-Lauf über alle 13 Trainingsspiele mit dem jetzigen Entwickler (bisher nur 3 Spiele, Läufe gga-learn 4/5);
   dafür in `notebook/learn.py` `GAMES = None`, `ATTEMPTS = 4`. Dann Phase C bauen (Schreiber bekommt die Vorlage des
   passenden Genres) und laufen lassen.
2. E1: „self“ aktiv testen: im Kontrolltest kurz links/rechts/hoch/runter und sehen, was sich bewegt (Contingency
   Awareness, Bellemare 2012), statt auf zufällige Tastendrücke zu warten.
3. E2: Arten aus Folgen bestätigen: berührt self eine Farbgruppe und sinken danach Leben/Gesundheit oder endet der Lauf
   → hazard (bestätigt); steigt der Score → pickup. Bestätigung schlägt die Vermutung des Klassifizierers; erst
   bestätigte Gefahren lösen die Bitte um einen Ausweich-Controller aus.
4. C2: Klick-Präzisierung nach GUI-Lens (2608.03270): `locate` auf dem ganzen Bild, dann den Ausschnitt um die
   Schätzung vergrößert erneut, dann Jeff prüfen lassen („liegt die Markierung auf dem Knopf?“).
5. Testlauf auf den 4 Wettbewerbsspielen mit Videos, um C1/E3/Priming zu prüfen.
