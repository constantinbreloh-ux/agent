---
name: review-run
description: Prüf-Schleife für einen fertigen Kaggle-Lauf des GGA-Autopiloten. Findet die größten Probleme (verlorene Spielzeit, Score-Wirkung), belegt jedes mit Log, Modellantwort, Videobild und Codestelle, gleicht mit WORKGRAPH ab und schlägt allgemeine Lösungsansätze vor. Use when a run (runs/<version> or runs/latest) has finished and the user asks what went wrong, what to fix next, or for a review of a run.
allowed-tools: Read, Grep, Glob, Write, Bash(python3 .claude/skills/review-run/timeline.py:*), Bash(python kaggle_run.py --fetch), Bash(ffmpeg:*), Bash(ffprobe:*), Bash(git log:*), Bash(git show:*), mcp__abf140de-378e-4909-b4d5-c5cffb3909e9__discover_papers, mcp__abf140de-378e-4909-b4d5-c5cffb3909e9__get_paper_content
---

# Lauf prüfen (review-run)

Du bekommst einen fertigen Lauf und sollst herausfinden, **wo der Agent Spielzeit und Punkte verliert**,
jedes Problem **belegen** und **allgemeine** Lösungsansätze vorschlagen. Du änderst dabei keinen Spielcode
und startest keinen Kaggle-Lauf. Am Ende steht ein Bericht unter `reviews/review-<version>.md`.

## Regeln, bevor du anfängst

- Lies `CLAUDE.md` und `WORKGRAPH.md` (Ziel, Befunde F…, Plan, gescheiterte Versuche). Was dort steht, gilt.
- **Nie `python kaggle_run.py` ohne Flags**: das startet einen GPU-Lauf und kostet Kontingent des Nutzers.
  Erlaubt ist nur das Herunterladen: `python kaggle_run.py --fetch`. Hängt der Status-Aufruf an 429,
  rufe direkt `python -c "import kaggle_run; kaggle_run.fetch('latest')"` auf (das Listen geht trotz 429).
  Fehlt `kagglesdk`: `pip install kagglesdk`.
- Prüfe, welcher Code lief: `runs/<v>/autopilot.py` mit `git show <commit>:autopilot.py` vergleichen.
  Codestellen im Bericht beziehen sich auf den aktuellen Stand; nenne Fixes, die nach dem Lauf kamen.
- **Nichts erfinden.** Ein Problem ohne Beleg wird verworfen oder als „unsicher“ markiert.
- Lösungen sind **allgemein** (gelten für unbekannte Spiele), nie auf ein Spiel zugeschnitten.

## Die Dateien eines Laufs

| Datei | Was drin ist |
|---|---|
| `sheet.json` | Liste, ein Eintrag je Spiel: Score-Schätzung, Versuche, Game Overs, Rollen, Controller-Anteil, Lektionen, Notiz … |
| `log.txt` | JSON-Zeilen; je Spiel eine Zeile `Events: [(t, text), …]` (Reihenfolge wie in sheet.json) |
| `replies.txt` | Jede Modellantwort: `=== <t> s, <rolle>: <anlass> (<dauer> s, <tokens> tokens, …)`, Spiele getrennt durch `##### <spiel>` |
| `serve.log` | Server (SGLang); nur bei Verdacht auf Ausfälle |
| `video_<spiel>_1/*.webm` | Bildschirmvideo; liegt etwa 5–15 s **hinter** der Spielzeit (Seitenaufbau). Versatz an einem Ereignis eichen (z. B. Game Over). |

## Schritt 1: Belege sammeln (Zeitleiste je Spiel)

1. Kennzahlen: `sheet.json` je Spiel lesen (score / estimated score, best reading, attempts, game overs at s,
   controller share, idle share, reply failures, checker verdicts, lessons, note).
2. Zeitleiste bauen:
   ```
   python3 .claude/skills/review-run/timeline.py runs/<v> --out <scratchpad>/<v>
   ```
   Das druckt je Spiel 10-s-Fenster (Zustand laut Spieler, höchster Progress, Antworten, Fehler, Flags
   M = Menü klemmt, N = kein Fortschritt, G = Game Over) und schreibt `<spiel>.events` und `<spiel>.player`
   (eine Zeile je Spieler-Antwort: Zeit, Anlass, Progress, State, ACTION) zum Nachschlagen.
3. **Sekunden zählen**: Wo vergeht Zeit ohne Fortschritt? Typische Muster: Zustand `game_over`/`level_end`/`menu`
   über viele Fenster; dieselbe ACTION viele Male hintereinander; Fenster ohne Spieler-Antwort, in denen ein
   Controller läuft, der Prüfer aber „stuck“ sagt; lange Antwortzeiten (Spalte Dauer ≥ 5 s, „1700 tokens“ = Denken
   abgeschnitten); `cut, asked again` (Nachfrage nach abgeschnittener Antwort).
   Nützlich: Serien gleicher Aktionen zählen (`<spiel>.player`, gleiche ACTION ≥ 5× hintereinander).
4. Video ansehen, wo die Zeitleiste auffällt:
   `ffmpeg -loglevel error -ss <s> -i <video> -frames:v 1 -vf scale=800:-1 <scratchpad>/x.png` (dann mit Read
   ansehen), für Abläufe ein Kachelbild: `-ss <s> -t 32 -vf "fps=1,scale=200:-1,tile=8x4" -frames:v 1`.
   Achte auf Text im Spiel (Fehlermeldungen, Regeln auf dem Startbild, Ergebnis-Bildschirm).

## Schritt 2: Kandidaten aufstellen und ordnen

- Schreib jeden Verdacht als eine Zeile: Problem, betroffene Spiele, verlorene Sekunden (summiert über alle
  Spiele), vermutete Score-Wirkung.
- Ordne nach verlorenen Sekunden bzw. Score-Wirkung **über alle Spiele**. Ein Problem, das in mehreren Spielen
  auftritt (allgemeine Ursache), steht vor einem gleich großen, das nur ein Spiel trifft.
- Fasse Symptome mit derselben Ursache zusammen, trenne verschiedene Ursachen desselben Symptoms
  (z. B. „falscher Klick“ und „Hilfe greift zu spät“ beim selben Ergebnis-Bildschirm).

## Schritt 3: Jeden Kandidaten prüfen

Für jeden Kandidaten brauchst du **drei Belege**:
1. **Log/Antwort**: Spiel + Zeit + Zitat aus `*.events` oder `replies.txt`.
2. **Videobild**: Spielzeit (und Videozeit), was zu sehen ist.
3. **Codestelle** als `datei:zeile` (aktueller Stand), die das Verhalten verursacht oder hätte verhindern sollen.
   Wo möglich, die Ursache offline nachstellen, z. B. eine gespeicherte Antwort durch `qwen.parse` schicken
   (gga.protocol wie in `test_agent.py` als Attrappe einsetzen; Skript in den Scratchpad, nicht ins Repo).

Sicherheit: **hoch** = alle drei Belege und Ursache nachgestellt; **mittel** = Belege da, Ursache plausibel;
**unsicher** = ein Beleg fehlt. Ohne jeden Beleg: streichen.

## Schritt 4: Gegenprüfung mit WORKGRAPH

- Steht das Problem schon in WORKGRAPH (Befunde, Plan, gescheiterte Versuche, Retracted)? `grep` nach
  Spielname, Stichwort, Codefunktion.
- Wenn ja: Was wurde versucht, und **warum hat es nicht gereicht**? (Nicht gebaut? Gebaut, aber im Lauf nicht
  ausgelöst? Ausgelöst, aber deckt nur einen Teil ab?) Ein schon verworfener Ansatz wird nicht wieder empfohlen,
  außer du nennst, was diesmal anders ist.
- Fixes, die nach dem Lauf committed wurden (ungetestet), ausdrücklich nennen und sagen, welchen Teil sie
  abdecken und welchen nicht.

## Schritt 5: Lösungsansätze

Je Problem 1–3 Ansätze, jeweils mit:
- **Was** (allgemein, keine Spielnamen im Code), **wo** (Codestelle),
- **erwartete Wirkung** (Sekunden oder Score, grob, mit Begründung aus den Belegen),
- **Risiko** (was kann es in anderen Spielen kaputt machen?),
- **Literatur**, wo passend: alphaXiv/arXiv-Suche (`discover_papers`), nur echte Paper mit ID, die du
  zumindest im Abstract gelesen hast. Sag, was du gelesen hast. Keine persönlichen Daten in Suchanfragen.

## Schritt 6: Schleife und Abbruch

Der Artikel nennt keine Abbruchbedingung; diese gilt hier:
- **Höchstens 3 Runden.** Eine Runde = Schritte 2–5 für die noch ungeprüften Kandidaten.
- Nach jeder Runde neu ordnen (geprüfte Sekunden statt geschätzter).
- **Schluss**, sobald eine Runde **kein neues belegtes Problem unter die Top 5** bringt, spätestens nach Runde 3.
- Im Bericht kurz festhalten, was jede Runde gebracht hat und warum Schluss war.

## Schritt 7: Bericht

Datei `reviews/review-<version>.md`, auf Deutsch, kurz:
1. Kopf: Lauf, Code-Stand, Spiele, Score je Spiel, Runden der Schleife.
2. **Tabelle**: Rang | Problem | betroffene Spiele | verlorene Sekunden | Beleg (Spiel + Zeit) | Codestelle | Sicherheit.
3. Je Problem: Belege (Log, Video, Code), Gegenprüfung WORKGRAPH, Ansätze mit Wirkung/Risiko/Literatur, „warum“.
4. Verworfene/unsichere Kandidaten mit Grund.
5. Was übersprungen wurde und welches Risiko bleibt.

Danach: WORKGRAPH nur ergänzen, wenn der Nutzer das will oder ein neuer Befund feststeht (Regel in CLAUDE.md);
Bericht und Skill committen und auf den Entwicklungs-Branch pushen (kein PR ohne Auftrag).
