# Umsetzung der Kosten-Vorschläge 1, 2, 4, 5 (Code-Stand `1ae9144`)

Messgrundlage (v42, `ReqTimeStats` im `serve.log`): Prefill = 73 ms + 87 ms je 1 000 neue Tokens, Decode 5,4 ms je
Ausgabe-Token. Spieler-Aufruf: 3 686 Eingabe-Tokens, 1 088 gecacht, Prefill 264 ms, Antwort ≈ 0,9 s.
Alles unten ist ein **Vorschlag** (nicht eingebaut, nicht getestet). Jeder Punkt hat einen Zähler, damit der nächste
Lauf zeigt, ob er wirkt.

---

## 1. Das `<tool_call>`-XML lesen statt abschneiden (korrigiert)

**Was das XML ist.** Qwen ist darauf trainiert, Werkzeuge in einem eigenen Format aufzurufen:
`<tool_call><function=NAME><parameter=KEY>WERT</parameter></function></tool_call>`. Der Server könnte das in
strukturierte `tool_calls` umwandeln (`--tool-call-parser qwen3_coder`), aber nur, wenn eine Anfrage eine `tools`-Liste
mitschickt. Wir schicken keine, also bleibt das XML Text in der Antwort, und `parse()` liest nur ACTION-/WRITE-Zeilen:
**das XML wird heute komplett ignoriert.** Die Funktionsnamen erfindet das Modell (`submit`, `call`, `click`, `write`).

**Was drinsteht** (v42, 39 Spieler-Antworten mit XML):
- 30-mal eine **Kopie der ACTION-Zeile** (`<function=call><parameter=cmd> press ArrowLeft; wait 300`) – harmlos, nur Tokens.
- **9-mal ein Auftrag an den Schreiber** (`<function=write><parameter=goal> Stay on the green line …`), während die
  ACTION-Zeile eine Aktion spielt. Das Modell wollte beides: jetzt spielen *und* einen Controller bestellen. Alle 9 in der
  Lineal-Runde: off_line 6 (23,6 / 31,2 / 33,4 / 52,8 / 279,0 s, einer bei 0,2 s), asteroid 2, cavebots 1. Danach kam kein
  „writer asked“ – **die Aufträge gingen verloren**. In off_line hatte der Dirigent bei 33,6 s sogar selbst gesagt „ask the
  writer for a controller“; der Spieler tat es, im XML. off_line ruler hatte Controller-Anteil 0,04 (plausibel ein Grund,
  nicht bewiesen).
- Warum das XML-Format? Ein `WRITE:`-Zeile gewinnt in `parse()` gegen die Aktion (`qwen.py`, `parse`: WRITE wird zuerst
  geprüft und allein zurückgegeben). „Spielen *und* bestellen“ geht im Textformat nicht – das XML ist der Ausweg des Modells.

**Darum: nicht bei `<tool_call>` stoppen** (das würde die 9 Aufträge endgültig wegschneiden), sondern einen
Schreib-Auftrag im XML *zusätzlich* zur Aktion ausführen.

`qwen.py`, in `parse()` vor dem `return` der Aktion:

```python
XML_WRITE = re.compile(r'<tool_call>\s*<function=write>\s*<parameter=goal>\s*(.+?)\s*</parameter>', re.S | re.I)

    params = to_pixels(params, width, height)
    targets = named(params)
    decision = {'tool': choice['tool'], 'params': params, **({'targets': targets} if targets else {})}
    # F69: v42 ruler, 9 replies played an action and asked the writer in Qwen's own tool format; it was ignored
    extra = XML_WRITE.search(reply)
    if extra:
        decision['also_write'] = extra.group(1).strip()[:400]
    return decision
```

`autopilot.py`, bei der Entscheidungs-Verarbeitung (neben dem `'write' in decision`-Zweig, `autopilot.py:1385`), bevor die
Aktion zurückgegeben wird:

```python
if decision.get('also_write') and self.writing is None:
    self.writing = decision['also_write']
    self._job('writer', 'writer', self.write, self._obs, self.writing)
    self.events.append((t, f'writer asked (tool_call XML, the action plays too): {self.writing[:80]}'))
    self.stats['xml writes'] += 1
```

Optional zusätzlich im Spieler-Prompt eine Zeile: „You may add `WRITE: <goal>` on its own line after the ACTION line to play
now and ask for a controller.“ – dann muss `parse()` WRITE + ACTION gemeinsam annehmen (gleiches `also_write`).

**Test**: eine gespeicherte v42-Antwort (ruler/off_line 23,6 s) durch `parse()` schicken → Aktion *und* `also_write`.
**Wirkung**: verlorene Controller-Bestellungen kommen an (v42: 9). Die 30 Kopien kosten weiter ≈ 80 Tokens je Stück
(≈ 13 s je Lauf) – das ist es nicht wert, sie mit einem Stopp zu riskieren. **Risiko**: gering; ein Schreib-Auftrag startet
nur, wenn gerade keiner läuft.

---

## 2. Festen Kontext vor das erste Bild (Prefix-Cache)

**Grund.** Heute: `[System] → [Screenshot] → [Kontext] → [ältere Bilder] → [Anzeige-Zoom] → [Frage] → [Screenshot]`.
Der Cache kann nur einen *gleichen Anfang* wiederverwenden; weil sich der Screenshot jedes Mal ändert, endet der gemeinsame
Anfang nach dem System-Prompt (gemessen: 1 088 von 3 686 Tokens gecacht). Der Kontext (Brief, Notiz, Messgröße, Regeln,
Lektionen, Stufen …) ist aber über viele Züge gleich und wird jedes Mal neu gerechnet. Der Server ist dafür eingerichtet:
`--enable-cache-report`, `mamba_radix_cache_strategy='extra_buffer'`, `mamba_track_interval=64` (Zustand alle 64 Tokens).

**Was sich je Zug ändert** (`context()`, `qwen.py:902`): nur *Board*, *World model* und *Named clicks measured*.
Alles andere ändert sich selten (neue Notiz, Lektion nach einem Tod, Stufe erreicht).

**Neue Reihenfolge:** `[System] → [fester Kontext] → [Screenshot] → [ältere Bilder] → [Zug-Kontext] → [Zoom] → [Frage] → [Screenshot]`.
Bild-vor-Frage bleibt (Anthropic: Bilder vor Text; SLP 2611.30909: Bild, Frage, Bild), und die Anweisung steht weiter vor
dem letzten Screenshot (Anthropic Computer Use: Anweisung vor dem Screenshot verbessert Klicks).

**Code** (`qwen.py`):

```python
def context(self, obs, view):   # unchanged for every other caller
    return self.context_static(obs, view) + self.context_moves(view)

def context_static(self, obs, view):
    """F69: the part that stays the same for many moves, put before the screen so the server can cache it."""
    metric = view['metric']
    return (self.brief(obs) + f"Game note:\n{self.note_text(view)}\n"
            + ...                       # wie bisher bis einschließlich Playbook
            + (principles(view['note']) + '\n' if view.get('principles') and principles(view['note']) else '')
            + (f"Playbook from a similar game ...")   # Template wie bisher
            )                           # ohne Board, World, Clicks

@staticmethod
def context_moves(view):
    """What changes every move: after the screen."""
    return ((f"Board you wrote before your last move:\n{view['board']}\n" if view.get('board') else '')
            + (f"Your world model from your last move:\n{view['world']}\n" if view.get('world') else '')
            + ('Named clicks measured this game, x y on the 0-999 grid (did the screen answer?):\n'
               + '\n'.join(view['clicks']) + '\n' if view.get('clicks') else ''))
```

In `Agent.ask(..., lead='', moves='', ...)`:

```python
content = [*([{'type': 'text', 'text': lead}] if lead else []), now, *older,
           *([{'type': 'text', 'text': moves}] if moves else []),
           *([{'type': 'text', 'text': ZOOM_TEXT}, {'type': 'image_url', ...}] if enlarged else []),
           {'type': 'text', 'text': text}, now]
```

In `think()` (drei Spieler-Aufrufe + Nachfrage): `lead=self.context_static(obs, view), moves=self.context_moves(view)`.

**Messen statt glauben.** `chat()` gibt die gecachten Tokens mit zurück und `ask()` legt sie in `Agent.replies`:

```python
cached = ((out['usage'].get('prompt_tokens_details') or {}).get('cached_tokens'))
```

Im Sheet je Rolle „tok cached“ neben „tok in“. Erwartung: Spieler von ≈ 1 088 auf ≈ 2 200–2 600 gecachte Tokens.

**Wirkung.** ≈ 1 100–1 500 Tokens weniger Prefill je Spieler-Aufruf → **≈ 0,10–0,13 s** (≈ 11–14 % von 0,9 s), in
Echtzeitspielen also mehr Züge pro Minute. Für Jeff (904 Tokens, 0 gecacht) dasselbe Muster: Brief + Bedingung vor das
Bild, ≈ 10–20 ms je Aufruf, aber 2 700 Aufrufe je Lauf. **Risiko.** Das Modell liest den Kontext jetzt, bevor es das Bild
sieht – das kann Antworten verändern (ein A/B-Lauf nötig). Ob der Hybrid-Cache bei 64-Token-Schritten wirklich trifft, zeigt
erst „tok cached“.

---

## 4. Gezielt zoomen statt doppelt laden (Klicks im Spielfeld)

**Grund.** Dasselbe Vollbild ein zweites Mal hilft bei kleinen Zielen nicht (2612.08138: 0,529 gegen 0,494 ohne);
ein vergrößerter Ausschnitt um das Ziel hilft stark (+7 bis +26 Punkte; der Gewinn kommt vom Vergrößern). Nützlich sind
6–12× bei Objekten, ≈ 4× bei Text (2611.26904). Zoom nur bei Unsicherheit, nicht immer (UI-Zoomer 2604.14113,
GroundCascade 2611.13177, F56). Heute läuft C2 (Ausschnitt + Locate + Jeff-Ring) nur in langsamen Spielen und auf Menüs
(`qwen.py:1015`); im Echtzeit-Spielfeld nie. Gleichzeitig weiß der Dirigent seit Plan 34 genau, wann ein Spielfeld-Klick
nichts bewirkt hat (`_got_jeff_effect`, `autopilot.py:2218`; v42 cavebots: 18 von 27 Prüfungen „nichts“). Das ist das
Unsicherheitssignal.

**Vergrößerung heute:** Das Modell sieht den ganzen Bildschirm auf 768 px. Ein Ausschnitt mit Anteil *z* auf 768 px
vergrößert um 1/*z*: `ZOOM_MENU=0.7` → 1,4×, `ZOOM=0.3` → 3,3×. Vorschlag: zweistufig, 0,7 (das Ziel liegt sicher im
Ausschnitt, auch wenn der Spieler 25 % daneben lag) und dann 0,15 (6,7×) um den gefundenen Punkt.

**Code.**

`autopilot.py` – nach einem „nichts passiert“ ein Zeitfenster zum Nachsehen öffnen:

```python
RELOOK_S = 20   # F69: after a play-field input did nothing (Jeff), named clicks are looked up for this long

# in _got_jeff_effect, im Zweig "changed is False":
self.relook_until = t + RELOOK_S

# in _view(...):
'relook': getattr(self, 'relook_until', 0) > t,
```

`qwen.py` – im Spieler-Pfad und in `refine`:

```python
ZOOM_FINE = 0.15   # F69: second stage around the found spot, ~6.7x (2611.26904: objects gain up to 6-12x)

relook = bool(view.get('relook')) and not view.get('slow') and not on_menu
if targets and (view.get('slow') or on_menu or relook):
    menu = on_menu and not view.get('slow')
    self.refine(obs, decision['params']['steps'], targets[:1] if relook else targets[:ZOOM_CLICKS], menu, fine=relook)

def refine(self, obs, steps, targets, menu=False, fine=False):
    arm = 'relook' if fine else 'menu' if menu else 'refined' if self.c2_moves % 2 == 0 else 'control'
    ...
    for i, name in targets:
        x, y = steps[i]['x'], steps[i]['y']
        spot = self.pinpoint(obs, x, y, name, ZOOM_MENU if (menu or fine) else ZOOM)
        if fine and spot:   # coarse-to-fine: the wide crop finds the thing, the narrow one places the click
            spot = self.pinpoint(obs, *spot, name, ZOOM_FINE) or spot
        found.append((i, name, x, y, spot))
    ...
    if arm in ('refined', 'menu', 'relook'):   # Schritte verschieben wie bisher
```

`c2_outcome` zählt dann automatisch „C2 relook moves / answered“.

**Kosten.** Je Stufe ein Locate (Median 0,2 s) und bis zu zwei Jeff-Ringe (je 0,2 s) → ≤ 0,6 s, zweistufig ≤ 1,2 s, und nur
für den ersten benannten Klick und nur in den 20 s nach einem Fehlschlag. **Wirkung.** Unsicher: hilft, wenn der Spieler das
richtige *Ding* meint, aber die Koordinate verfehlt (Knopf, Gegenstand). Hilft nicht, wenn der Name selbst falsch ist
(cavebots: „dig block“ – jeder Block passt zum Namen). Dafür ist das Lineal da (F68). **Risiko.** F61: C2 hat auf einem
Spielfeld schon einmal zehn Grabklicks auf einen Punkt gezogen – die bestehende „merged kept“-Regel bleibt aktiv, und
`targets[:1]` begrenzt den Schaden.

---

## 5. blarglike: Denken und World-Zeilen kürzer

**Grund.** In rundenbasierten Spielen ist der Spieler der ganze kritische Pfad. v42 blarglike: Denken 64–79 % der Ausgabe
(≈ 150–190 s je Spiel), 16/17 Gedanken enden genau bei 1 300 Tokens (`300 + 200 + 800`), danach eine zweite Antwort mit dem
weitergetragenen Gedanken. Die vorhandene Bremse `THINK_CUTS = 2` greift nie, weil sie nur zählt, wenn *auch* die zweite
Antwort keinen Befehl hat (`qwen.py:986`) – das kommt fast nie vor. Dazu die fünf World-Zeilen nach jedem Zug: 18–31 %
der Ausgabe (≈ 43–74 s je Spiel); eingeführt in F41 nach dem ARC-AGI-3-Vorbild, Nutzen nie gemessen; nur die
„Action model“-Zeile war dort nachweislich inhaltlich nützlich.

**5a – nach 2 abgeschnittenen Gedanken einen Zug ohne Denken** (`qwen.py`, `think()`):

```python
REST_AFTER_CUTS = 2   # F69: two thoughts in a row ran to max_tokens: the next move is played without thinking

rest = self.thought_cuts >= REST_AFTER_CUTS
thinking = self.cut_thoughts < THINK_CUTS and not rest
THOUGHT.text = ''
reply = '' if not thinking else self.ask(...)          # wie bisher
if rest:
    self.thought_cuts = 0                              # one move rested, the next one thinks again
    self.stats['moves rested from thinking'] += 1
elif thinking:
    self.thought_cuts = 0 if reply.strip() else self.thought_cuts + 1
```

und in `Agent._reset`: `self.thought_cuts = 0`. Der Zug ohne Denken läuft durch den schon vorhandenen Zweig
„(no thinking)“. **Wirkung.** Bei 16 Abbrüchen ≈ 5 gesparte Gedanken × 7,6 s ≈ **35–40 s je Spiel**. **Risiko.** Diese Züge
sind schlechter; da der Score dort seit v39 bei 2 steht und das Brett-Lesen der Engpass ist (F66), ist die Zeit wichtiger.

**5b – World-Zeilen auf drei kurze Zeilen** (`qwen.py:350`):

```python
WORLD = ('After your ACTION line, update your notes, one short line each (at most 15 words):\n'
         'Action model: <what each input you tried did, and what did nothing>\n'
         'Open questions: <the one thing you do not know yet, and the move that would tell>\n'
         'Plan: <the next 1-3 moves>\n')
WORLD_TOKENS = 100
```

`world_of` liest weiter dieselben Labels (`WORLD_LABELS`), es fallen nur „World model“ und „Goal“ weg (das Ziel steht
schon in der Notiz, das Bild zeigt den Zustand). **Wirkung.** etwa die Hälfte der 7 500–12 900 Tokens → **≈ 20–35 s je
Spiel**. **Risiko.** Geringer; die nachweislich nützliche Zeile bleibt.

---

## Reihenfolge und Prüfung

1 (XML-Auftrag lesen) und 5a zuerst (klein, sicher, sofort messbar), dann 2 mit „tok cached“, 4 und 5b zuletzt. Ein Testlauf mit den
Zählern „xml writes“, „tok cached“, „C2 relook moves / answered“, „moves rested from thinking“ zeigt, ob jeder Punkt
greift. `python test_agent.py` muss grün bleiben; die neuen Tests gehören dazu.

---

## Abwägung: alle Befehle im nativen XML-Tool-Format?

| | Daten / Quelle | Bedeutung |
|---|---|---|
| Fehlerquote heute (Textformat) | v40 6/429, v41 3/250, v42 27/585, davon 24 der behobene `keyup`-Fehler → ≈ 0,5–1,4 % | wenig zu gewinnen |
| Mehrkosten XML | Median +82 Zeichen je Antwort (21 XML-Kopien in v42) ≈ 25–30 Tokens ≈ **0,13–0,16 s je Spieler-Aufruf** (≈ 15 % von 0,9 s); ≈ 85 s je Lauf | spürbar in Echtzeitspielen |
| Lange Ketten | cavebots-Ketten mit bis zu 48 Schritten; nativ wären das 48 Aufrufe oder ein `act(cmd)` | Ketten sind unsere Stärke (2608.06370: Skript-/Code-Aktionen ≥ JSON-Aufrufe bei 11/14 Modellen, JSON verliert Aufrufe bei großer Zahl) |
| Schema-Wahl | 2609.34971: dieselbe Aufgabe 0–97 % je nach Werkzeug-Schema, modellabhängig; „alles in ein Werkzeug“ (merged) −19 Punkte im Median, bei Qwen3.5-27B bis −0,67 | ein Umstieg ist ein unbekanntes Risiko, nur per A/B-Lauf zu klären |
| Format an sich | 2610.12056: der „Struktur-Aufschlag“ kommt von Antwort-vor-Begründung, nicht von XML; Begründung zuerst, dann XML ist so gut wie frei | unser Aufbau (Progress/State, dann ACTION) ist schon richtig herum |
| Abgeschnittene Antworten | `trim_cut` rettet heute die gültigen Kettenteile; ein abgeschnittenes XML ist ganz verloren | Rückschritt |
| Was das Modell wirklich wollte | 9 der 39 XML-Fälle: spielen *und* Controller bestellen – das Textformat erlaubt nur eins | das ist die eigentliche Lücke |

**Empfehlung:** nicht umstellen, sondern (a) XML als gleichwertige Eingabe *lesen* (toleranter Leser, kostet nichts) und
(b) im Textformat `ACTION` + `WRITE` zusammen erlauben. Ein natives Tool-Format nur als eigene Variante in einem Testlauf
(Zähler: Formatfehler, Ausgabe-Tokens je Aufruf, Antwortzeit, Score), falls die XML-Ausweichfälle weiter steigen.

```python
XML_CALL = re.compile(r'<tool_call>\s*<function=([^>\s]+)>(.*?)(?:</function>|</tool_call>|$)', re.S)
XML_PARAM = re.compile(r'<parameter=([^>\s]+)>\s*(.*?)\s*(?:</parameter>|(?=<parameter=)|$)', re.S)

def xml_calls(reply):
    """Qwen's own tool format -> [(function, {parameter: value})] (v42: 39 player replies used it)."""
    return [(f.lower(), dict(XML_PARAM.findall(body)) or {'text': body.strip()}) for f, body in XML_CALL.findall(reply)]

# parse(): (b) WRITE next to an ACTION line no longer drops the action
write = re.search(r'^\s*WRITE:\s*(.+)$', reply, re.M)
if write and re.search(r'^\s*ACTION:\s*(?!WRITE)', reply, re.M):
    also_write = write.group(1).strip()        # play the action, ask the writer too
# ... am Ende, Aktion gebaut:
for fn, params in xml_calls(reply):
    if fn == 'write' and not also_write:
        also_write = (params.get('goal') or params.get('text') or '')[:400]
# kein ACTION/WHEN/WRITE gefunden, aber XML da: den ersten Befehl daraus nehmen (cmd/action/text), sonst wie bisher Fehler
```
