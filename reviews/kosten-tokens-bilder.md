# Kosten: Kommentar-Tokens und doppelter Screenshot (Daten v42, Code `1ae9144`)

## Messgrundlage
- **Zeit je Token** (Regression über 63 Rollen-Mediane aus v40–v42, gewichtet mit der Zahl der Aufrufe):
  `Aufrufzeit ≈ 0,13 s + 0,067 s je 1000 Eingabe-Tokens + 0,57 s je 100 Ausgabe-Tokens`.
  → **1 Ausgabe-Token ≈ 5,7 ms, 1 Eingabe-Token ≈ 0,07 ms** (Faktor ≈ 85). Passt zu `serve.log`: Decode bei einer
  Anfrage im Median 152 Tokens/s (EAGLE/MTP, Akzeptanzlänge 2,95). Die Bild-Encoder-Zeit steckt im Achsenabschnitt
  und ist nicht getrennt messbar.
- **Bild-Tokens** (Modellkarte `Qwen/Qwen3.8-Flash-Next`: Patch 16, Merge 2 → 1 Token je 32 × 32 px):
  Screenshot 768 × 480 ≈ **362 Tokens**, 16:9 (768 × 432) ≈ **338**, mit Lineal (790 × 502) ≈ **402**.
- **Prefix-Cache**: laut `serve.log` sind nur **14 %** der Prompt-Tokens gecacht (4,59 Mio. neu, 0,72 Mio. gecacht).
- **Nachgemessen** (`ReqTimeStats` im `serve.log`, 3 311 Anfragen): **Prefill = 73 ms + 87 ms je 1 000 neue Tokens**
  (Bild-Encoder eingeschlossen), Decode 5,4 ms je Ausgabe-Token. Spieler-große Anfragen: 3 686 Tokens, davon im Median
  1 088 gecacht (≈ System-Prompt), 2 691 neu, Prefill 264 ms. Jeff: 904 Tokens, 0 gecacht, Prefill 139 ms.

## 1. Wie viele Ausgabe-Tokens gehen in Kommentare?

Ausgabe je Rolle in v42 (beide Runden, 169 378 Tokens): Spieler 137 267, Analyst 13 488, Schreiber 12 813,
Prüfer 2 866, Jeff 2 698 (je 1 Token), Locate 246.

**Spieler je Spiel** (Anteile an seinen Ausgabe-Tokens; in Echtzeitspielen ohne Denken anteilig nach Zeichen verteilt):

| Spiel / Runde | Ausgabe | Befehl | Status (Progress/State) | anderer Text | Denken |
|---|---|---|---|---|---|
| asteroid default / ruler | 967 / 10 341 | 78 % / 85 % | 22 % / 10 % | 0 % / 6 % | – |
| cavebots default / ruler | 15 848 / 9 227 | 84 % / 85 % | 12 % / 12 % | 5 % / 4 % | – |
| off_line default / ruler | 7 092 / 10 208 | 91 % / 66 % | 8 % / 8 % | 1 % / **26 %** | – |
| blarglike default / ruler | 41 877 / 41 707 | 3 % / 3 % | 1 % / 1 % | **18 % / 31 %** | **79 % / 64 %** |

- **Echtzeitspiele**: Kommentare spielen kaum eine Rolle (0–6 %). Ausnahme off_line ruler (26 %): das ist kein
  Kommentar, sondern Qwens eigenes `<tool_call>…</tool_call>`-XML, das an die ACTION-Zeile angehängt wird
  (bekannt seit F17). Über den ganzen Lauf: 37 Antworten, ≈ 3 000 Tokens, **≈ 17 s** (v41: 3 s, v40: 1 s, Tendenz steigend).
- **blarglike (rundenbasiert)**: Hier liegt fast alles. Denken ≈ 26 700–33 000 Tokens je Spiel (**≈ 150–190 s**).
  Dazu die verlangten Zusatzzeilen „World model“, „Action model“, „Plan“, „Open questions“, „Goal“: 18–31 %
  ≈ 7 500–12 900 Tokens (**≈ 43–74 s je Spiel**). Diese Zeilen sind Absicht (`WORLD`, werden im nächsten Zug
  wieder gezeigt); ob sie etwas bringen, ist nicht gemessen.
- **Schreiber**: Code-Kommentare nur ≈ 3 % (≈ 400 Tokens, ≈ 2 s im ganzen Lauf). **Analyst**: 96 % Fließtext, aber
  das *ist* sein Produkt (Notiz, Lektion); läuft neben dem Spiel, nicht auf dem kritischen Pfad.
  **Prüfer**: ≈ 42 Tokens Begründung je Urteil (wird für den Ersatz-Auftrag gebraucht).

## 2. Was kostet ein zweites Laden des Screenshots?

**Er wird schon heute zweimal geladen.** `qwen.py`, `ask()`: der aktuelle Screenshot steht als erstes *und* als
letztes Element im Prompt („the model reads everything with it in view and answers right after seeing it again“).
Das gilt für alle Rollen, auch für Jeff.

| Posten | Tokens | Zeit je Aufruf | Anteil am Spieler-Aufruf (0,9 s) |
|---|---|---|---|
| zweite Kopie des Screenshots | +338–402 Eingabe | **≈ 0,03 s** (87 ms je 1 000 Tokens, Encoder eingeschlossen) | ≈ 3–4 % |
| zum Vergleich: 5 Ausgabe-Tokens | 5 | ≈ 0,03 s | – |
| ungenutzter Prefix-Cache (Bild steht vor dem festen Kontext) | ≈ 1 100–1 500 feste Kontext-Tokens je Spieler-Aufruf neu (2 691 neu − 2 Bilder − Anzeige-Zoom − Frage; Schätzung) | **≈ 0,10–0,13 s** | ≈ 11–14 % |

- Auf dem kritischen Pfad (Spieler-Aufrufe, 17–90 je Spiel in v42) kostet die zweite Kopie **≈ 0,5–3 s je
  300-s-Spiel**. Jeff (2 698 Aufrufe, läuft parallel) ≈ 80 s Rechenzeit über den ganzen Lauf.
- **Größerer Hebel als das Bild**: Weil der Screenshot ganz vorne steht, endet der Prefix-Cache beim System-Prompt;
  der gleichbleibende Kontext (Brief, Notiz, Lektionen, Messwerte) wird bei jedem Aufruf neu gerechnet.
  Unsicher: wie gut SGLangs Radix-Cache bei diesem Hybridmodell (lineare Attention, Mamba-Zustände, Seitengröße 64)
  überhaupt greift.

## 3. Wo bringt genaueres Hinsehen etwas? (Literatur)

| Quelle | Befund | Bedeutung für uns |
|---|---|---|
| **Anthropic, Vision-Doku** (platform.claude.com/docs/en/build-with-claude/vision) | „Claude works best when images come before text.“ Bild-Tokens = ⌈B/28⌉ × ⌈H/28⌉. | Erstes Bild vorne ist richtig. |
| **Anthropic, Computer-Use-Doku** (…/agents-and-tools/tool-use/computer-use-tool) | Für Klicks: „place the instruction text *before* the screenshot image … improves click accuracy.“ Eigene `zoom`-Aktion: Region in voller Auflösung, „to read small text or dense UI that isn't legible in a downscaled full screenshot“; Koordinaten bleiben im Maß des ganzen Screenshots. | Unser zweites Bild *nach* der Frage entspricht genau dieser Empfehlung; Zoom ist bei Anthropic ein eigener, gezielter Schritt, kein Dauer-Doppelbild. |
| **Anthropic, „Developing a computer use model“** (2024) | Claude „counts how many pixels … it needs to move a cursor“; „Training Claude to count pixels accurately was critical.“ | Klickgenauigkeit ist ein Zählproblem → Lineal (F66/F68). |
| **Second-Look Prompting**, arXiv 2611.30909 (gelesen S. 1–10, 30–31) | ⟨Bild, Frage, Bild, Frage⟩ verbessert alle 12 Modelle (+0,8 Punkte im Mittel; Qwen3.8-27B +2,2 bis +3,1). ⟨Bild, Frage, Bild⟩ (unser Aufbau) +0,5. Zweite Kopie in **halber Auflösung** ist billiger und minimal besser. Latenz ±0,16 s. **Aber**: Grounding (RefCOCOg) −1,1 Punkte. | Unser Doppelbild ist für Entscheidungen gut begründet; für reine Koordinaten-Fragen kann es leicht schaden. |
| **Why Looking Again Works**, arXiv 2612.08138 (gelesen S. 1–2, 7–10, 18–26) | Dasselbe Vollbild nochmal: **kein** Gewinn (0,529 vs. 0,494 direkt). Ein **Ausschnitt** des Ziels: +26 Punkte (V*), +7–17 (ZoomBench, auch Qwen3.8). Der Gewinn kommt vom Vergrößern („compaction“), nicht von neuen Pixeln. | Für kleine Ziele hilft der Zoom-Ausschnitt (wie C2/Locate), nicht das Doppelbild. |
| **What Does a Zoom Actually Add?**, arXiv 2611.26904 (gelesen S. 1–6, 8, 11, 22) | Schon gesehene Pixel vergrößert retten 47–73 % der Zoom-Fälle; nützliche Vergrößerung 6–12× bei Objekten, **4× bei Text** (danach schlechter). Nur Ausschnitte auf das Ziel helfen (Schein-Ausschnitt 1–3 %). | Anzeige-Zoom (bis 3×) passt; Klick-Zoom darf stärker vergrößern. |
| bereits in F56: UI-Zoomer 2604.14113, GroundCascade 2611.13177, MHVF 2610.17792 | Zoom nur bei Unsicherheit; immer zoomen kann schaden. | Gezielt statt pauschal. |

## Empfehlungen (nach Wirkung pro Aufwand)

1. **`<tool_call>`-XML lesen statt abschneiden** (korrigiert, siehe `umsetzung-kosten-vorschlaege.md`): 30 von 39 sind Kopien der ACTION-Zeile, aber 9 enthalten einen Schreiber-Auftrag, der heute verloren geht. Ein Stopp würde ≈ 17 s sparen und diese Aufträge endgültig abschneiden.
2. **Festen Kontext vor das erste Bild** (System → Brief/Notiz/Lektionen → Bild → Frage → Bild): macht den Kontext
   cachebar, ≈ 0,10–0,13 s je Spieler-Aufruf. Bild-vor-Frage bleibt erhalten (Anthropic, SLP). Risiko: Verhalten
   ändert sich; vorher messen, ob der Cache bei diesem Hybridmodell greift (`#cached-token` im `serve.log`).
3. **Zweite Kopie in halber Auflösung** (SLP-half): spart ~170–200 Tokens je Aufruf, laut Paper gleich gut oder besser. Klein.
4. **Für Klicks gezielt zoomen statt doppelt laden**: Locate/C2 mit Vergrößerung ≥ 4× (Objekte bis 6–12×) auch für
   benannte Spielfeld-Klicks; kostet einen Locate-Aufruf (Median 0,2 s, 825 Tokens). Das ist der Prozess, bei dem genaueres
   Hinsehen messbar hilft (2612.08138, 2611.26904).
5. **blarglike**: Die großen Posten sind Denken (150–190 s) und die World-Zeilen (43–74 s) – nicht die Bilder.

## Unsicher / nicht gemessen
- Encoder-Zeit steckt in den 87 ms je 1 000 Tokens; getrennt ist sie nicht messbar.
- Zeichen→Token-Umrechnung ist geschätzt (4,3 Zeichen/Token, kalibriert an Analyst/Prüfer); Ziffern in Befehlen zerfallen in mehr Tokens.
- Ob das Doppelbild in *unseren* Spielen hilft, ist nicht A/B-getestet; die Paper messen Benchmarks, nicht Spiele.
