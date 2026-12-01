# Eine GPU, viele Rollen: Continuous Batching und Priority Scheduling in vLLM

Stand: 30.11.2026 · Gilt für: vLLM 0.34.0, Gemma 4 31B QAT w4a16, 1× RTX Pro 6000

## 1. Wie ich vLLM heute nutze

Ein `vllm serve` mit `--max-model-len 16384 --gpu-memory-utilization 0.9 --max-num-seqs 8 --limit-mm-per-prompt {"image": 6} --scheduling-policy priority` bedient alle Rollen.
Jede Anfrage ist ein einzelner Chat-Aufruf ohne Streaming (`temperature 0`, `max_tokens` von 30 bis 1500, `priority` 0 für den Spieler und 1 für den Rest, Timeout 85 s). Dazu kommen bis zu 6 Bilder (768 px), hinter einem gleichbleibenden „lead“-Text, damit der Prefix-Cache greifen kann (`notebook/setup.py`, `gemma.py`).
**Vermuteter Engpass:** Priority wirkt in 0.34.0 nur auf die Warteschlange und darauf, wer bei vollem KV-Cache verdrängt wird. Bei höchstens 3 gleichzeitigen Anfragen und `--max-num-seqs 8` wartet aber nie jemand. Der Spieler teilt sich deshalb jeden GPU-Schritt gleichberechtigt mit dem Schreiber, der 1500 Tokens erzeugt, und mit den großen Bild-Prefills der anderen Rollen.

### Nachgeprüft im Quellcode von vLLM 0.34.0 (`vllm/v1/core/sched/scheduler.py`)

| Was | Befund | Warum das wichtig ist |
|---|---|---|
| Reihenfolge pro Schritt | Zuerst kommen **alle laufenden** Anfragen dran, egal welche Priorität sie haben, erst danach wartende. | Eine laufende Hintergrund-Anfrage wird nicht gebremst, nur weil der Spieler kommt. |
| Wo Priority wirkt | (a) Sortierung der Warteschlange, (b) Auswahl des Opfers, wenn KV-Blöcke fehlen: `max(running, key=(priority, arrival_time))` | Ohne Warteschlange und ohne vollen KV-Cache hat `priority` **keine Wirkung**. |
| Weitere Stellschrauben, die es gibt | `--long-prefill-token-threshold`, `--max-num-active-seqs`, `--max-num-batched-tokens`, `--speculative-config`, `--enable-prefix-caching`, `--async-scheduling` | Alle existieren in 0.34.0 (in `arg_utils.py` geprüft). |
| Abbruch | Die Chat-Route nutzt `with_cancellation`: Bricht der Client die Verbindung ab, bricht vLLM die Anfrage ab. | Veraltete Hintergrund-Antworten lassen sich stoppen, statt sie zu Ende rechnen zu lassen. |
| Gemma-Drafter | `gemma4_assistant` wird zu `gemma4_mtp` umgebogen; der Drafter teilt den KV-Cache mit dem Zielmodell. | Speculative Decoding für Gemma 4 ist in 0.34.0 eingebaut. |

## 2. Quellen

| Titel | Link | Kernidee (1 Satz) | Relevant für mich, weil … |
|---|---|---|---|
| vLLM 0.34.0, Quellcode (Scheduler, Config, Gemma-4-MTP) | https://pypi.org/project/vllm/0.34.0/ | Priority ordnet nur die Warteschlange und wählt das Opfer bei KV-Knappheit; laufende Anfragen werden immer zuerst eingeplant. | Genau meine Version; erklärt, warum `priority` bei mir kaum etwas tut. |
| vLLM v0.34.0 Release Notes | https://github.com/vllm-project/vllm/releases/tag/v0.34.0 | Neue Standardwerte: Block-Größe 64, erweiterbarer KV-Cache mit `gpu_memory_utilization` 1.0, außerdem `--cache-aware-admission-window`. | Mein explizites `--gpu-memory-utilization 0.9` hält laut Notes Speicher zurück (dafür gibt es jetzt eine Warnung beim Start). |
| Sarathi-Serve (Agrawal et al.) | https://arxiv.org/abs/2403.02310 | Lange Prefills in Stücke teilen und neben laufenden Decodes einplanen („stall-free“), damit Decodes nicht stocken. | Die Bild-Prefills der Hintergrund-Rollen können die Spieler-Antwort aufhalten. |
| Decode-Latency Feedback Prefill (Agarwal et al.) | https://arxiv.org/abs/2609.38386 | Prefill-Stückgröße per Rückkopplung auf eine Ziel-Latenz regeln; half auf einer GPU mit kleinem Modell, versagte bei großen Modellen. | Zeigt, dass ein fester Deckel einfacher und sicherer ist als eine Regelung, und dass man messen muss. |
| BROS: Hybrid Real-time and Best-effort Requests (Wan et al.) | https://arxiv.org/abs/2504.09590 | Echtzeit- und Best-Effort-Anfragen auf einer GPU: dringendste zuerst, Batch-Größe wie bei TCP anpassen, Best-Effort nur füllen, wenn die Frist hält. | Das ist genau mein Fall: Spieler = Echtzeit, Schreiber = Best Effort. |
| Autellix (Luo et al.) | https://arxiv.org/abs/2502.13965 | Agent-Programme als Ganzes planen (wer schon viel Rechenzeit hatte, wird zurückgestellt), statt jede Anfrage einzeln. | Meine Rollen gehören zu einem „Programm“; der Dirigent kann so planen. |
| TOPAS (Ni et al.) | https://arxiv.org/abs/2608.25523 | Gemeinsam entscheiden, welche Agent-Präfixe im KV-Cache bleiben und welche Anfragen starten; abwechselnde Agenten halbieren sonst die Batch-Größe. | Meine Rollen haben verschiedene System-Prompts, die sich den Cache teilen. |
| ZETA (Lu et al.), nur Abstract und Kap. 5 gelesen | https://arxiv.org/abs/2611.36517 | Echtzeit-Spielagent mit 200-ms-Takt: schnelles „System 1“ und langsames „System 2“, der nächste Prefix wird vorbereitet, während die aktuelle Aktion läuft; CUDA Graphs sind entscheidend. | Gleicher 200-ms-Takt wie bei mir; zeigt, was „vorwärmen“ bringt. |
| Gemma 4 31B MTP-Drafter (Model Card) | https://huggingface.co/google/gemma-4-31B-it-assistant | Offizieller Drafter für Speculative Decoding, laut Google „bis zu 3x“ schnelleres Decoding bei gleicher Qualität. | Mehr Tempo für alle Rollen, ohne das Modell zu wechseln. |
| QAT-Drafter (config.json) | https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-unquantized-assistant | Variante des Drafters für die QAT-Linie: 4 Schichten, hidden 1024, BF16. | Mein Modell ist QAT; dieser Drafter passt vermutlich besser (**unsicher**). |
| Kaggle „GGA LB[0.360]“ (kozykappa) | https://www.kaggle.com/code/kozykappa/gga-lb-0-360 | Die Top-Notebooks nutzen SGLang mit `--max-running-requests 2`, `--schedule-policy lpm` (Longest Prefix Match) und `--speculative-algorithm NEXTN`; keine Prioritäten. | Praxis im selben Wettbewerb: wenig Parallelität plus Speculative Decoding. |

Nicht verwendet, weil nicht geöffnet: Googles MTP-Doku (`ai.google.dev`, aus dieser Umgebung nicht erreichbar) und Paper, die ich nur in der Suchvorschau gesehen habe.

## 3. Ideen

Alle Ideen sind mit dem 200-ms-Takt vereinbar, weil `step()` nie auf das Modell wartet. Sie verkürzen nur die Zeit, bis eine Antwort kommt.

| # | Idee | Was ändert sich | Aufwand | Erwarteter Nutzen | Quelle oder „eigene Idee“ |
|---|---|---|---|---|---|
| 1 | **Erst messen** | Pro Aufruf zusätzlich `prompt_tokens_details.cached_tokens` aus der Antwort loggen (in 0.34.0 vorhanden). Spieler-Latenz getrennt auswerten: allein laufend gegenüber neben dem Schreiber. | S | Zeigt, ob der Engpass wirklich das Teilen der GPU ist oder der Prefill. Ohne Messung ist jede weitere Idee Raten. | eigene Idee; DLFP (messen statt annehmen) |
| 2 | **Gemma-MTP-Drafter einschalten** | Drafter als Kaggle-Dataset hochladen, `--speculative-config '{"model": "<pfad>", "num_speculative_tokens": N}'`. N ist **unsicher**, die Google-Doku war nicht lesbar. | M | Laut Google bis zu 3x schnelleres Decoding, gilt für alle Rollen. Der Schreiber mit 1500 Tokens blockiert dann kürzer. | HF Model Card, vLLM-Code (`gemma4_mtp`) |
| 3 | **Prefill-Deckel** | `--long-prefill-token-threshold` (z. B. 512–1024) und `--max-num-batched-tokens` setzen, damit ein großer Bild-Prefill einer Hintergrund-Rolle die Decode-Schritte des Spielers nicht lange aufhält. | S | Gleichmäßigere Spieler-Latenz. Warum: Der Deckel greift nur, wenn mehrere Anfragen laufen, also genau im Störfall. | Sarathi-Serve; vLLM-Config-Doku im Code |
| 4 | **Veraltete Hintergrund-Aufrufe abbrechen** | Wenn der Dirigent eine Antwort ohnehin verwerfen würde (andere Szene, neuer Zähler), die HTTP-Verbindung schließen. vLLM bricht die Anfrage dann ab (`with_cancellation`). | S–M | Die GPU arbeitet nicht mehr an Antworten, die keiner braucht, und der Spieler bekommt mehr Rechenzeit. | eigene Idee; Prinzip „verschwendete Arbeit“ wie bei Autellix |
| 5 | **Gemeinsamer Prefix für alle Rollen** | Alle Rollen beginnen mit demselben Block (Tool-Liste, Brief, Notiz); der rollenspezifische Text kommt erst danach. Mit Idee 1 prüfen, ob `cached_tokens` steigt. | S | Weniger Prefill pro Aufruf, kleinerer KV-Bedarf. Warum: verschiedene System-Prompts konkurrieren sonst um den Cache. | TOPAS (Prefix-Residenz), Autellix |
| 6 | **Spieler-Prefix vorwärmen** | Kurz bevor der Spieler gefragt wird, eine Anfrage mit `max_tokens 1` und dem festen Teil (System + lead) schicken. Die echte Anfrage hängt dann nur noch das neue Bild an. | M | Kürzerer Prefill im kritischen Moment. **Unsicher**, ob das bei meinen Prompts messbar ist; ZETA hatte viel längere Kontexte. | ZETA (Kap. 5, „prefix preparation“) |
| 7 | **Hintergrund nach „Schlupf“ dosieren** | Der Dirigent startet einen neuen Hintergrund-Aufruf nur, wenn gerade kein Spieler-Aufruf läuft, und senkt `max_tokens` des Schreibers, wenn die Spieler-Latenz steigt (Regel wie bei TCP: bei Problemen halbieren, langsam wieder erhöhen). | M | Garantiert dem Spieler Vorrang, auch ohne dass vLLM Prioritäten umsetzt. Warum: In vLLM 0.34.0 verdrängt Priority keine laufende Anfrage. | BROS (adaptive Batch-Größe); eigene Übertragung auf die Anwendungsebene |
| 8 | 🤪 **verrückt: zweites, kleines Modell nur für den Spieler** | Neben Gemma 31B (Schreiber, Prüfer) läuft ein zweiter vLLM-Server mit `gemma-4-26B-A4B` (MoE, 3,8B aktiv) auf derselben GPU, mit getrennten `--gpu-memory-utilization`-Anteilen. | L | Der Spieler wird viel schneller, laut Model Card läuft 26B-A4B „fast so schnell wie ein 4B-Modell“. Risiken: Speicher, Startzeit unter 15 min, zwei Server, die um Rechenzeit konkurrieren. | eigene Idee; HF Model Card (Geschwindigkeit) |

**Reihenfolge, die ich empfehle:** 1 → 3 → 4 → 2. Warum: 1 zeigt, ob es das Problem überhaupt gibt. 3 und 4 sind je eine kleine Änderung ohne neue Abhängigkeit. 2 bringt vermutlich am meisten, braucht aber einen Upload und Kaggle-Läufe.

## 4. Was ich als Nächstes lernen sollte

1. **Prefill gegen Decode:** Prefill ist rechenintensiv, Decode speicherintensiv, und warum beides im selben Batch zu Wartezeiten führt (Sarathi-Serve, Abschnitt 3).
2. **Was ein Scheduler pro Schritt tut:** einmal `schedule()` in `vllm/v1/core/sched/scheduler.py` von oben nach unten lesen, zuerst die laufenden, dann die wartenden Anfragen.
3. **Speculative Decoding:** Drafter, Verifikation, Akzeptanzrate, und warum das Ergebnis bei Greedy-Decoding exakt gleich bleibt.

## 5. Offene Fragen

- Ist der `gemma4_assistant`-Drafter mit dem **w4a16-ct**-Zielmodell kompatibel, und welcher der beiden Drafter passt? Nur durch einen Startversuch zu klären.
- Welches `num_speculative_tokens` empfiehlt Google? Die Doku-Seite war hier nicht erreichbar.
- Ist der Prefix-Cache für Gemma 4 (multimodal, Sliding Window) standardmäßig an? `enable_prefix_caching` ist im Code `None` und wird vom Modell abhängig gesetzt; das konkrete Ergebnis habe ich nicht geprüft.
- Wie lange dauert ein Spieler-Aufruf heute allein gegenüber neben dem Schreiber? Ohne diese Messung (Idee 1) ist der vermutete Engpass nur eine Vermutung.
- Passen zwei vLLM-Server (Idee 8) in die 15 Minuten Startzeit und in 96 GB?
