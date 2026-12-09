# Working graph (Self-Context, arXiv 2612.01681)

Claude keeps the exploration state of this project here instead of in its context. Rules:
- add / edit / remove / link nodes as findings change; a removed node moves to "Retracted" with its reason
  (failed approaches are kept, so they are not retried).
- Folded history: one note per finished work block. The full record stays in git, runs/ and replies.txt (unfold there).
- Read this file first after a context compaction or in a new session.

## Goal
G: A generalist agent that scores well on unseen browser games (Kaggle "Generalist Gaming Agent"),
   Qwen3.8-Flash-Next + Jeff, real time. User: German, wants short answers with tables and a "warum".

## Standing rules (from the user)
- Ask before every `python kaggle_run.py` push (CLAUDE.md). A user request for a run counts as approval.
- Commit and push automatically once a change is done and tests are green (user, after F35). Test runs
  still only with the user's yes. Test settings in learn.py may be committed; reset them before a full run.
- Nothing invented: unsure -> write "unsicher". No personal data in searches.

## Subgoals
- S1 [done] Developer learns between attempts (phase B). Finding F1.
- S2 [v8 done: terraform up, petty/glitched flat] Thinking games: D1 (player thinks when the game waits) + D2 (developer writes a playbook, not a controller).
      Test run gga-learn v7: petty_kingdoms, glitched_15, terraform x 3 attempts. parent: F3
- S3 [T1-T5 built, T6 open] Tools review against "Writing effective tools for agents" (Anthropic, 2025-09-11). parent: F4
- S4 [pending] Phase C: gate templates vs none, paired on val, 2 rounds (PLAN.md). Wait for S2: templates should cover both kinds of games.
- S5 [built, untested in a run] E2 kinds from consequences, C2 + C2b click refinement with A/B check. E1 passive (W2).
- S6 [pending] Competition test run (4 games, videos) to check C1/E3/priming.

## Findings
- F1 (run v6, 13 train games x 4): a later attempt beat attempt 1 in 7 games, worse in 1 (hyperspace), equal in 5.
      Very noisy (super_section 1183 -> 75 -> 1546). 10 templates. Developer gave code 39/39.
- F2 Reflex games learn (boing 38 -> 124, cat_out 29 -> 169); thinking games stay flat (petty_kingdoms always 1,
      glitched_15 0-3). Also 0: sopwith_back, rainbow_dash.
- F3 Causes for thinking games: player never thought (0 of ~1100 replies); click spam (same 6-click loop, one click x30);
      the developer's pixel controller took petty_kingdoms over (player 2 calls); 60 s attempts too short (unsicher).
- F4 rainbow_dash needs the digit key 2: `press 2` failed 37x in run v6 (the parser took 2 for a duration) -> always 0. Fixed (uncommitted).
- F5 `ACTION: WRITE: ...` / `ACTION: WHEN: ...` failed 12x / ~10x in run v6. Fixed (uncommitted).
- F6 Player format errors in run v6: "no ACTION line" 48x; 16 of 1113 player replies cut at max_tokens.
- F7 dodge_that_shit reader patch applied, value stays 1.7-1.8 (dies within 2 s per life? unsicher, no video).
- F8 far_from_ground_control always 680: reader may be stuck (unsicher, not checked).

- F9 v7 (D1/D2 test): petty_kingdoms 1/1/1 (no change), glitched_15 1/2/1 (no change), terraform 6/49/45
      (best so far was 38). Player thought in 61 replies, 21 no-thinking fallbacks. slow() flipped per attempt
      (glitched_15 V2, terraform V2 ended real-time) -> developer wrote a controller there instead of a playbook.
      Not yet analysed in detail (why petty stays at 1).

- F10 Offline replay of stored player replies through the current parser (scratchpad replay.py): v6 46 -> 7 failures.
      Left: commands and WHEN on one line, 'hold' without key.
- F11 v7: 21 of ~60 thinking player calls ran into the 1800-token limit (9-13 s each, 3500-7800 chars of thought) -> wasted turn + fallback.
- F12 Error messages to the player are not actionable ('not a command: press 2'): rainbow_dash repeated the same error 16x in one attempt.

- F13 T1-T5 built (uncommitted): actionable error messages (USAGE), `repeat N`, mode-dependent player intro, thinking
      budget 2200 + 'keep it short', tool_stats.py. Replay of v6 with the current parser: 46 -> 7 failures.
      test_agent.py once failed on 'step() blocked' (timing, passed on rerun).

- F14 v6 classifier: 271 names, 173 'other', 37 self, 32 hazard, 18 enemy, 11 pickup; it also ran in thinking games
      (petty 18, glitched 8, terraform 12 calls) where nothing moves that matters. Correctness unknown (no video).
- F15 PlaySmith (arXiv 2611.35702): Observer (tracked objects) + action-conditioned displacement records (ACD:
      action -> object motion) + code Predictor + controller that scores candidate action sequences H steps ahead.
      8 browser games; Predictor on vs off: higher return in all 8 (Fruit Catcher 115 -> 316). Without ACD records the
      prediction F1 falls 0.835 -> 0.536: knowing what one's own actions do is the main signal.

- F16 Built (uncommitted, tests green): W1 ahead()/threats() (+ ax, ay in objects(); the player hears "a hazard hits
      you in 0.5 s from above if you stay"); W2 best_move() from per-key self speeds measured in objects() (E1 as
      passive action-conditioned displacement; the control check already presses each named key); controllers get
      ahead/threats/best_move; 4: classifier off in slow games. C2 and E2: decide after v8.

- F17 v8: rainbow_dash 4200/1100/2100 (always 0 before: press 2 fix works); attempts 2-3 had developer controllers and
      scored below the player's attempt 1. terraform 18/30/36 (rises each attempt). petty_kingdoms 1/1/1, glitched_15 1/0/1.
      slow() stayed fixed per game. Thinking: 18 of 79 hit the limit (v7 22 of 61), median 276 tokens. repeat unused;
      keydown/keyup 12x each. 4 failures logged. 12 replies carried Qwen's native <tool_call> XML after the ACTION line.
- F18 C2 evidence (v8 notes by the player itself): glitched_15 "Tile centers ... playbook coords were too low/right, so
      earlier clicks missed"; petty_kingdoms "Send army button is at y~472 (not 505)". Clicks miss in thinking games.
- F19 The unstick helper (screen still 6 s despite inputs -> click middle, Enter, Space, Escape) fired in glitched_15
      and opened the help overlay (Escape) / Space resets that puzzle. In slow games it does harm.

- F20 Built (uncommitted, tests green): C2 (slow games only: the player names each click, 'click 700 505 Send army';
      a crop of 30% of the screen around it, enlarged to 768 px, is searched; Jeff checks a magenta ring there; only a
      confirmed spot replaces the player's; at most 5 clicks a reply; stats 'clicks refined' / 'clicks kept').
      U1: unstick helper off in slow games. Test run gga-learn v9 pushed (user approved): petty, glitched, terraform
      (C2/U1) + dodge_that_shit, far_from_ground_control, cat_out (W1/W2), 3 attempts each.

- F21 v9: petty 1/1/1; glitched 2/0/4 (4 = best so far); terraform 42/42/7; dodge_that_shit 1.8/1.8/1.8;
      far_from_ground_control 579/529/680; cat_out 24/30/30. No visible gain from C2 or W1/W2.
- F22 Own regression: 'keyup/keydown stands alone' failed 56x (players switch direction: 'keyup ArrowLeft; press ...').
- F23 C2 ran 88x (petty 40, glitched 33, terraform 15), found 85; Jeff said yes 85 of 85: the ring check does not
      discriminate. How far clicks moved is not logged. petty's real blocker now: sliders (Recruit/Send) set by drag do
      not register; C2 does not cover drags.
- F24 W1/W2 blind: dodge_that_shit had 0 classifier calls (no kinds -> threats/best_move see no danger) although its
      controllers called best_move/threats. far/cat: classifier inconsistent per color (gray other vs gray hazard,
      pink self vs pink other). -> E2 justified.
- F25 dodge_that_shit is 1.8 in every attempt of v6-v9 and far_from_ground_control tops at 680 again: readers suspect.
- F26 R1 (game code + games_extra.json read): both readers are right, the values are ceilings. far: score +0.2 per
      frame (~12/s), so 680 = alive the whole 1-min attempt (reference 1280 is for 2 min). dodge: marked trivial
      (idle 1.1, reference 1.3); 13 things fall at once at 1.1-2.8 px/frame onto a 1.5 px/frame player, a hit
      reloads the page (alert + window.location); 1.8 s is likely the first wave (unsicher). -> Neither game can show
      a gain in 1-min phase-B attempts: leave them out of check runs.
- F27 Built (uncommitted, tests green): K1 keydown/keyup inside chains (replay of v9: 56 -> 0 failures; 12 empty
      thinking replies stay). C2 check: A/B per move in slow games (every other move keeps the player's spots, both
      arms look the spot up), 'answered' = the 64x64 preview changed at the next player call; shift logged as event
      + 'C2 shift px'. C2b: Jeff also sees a decoy ring (confirmed / blind / no); named + interpolated drags
      (DRAG_MOVES 6). E2: contact (gap <= HIT_GAP) within CONTACT_S before a death -> hazard, before a progress
      display change -> pickup, final over the classifier; fallback: unknown things are dangers while the note
      names dangers and no kind is known. learn.py row: 'C2 check', 'kinds learned'.
- F28 v10 (crashed at game 5: 'boing' typo, rest in v11): petty 1/1/1, glitched 1/0/0, terraform 13/51/20,
      cat_out 30/35/23. C2 A/B: screen answered 6 of 20 refined vs 5 of 17 control moves: no effect visible (small
      sample). Jeff with decoy: 93 confirmed, 11 blind, 8 no -> Jeff does discriminate (v9's 85/85 were likely right).
      Mean shift ~25-100 px in petty/glitched, ~3 px in terraform. petty: 2 of 23 measured moves changed the screen
      at all -> its clicks/drags do nothing, whether placed or not. E2 learned no kind (cat_out died several times):
      no contacts recorded, probably no self found at the time (unsicher: deaths/contacts are not logged).
      K1: 0 keydown/keyup failures (none used: no dodge/far in v10).
- F29 v11 (rest of v10): boing_kat 38/37/37 (seeds no gain); super_section 0/555/1712 (1712 = best so far; attempt 1
      was 0 because the mode check called it turn-based at 25 s -> slow() -> thinking player in a shooter; mode flips
      within attempts too); dodge 1.9/1.8/1.8 at 2 min (the ceiling is per life, not time; deaths reload the page and
      no game over is ever seen); far 1400/1400/1400 at 2 min = alive the whole attempt again (time-capped, no signal).
      K1: 73 keydown + 73 keyup, 0 failures. Thinking: 0 of 44 hit the limit. E2: no kind learned in any of the
      12 attempts of v10+v11, although boing_kat and cat_out showed game overs -> E2 is blind in practice; why is not
      logged.
- F30 Research on object categorization (papers read via alphaXiv): PlaySmith 2611.35702 (VLM names entities,
      GroundingDINO+SAM crops checked by the VLM train a YOLO per class; observer F1 ranked inversely with return,
      the gap is dynamics; without action->displacement stats (ACD) F1 0.835 -> 0.536); OCAtari 2306.08649 (color +
      position priors beat learned discovery, 94% vs 31-77% F1; small objects and particles fail); VLM annotation
      2608.05949 (VLMs weak on game questions, resolution and averaging several answers help, batching hurts);
      Intuitive physics priors 2409.13886 (Agent/Static/Moving-good/Moving-bad/Agent-object; agent by uniqueness,
      permanence, action binding; new object near agent after a key = own shot; categories by touch outcome, by color).
      Ours already matches the cheap half (color bins, steering self, touch outcome); missing: logs, own-shot class,
      static/moving split, vote over several VLM answers, death signal for reload games.
- F31 Two code causes of E2's blindness (F29), found while building O1-O6: the pixel game-over path called _bump()
      without game_over, so learn_kinds never ran there; and _on_menu() was true for the first play scene until it
      gave way unless a controller had started, so the classifier (menu-gated) never ran while the player played.
- F32 v12 (O1-O6, 3 attempts): dodge 1.8 x3, boing 38/37/37, cat_out 30/31/24, super_section 0/256/0 (v11:
      0/555/1712) -> no score change. 'E2 check' shows where the chain breaks: (1) dodge, boing and super_section
      1/3 had 0 play steps: the conductor took play for a menu all game (in dodge on_start likely stays true: the
      play screen differs from the first screen in < 3% of preview pixels; unverified), so classifier and E2 never
      ran, and C1 pressed Escape/Space/clicks into running games ("menu screen unchanged", 35x in v12, 95x v11).
      (2) self known in 0-17 of ~240 play steps (cat_out, super_section): keys of a running sequence or held
      press are not in tr['keys'] after its first step, so steering evidence is missing. (3) O2 misfires: cat_out
      counted 36 colors as own shots (Space held = fire_t every call; a stale self) -> real hazards may be hidden.
      (4) no death signal at all in 12 attempts (dodge reloads: no full-screen change seen either). super_section 3
      sat on a loading screen all attempt; 8 replies failed on "WHEN inside a command chain".
- F33 v13 (P1-P5, same games as v12): dodge 7.9/1.8/1.8 (first score above 1.9 ever), boing 37 x3, cat_out
      31/29/30, super_section 1640/1502/0 (v12 0/256/0). Play steps now ~all steps (P1 works; v12: 0 in dodge/boing).
      dodge 1: self in 154 of 587 steps, 19 contacts, 4 reload deaths (P4) of which 2 with a contact -> E2 learned
      2 hazard colors (gray, black bins; whether those are the falling things is unverified). dodge 2/3 (seed
      controller, press_key 100-150 ms): self 0 again, cause unknown. boing: 16-44 death signals per attempt with 0
      contacts: P4 fires in the scroller (false positives; harmless only while self is unknown). cat_out: self in
      0-2 steps. super_section 3 sat on the loading screen again (2 of the last 6 attempts). P5: 0 WHEN failures.
- F34 v14 (Q1/Q2/R1/R4; dodge, boing, petty, sopwith; 3 attempts): dodge 1.8 x3; boing 28/122/18 (122 = best
      ever, v13 37 x3; cause unknown); petty 1 x3; sopwith 0 x3. R4: the analyst's Type was right in 4 of 4 games
      (dodger, platformer, strategy, shooter) -> type reading needs no sharper image. R1: screens are 1600x1000,
      model images 768x480 (x0.48); dodge plays in grid x 352-615, y 36-484 and boing in x 302-696, y 20-484
      (about a quarter of the width): there the game is ~200 px wide in what the model sees, so a play-area crop
      (R2) would give ~2x linear detail; petty and sopwith use the whole screen. Q2: in dodge the controllers held
      steering keys in 26 of 585 steps (attempt 1) and 0 (2, 3): they wait for Jeff's "about to hit?" and never
      move, so self cannot be found and E2 stays empty. Q1: boing's false reset deaths gone (2 signals, 1 contact).
      E2 noise: sopwith learned 4 green bins (terrain) as pickups and 6-7 colors as hazards from 300-500 contacts
      an attempt; boing learned 6 hazard colors from one death: contacts with big background things count.
- F35 v15 (S1/S2; 1 attempt each, 15 min from queue to end): dodge 4.6 (v14 1.8 x3, v13 7.9/1.8/1.8): S1 steered
      at 5 s and 10 s, then self known in 309 of 587 play steps (v14: 0), steering keys in 423 (v14: 26), 96
      contacts, 4 reload deaths (2 with a contact) -> 3 hazard colors learned (black (1,1,1), grays (4,4,4),
      (5,5,5); whether these are the falling sprites is unverified). sopwith 0: self in 228 of 283 steps, 1080
      contacts but no death with a contact -> S2 learned nothing (v14: terrain as pickups). boing 38: Space only,
      no steering keys -> S1 does not apply, self 0. One attempt per game: no score claim beyond "S1 finds self".

- F36 v16 = full phase B (all 13 train games x 4 attempts, agent of items 1-9; 1 h 54 min from queue to end). Raw
      best per attempt vs v6 (last full B, old agent): dodge 1.8 -> 7.8/8.2/8.3/6; far 680 -> 1400/1188/1036/876
      (falls each attempt); rainbow_dash 0 -> 0/4300/13500/14200; reverse 400 -> 900; super_section 1546 -> 1932;
      terraform 38 -> 58; boing 124 -> 79; cat_out 169 -> 30 x4; glitched 3 -> 2; hyperspace 9 -> 7; blast 6 -> 9;
      petty 1, sopwith 0 unchanged. 11 templates; petty and sopwith none: the best attempt is chosen by max() and a tie
      takes attempt 1, which has no developer code yet (so Strategy has no template for val's captain_katamov).
      Same run of autopilot v37 on the 4 sample games: mean estimate 0.085 (v36 0.071); off_line attempts 3 -> 13 s,
      cavebots 1 -> 94 s; blarglike 0.03 -> 0.01 (B6 step gap? unverified), asteroid restart 2 -> 9-18 s. Submitted.

- F37 petty_kingdoms in v16 (score 1 region = the home region, all 4 attempts): not a lack of strategy (the
      playbooks say "expand one border region per turn", "attack only with advantage"), but execution. Attempts 2
      and 3 never left the menu: the playbooks after attempts 1 and 2 put Start game at y 249/255, while attempts 1
      and 4 started it at y 424/425 (why the developer's y was off: unsicher). In play: 8-10 player turns a minute
      (replies 5-15 s, some cut at the token limit), End turn clicked 0 times in the 2 attempts on the map, the
      Recruit button looked for at 4 different spots, locate found no 'Send army button'.

- F38 ARC-AGI-3 Milestone #1 winner, Tufa Labs "The Duck" (arcprize.org/blog/arc-prize-2026-milestone-1; code read from
  Kaggle dataset jeroencottaar/taaf-kaggle-source-share): Qwen3.6-27B FP8, thinking on, temperature 0.6, context 32k.
  One tool only, `python`, fresh each call (30 s limit, output capped at 1024 tokens), many calls per turn. The game
  state is given as variables: current_frame (.ascii, .segmentation = 4-connected same-color objects with a
  shape hash, boundary, children, adjacency), previous_frame, history, transitions, last_action_result
  (board_changed, level_completed, game_over), valid_actions; action([...]) runs real moves from inside the code
  (batches, loops, BFS). Plus the grid image (4x upscale). Each turn the model rewrites a world model (World/Goal/
  Action model, Recent findings, Open questions, Plan, Cross-level notes), carried to the next turn; all but
  Cross-level notes are cleared on a new level. Old messages are evicted, system prompt and recent turns kept.
  Prompt: HUD/timer bars are not puzzle pieces; once the action effects are known, stop probing and search (BFS).
  "Hand-crafted tools actually hurt the model" (no details given). 2nd (Reki, Gemma-4-31B, JSON actions): 1-4
  actions a turn, reflection memory every ~10 steps, a click heuristic for small rare-colored button shapes, a
  "dead signature" rule (stop clicking an object type that never changed anything this level). 3rd: the best run
  turned all extra machinery off. Caveat: ARC-AGI-3 is turn-based on a 64x64 grid; most of our games run in real time.

- F39 v17 (stage 1+2 test, 4 games x 3 min) is void: 0 player replies, 881-894 reply failures per game,
  AttributeError "'bool' object has no attribute 'get'". The notebook runs setup.py, qwen.py and learn.py in one
  namespace, and learn.py's test switch PRINCIPLES = True replaced qwen.PRINCIPLES (the dict), so context() failed
  on every call in every game. Scores came from the model-free start helper only (terraform 46, the rest 0).
  Fixed: USE_PRINCIPLES, plus a test that no notebook cell rebinds a name of qwen.py or setup.py. The submission
  (play.py) was not affected. Stage 1+2 remain unmeasured.

- F40 v18 = the v17 test rerun after the fix (stage 1+2 + D + E; 4 games x 3 min x 1 attempt, principles on). Raw:
  petty 1 (v16: 1,0,0,1), glitched 0 (v16: 0,2,1,2), terraform 41 (v16 at 1 min: 50,41,5,58), captain_katamov 3100
  (normalized 0.97; earlier only val 100 in gga-learn-1). Reply failures 0-6. Thinking still cut: glitched 15 of 18
  thoughts at 1200 tokens (4000+ chars each), 130 of 168 s player time lost; petty 5/25, terraform 5/15. Board: works
  in glitched (18 boards, the player tracks the hole and tile moves), 51 in terraform. Repeat ban 4/1/4/16. Dead colors
  0 (never reached 3). petty: C2 found the real Start button (y 398, not 253), play from 16.8 s, End turn clicked once,
  then 2.5 min of Recruit/Send sliders that changed nothing; still 1 region. captain: real-time, note strategy, so
  stage 1 cut 78 sequences; score near the best all the same. Never fired in v18: variants, layers, constraints,
  writer, unstick, self test, dead colors; no controllers at all.

- F41 v19 = v18 + A (world model). Raw: petty 1 (=), glitched 0 (=), terraform 72 (best so far; v18 41, v16 max 58),
  captain_katamov 100 (v18 3100). One 3-min run per game, so noise is large. A is written: 14-22 world models per game;
  petty's Action model reasons ("Army is already 10/10, so recruiting is blocked"; "slider drag missed the handle")
  but the region count stays 1. D fired 11x in petty (white). Thinking still cut: glitched 13/17 (125 s lost),
  petty 7/17 (77 s), captain 6/24 (71 s). captain's drop: the mode judge flipped to turn-based at 24.6 s and stayed
  until 145.8 s (v18: real-time from 28.6 s), so the player thought ~2 min in a real-time game; v19 had 60 player
  calls, v18 132. The v37 submission is still PENDING.

- F42 v20 = v19 + item 14 (next-move-only thinking, short wait rounds, THINK_CUTS 2). Raw: petty 1, glitched 2 (ties
  its best), terraform 49 (v19 72, v18 41), captain 1100 (v19 100, v18 3100): one run each, noisy. Thinking: THINK_CUTS
  did the work (lost to cut thoughts: glitched 125 -> 20 s, petty 77 -> 22, captain 71 -> 12; glitched player calls
  28 -> 85; thinking switched off at 14.4 s in glitched, once in petty). The next-move sentence did not shorten
  thoughts (glitched mean 4415 chars, v19 3973). Wait rounds: never used (0). D in glitched: gray became dead after 3
  clicks on tiles that could not move, then 13 refusals in a row (39-68 s) blocked every gray tile, the movable ones
  too: the dead-color rule is wrong for sliding puzzles, where all tiles share a color. New: from 73 s glitched
  clicked the same tile back and forth (465 333 / 393 332) about 10 times; each move changed the screen, so neither
  the repeat ban nor D saw that it undid itself. captain: mode flipped to turn-based 4 times.

- F43 v21 = v20 + item 15. Raw: petty 1, glitched 2, terraform 35, captain 2000 (v20 1100, v19 100). Mode: captain
  stayed real-time (0 flips; v20 4), 125 player calls. glitched now reads real-time from the start (as feared):
  1 thinking call, 1 world model, 153 calls, score unchanged 2. Undo hints: glitched 6, terraform 2, captain 17 (captain
  is real-time but its note says strategy, so _thinking measures it). petty: 16 reply failures, all "no ACTION line":
  the reply ended after the five world-model lines (223 tokens, the same reply again at temperature 0). Fixed: the
  world model now comes after the ACTION line.
- F44 Inventory for downscaling (user, after v21). Calls per role, v21 (4 games x 3 min): player 408, jeff 231, checker
  62 (all plan checks, no controller played), analyst 37, classifier 36, locate 28, planner 5; writer/variant/developer 0.
  Classifier answers in v16 (52 attempts): other 266, self 76, hazard 65, pickup 28, enemy 16, shot 2; v21 glitched 12 of
  12 'other'. Research: Sarbloh (arXiv 2611.06793, ARC-AGI-3, Qwen3.8-Flash-Next): code perception (connected components,
  5-pass identity matching, edge HUD as telemetry, computed relations); roles are stated only as guesses with a one-action
  test (Measured-Guessed Rule); a correct object list without roles scored 3/28 on their rubric, role guesses + tests 20/28,
  + computed relations 25/28 at ~370 tokens. AtariBench (2611.08755): VLMs are weak at motion (47-74% vs perception
  61-100%); older frames in the prompt hurt present-frame grounding (spatial errors 39% vs 11% current frame only).
  Pattern over F1-F43: interface fixes helped (parser/keys, play-scene P1, self test S1, THINK_CUTS); helpers acting on
  their own hurt (unstick, C1, D, developer controller takeover, mode flips); model judgement layered on perception
  (classifier, E2) never became reliable. Proposal to the user: lock the game-type decision once; drop the VLM classifier.
- F45 v22 = item 17 (thinking lock) + item 16 (Jeff P(Yes)); 4 games x 2 min x 2 attempts (v18-v21: 3 min x 1). Raw:
  captain 1100/1300, glitched 2/0, terraform 62/60, petty 1/0. Waits line right in 8 of 8 attempts (captain no, glitched
  yes, terraform no, petty yes), locked at 20.0 s each; glitched thinks again (33-34 player calls; v21 153 read it
  real-time), captain stays real-time. Jeff: logprobs arrive (1144 of 1144 calls with p); p < 0.3: 524, 0.3-0.7: 313,
  >= 0.7: 307; 132 Yes words read as no (unsure); C2 ring checks are bimodal (spot ~0.99, decoy ~0.05). Attempt 2 of
  captain and terraform played developer controllers (player 1-2 calls, Jeff 417-444 sensor calls). Scores within the
  noise of earlier runs; the lock removes the flips, not yet a score gain.
- F46 v23 = item 18 (Jeff check) + item 19 (no classifier/E2); rainbow, boing, captain, petty, 2 min x 2. Raw: rainbow
  0/3800 (1-min runs: v16 0/4300/13500/14200, v8 4200 max), boing 38/85 (1 min: 37-38, best 79-124 after controllers),
  captain 1300/1100 (v22 1100/1300), petty 1/1. No crash or error from the deleted classifier. Brief kinds {} in all 8
  attempts: B1 gives no kinds on these games, so no object has a kind except own/static. Judge agrees with Jeff 32 of
  33 counted (no 15/15, unsure 7/7 = judge also says no, yes 10/11; the one miss: captain yes 2 of 3); 46 judge calls,
  178 s, 13 cut at 1200 tokens without an Answer line. Too high to tell much: the model judging itself mostly repeats
  itself; it says JEFF_YES 0.7 is not too strict. p bands over all logged Jeff replies: no 995, unsure 157, yes 111.
  Waits lock right again (captain, rainbow, boing no; petty yes). Player format errors: 10 (WHEN/WRITE inside a chain).
- F47 PlaySmith appendix read + Kaggle check. Needs per game 4 train + 2 dev episodes x 400 decisions before play,
  ~507k input tokens, YOLOv8n training (30 epochs), GroundingDINO Swin-T + SAM ViT-B; total time incl. 10 eval episodes
  983-5219 s per game (Table 11). Competition: one unseen game, 10 min, no internet, SGLang holds 94% of the 96 GB
  (6.5 GB free). On Kaggle: SAM (metaresearch/segment-anything) and Ultralytics YOLO11 exist as Kaggle Models;
  GroundingDINO only as user datasets; ultralytics/groundingdino wheels in our image: unsure. With Qwen3.8 Flash their
  mean Z is 0.220, below random on 4 of 8 games. Verdict: the full pipeline does not fit 10 min; usable parts: the ACD
  KS test (numpy, appendix C: KS >= max(0.25, eta), >= 20 samples per action, >= 1 px/step quantile gap) on our own
  objects() tracks, and the infer_state/transition/render interface + replay check for the phase-B developer.
- F48 v23 controllers and Jeff uses. Templates: rainbow (68 lines, Jeff ASK bomb_in_lane + golden_present; picks
  targets by kind 'pickup'/'enemy', which no longer exist after item 19 -> it only dodges on Jeff's word and recenters),
  boing (46 lines, own pixel gap/spike scan; Jeff ASK prompt + stuck only as fallbacks), petty (playbook, no code).
  captain's developer controller crashed (UnboundLocalError 'threats'), its repair was too slow (0.13 s a call) and
  stopped. Jeff's 1263 calls: controller sensors 734 (yes 15: boing prompt 1/196, stuck 0/196, writer's danger/jump
  0/56, rainbow bomb 8/140, golden 5/135, menu/over 1/9), player WHEN triggers 382 (boing gap/spikes 21/321, captain
  3/61), C2 click rings 147 in petty (73 yes: spot + decoy). Most sensor calls ask every call for rare events, say no.
- F49 v24 = items 20 (KS test) + 21 (controller prompt kinds); same games as v23. Raw (v23 in brackets): rainbow 0/0
  (0/3800), boing 37/85 (38/85), captain 1200/2300 (1300/1100; 2300 is the best since v18's 3100, developer controller
  played 69 steps), petty 1/1. Prompt: no template uses pickup/enemy kinds any more (only "self"). KS: boing found no
  key effect in either attempt (v23 attempt 1 found space (6.9, -15.1)): with 5 quick samples eta is 0.87, stricter;
  boing's score is the same, its controller reads the ground from pixels. rainbow attempt 2 lost by the start: the
  seed controller started at 6.0 s on the PLAY NOW menu (a player click missed the button 3x), never started the
  game; the checker saw it in all 13 checks ("failed to start the game, remaining on the menu"), REPLACE overruled (no
  number trend on a menu); the Waits lock at 23 s read the menu and locked "yes" (thinking). Gap: nobody owns a menu
  while a controller runs (checker prompt: "clicking menus is not the controller's job").
- F50 Downscaling inventory over v23 + v24 (16 attempts, user). In-play variants: 10 written, 7 trials, 0 better.
  Checker: 175 calls, half of them plan checks (48 + 49); controller verdicts REPLACE 16, acted on 3. Planner: 13 plans,
  also in real-time games (captain every attempt; rainbow attempt 1 on its menu after "the game looks turn-based" at
  9.4 s, before the lock); petty stays 1 region. Start: rainbow attempt 1 never started in either run (77 start-helper /
  menu-stuck inputs to 119 s; PLAY NOW click at 499,378 measured "nothing changed"). Jeff controller sensors (v23) 734
  calls, 15 yes. Judge 42-46 calls a run, ~3 min, agreement 32/33. Metric checks: 15 failed, 12 held.
- F51 In-play learning systems (user asked "credit during play"). B LAYERS (package A-E, commit 91ecd96): each attempt
  (one life/run) is filed under the layer that played most of it with its gain/min; after LAYER_MIN = 2 attempts per
  layer the clearly better one (1.2x) gets priority. It decided once ever (v6), 0 times in v22-v24: 2-min attempts
  rarely hold 2 game overs per layer (v24: game overs only in captain, 7, nearly all player). D CONSTRAINTS (two
  lessons name a resource run out): 0 in v22-v24. Lessons: 2-15 a run, only into the context ("Lessons from earlier
  runs"). Variants/trials: 0 of 7 better (now off). So no in-play credit signal is acting at present.

- F52 Research "improve during one run, faster evaluation than game overs" (user; read via alphaXiv, 2026-12-06).
  2611.24590 (code as policy, GameWorld 170 tasks): developer revises a program between up to 8 x 60 s executions,
  sees frames/inputs/errors but never the evaluator score; 47.80 % vs 30.90 % progress for a trained 2B controller;
  single-game weight training only modest. 2610.02196 InterEvolve: LLM writes staged reward programs (stage reward +
  completion condition + constants); verifier stays fixed "so the agent cannot ease a task by rewriting its
  evaluator"; replace only if the gain beats run-to-run noise (3 re-evals); single stage 86.5 -> 44.7 % success.
  2611.11565 EARN: score-increase events credit the action segment before them; progress at or below a repeated
  "frontier" gets ~0.02 credit, new progress 1. 2611.03622 D&A: asking a VLM for progress directly is biased to
  success; GPT-5.3 even wrote a reward that scores pixel motion; describe blind to the task, then assess against an
  explicit success criterion (Kendall tau +0.16/+0.23 for Qwen3.6-Plus). 2610.41264 Freeciv: in-game score points
  the wrong way in 8-68 % of position pairs across 8 strategy games, frontier LLM judges below chance on those.
  2607.03441 aTTT: in-episode LoRA updates; same summary put in context scored below no-TTT (49.3 vs 50.7).
  2611.08308 RM-VLM: LLM writes a stage machine from the task, VLM labels each stage condition, stage beats
  whole-task VLM reward. For us: window_gain + entry['readings'] already give gain/min per controller window from
  number reads; B LAYERS ignores them and waits for game overs (F51).
- F53 Run v25 (gga-learn 25, F52 evaluator, 4 games x 2 attempts x 2 min, B, principles on). Scores (raw, att1/att2):
  rainbow 0/0 (v23 0/3800, v24 0/0), boing 38/38 (v23 38/85, v24 37/85), katamov 3100/3100 (v23 1300/1100,
  v24 1200/2300), petty 1/1. Katamov att1 had no controller (player alone 3100): the jump is not F52's doing.
  Stages: analyst writes them only in the 22 s "time" note (start note has none); 6 of 8 attempts got 3 stages,
  rainbow att1 and petty none. Reached 1 of 18 (katamov att2 "1 users went offline", 58 s). Causes seen:
  (1) strict order blocks: katamov att1 saw level_end at 32.6 s, but stage 1 "the first bomb is dropped" (an
  action) never confirmed, so "the first level is cleared" was never asked. (2) transient screens: att2 level_end
  at 100.0 s, "controller plays again" 102.4 s; 2 yes 5 s apart need the screen up >= 5 s. (3) momentary events
  instead of lasting states ("first unicorn caught", "first dark bomb dodged") despite "confirmable on one screenshot".
  Katamov att1 Jeff samples come only from stage questions (armed 0, sensor 0): bands no/unsure/yes all present, so
  Jeff said yes at least once, never twice in a row. Judge agrees on "no" 3 of 3 everywhere; yes/unsure judge
  replies mostly without an Answer line (0 of 0). Stage-check count is in play.py only, not in learn.json.
  Number points worked: boing att1 +2.62, katamov -0.24 / +0.75. B: no decision anywhere, by design of this test:
  B data is per attempt (_reset), att1 has no controllers (unseeded), att2 controllers take 80-96 % of steps;
  4 windows per 2-min attempt can never give 3 per layer. Rainbow: menu never left in either attempt (start problem;
  10 reply failures "not a command: press"; click at 798,378 changes nothing); item 22 menu stop worked (26.8 s).
- F54 Review of the whole agent + v25 data (user: "does everything interlock?"). Truncation explains 3 of F53's puzzles:
  (A1) REVISE note capped at 250 tokens: 3 of 8 revisions ended 'length' = exactly the attempts without stages
  (rainbow att1, petty att1+2; the others 198-230 tokens). (A2) player capped at 300: 56 of 286 replies cut; rainbow's
  '...; wait 500; press' failed the whole line, so 'click 499 378 PLAY NOW' first in it never played (10x 'not a
  command: press'). (A3) judge thinking capped at 1200: 15 of 50 cut before 'Answer:' -> F53's "0 of 0".
  Also: (A4) every note with metrics reset record/numbers/verify even for the same metric; (B1) verify saw only the
  player's progress lines, not the checker's numbers (controllers play 80-96 % of att2); (B2) the player likewise;
  (B3) the developer got only the brief: no note, stages, F52 points; (B4) stages rewritten each attempt.
  Bloat: variant/trial code idle (VARIANTS off), _thinking() == slow(), two DANGER lists (enemy/shot never produced
  since F44), four reading lists, plan + plan-check parallel to stages (F50: half the checker calls).
  Checked, fine: Jeff is no bottleneck (1205 calls, median 0.2 s), so fast confirm takes ~0.4 s.
- F55 Run v26 (gga-learn 26, F54 = plan 26, same 4 games x 2 x 2 min as v25). check_run.py: A1 ok (0 notes cut,
  every attempt 3 stages), A2 ok (11 cut replies, 11 tails dropped, 0 'not a command'), A3 ok (11 judge retries, no
  "0 of 0"; judge agrees 2-3 of 3 per band), B1 ok (17 verify calls, 2.9 numbers each), B3 ok (4/4 developer calls
  got note+stages+points), B4 ok (4/4 later attempts carried stages), C5 ok (0 planner calls). A4: kept 8, reset 9.
  Stages reached 6 of 24 (v25 1 of 18): boing "end mark reached" (stage 3 before 1: order unblocked), boing att2
  "Level 2 shows", katamov "1/2 users go offline" x3, petty "the map appears" (a game-start stage: free point; the
  prompt bans it, the analyst wrote it anyway). Rainbow stages still events ("first unicorn is caught").
  Scores raw: rainbow 0/0, boing 38/85 (v23/v24 38/85, v25 38/38), katamov 1200/1300 (att1 player alone; v25 3100,
  v23/v24 1100-2300: v25 was the outlier), petty 1/0. No score change attributable to F54.
  Start is the open problem: rainbow never left its menu in either attempt although the PLAY NOW click now plays
  (~60 sequences 'click 499 378 PLAY NOW button; ...': nothing); petty att2 never left its menu (att1 left it at
  ~35 s after repeated 'click 500 254 Start game'), the att2 playbook has no start line and the player armed
  WHEN "the map ... is shown" instead. The menu-stuck helper clicks x 800 px at grid y 300/400/500..., never 378.
  Unsicher: whether a click inside a sequence (button held for a step) registers on these menus at all.
- F56 Research "click accuracy" (user, alphaXiv 2026-12-06). Training-free GUI grounding: 2604.14113 UI-Zoomer:
  zoom only when uncertain (8 samples at T 0.9, pairwise IoU + token confidence); unconditional zoom fell below
  direct prediction on ScreenSpot-v2 (DiMo-GUI 81.84 -> 77.20 %); Qwen2.5-VL-7B UI-Vision +10.3. 2611.13177
  GroundCascade: full-screen vs zoom (half-width crop) agreement, L-inf <= 0.01 -> stop, else second opinion;
  +2.35-2.66 pp with Qwen3.6/3.8-27B, 2.4-2.7 calls; gating beats random second opinions. 2610.17792 MHVF: several
  full-screen hypotheses -> zoom (kappa 3) -> red ring + yes/no logprob margin (l_yes - l_no) -> best; Qwen2.5-VL-7B
  ScreenSpot-Pro 23.6 -> 53.6 %; no magnification costs 5-12.5 pp; gains on targets < 1 visual token, -2.3 pp on
  large ones; ~5x visual tokens. 2609.32036 ScreenHaystack: position-dependent blind zones (Qwen3-VL-8B -16.1 pp
  inside), not a global coordinate drift. Own gaps: C2 runs only in locked slow games, so never on start menus or in
  real-time games (rainbow 0 refinements; petty v26 att1 clicked 'Start game' at y 254, v18 C2 found it at y 398);
  model images are thumbnailed to 768 px from 1600x1000. Our C2b decoy ring is the MHVF verifier (spot ~0.99, decoy
  ~0.05, F48) but uses Jeff's p threshold, not the margin.
- F57 Playwright test, local Chromium 1600x1000, games from the Kaggle dataset (user: "test, reflect, build, then a
  full run"). rainbow: PLAY NOW is an HTML button at y 619-665 px (grid ~642); a click at its centre starts the game,
  so does down / 200 ms / up there; down there + move away + up does not. The player's 'click 499 378' hits the TITLE
  "RAINBOW DASH XR" (~340-390). petty: title h1 at y 277-368, Start button 408-442; v26 att1 clicked y 254 (title
  area); (811, 425) starts it (10 regions), 800 x 254/300/400/500 do not. So both start failures are the model
  clicking the headline, not a dropped click: our sequence releases where it pressed (qwen.py click -> press step +
  release step at the same x, y). H7 refuted. Also: the helper / menu-stuck column (y 300-800, 100 apart) missed both
  buttons (46 and 34 px tall); C2 (crop 30 %) could not have fixed it either: the button lay outside the crop.
- F58 Run v27 (gga-learn 27, plan 27; 20 games = train 13 + val[:7], 3 attempts x 1 min, principles off).
  Start: 58 of 60 attempts played (v26: 3 of 8 attempts never started). rainbow 5000/1400/4300 (v26 0/0, v25 0/0),
  petty 1/1/1. Never played: super_section#1 (player said 'State: loading' + wait for all 60 s; the 50 helper clicks
  and the stuck-helper's Space/Enter changed nothing; #2/#3 pressed Space as 'menu' and left at 12.4 s; unsure
  whether the game really loaded slowly or the player misread a still menu) and terraform#2 (the player alternated
  'Easy' at y 425 and 'Restart' at y 767 for 60 s, no role ever said 'playing'; #1/#3 started with the same Easy
  click: likely the game ran and Restart reset it, unsure). Menu left late (> 30 s): hyperspace#3 58.6 s,
  falling_down#2 43.6 s / #3 55.6 s. C2 on menus: 58 moves refined, screen answered 33; helper clicks 837.
  Learning across attempts: mean normalized #1 0.54, #2 0.59, #3 0.71; later attempts better in 11 games, worse in 6.
  Zero: sopwith_back 0/0/0 (menu left at 3 s, no score), glitched_15 low (player prints a Board grid, 5 of its
  replies cut at 400 tokens with no ACTION line). Checks: A1 0 of 137 notes cut (5 attempts had 'Stages: none',
  the analyst's own call on survival games: checker fixed to accept it); A2 59 cut player replies, 53 kept their
  commands, 6 had no ACTION line at all (glitched 5, terraform 1); 4 not-a-command failures are invented verbs
  ('release MouseLeft', 'keyup' without key, a prose click), not cuts; A3 181 retries, 137 gave an Answer, one band
  empty (terraform#1 'no'): the Jeff conditions there were 'what type of element is falling', not yes/no questions;
  B1/B3/C5 ok; B4 36 of 36 carried (checker fixed: attempts whose earlier attempts had no stages are skipped).
  Stages reached 43 of 171. Not comparable to v26 raw scores (v26 2 min, v27 1 min).
- F59 Playwright (local Chromium 1600x1000, plan 28 items 3/4). super_section: a bug in the game, not ours. Its title
  waits for fontLoaded, set only by document.fonts.onloadingdone; when the font is ready before that handler exists
  the event never comes: fonts.status 'loaded', fontLoaded false, '[LOADING ...]' forever, Space and clicks do nothing
  (stuck 1 of 3 and 1 of 12 fresh loads). No input fixes it (no reload action): v27 super_section#1 lost nothing we
  could have saved; the player's 'State: loading' was right. terraform: 'Easy' (725,406 150x45 px = grid y 406-451)
  starts the game; its play screen (planet, element counters, elements coming) shows only a 'Restart' link (grid y
  ~767), which calls game.restart() -> back to the difficulty menu. v27 terraform#2 = Easy -> Restart -> menu loop.
- F60 Run v38 (gga-autopilot 38, plan 29: the 4 sample games x 2 plays x 600 s, plan 28 code in). Estimated score
  play 1 / play 2: asteroid_capitalist 0.233 / 0.283 (best 1340 / 1630 dollars), blarglike 0.341 / 0.372 (50 / 50),
  cavebots 0.145 / 0.035 (87 / 21 survival s), off_line 0.11 / 0.11 (86 / 86); mean 0.207 / 0.200 (v37 at 120 s:
  0.085; other length, not comparable). Every game left its start screen (1-5 s) and played. Findings:
  (1) blarglike: all 207 reply failures (154 + 96 'reply failures' rows count the wake events) are one kind: the BOARD
  rows ran away ('_ _ _ _' lines until max_tokens 500, no ACTION line). 205 of 207 were no-thinking replies: 2 thoughts
  were cut at 1700 tokens (117 s, 189 s) -> THINK_CUTS -> no thinking for the rest; then 205 of 347 no-thinking replies
  failed (59 %), ~2.3 s each (~470 s over both plays). The frozen screen 182 / 157 s and idle 0.91 / 0.77 follow
  from it. Same runaway as terraform in v27 (plan 28 item 1); 1b (cut thoughts) shows again here.
  (2) asteroid play 1: Qwen was not up for its first ~48 s (218 'Connection refused'): precaching 185 GB took 587 s
  this time, the ready gate gave up at 754 s and the game started without Qwen (by design); the server answered from
  ~08:33:25. Infrastructure, not the agent; whether the competition box loads that slowly: unsicher.
  (3) off_line: 56 / 57 deaths, one every ~10 s; 1913 / 986 ArrowUp; best 86 in both plays (the same number twice:
  maybe the highscore display, unsicher); writer controllers made no progress (0.0 points/min).
  (4) cavebots: largest spread (87 vs 21 s). No building ever (stages 0 of 4, writer 0 calls); play 1 wandered menus
  (Credits, difficulty); restart -> playing up to 50-63 s; keys q/w/e/r only in play 2.
  (5) Plan 28 counters all 0 (ASK rewrites, reset clicks refused / let through): not triggered, so not tested here.
- F61 Videos of v38 (8 x 10 min, frames by ffmpeg). (1) blarglike: the HUD reads 'Battery: 27 / 50 | Nutrients: 1 |
  Floor: 2 | Score: 2 | High Score: 0'; the note's Metric was Battery (games.json says score / maximize), so 'best
  reading 50' is the full battery and the estimates 0.341 / 0.372 are wrong: the real score was 2 in both plays
  (floor 2 x 1 nutrient). The player sat near 'You've reached an exit!' at battery 2-5 for minutes while replies ran
  away. (2) cavebots: a dig game (left click 'Order: dig here' next to the tunnel, hints on hover, 'Unreachable
  block', 'Error: can't dig here'). The player clicked columns of blocks far above the tunnel; C2 ran its MENU arm on
  the play screen and moved 35 named dig clicks 176-346 px, nearly all onto one spot by the core (770,475) -> 'can't
  dig here'. On real menus the same arm fixed the player's y (OK 266 -> 586 px, PLAY 143 -> 334): the player's y on
  this 1600x900 game was ~0.43x too small, cause unsicher. Defeat screen: 'Bots created 0, Tiles excavated 0'. The
  SETTINGS screen is titled 'Credits' (game quirk); by 8 min difficulty stood at 'hard' (who changed it: unsicher).
  (3) off_line: the player starts at the bottom of the green line and holds ArrowUp into the orange squares (1913 /
  986 presses), dies in ~10 s (score ~6/s; best 86 reached in both plays, play 2 started at highscore 0). The writer's
  controller filtered hazards by kind 'static' (the squares move), dodged sideways off the line, and stopped at every
  death ('the start screen shows again'), so it ran 1-3 % of the time. (4) asteroid_capitalist: plays normally
  (formations, dollars up to 1630); 3 of 5 controllers crashed (None subscript, UnboundLocalError).
- F62 Run v39 (gga-autopilot 39, plan 30 built 1, 3, 4, 5; the 4 sample games x 1 play x 300 s). Estimated score:
  asteroid_capitalist 0.153 (880 dollars), blarglike 0 (best reading 0), cavebots 0.455 (273 survival s), off_line
  0.058 (45); mean 0.167 (v38 at 600 s: 0.207 / 0.200; other length, not comparable). Videos (ffmpeg) checked.
  (1) asteroid: Qwen not up for the first 83 s: all 390 reply failures are 'Connection refused' (precaching 185 GB
  625 s, gate 'ready' at 752 s, uvicorn up 13:04:16): the same gap as F60 2. Then 2 level ends, controller #2 'plays
  again' twice (30 item 5 fires), 880 dollars in ~217 s with Qwen.
  (2) blarglike: 0 reply failures (v38: 207): 30 item 1 works. Still 2 thoughts cut (86.6 s) -> no thinking for the
  rest; then 92 'your last input changed nothing' (into walls, ArrowDown 101x). HUD: Score 2 at ~60 s (floor 2 x 1
  nutrient), battery 0 at 118 s, attempt 2 stayed on floor 1 with Score 1. Real score 2 (= v38). Estimate 0 is wrong:
  the first note's guesses were Battery, Floor; supplies_last put Floor first in memory, but the note TEXT still listed
  Battery first and the player wrote the battery (50..0) as Progress. The revised note (118 s) chose Score (30 item 3
  works), numbers were reset, then the player wrote 'Score 0' while the HUD showed 1 (small HUD text misread).
  Fixed (F62 fix): autopilot.with_metrics rewrites the note's Metric lines in the order in force (and after a metric
  switch); qwen.metrics_of reads 'Metric N:' for any N. The misread is open (plan 31 a).
  (3) cavebots: played all 300 s; no building in the video (Energy 13 -> 21, Iron 9, Stone 5, 'Unreachable block'
  tooltips, q pressed 217x); the core was not attacked within 5 min, so 0.455 is the short length, not play.
  C2 merged kept 4 (30 item 4 fires), C2 menu moves 5 / answered 3. Model metric switched once to 'Episode
  Progress' (7 prediction failures kept it, 'the number moves').
  (4) off_line: controller #1 ran 96 % of the time ('plays again' once), checker KEEP 4x. Video: the player sits at
  the bottom of the line and dies every ~8 s; 2-s frames repeat an 8-s cycle (5, 17, 29, 41), Space pressed 1434x
  restarts at once, so only 2 game overs were counted (6, 11 s) of ~35. The checker kept it because the number rises
  inside each life. (5) 'player cut re-asked' fired once (asteroid).
- F63 Run v40 (gga-autopilot 40, plan 31 built a-d; same setup as v39: 4 sample games x 1 play x 300 s). Estimated
  score: asteroid_capitalist 0.09 (520 dollars; v39 0.153), blarglike 0.001 (best reading 2; v39 0), cavebots 0.15
  (90 survival s; v39 0.455), off_line 0.1 (78; v39 0.058); mean 0.085 (v39 0.167). One play per game: the spread
  between runs is large, the cavebots drop is the core dying at 94 s this time (still nothing built, as F62 3).
  (a) display zoom sent 82 / 46 / 157 / 148; blarglike now reads Score 2 (= HUD at floor 2): works.
  (b) off_line: 33 attempts counted (v39: 3), 25 by the start screen between signals; lives 6-13 s; the checker
  heard them (KEEP 'dies after about 8 s'), best reading 78 (v39 45). The controller still dies every ~8 s.
  (c) blarglike: 10 cut thoughts carried: SGLang does return a cut thought in reasoning_content. Still 0.001.
  (d) not exercised: precaching took 282 s (v39 625 s), Qwen answered before the first game; 0 server-down replies.
  New loss (all games with a results screen): after a game over the player wrote 'State: game_over' / 'level_end'
  and clicked the same wrong spot for 20-30 s (cavebots 480,297 'OK button' 30x; asteroid 498,375 'PLAY' 30x, the
  button is at y ~625). The F61 rule 'only State: menu gets the menu crop' skipped C2 there; the first 'State: menu'
  reply (cavebots 127.8 s) moved the click 65 px onto PLAY at once. asteroid's 2nd game over (179 s): writer
  controllers #2-#5 sat on the results screen for 120 s to the end (checker REPLACE 'stuck on the menu' 6x), and
  _menu_stuck stayed off because a controller ran. Kaggle: 1 h queue; the status call hit 429 for > 2 h after the
  run ended (1815 s), the output list call still worked.
  Fixed (F63 fix): qwen think gives the menu crop to State menu, game_over and level_end; _menu_stuck acts under a
  controller once a role said a non-playing state after that controller started.

- F64 Review v40 with the new skill review-run (reviews/review-v40.md, no code changed). Lost seconds of 1200:
  (1) results screens ~218 s (asteroid 29 + 121, cavebots 34 + 34); causes beyond the 4159caa fix: repeat refusal
  only in slow games (autopilot _repeat), menu helper starts at y 400 after 10 s and never tries exits that worked,
  a menu stuck >= PLAY_S counts as a play scene so its exit is never learned (cavebots 2nd game over not replayed),
  and the parser drops 'click ...; REUSE #1' (asteroid 85.8 s: the right click 498 627 lost; WHEN | REUSE fails).
  (2) same failing strategy across lives: cavebots digs one unreachable row 30-223 s, Q/W/E/R never pressed;
  off_line 31 of 32 lessons identical and against the start-screen rule (blue squares restore health).
  (3) game failure text ('can't dig here', 'run into a wall') counts as a change, not a failed move.
  (4) blarglike 15 thoughts cut at 1700 tokens = 144 s. (5) re-ask checks has_action before trim_cut: 45
  needless re-asks, 53 s. Unsure: off_line controller dropped by layers at 53.6 s; display box from start screen.

- F65 Run v41 (gga-autopilot 41 = plan 33; 4 sample games x 1 play x 300 s), SUBMITTED (ref 59517972, score pending).
  Estimated score: asteroid 0.148 (850; v40 0.09), blarglike 0.001 (2; =), cavebots 0.163 (98 s; v40 0.15),
  off_line 0.019 (no reading; v40 0.1); mean 0.083 (v40 0.085).
  Results screens fixed: asteroid back in play ~2 s after each level end (v40 29 s and 120 s), cavebots 14 s, then 3 s
  by the learned exit (v40 34 s each). B2: cavebots pressed w, e, r at 76.8 s; q used 483x (v40: no build key).
  A1 'same input refused' 0 (not needed: C2 menu now hit the button). blarglike 20 cut thoughts carried.
  New loss: off_line controller #1 died every ~4 s, 63 attempts, 'plays again' after each; the checker judged it
  only at 21.8 and 23.4 s, then never: each restart reset controller_t, lives (4 s) < CHECK_S (10 s). In v40 the
  player took over at 53.6 s. Metric switched to Highscore at 93.8 s and back at 155 s: best reading None.
  Fixed (F65 fix, after the submission): _restart_controller keeps the checker's clock. Not in v41.

- F66 Review v41 + build session (reviews/review-v41.md, no code changed). Build session: v41 was submitted
  automatically before its test was compared with v40; only events read, no videos. Videos show: off_line controller
  #1 steps right off the line after ~2 s, lives in the 120-136 s sample all end at score 13 (62 lives, mean 4.0 s;
  the checker-clock fix 35578c2 only lets the checker look); cavebots builds nothing (Iron 0, Stone 0, no bot) while
  pressing q 483x at grid y ~248, the tunnel is at y ~520-590 (same play-field y error as F61/F64; menus are hit
  right; cause unsicher); blarglike 24 thoughts cut at 1300 tokens (185 s). Metric switch empties best reading.
  Results screens fixed (~200 s back vs v40). Lit read: 2611.06863 (fresh code + short guidance 85.3 % vs resample
  68.3 %, editing 21.4 %), 2611.34152 (Qwen3-VL-8B-Thinking localisation 23.3 % -> 75.4 % with a coordinate ruler),
  2610.25768 (decision reader on the last ~1k tokens of a cut thought +8.6 pp vs forced answer), 2610.36831
  (grade a click by its effect).
- F67 Test v42 (Plan 34, 4 sample games, 1 play x 300 s per round, no submission). Mean default 0.114, ruler
  0.174, v41 0.083. Per game default / ruler / v41: asteroid 0.156 / 0.151 / 0.148; blarglike 0.001 / 0.001 / 0.001;
  cavebots 0.198 / 0.440 / 0.163; off_line 0.102 / 0.105 / 0.019. n = 1 per cell: the ruler's edge rests on one
  cavebots game. Videos: cavebots default clicks blocks far off the tunnel ("Error: can't dig here", "Unreachable
  block"; 12 dead-spot refusals, 18 of 27 effect checks none), core lost at 110 s; ruler digs at the tunnel, builds
  patrol bots, core alive at 298 s (mutants barely came; survival partly luck, unsicher). off_line: both rounds best
  ~80; default lives 7-8 s under 7 controllers (same-lives rewrite fired 2x, lives stayed 7-8 s); ruler round has
  almost no controller (share 0.04), the player holds ArrowUp to the top edge, every life 13 s. 19 ruler replies
  failed on a chain ending in a bare `keyup` (the model's own ACTION line, not a max_tokens cut): fixed, a bare
  `keyup` in a chain now releases what the chain holds. A model-written controller crashed twice (UnboundLocalError
  'threats'), repaired each time. blarglike unchanged (one floor, battery out).

- F68 Review v42 (reviews/review-v42.md, review session, no game code changed). Small fixes by effect per effort:
  (1) ruler on by default (cavebots 0.198 -> 0.44, video: digs at the tunnel, Stone 3, bots; others equal);
  (2) model code `threats = threats(...)` shadows the helper -> 2 crashes: rename such locals at load (AST);
  (3) checker REPLACE overruled 7x in off_line: 'rising' counts the rise inside a 7-s life; in a death loop use the
  best per life; (4) blarglike 16/17 thoughts cut at 1300, THINK_CUTS never fires because carried replies act;
  (5) menu changes counted as game overs (cavebots attempts 3, 3, 5 s). F67 keyup fix checked offline: ok.
  Built (user: get the current system running consistently before bigger changes): 1 (VARIANT ruler True), 2
  (autopilot.unshadow, stat 'helper names unshadowed'), 3 (DEATH_LOOP_LIVES = 2: after 2 lives of a controller only a
  reading above its earlier lives' best is 'rising'), 4 (cuts_in_row: after THINK_CUTS cut thoughts in a row one move
  without thinking, stat 'moves without thinking after cuts'). Not built: 5 (game overs come from 4 paths - state,
  pixels, start screen, scene; a filter there risks missing real early deaths for little time won). Test plan v43:
  the defaults twice (ROUNDS 'default', 'default again'), to see whether the system plays consistently.
- F69 Ruler and pixel work (user). The ruler's labels are the 0-999 grid, so positions read off it go into commands
  unchanged (RULER_TEXT: no pixel arithmetic; test: same click with and without the ruler). Of the pixel work only C2
  click refinement places the model's clicks: v42 C2 moved clicks median ~15 px with the ruler, ~75 px without (cavebots,
  up to 325 px). objects(), the effect check, the display zoom and the self search place nothing for the model.
  Built: VARIANT['refine'] (default True) switches C2 off. Test plan v43 (user's choice, replaces 'default twice'):
  ROUNDS 'default' (ruler + C2) and 'no C2' (ruler, C2 off). Read: score per game, C2 moves, dead spot refused,
  effect none. A review-session build order (XML reader, ACTION+WRITE, prefix cache, half-size 2nd screenshot,
  relook zoom, shorter WORLD) waits for the user's answer; its 5a is F68 4.
- F71 Built the review session's cost order (user: "führe den Bauauftrag"; reviews/umsetzung-kosten-vorschlaege.md).
  A: qwen.xml_calls reads Qwen's own <tool_call> XML: a write call next to an action orders a controller
  ('also_write', stat 'xml writes'), a reply with only a tool call plays its command ('xml commands'); the XML bodies
  are removed before the line parser, so a goal text can no longer pass as a command. B: an ACTION (or WHEN) line plus
  a WRITE line both count ('line writes with an action'); the prompt says so. A writer starts only if none writes.
  2: context() split into context_static (before the first screen) and context_moves (board, notes, measured clicks;
  after the screens); every ask puts its lead first, so Jeff's brief and condition go before the screen too; chat()
  reads usage.prompt_tokens_details.cached_tokens, sheet roles show 'tok cached'. 3: the screen's second copy goes at
  0.71 per side (stat 'half last screens'), not for locate. 4: an effect check that saw nothing opens RELOOK_S = 20 s
  in which the first named click of a play-field move is looked up wide (ZOOM_MENU) then narrow (ZOOM_FINE = 0.15),
  arm 'relook' ('C2 relook moves / answered'); off with VARIANT refine False like C2. 5a: already F68 4 (cuts_in_row,
  stat 'moves without thinking after cuts', reset in _reset). 5b: WORLD has 3 lines (Action model, Open questions,
  Plan, at most 15 words), WORLD_TOKENS 100; the max_tokens of a thinking player fall 1300 -> 1200 (cap kept low as in
  F64 D1). Not checked in a run: whether the cache hits ('tok cached'), whether reading the lead before the screen
  changes answers. v43 rounds still 'default' vs 'no C2' (C2 off also turns the relook off).

- F69 Cost check (reviews/kosten-tokens-bilder.md, v42 data, user asked). Per call: ~0.13 s + 0.067 s per 1000 tokens
  in + 0.57 s per 100 tokens out (1 out token = 5.7 ms = ~85 in tokens). Screenshot = ~338-402 tokens (patch 16,
  merge 2); the current screen is already sent twice (ask(): first and last), the copy costs ~0.03 s a call,
  0.5-3 s per 300-s game on the player path. Prefix cache only 14 % (screen first ends the cache at the system
  prompt): ~0.10-0.13 s a player call (ReqTimeStats: prefill 73 ms + 87 ms per 1000 new tokens; player calls 3686 in, 1088 cached). Out tokens: real-time player replies are 66-91 % commands; off_line ruler 26 %
  is Qwen's appended <tool_call> XML (~17 s a run); blarglike thinking 64-79 % (150-190 s) + WORLD lines 18-31 %
  (43-74 s). Lit: SLP 2611.30909 (V,T,V,T +0.8, Qwen3.8 +2-3, half-res copy as good, grounding -1.1), 2612.08138
  (same full image again adds nothing, a target crop +7-26 points, by enlargement), 2611.26904 (upsampled seen pixels
  fix 47-73 %, 6-12x objects, 4x text); Anthropic docs: image before text; for clicks instruction before screenshot;
  zoom action for small text. Correction: the XML is 30x a copy of the ACTION line but 9x (all ruler round: off_line 6, asteroid 2, cavebots 1) a writer request next to an action, ignored by parse() (no tools list sent, so the server leaves it as text) -> read it as also_write, do not stop at it. Proposals: static context before the first image; half-res copy;
  targeted zoom for named play-field clicks.

- F70 Weighed: all commands in Qwen's native XML tool format? No (reviews/umsetzung-kosten-vorschlaege.md). Text-format
  failures are 0.5-1.4 % of player replies (v40-v42, keyup fix aside); the XML wrapper costs a median 82 chars
  (~25-30 tokens, ~0.13-0.16 s a player call); chains of up to 48 steps fit the text form (2608.06370: script/code
  actions >= JSON calls, JSON drops calls at large fan-out); schema choice alone moves success 0-97 % (2609.34971,
  merged tools -19 points median); the structure tax is answer-first ordering, not XML (2610.12056). Instead: read XML
  as an equal input (tolerant reader) and allow ACTION + WRITE together; native tools only as an A/B variant.

- F72 Review session's checker tests of F68/F70 (test_review.py, imported by test_agent.py; user via the build
  session: "Tests von der Review Loop schreiben lassen bis diese alle grün sind"). 3 bugs found and fixed:
  (1) relook_until was not reset in _reset: one Agent plays every game, so a window opened at t ~290 s stayed open
  for most of the next game; (2) unshadow renamed a parameter's uses but not the parameter ('def dodge(threats):
  threats = [...]' -> UnboundLocalError on valid code) and walked into nested functions; now scope by scope,
  parameters kept, closures share the rename; (3) xml_calls failed on JSON closed by a stray </invoke> or
  </parameter> (4 of 37 real XML bodies in v40-v42; now 1 left, which holds no command). Checked and fine: cut
  XML, several calls, any case, goal with a command word, ACTION + XML copy played once, broken ACTION + good copy,
  WHEN/KEEP/REUSE + WRITE, has_action on XML-only, prompt order of locate/player/Jeff, ruler outside, last copy at
  LAST_SCALE (locate full), no empty text part, cache report None when the server omits it, context_static
  unchanged by board/notes/clicks/numbers, refine(fine) wide then narrow, no narrow look when the wide one finds
  nothing, checker death loop (game overs before the controller ignored; lower-is-better). Gaps, not fixed (no
  real case): an XML-only command under proto json (json proto is used by tests only); <function=click> with y
  before x would swap them; Hermes-style JSON-only <tool_call> bodies are not read (never in player replies).

- F73 Test v43 (F68-F72; rounds 'default' = ruler + C2, 'no C2'; 1 play x 300 s, no submission). Estimate mean
  default 0.182, no C2 0.132 (v42 default 0.114, ruler 0.174). Per game default / no C2: asteroid 0.137 / 0.172,
  blarglike 0.054 / 0.001, cavebots 0.465 / 0.238, off_line 0.070 / 0.118. Videos: the differences are not play.
  blarglike default reached the same Floor 2, score 2 on screen; its 'best reading 50' is a misread (the battery's
  '/ 50' likely). cavebots: both rounds dig at the tunnel, build bots and keep the core alive to the end (298 s with no
  game over in 'no C2'); 0.465 vs 0.238 comes from which number was read (Time 279 vs Survival Time 143). off_line:
  both rounds sit on the line at the bottom and are hit by orange, lives 7-8 s, best 55 / 92. So: no play change
  measured, and the estimate itself is unreliable where a role misreads the metric (survival games should use the
  longest attempt; the reading needs a plausibility check). Counters: 'line writes with an action' 2-7 per game
  (B works, the model now writes WRITE as a line; xml writes 0); 'helper names unshadowed' 6, no controller crashed;
  'moves without thinking after cuts' blarglike 13 / 4, off_line default 5 (off_line was treated as slow there:
  player 2.7 s per call, unsicher why); relook 0 everywhere (never triggered: few effect checks while the player
  clicked); C2 menu moves 7 / 3 in default. Cache: player 768-1280 tokens cached of ~3500, as in v42 (1088). The
  server's '#cached-token' values are multiples of 64 and never above ~1280: the prefix cache stops at about the
  system prompt, the lead before the screen is not reused. Cause unsicher (lead not byte-identical between calls,
  or the hybrid model's state cache only keeping branch points). New: asteroid controllers stopped 2x per round with
  "hold_keys has no parameter 'buttons'".
- **F74 Review v43 (reviews/review-v43.md, skill review-run)**: five fixes, ordered by effect per effort. (1) asteroid
  controllers return `hold_keys` with `buttons`/`x`/`y` (4 refusals: default 18.0 / 25.8 s, no C2 12.0 / 247.8 s), each
  stops the controller: convert to a `sequence` (hold step + release step) in `_run_controller` after `to_pixels`.
  (2) cavebots estimate used the model's metric ("Time" / "Survival Time", direction higher): best reading 279 / 143
  instead of longest life 283 / 298; videos show the core alive at the end in both rounds. Fix in `play.py:92`: survive
  when the games.json metric names survival (evaluation only). (3) off_line default locked as a thinking game at
  30.8 s from a note revised at 25.8 s on the start screen ("Waits: yes"), although 9.4 s said real-time; player 2.2 s
  per call vs 0.8 s in no C2. Fix: record menu/game-over state at job start; refuse "Waits: yes" while
  `_screen_slow()` is False. (4) prefix cache: player depth fixed per game (768-1280), about the system prompt
  (real-time ~1052, slow ~658 tokens) + 150-350; Jeff-heavy games often 0; Jeff's identical requests reach 704.
  32 mamba slots = 4 requests x 8, 6.75 GB free. Proposal: MAMBA_CACHE 32 -> 64 and log length/hash of system prompt
  and lead per call; cause unsicher. (5) blarglike "best reading 50" = battery after the restart (150.6 s); video
  shows Score 2. Prefer the number next to the metric's name, count outliers only when seen twice. Side: relook never
  triggered; the analyst sometimes answers the control check with XML only.

- F75 Built review v43's five fixes (user: "Mach alles"). 1: autopilot.held_as_sequence turns a controller's hold_keys
  with buttons or x/y into a held-then-released sequence (mouse words -> buttons, other names -> keys; stat
  'controller actions repaired'). 2: play.py's estimate takes the longest life when the competition metric names
  survival. 3: _job records 'off_play' (last state menu/game_over/level_end when the job started); a note revised
  then puts the thinking lock off. Not built: the review's 'a measured real-time screen overrules Waits: yes' - it
  breaks F44 (the Waits line beats the screen, for animated turn-based games; test D1/F44). 4a: MAMBA_CACHE 32 -> 64.
  4b: each call logs length/crc32 of system prompt and lead (replies[..][10]); sheet row 'player calls with the same
  system and lead as the one before'. 4c: VARIANT primer (test round 'primer'): after a new player lead, a 1-token
  request with system + lead only at low priority (stat 'primer calls'). 5a: qwen.metric_number: the number after
  the metric's name in the reply wins over the Progress line's first number (player and checker). 5b: a reading > 5x
  the best and >= 10 above it waits for a second one >= half of it (best 0 exempt: every score starts there; stats
  'readings held' / 'confirmed'). Next test: ROUNDS 'default' vs 'primer'.

- F76 Test v44 (F75; rounds 'default' = 64 mamba slots, 'primer' = plus 4c; 1 play x 300 s; no submission). Estimate
  mean default 0.145, primer 0.177; asteroid 0.108 / 0.151, blarglike 0.001 / 0.001, cavebots 0.361 / 0.496 (now the
  longest life: 217 / 298 s), off_line 0.111 / 0.059. Videos: same play as v42-v43 (asteroid $30-$870 a life with
  controllers that now fire, cavebots digs at the tunnel and keeps the core, blarglike Floor 2 score 2, off_line
  sits at the bottom of the line and is hit, lives 2-15 s); round differences are noise. Fixes work: 'controller
  actions repaired' 243 / 1031 in asteroid, no hold_keys/buttons stop (two new controller refusals: hold_keys with
  no keys, 'MouseLeft' as a key in a sequence); off_line player 0.7 s a call, its notes on the start screen put the
  lock off (no thinking there); blarglike reads 2, not 50. Cache: the player's lead equals the previous call's in
  62-95 % of calls, yet cached tokens stay 1088-1600 (default) and 1344-1664 (primer) of ~3500; '#cached-token' tops
  at 1600. So the lead does not change - the server keeps no state at its end; 64 slots and the primer add
  ~200-300 tokens (~20-30 ms a call). Not worth more config work; the cause is inside SGLang's hybrid cache (unsicher).

- F77 Overnight learning run (user: "20 Spiele mit je 3 Durchläufen ... brauchbare Vorlagen ... Datenerheber"). gga-learn
  phase B, GAMES = 13 train + 7 val, ATTEMPTS 3, MINUTES B 1 -> 2 (lives and lessons need time). Templates: only from a
  train game whose best attempt scored (raw > 0) -> templates.json; the rest -> templates_rejected.json with the
  reason; each template says whether it improved on attempt 1. Data per attempt (learn.json 'F77 diagnostics',
  also play.py's sheet): 1 first playing s / ever played / start helper inputs / menu stuck / back on start, failures
  by kind; 3 slow moves / answered by the screen / median s between decisions, frozen s, cut thoughts; 4 every life
  (end, length, cause, controller), seconds from a death to the next controller start, replies dropped, stops;
  5 lessons with their time, distinct lessons, mean life before vs after the first lesson, first vs second half;
  6 writes / repairs / repaired actions / stop reasons; 7 stages reached; 8 jeff calls / under a controller, per role
  calls, total s, median s, tok in, tok cached ('F77 roles'); 9 controller actions refused; metric / held / best.
  events.jsonl: every event of every attempt. kaggle_run fetches .jsonl too.
  learn v28 died after 24 min in blast_13kb's 3rd attempt: Playwright's node driver threw an unhandled EPIPE, the
  kernel died (2 rows kept; diagnostics printed fine). v27 had played blast_13kb at 1 min without it; cause unsicher
  (browser crash in a longer attempt?). blast_13kb now goes last; relaunched as learn v29 (the user's overnight run).

- F78 State judge as a variant (user, after reviews/groesste-fehler-v29.md: G1 'claims are believed instead of measured';
  "baue erst ihn als Variante ... achte darauf, dass du die State-Entscheidung auch zentrierst"). VARIANT['judge'] (off in
  the defaults). qwen.judge_state: one token (playing / menu / game_over / loading / unclear) with its logprob, from the
  brief and the note's Type/Goal/Controls/Rules/Waits lines, the reference screens (the first screen, the last confirmed
  game over), its previous look and the screen now, plus what was measured ('an input was given and the screen
  changed / did not', 'the counter moved'). autopilot._judge_tick asks after an input, a clear change (JUDGE_CHANGE)
  or every JUDGE_EVERY_S. _measure_agrees: a screen like the first one is no play; an input the screen did not answer
  on a menu is no play; a counter that moved is play; a match with the start or game-over reference is a menu / game
  over. A verdict the measurement allows (or one with p >= 0.8 the measurement cannot judge, but not to leave play)
  switches at once; otherwise only a second verdict alike does. Centralized: only source 'judge' writes
  memory['states'] (player's State line, checker, analyst are hints, counted as '<role> said X, judge Y'); the start
  helper stops when the judge sees play; the seed starts only on the judge's play; the checker's 'dead' needs the
  judge's game over; _menu_now / _said_menu read the judge (lock, menu crop, off_play, menu stuck); the player's menu
  crop uses the judge's state; a game over the pixels saw sets the judge's state too; a judge game over ends the run
  on one sighting. Data: an event per verdict with its measurements, stats 'judge calls / switches / vs measurement
  disagreed / unsure, waits / switches after a second verdict', up to JUDGE_LOG small pictures per attempt.
  Check run (learn PHASE 'J'): falling_down, hyperspace, sopwith_back, goblin_tower, pulse, glitched_15 x 2 x 30 s,
  videos on, judge/<game>_<n>/NNN_<t>s_<verdict>_<state>.jpg, learn.json 'F78 judge' and verdict lists.

- F79 Judge check run learn v30 (6 games x 2 x 30 s; judge pictures and videos checked). Right: pulse (menu -> play at
  2.0 s, game over at 15.4 s), sopwith_back (menu with 5 options -> play at 2.6 s), goblin_tower (title -> play at
  0.6 s), glitched_15 (a still puzzle stays playing for 30 s). Wrong: falling_down both runs: 'playing' p 0.96-0.98 on
  a waiting screen (platforms still, only background bubbles move; video: nothing moves until ~28 s in run 2, raw 0 /
  33). The measurement let it pass: the bubbles alone move 0.016-0.07 of the preview per look, more than C2_CHANGED
  (0.005), so 'an input the screen answered' was true for any input. hyperspace run 1: GAME OVER overlay with a
  blinking GO: the verdict flips game_over / playing 7 times in 8 s (p 0.41-0.9). So: (a) 'answered' must mean a
  change after the input above the screen's own motion without input; (b) entering play needs that evidence, not p
  alone; (c) hysteresis against flips. Cost: 34-66 judge calls per 30 s (input-driven), ~770-970 tokens in, cache 64
  tokens; its seconds were not logged (bug: 0.0 written). kaggle_run now pages the output listing (497 pictures had
  hidden learn.json).

- F80 Judge measurements rebuilt after reviews/richter-v30.md (user: "Ja, setze das um"). E1: _box_moved reads the note's
  progress display box from the pixels (48x12 gray, >= JUDGE_BOX 0.05 of it changed since the judge's last look) and
  counts as 'counter' with the model's numbers. E2: inputs are kept with their screen and grid spot; their answer is
  read JUDGE_AFTER_INPUT_S 0.6 s later in a window (JUDGE_LOCAL 0.25) around the click, else the self, else the whole
  screen, minus the median own motion there from looks without input; answered = excess >= JUDGE_ANSWER 0.02. E3:
  the verdict is the state with the largest summed p over JUDGE_SMOOTH 3 looks (raw -> smoothed in events and picture
  names). E6: at most one look per JUDGE_EVERY_S, after an input only once its answer can show (a clear change still
  looks after 0.5 s). 4: judge seconds logged. E4/E5: play named without evidence starts a probation; after
  JUDGE_PROBATION_S 12 without evidence an event 'would fall back' and stat - logged only. Not built: my proposal 1
  (own motion as a lock without delay; review: it would never let pulse/hyperspace/glitched play) and 2 as a hard
  rule (replaced by E4). Thresholds JUDGE_ANSWER / JUDGE_BOX are guesses (not derivable from v30).
  Review loop round 1 (no Go yet), fixed: (1) steady input could starve the judge: only the oldest open input is
  kept (by time), and the judge looks at the latest after 2 x JUDGE_EVERY_S; (2) the box only supports play, never
  vetoes a menu / game over (the model's numbers still do); (3) the box counts only a step that then stays (A != B,
  B ~ C), not background drifting through it; (4) without 2 quiet pairs (one per look interval without input) the
  answer is unknown (None) and no veto; (5) answered = around the click, around the self, or anywhere, each minus its
  own motion. Logged per look: answered + where, box, quiet pairs, gap since the last look.
  Review round 2: GO (pushed). For the next check run: (a) the step-box misses counters that run every look
  (distance/time: far_from_ground_control, rainbow_dash, off_line, cavebots): read E4's 'would fall back' for those
  games apart before arming it; (b) measure death -> judge game_over (up to ~4 s under steady input: 2 s pause plus
  smoothing), where neither the pixel game over nor a big-change look catches it.

- F81 Judge check v31 unusable: with the judge on every step with an action died on NameError 'image' (the F80 input
  record in _measure), so sopwith / goblin / pulse never left their menus. Fixed (ac7dabd, review Go, pushed). Review
  asked before the next check run: A pyflakes over autopilot.py, qwen.py and each notebook's cells as one namespace
  in test_agent.py ('undefined names ok'; it flags the v31 bug); B whole-step tests of the judge paths (menu, menu,
  play x3, game over x3: no agent error, seed and helper stop only after the judge's play, the run ends on its game
  over; unclear/loading keep the state); C stats 'agent errors', in learn.json / the sheet, with a WARNING line.

- F82 Judge check v32 (F80 + F81; 6 games x 2 x 30 s). No agent errors. Menus right in all 6 menu runs: sopwith
  3.8 / 4.0 s, goblin 1.4 / 1.4 s, pulse 4.0 / 4.0 s (1-2 s later than v30: smoothing). Flipping gone: hyperspace 1-2
  switches (v30: 7). Still wrong: falling_down 'playing' from the first look in both runs (a sure first look switches;
  video: platforms still until ~26 s in run 1, raw 33 / 0). E4 'would fall back' fired 5x: both falling_down runs
  (right, at 14-16 s) but also both glitched_15 (a still puzzle, wrong) and hyperspace 1 (wrong): arming E4 as is would
  hurt puzzles. Evidence (counted in learn.json by the review session): answered True in falling_down 1 (3x, all),
  hyperspace 1 (1x, click), sopwith (6x + 6x, mostly self), pulse (3x + 5x, click); box True in falling_down (2x, 1x),
  hyperspace (1x, 3x), goblin 2 (1x); box None in sopwith, pulse, glitched (no box or too large). Own finding: goblin,
  a platformer that surely plays (raw 150 / 170), got answered False 23x and 15x and never True: E2 gives counter-
  evidence in a scrolling game. hyperspace 2: game_over from 13.6 s to the end
  while the video shows play again later (p 0.5-0.7, unsicher). Cost: 25-46 judge calls per 30 s, median 0.18-0.29 s,
  760-930 tokens, cache 64. Death -> game_over not measurable without death times (no event); left open.

- F83 Submission (user: "submission-ready machen und submitten"): gga-autopilot v45 with --submit from commit 30aa68c
  (play.py ROUNDS = one 'default' round; the submission plays DEFAULT_VARIANT {'proto': 'line', 'ruler': True}: judge
  and primer off). The notebooks in that commit are the ones make_notebook.py built and kaggle_run uploaded (tree clean
  after the upload). Next for the judge (review): default only for the start (menu -> play: helper stop, seed after);
  game over stays with the pixel / start-screen detection, E4 off; before a submission with it, a comparison run on
  the 20 learning games, judge on vs off, same length.

## Hypotheses
- H1 [v7: not confirmed for petty/glitched] D1+D2 lift petty_kingdoms above 1 region and glitched_15 above 3. Test: S2.
- H2 Thinking at ~10 s per move leaves too few moves in 60 s; then D3 (longer attempts for slow games) is next.
- H3 rainbow_dash scores > 0 once `press 2` works (F4).

- H4 E1 (active self test) is worth more as the ACD source of a predictor than as a self finder alone.
- H5 [v8: supported, F18] C2 (click refinement) matters more now: thinking games are click-only and a wrong click there is silent.
      Check in v8 whether misclicks happen before building.
- H7 [refuted, F57] A click played as a sequence step does not start rainbow's (canvas) menu while the click tool might;
      and/or the start that worked in attempt 1 (start_exit) is lost in attempt 2. Test locally with Playwright.
- H6 [v9: untested, kinds missing] Prediction (W1 helper predict/time-to-contact, W2 lookahead over candidate moves) helps reflex games;
      a per-game code world model from the developer (W3) later, in phase B.

## Plan (next)
1. [done] K1/C2 check/C2b/E2 committed.
2. [pushed, user approved] Test run v10: petty, glitched, terraform (C2 A/B, drags) + cat_out, boing, super_section
   (E2) + dodge, far at 2 min (learn.py LONGER, user's call after F26). Read 'C2 check' (refined vs control
   answered share) and 'kinds learned'.
3. [built, user's call after F30] O1 'E2 check' row (play steps with self, contacts, death/pickup signals with a
   contact, classifier answers); O2 own shots (appear by self <= 0.5 s after a non-steering key; a color seen so
   twice is own) never dangers or contacts; O3 static kind (never moved in KIND_AGE calls), self permanence (no
   penalty at a wall), one self only; O4 one crop per call, up to 3 votes per color 2 s apart, majority, 192 px
   crops, 12 calls; O5 a full-screen change in play is a death signal, and every non-round game over teaches E2
   (was only _bump(game_over), not the pixel path); O6 key_effects(): per thing, move with a key minus without
   (>= 20 calls each, >= 3 units) -> self for non-arrow games, and "space moves you up" in the signals.
   Also fixed: without a controller the first play scene counted as a menu (classifier never ran there).
   Next run: read 'E2 check' per game first.
4. [built, user's call after F32] P1 a scene counts as play once "playing" was reported, even if it matches the
   start screen (dodge); a game over resets that. P2 _steering() lays out each input's keys in time (a sequence's
   last step stays held), so steering/ACD see held keys after the first step. P3 own shots only on a key press,
   next to a self seen <= 0.4 s ago, a color after 3 such. P4 (read dodge's game.js: death = alert + page reload,
   every sprite jumps back; no full-screen change) >= 3 moving things and >= 70% of them lost in one call =
   reset = death signal. P5 'wait N; WHEN: c | cmd' parses (waits dropped). Test run v13: the v12 games, 3 attempts.
5. [built, user's call after F33] Q1 a reset is a death only if self was seen <= 1 s before and is
   gone now (_reset_death). Q2 'E2 check' adds play steps with steering / other keys and the best 'steered' score.
   Q3 (analysis): super_section shows [LOADING ...] until document.fonts.onloadingdone fires (main.js); its
   font is only named in CSS, so whether the event fires depends on the browser: no input helps; a harness/game
   flake, not the agent (2 of 6 attempts).
   Open idea (user): sharper images early. Model calls get screens shrunk to <= 768 px a side (qwen.ask
   thumbnail); the real screenshot size is not logged yet (unknown).
6. [built, user's call] R1 row 'screen px, play area' (screenshot size, where things moved); R4 row 'note type'
   (the analyst's Type line) next to 'genre'. Only if screens are > 768 px or the play area is small, and types
   are often wrong: give the analyst's start note the full image / play-area crop. Test run v14: dodge (Q2),
   boing (Q1), petty_kingdoms, sopwith_back (four genres for R4), 3 attempts.
7. [built, user's call after F34] S1 _self_test: in play, self unknown 5 s, arrows/WASD in the
   brief -> the conductor presses left, right, left, right (300 ms) once, at most twice a game. S2 contacts only
   with things <= 4x self's area and not static; a death or display change teaches at most the 2 latest colors.
   Test run v15 (user: <= 20 min; model load alone ~13 min in v14): dodge, sopwith, boing, 1 attempt each.
8. [built, user's call after F35] S1 keys from the brief + the note's Controls line (move_keys): keys only from a
   sentence with a moving word (move, jump, fly, steer, step, ...): arrows (left/right only if it says so) or
   WASD, Space, single letters ('press J', 'use A and D'); build/fire/scroll keys left out (cavebots: none).
   Steering keys pressed twice, others 3 times with quick_keys: key_effects needs only ACD_QUICK = 5 calls
   for them (boing: Space -> the cat that jumps is self). Not yet run.
9. [built, user's call] Brief facts (brief_facts, read once at the first image): B1 a color named in a clause with
   a hurt word (avoid, kill, damage, drain, enemy, ...) is a hazard, with a get word (collect, eat, heal, coin, ...)
   a pickup; it is taken as is (no classifier call), and the player is woken at once when such things move.
   B2 'Your score is ...' -> an extra metric guess appended to the analyst's metrics (survive/lower/higher).
   B3 a restart key in quotes ('press "R" to restart') is found. B6 a brief that says inputs are ignored while a
   step animates -> an empty step after a key step lasts >= STEP_GAP_MS = 400 ms (unsicher: the gap is a guess).
   B4 (play area from the brief) waits for R2 (crop the model's images to the play area). B5 not needed. Not yet run.
10. [done: v37 submitted, score pending; B = gga-learn v16, F36] Submit the current agent (gga-autopilot v37 = items 1-9), then a full phase-B run on all 13 train
   games, 4 attempts: fresh templates for phase C (the last full B was v6, an agent far older). Phase C is not yet in
   learn.py (only A and B): build it while B runs.
11. [built, user's call after F37] Genre principles: qwen.PRINCIPLES, 5 handwritten lines each for strategy (end each
   turn after 1-3 actions, select before an action, read numbers, spend, attack with advantage) and puzzle (test move,
   a move must change the board, lock in the easy parts, keep moving, undo in a dead end), chosen by the note's Type
   (hidden games come without genre), switched by Agent.principles (off in real play until measured). Phase C in
   learn.py: on val, ROUNDS 2 x ARMS none / templates / principles, 2 min each. Templates arm (user: chosen in the
   run, not fixed beforehand): the agent gets all 11 train templates and, once the analyst's first note is written,
   one call picks the game that plays most like this one (number, or 0 = none fits); the writer then gets its code,
   the player its playbook. Row 'template' = the pick. Tie in B now goes to the later attempt. Not yet run.
12. [built, test run pending] Strategy/puzzle stages 1+2 (from lmgame-Bench 2505.15146, AutoHarness 2603.03329,
   Vox Deorum 2512.18564, Feedback That Backfires 2610.30205; F37 + v16 glitched: 18/43 thoughts cut, 138 of 240 s
   lost). Stage 1, active when slow() or the note says puzzle/strategy (_thinking): Z1 thinking 1200 tokens (was 2200),
   at most 5 sentences; Z2 at most TURN_MOVES = 3 inputs per sequence; Z3 no self-test keys; repeat ban in code (same
   input signature on an unchanged screen is refused, the player hears that it changed nothing, without the move
   string; the "do not repeat" prompt line is gone). Stage 2: puzzle notes get BOARD (write the board as text, compare
   with the board from the last move, memory['board']); Z4 measured named clicks ("Start at 500 400: the screen
   changed|nothing changed", last 8) to the player and as events to the developer. Test run: phase B, 4 games
   (petty_kingdoms, glitched_15, terraform, captain_katamov = val, slight leak), 3 min, 1 attempt, PRINCIPLES on.
   Reset learn.py (GAMES None, ATTEMPTS 4, B 1 min, PRINCIPLES off) before a full run.
13. [A, D, E built; after v18 the user chose A only of: thinking fallback, A, delete Layers+Constraints, variants off] From F38: A world-model block for the slow player
   (World/Goal/Action model, Open questions, Plan; carried, cleared on a new level), after v17's evidence on Board:.
   D dead colors: in a thinking game a click on a color (KIND_BIN under the spot) that changed nothing DEAD_AFTER = 3
   times and never anything on this screen is refused, the player hears the color, not the move. E: BOARD says an edge
   strip or bar that changes every move is a timer, not the board. B (static segmentation as text) if Board: helps
   little; C (Python REPL player) only if A, B, D, E do not lift the puzzles. F (delete Layers, Constraints) pending.
   A as built: slow games only; WORLD asks for five lines (World model, Goal, Action model, Open questions, Plan) after
   the thoughts, world_of() keeps them in memory['world'], context() hands them back next move; kept over a game over,
   cleared on a round end; +WORLD_TOKENS = 200 output tokens. Run in v19 (F41).
14. [built, not run; user after F41: 1 and 2, plus short thinking rounds] Shorter thinking. SLOW now says: think only
   about the next single move, not the whole solution, stop once it is known (the plan lives in the world model); for
   more thought, think in short rounds: write the finding into the world model and play ACTION: wait 100, asked again
   at once. A wait is exempt from the repeat ban. THINK_CUTS = 2: after two slow thoughts in a row cut at max_tokens
   the game plays without thinking (the no-thinking reply was already the fallback per call). Mode hysteresis for
   captain (item 3 of that list) not chosen.
15. [built, not run; user after F42] Undo seen: in a thinking game, when a move changed the screen back to what it was
   two moves ago, the player hears "your last move undid the one before it" (stats 'undos seen'; nothing refused).
   Item 14's next-move and wait-round sentences removed again (no effect in v20), with the wait exemption; THINK_CUTS
   kept. Mode: once real-time was seen, turn-based again only after a whole MODE_WINDOW (30 s) without any movement.
   D for puzzles not chosen (it blocked movable tiles in v20 glitched).
16. [built, not run; user after F44, idea from TypeSafe's Jev (API only, no weights, no internet on Kaggle: not usable
   itself)] Jeff with probability: the request asks SGLang for the first token's top 5 logprobs; P(Yes)/(P(Yes)+P(No))
   >= JEFF_YES = 0.7 (a guess) is a yes; a Yes word below it counts as 'jeff unsure yes'; without logprobs the word
   decides. Replies log '(p 0.xx)' to tune the threshold. Whether the server returns logprobs: unverified.
17. [built, test run v22 pushed, user's call after F44 (option a)] Thinking lock: the first note revision (20 s or the
   first scene change, 5 frames) adds 'Waits: yes|no'; it locks slow() and _thinking() for the rest of the attempt (no
   line: the screen's slow() at that moment); before it, the old reading. Event 'thinking game locked', stat 'thinking
   locked'. Test run v22: captain_katamov (real-time), glitched_15, terraform, petty_kingdoms (only two Puzzle games exist
   in the jam set), 2 min x 2 attempts, phase B, principles on. Also carries item 16 (Jeff P(Yes)).
18. [built, run in v23; user after F45] Jeff check: per p band (no < 0.3 <= unsure < JEFF_YES <= yes) up to JEFF_AUDIT = 3
   of Jeff's questions are kept at random (image, condition, p); after each learning attempt the same model, thinking
   (1200 tokens), answers them again (role 'judge'); row 'Jeff check (judge agrees)': agreement with Jeff's decision per
   band. A proxy: the model judges itself at the same 768 px image size.
19. [built, run in v23; user's option b after F44] Object classifier and E2 deleted: no VLM kind calls, no kinds from
   touches/deaths/display changes, rows 'kinds learned' and 'E2 check' gone. Kinds only from the brief (B1), own shots,
   static; unknown things still count as dangers while the note names dangers and the brief names none.
   Test run v23: rainbow_dash, boing_kat (real-time), captain_katamov, petty_kingdoms (the two Strategy games), 2 min x 2.
   v23 done -> F46: scores within noise, no breakage; judge agrees 32/33 (weak signal).
20. [built, user after F47] KS test in key_effects (PlaySmith appendix C): a thing keeps its last ACD_KEEP = 120 moves
   with the keys held; per key and axis a two-sample KS distance >= max(0.25, DKW eta at 0.01) and a mean 19-quantile
   gap >= ACD_EFFECT; unflagged axes report 0. Offline check: noise sd 30 with no key effect -> 0 of 200 false
   effects (old mean difference: 116 of 200); a +6 unit key effect found 100/100 at noise sd <= 5, 42/100 at sd 10.
   ~0.5 ms per thing a call. Not yet run on Kaggle.
21. [built, user after F48] Controller prompt (writer + developer share CONTROLLER): kinds listed as they are after item
   19 (self, own, static, brief kinds from mem["brief_kinds"], else unknown; "nothing names enemies or pickups");
   targets vs dangers by color and size in P (measured list where there is one), brief kinds, or ASK; threats()
   described with unknown things counting while the note names dangers. Not yet run on Kaggle.
   Test run v24 (user): items 20 + 21, same four games as v23, 2 min x 2.
   v24 done -> F49.
22. [built, user after F49] Three fixes. (a) A controller the checker sees on a menu MENU_CHECKS = 2 times in a row is
   stopped (status 'menu'), the player is woken to start the game (the old "two menus after play" end needs play
   first; rainbow never played). (b) The Waits lock is put off while the last named state is menu (_said_menu: a
   role's State line, not the scene guess); the note is revised again ('lock') once another state is named.
   (c) S1 presses non-steering keys ACD_QUICK = 5 times a test (was 3); their KS floor is ACD_KS_QUICK = 0.8 without
   eta (eta at 5 samples is 0.87 = all 5 outside). Offline: noise sd 30, 5 held: false effects 0.5 -> 140/500,
   0.7 -> 14, 0.8 -> 1, 0.9 -> 0; a jump (held -15, free mix 0/+-12) found 0.8: 85% clean, 40% spread 5, 20% spread 8.
23. [built, user after F50] (1) VARIANTS = False: no timed variants, a checker REPLACE goes straight to the writer;
   trial code kept idle. (2) slow() and _thinking() are the lock only: real-time until it (no screen/note guess);
   the planner starts only once locked yes (no planner from "the game looks turn-based"); the lock's fallback without
   a Waits line is _screen_slow() (the old guess). Helpers that press keys on their own (S1 self test, unstick) stay
   careful before the lock: _careful() = lock, else the old guess (v16 glitched: arrows slid rows, Escape the help).

24. [built, user after F52: "beide bauen", one system, used wherever it should be] F52 evaluator = ONE progress
   signal self.gains [(from, to, points, what)], read by gain_between(start, end). Events: (1) stage of the analyst's
   milestone list reached: REVISE asks "Stages:" (3-5, in order; not start, motion or score), the first list a note
   brings is FROZEN for the game (InterEvolve), MOTION regex drops motion stages (D&A); Jeff asks only the next stage
   every STAGE_CHECK_S = 5 s, STAGE_CONFIRM = 2 yes in a row reach it (D&A bias), once per game (EARN), 1 point.
   (2) the number read, all roles through one _read(): change since the last play reading of the attempt, up to the
   game's best x REPEAT_W = 0.25, past it x 1 (EARN frontier), / max(best, new) (unit-free), spread over the time
   between the readings (EARN segment credit); a new attempt's first number no loss, a menu's no play. (3) a death
   -1 only where no number is read. Consumers switched: B LAYERS per LAYER_WINDOW_S = 30 s window of off-menu play
   (LAYER_MIN = 3 windows, beats by 20 % of the larger magnitude), gain(entry) over its play spans -> _best,
   library text, play.py; checker REPLACE gate = no points since this controller's last check; variant trial; stuck
   signal (progress_t) and "last progress" in signals; context() shows the milestones to every role and B's verdict
   both ways (controller preferred was unused before). Kept apart on purpose: window_gain only for the metric's own
   test (verify = the fixed verifier); planner subgoals stay player guidance (re-planned, so no evaluator).
   REPEAT_W, DEATH_POINTS, window length: chosen, not measured. Not yet run on Kaggle.
   Side fix: the 1000x1000 frame is built once per step (was twice: objects + controller), median step 9 -> 6 ms;
   the test's step-block check tolerates one spike > 50 ms per play() (old code spiked to 55 ms too).
25. [built, user after F53] Stage fixes for F53's 1 of 18. (1) Jeff asks the unreached stages in turn (round the
   list, one every STAGE_CHECK_S), not only the next: a stage never confirmed blocks none after it (v25 katamov:
   level end seen at 32.6 s while stage 1 waited). Each stage still counts once per game. Yes counts are per stage
   (stage_yes / stage_first dicts by index; a yes for one stage is never another's second). (2) Fast confirm: a
   stage with one yes is asked again at the next step, before any other and without the 5 s wait; still
   STAGE_CONFIRM = 2 in a row, dated at the first yes (v25: a level end showed ~2.4 s). (3) REVISE's Stages line
   asks for lasting states that stay on screen (never a single hit, catch, shot or action; start and motion ban
   kept); example "level 2 shows ; the first gate stands open ; level 3 shows". (4) learn.json row
   'F52 stages reached/total, checks, points, B layer' carries stats['stage checks'].
   Known, not changed: a stage is dated at its first yes but booked at the second; if a B window or a checker
   check closes in between, that window/check misses the point (same as a number's spread-back share). With (2)
   the gap is one step + Jeff's latency. Not yet run on Kaggle.
26. [built, user after F54: "baue alles, starte einen Testlauf, baue Prüfungsprozesse ein"] Backup branch
   claude/backup-pre-f54 (b7b5a02). A1 note max_tokens 250 -> 400. A2 trim_cut: a player reply that ended 'length'
   drops the unfinished command after the ACTION line's last ';'. A3 audit_jeff: no Answer line -> one plain
   re-ask (no thinking, 10 tokens). A4 a note's metrics reset numbers/frontier/verify only if the metric's name
   changes (stats metric kept / reset). B1 verify reads memory['numbers'] (all roles). B2 the player's "numbers
   read so far" = memory['numbers']; memory['progress'] (text) is gone. B3 develop() gets per attempt the
   milestones with reach times and F52 points, and the last attempt's note. B4 Agent.stages: learn.py hands the
   first attempt's milestones to later attempts (frozen, event "carried over"). C1 variant/trial path deleted
   (vary, PATCH, VARY, trials, EDIT_FAILS, VARY_AFTER_S, TRIAL_S; REPLACE goes to the writer). C2 _thinking()
   merged into slow(). C3 one DANGER = ('hazard',). C4 play_numbers -> read_in_play; window_gain -> gain_between(..,
   'number'). C5 planner + check_plan deleted; the milestones are the plan ([NEXT] marks the first unreached).
   Checks: learn.json row 'F54 checks' per attempt + log line 'F54 B3 given'; check_run.py prints a verdict per
   change and the scores next to v25. Test run v26: same settings/games as v25.
27. [run v27, F58; user after F57: "setze das Ergebnis um, starte einen vollen Testlauf mit 20 Spielen a 3 Durchlaeufe"]
   (1) START_YS: helper and menu-stuck click x 500 at y 400-850 then 375-250, 25 grid units apart (hits both
   buttons); HELP_S 6 -> 12 (the column takes ~10 s). (2) C2 on menus before any lock (view 'menu' = _menu_now()),
   crop ZOOM_MENU = 0.7, always applied (arm 'menu', no control arm). (3) player prompts: "click the button itself (a
   box with its label, often below the title), never the title text". Checks: learn.json 'F54 checks' gains 'F57
   start left at s / ever played', 'F57 C2 menu moves / answered', 'F57 helper and menu-stuck clicks';
   check_run.py verdict "every attempt starts the game".
   Run v27 (full, user): train 13 + val[:7] = 20 games x 3 attempts, B 1 min (standing full-run rule), principles
   off; templates only from train games (phase C gates on val).
   Result F58: the start works (58/60); templates came only from train games (11).
28. [after F58; 1a, 2, 4 built; 3 dropped (F59)] Closer look at v27 (user asked why):
   (1) the 6 cut player replies without ACTION were NOT long boards: glitched 4x a thought that used its whole
   budget (the no-thinking fallback then played, ~10 s lost each), glitched 1x board + text then cut, terraform 1x a
   runaway loop of '_ _ _' rows. But terraform#2 had 7 failed replies (ended: stop) on its MENU: 'Board: Water:0 ...
   Easy Medium Hard Restart', a sentence, no ACTION line. 1a [built]: BOARD only when the last state a role named is
   not 'menu' (view 'said menu' = _said_menu(); not view['menu']: its scene guess calls every new screen a menu, the
   board test failed with it). 1b [open]: cut thoughts in glitched (SLOW_THINK_TOKENS 1200).
   (2) Not discard (user: that only makes errors). 1 of 193 ASK questions in v27 was not yes/no (terraform: 'what
   type of element is falling'); Jeff answers True/False, the controller compared it with 'water' and only waited.
   Proposal: at controller load, an ASK question that does not start like a yes/no question (is/are/does/can/...)
   goes back to the writer once with the reason (the MISSING_ASK one-more-try path), e.g. split into 'is the
   falling element water?'; rejected only if the retry still fails, as today.
   (3) Dropped as stated: super_section#1 got Space from the start helper (keys first) and again from unstick at
   ~15 s, and the screen did not change at all for 15 s. Open why (long load? focus?); Playwright on super_section
   first, as in F57.
   (2) [built] YES_NO / not_yes_no (autopilot); controller_code sends a non-yes/no ASK back once (NOT_YES_NO,
   stats 'ask rewrites'); _new_entry refuses it if still not yes/no (JEFF_REQUIRED). learn.json 'F58 ASK rewrites /
   rejected'. (3) [dropped, F59] super_section hangs on a game bug no input can fix.
   (4) [built, F59] RESET_NAME + _resets_run: a click named restart/retry/menu/back/quit/... right after a named
   click that changed the screen, no game over seen, is refused once with the reason; asked again it goes; with a
   game over it always goes. learn.json 'F58 reset clicks refused / let through'. Unsure: the refusal fires on
   'Back' of a level-select screen once (one wasted move). (5) late menu exits (hyperspace, falling_down), sopwith 0.

29. [run v38 -> F60] Competition test run (user after F59: "spiele zwei Versionen der vier
   vorgegebenen Kaggle-Spiele", then: each game twice, 10 min): gga-autopilot (play.py), GAMES asteroid_capitalist,
   blarglike, cavebots, off_line; ROUNDS default x2; PLAY_SECONDS 600 (was 120). Rows gain 'F58 ASK rewrites /
   refused not yes/no', 'F58 reset clicks refused / let through', 'F57 C2 menu moves / answered', 'ever played'.
   First run with plan 28 (1a, 2, 4) in it and the first at the competition's 10 min.

30. [built 1, 3, 4, 5; 2 open; run v39 -> F62 (user after F61: "baue die Dinge so ein ... allgemeine, mehrheitsfaehige Aenderungen")] (1) Board runaway (F60 1, 207 failures, ~470 s): no BOARD in a
   no-thinking reply; BOARD asks for an object list ("P at row 4 col 6; S at row 1 col 11") or at most 12 rows, not
   full '_' rows; a reply cut at max_tokens with 'Board:' and no ACTION is asked once more at once without BOARD.
   Lit: greedy loops (Holtzman 1904.09751; 2512.12895); DRY (2608.22761) halves loops, but its newline breakers miss
   row-by-row loops and its in-line penalty would hit legit '_ _' rows; whether SGLang has DRY: unsicher.
   (2) Cut thoughts (1b): instead of throwing a cut thought away and turning thinking off, continue it with the
   Qwen3 budget stop ("Considering the limited time by the user, I have to give the solution based on the thinking
   directly now.</think>", Qwen3 report 2505.09388 sec. 4.3). Needs an assistant-prefill continuation in SGLang:
   unverified. (3) Metric from the HUD label that matches games.json (F61 1). (4) C2 on play screens (F61 2): the
   0.7 menu crop only where a role said 'menu' ('said menu', as 1a); a snap is kept only if it moves the click less
   than ~1/8 screen or several clicks of one reply do not land on one spot (Lit: GroundCascade 2611.13177 / "zoom in,
   click out" 2512.05941: zoom can spoil a right click; context-detail displacement flags errors, AUROC 0.72).
   (5) off_line controllers (F61 3): re-arm the last ok controller after a restart without a model call (AutoPILOT
   2611.28202: macros 'continue' on reset, controllers see a reset epoch; controllers send 98 % of steps in hostile
   real-time games, 62.5 % vs 16.7 % success); writer hint: objects() kinds for moving hazards, dodge along the line.
   (6) Open: why cavebots ended on "Difficulty: hard" (F61 2); first-game server gap (F60 2).
   Built (general, no game names): (1) BOARD capped at 12 rows x 16 cells (bigger: the part around you and the
   goal); the no-thinking fallback of a slow game gets no BOARD; a reply that ends 'length' without a command the
   parser takes (has_action) is asked once more at once without BOARD and WORLD (RE_ASK, 300 tokens; stats 'player
   cut re-asked'). (3) GENRES: a number labelled Score/Points or the brief's score is the metric, a used-up supply
   never; autopilot.supplies_last puts guesses named battery/fuel/energy/health/ammo/... with direction other than
   higher after the others (energy a builder makes stays first). (4) C2 menu arm only when the reply's own State is
   menu (no State line: the scene guess as before); clicks >= 0.5 % of the diagonal apart that the lookup puts
   within 0.2 % of each other keep the player's spots (stats 'C2 merged kept'). (5) _restart_controller: the
   fallback (last ok controller of the screen) has no minimum run time any more. Re-checked: the restart path
   existed; in v38 off_line #1 had run 0.6 s (< BEST_MIN_S) and was never restarted. Rows: play.py 'F61 player cut
   re-asked / C2 merged kept', 'F61 controller plays again'; learn.json the first; check_run.py an info line.
   Not built: (2) needs an assistant-prefill continuation in SGLang, unverified without a GPU.

31. [built a, b, c, d (user after F62: "Baue Vorschlaege und starte Lauf"); run v40 -> F63] (a) Read the metric number from a zoomed crop of the note's progress display box (2x), not
   the whole screen (F62 2: 'Score 0' read, HUD 1). Lit: ViCrop, MLLMs Know Where to Look 2502.17422 (training-free
   crops of the region the model attends lift small-detail accuracy). (b) Death loop: the same screen coming back in a
   fixed cycle, or the start screen seen only between frames (Space restarts at once), counts as a game over; the
   checker then judges the best number per life, not the rise inside one (F62 4). (c) Cut thoughts (30 item 2) are
   still the turn-based blocker (F62 2): needs a GPU check of an assistant-prefill continuation in SGLang. (d) First
   game without Qwen (F60 2, F62 1, 83 s): whether the competition box loads that slowly: unsicher; option: the first
   game's start helper keeps working without the model (no reply-failure loop) until the server answers.
   Built (general): (a) qwen.display_crop: the note's progress display box cut from the full-size screen (1 % pad,
   at most 3x, <= 1536 x 240 px; none for a box > 25 % of the screen), sent with ZOOM_TEXT to the player and checker
   when a metric is in force; Progress lines say to read it there (stats 'display zoom sent'). (b) every step looks
   for the start screen between the 1 s signals (stats 'start screen between signals'); the checker gets the game
   overs since the controller was made, with life lengths (lives_text). (c) chat keeps reasoning_content
   (THOUGHT.text); a cut thought's last 3000 chars go into the no-thinking reply with the Qwen3 budget stop
   sentence (CUT_THOUGHT; stats 'cut thoughts carried'); a cut counts toward THINK_CUTS only if that reply has no
   command. Whether SGLang returns a cut thought in reasoning_content (not content): unsicher; if not, the old path.
   (d) connection errors (SERVER_DOWN) do not wake the player every 0.2 s: one event, asked again every 2 s, no
   'ready' ask meanwhile; 'answers again after N s' (stats 'server down replies' / 's'). Rows 'F62 ...' in play.py
   and learn.py, check_run info line.

32. [open, after F63] (a) cavebots builds nothing in two runs (F62 3, F63): the player digs 'Unreachable block' cells
   for minutes; the hint that a click was refused by the game ('can't dig here') should reach the player as a
   failed move, like 'changed nothing'. (b) off_line: the controller dies every ~8 s although the checker hears it;
   ask the writer for a controller per life cause (which hazard ended the life) instead of KEEP. (c) Kaggle wait:
   fall back from the 429 status call to the output list after a long 429 streak; flush the log lines.
   (d) Re-run v41 with the F63 fix to see whether the results-screen loss (up to 120 s per game) is gone.

33. [built A1, A2 (part), A3, B1 (prompt), B2, C1 (hint only), D1, E1, E2 (user: "Setze die vorgeschlagenen Ansaetze um ... submitte das und starte auch einen Test"); run v41 = test + submission] A1 refuse repeats on non-playing screens in every mode; A2 learn
   exits (scene is play only once 'playing' was said; helper tries known exits first, middle-out column); A3 parser
   plays commands before REUSE/KEEP/WRITE; B1 conditional lessons (Sentry 2610.02994) + demand a different first
   move after 2 equal lessons; B2 try note controls never used; C1 failure text as a failed move; D1 thinking
   budget ~800 with a planned stop; E1 has_action after trim_cut.
   Built: A1 _same_again refuses the same input on a still menu after the warning (only after a game over in this
   game, only if the screen preview did not change; stats 'same input refused') and plays _menu_other instead.
   A2 _menu_other tries inputs that left a menu earlier (exits, start_exit) before Escape and the column; help after
   MENU_STUCK_S / 2 within OVER_RECENT_S of a game over; a screen whose last State was menu/game_over/level_end is
   no play scene however long it stayed, so its exit is learned. Not built: the middle-out column. A3 parse: a
   WHEN whose action is REUSE/KEEP yields to an ACTION line; commands before '; REUSE #n' or '; KEEP' play.
   B1 LESSON asks for a different action when earlier lessons named the same cause, and ends with 'first: <the
   first commands of the next run>' (prompt only, no Sentry-style check). B2 note_keys: single keys the note's
   Controls names outside start/pause/menu clauses; on a no-progress wake without controller the conductor presses
   up to NOTE_KEYS_TRIED never-used ones (stats 'note keys tried'). C1 only a line in the no-progress wake (a game
   message after an input means it failed). D1 SLOW_THINK_TOKENS 1200 -> 800. E1 re-ask only if the trimmed cut
   reply has no command. E2 the command help asks for at most 12 commands per chain. kaggle_run.py --submit
   submits a COMPLETE version (create_code_submission, competition generalist-gaming-agent); status poll 60 s.

34. [built 1a, 1b, 2a, 2b (variant, off), 4a; not 3a (user: "ja" to the weighing after the review session's request)] 1a identical lives -> no restart, writer writes anew with lives + last frames; 1b start-screen
   rule text in the writer prompt from the start; 2a effect check (Jeff) of named play-field actions in every mode;
   2b coordinate ruler (0-999 marks) added outside the model's screenshot; 3a Jeff picks the move from a cut thought's
   last ~1k tokens instead of a second generation; 4a best reading kept per metric. Process: test first, submit only
   if the test beats the last submission; look at videos before naming a cause.
   Checked first: off_line video 128-136 s (the square leaves the line, it turns purple, every life ends at 13);
   cavebots 70 s (tunnel at grid y ~530, the aim marker at ~262). Both review findings hold.
   Built: 1a _same_lives: the last SAME_LIVES (3) lives since a controller was made within SAME_SPREAD (25 %) of
   their mean (or 1 s) and below SAME_SHORT (0.8) of the game's longest attempt -> _restart_controller does not
   restart it (status 'same lives') and asks the writer 'anew, not an edit of #n' with the life lengths; qwen.write
   leaves the old code out for 'anew' goals (2611.06863: editing 21.4 % vs fresh 85.3 %). 1b NOTE has a tenth line
   'Rules shown:'; the first non-none one is kept in memory['rules'] (RULES_CHARS) and every context shows it.
   2a pointer_spot (click spot, or the sequence step that presses there); in play (not a menu) an input aimed at a
   cell (EFFECT_BIN 60 grid units) used just before is checked EFFECT_WAIT_S later, at most every EFFECT_EVERY_S:
   qwen.effect_check sends Jeff before|after crops with a ring; EFFECT_NOS (2) no's in a row -> the cell is refused
   for DEAD_SPOT_S (30 s), the player hears why (stats 'effect checks', 'effect none', 'dead spot refused'). 2b
   with_ruler: a 22 px top/left margin, ticks every 50, labels every 100 of the 0-999 grid, for player, checker
   and analyst images, plus RULER_TEXT; only with VARIANT['ruler'] (off in the defaults and the submission: it
   changes every image, so a test round first). 4a _keep_best stores a metric's best by name before its numbers
   reset; best_reading adds the kept best of the metric in force.
   Not built: 3a (Jeff picks the move from a cut thought): transfer from multiple-choice (2610.25768) to moves
   unsicher; 2b may fix the board reading that keeps thoughts from ending. 2c not built (2a covers it).

## Uncommitted changes (need approval)
- Committed 7154963: D1/D2, scroll/keydown/keyup, digit keys, ACTION-prefixed WRITE/WHEN, WORKGRAPH.md.
- Committed ea72532: T1-T5.
- Committed c2fdd85: W1/W2/4.
- Committed 5f8f5e4: C2, U1. 009e2ba: WORKGRAPH.
- Committed 9f16862: K1, C2 check, C2b, E2, LONGER. 305d046: bloat removal (N9). ab1d695: O1-O6, F29-F31. 2ba209c: P1-P5, F32. 9a96ae5: Q1/Q2, R1/R4, F33. Next: S1/S2, F34.
- learn.py reset to GAMES = None, ATTEMPTS = 4 for the full phase-B run (user, after item 9).

## Folded history (newest last)
- N1 Runs B..v5: developer budget 12000 + no-thinking fallback; server wait; 429 retry; best-attempt parent; palette; 10-20 frames.
- N2 Motion A/B/C: objects() tracker, self by contingency, blocked, area, kinds via classifier (E3 restrictions), C1 menu stuck.
- N3 Priming: SURVIVE everywhere; genre guide + metric chosen in the in-play note revision with frames (user: metric needs images).
- N4 Run v6 (full phase B) evaluated -> F1, F2. Genre analysis -> F3. D1/D2 built, v7 pushed (user approved).
- N7 Commit 7154963 approved and pushed; T1-T5 built.
- N6 User asked to apply Self-Context instead of compaction: WORKGRAPH.md + CLAUDE.md rule.
- N5 User asked for the agent's tools; scroll + keydown/keyup added to the player's commands (one per ACTION line).
- N8 v8 -> F17-F19, C2/U1 built, v9 -> F21-F25. User: build a C2 check, K1, E2, C2b, R1 -> F26, F27.
- N9 v10/v11 pushed (v10 crashed on the 'boing' typo, v11 = the rest). Bloat audit done and applied: module sets +
     diagnosis/patch loop (dead since runs 20-22), prompt variants act/hist/why/text + locate, lesson Cause line removed;
     slow player prompt without WHEN/KEEP/REUSE/WRITE (632 instead of ~1070 tokens); STATE_LINE shared with the checker.

## Retracted
- (none yet)
