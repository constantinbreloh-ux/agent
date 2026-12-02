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
- Commit only after explicit approval ("comitte"). Decline the Stop hook until then.
- Nothing invented: unsure -> write "unsicher". No personal data in searches.

## Subgoals
- S1 [done] Developer learns between attempts (phase B). Finding F1.
- S2 [evaluating] Thinking games: D1 (player thinks when the game waits) + D2 (developer writes a playbook, not a controller).
      Test run gga-learn v7: petty_kingdoms, glitched_15, terraform x 3 attempts. parent: F3
- S3 [T1-T5 built, T6 open] Tools review against "Writing effective tools for agents" (Anthropic, 2025-09-11). parent: F4
- S4 [pending] Phase C: gate templates vs none, paired on val, 2 rounds (PLAN.md). Wait for S2: templates should cover both kinds of games.
- S5 [pending] E1 active self test, E2 kinds from consequences, C2 click refinement (locate -> crop -> verify).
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

## Hypotheses
- H1 [v7: not confirmed for petty/glitched] D1+D2 lift petty_kingdoms above 1 region and glitched_15 above 3. Test: S2.
- H2 Thinking at ~10 s per move leaves too few moves in 60 s; then D3 (longer attempts for slow games) is next.
- H3 rainbow_dash scores > 0 once `press 2` works (F4).

## Plan (next)
1. Get commit approval for T1-T5.
2. Test run v8 on the thinking games + rainbow_dash (H3), measured with tool_stats.py.
3. Analyse v7 in detail (F9): why petty stays at 1, is 1500 thinking tokens enough (21 fallbacks), slow() flipping. Then S4.

## Uncommitted changes (need approval)
- Committed 7154963: D1/D2, scroll/keydown/keyup, digit keys, ACTION-prefixed WRITE/WHEN, WORKGRAPH.md.
- Open: qwen.py T1/T2/T4/T5, tool_stats.py (T3), test_agent.py tests.

## Folded history (newest last)
- N1 Runs B..v5: developer budget 12000 + no-thinking fallback; server wait; 429 retry; best-attempt parent; palette; 10-20 frames.
- N2 Motion A/B/C: objects() tracker, self by contingency, blocked, area, kinds via classifier (E3 restrictions), C1 menu stuck.
- N3 Priming: SURVIVE everywhere; genre guide + metric chosen in the in-play note revision with frames (user: metric needs images).
- N4 Run v6 (full phase B) evaluated -> F1, F2. Genre analysis -> F3. D1/D2 built, v7 pushed (user approved).
- N7 Commit 7154963 approved and pushed; T1-T5 built.
- N6 User asked to apply Self-Context instead of compaction: WORKGRAPH.md + CLAUDE.md rule.
- N5 User asked for the agent's tools; scroll + keydown/keyup added to the player's commands (one per ACTION line).

## Retracted
- (none yet)
