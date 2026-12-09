# Notebook cell: Qwen3.8-Flash-Next, served by SGLang (Pennyroyal) on localhost (setup cell), in every role of
# autopilot.Agent, Jeff included.
import base64
import io
import json
import math
import random
import re
import threading
import time
import types
import urllib.request
import zlib
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw

from autopilot import C2_CHANGED, GRID, JEFF_READ, not_yes_no, NOVEL_PIXEL, TURN_MOVES, Agent as AutoPilot, preview, to_pixels

SERVER = 'http://localhost:8000/v1/chat/completions'

TOOLS = '''Tools. Coordinates are on a 0-999 grid over the screen (x: left to right, y: top to bottom).
Durations are in ms, at most 10000. Keys: a printable character or a name such as ArrowLeft, Space, Enter,
Shift, Escape. Every reply except skip replaces what is still playing.
{"tool":"click","params":{"x":500,"y":500}}                     click; optional "button": "left", "middle" or "right"
{"tool":"move","params":{"x":500,"y":500}}                      move the pointer without clicking (aiming, hovering)
{"tool":"drag","params":{"x":100,"y":500,"x2":800,"y2":500,"hold_ms":100}}   press, move to x2,y2, release
{"tool":"scroll","params":{"x":500,"y":500,"dy":100}}           mouse wheel; dy > 0 down, 100 = one notch; optional dx
{"tool":"press_key","params":{"key":"Space","hold_ms":100}}     tap a key; hold it longer to keep moving
{"tool":"hold_keys","params":{"keys":["ArrowRight","Space"],"duration_ms":500}}   hold keys together, then release
{"tool":"key_down","params":{"key":"ArrowRight"}}               hold a key until key_up
{"tool":"key_up","params":{"key":"ArrowRight"}}                 release a key held by key_down
{"tool":"wait","params":{"duration_ms":500}}                    stop what is playing and idle
{"tool":"skip","params":{}}                                     change nothing: what is playing plays on
{"tool":"sequence","params":{"steps":[{"keys":["ArrowRight"],"buttons":[],"x":500,"y":500,"duration_ms":400},{"keys":["ArrowUp","x"],"buttons":["left"],"x":500,"y":500,"duration_ms":200}]}}
    a timed program of up to 200 steps that plays while you think. Each step holds exactly its keys and
    buttons (all else is released) for duration_ms; x, y are optional. The last step stays held.'''

# VARIANT['proto']: how the player's reply wraps its action: line (ACTION: commands, the submission's: run 32, no
# format errors, the shortest replies) or json (one tool call; most tests speak it). play.py can switch it per round.
SURVIVE = ('Staying alive comes first in every game: a lost life or run costs more than any points it could '
           'win. Work on progress whenever nothing threatens.')
VARIANT = {'proto': 'line', 'ruler': True}   # F68 1: the ruler is a default since v42 (cavebots 0.198 -> 0.440)
STATE_LINE = '''State: <what this screen shows: menu, playing, paused, game_over, level_end or loading>
  (a screen with a result but no "game over" - "you earned", "level complete", a score summary - is level_end:
  the round ended, nobody died; so is a menu that shows the result of the run just played)'''

COMMANDS = '''Commands. Coordinates are on a 0-999 grid over the screen (x: left to right, y: top to bottom); times in ms.
press KEY [MS]        tap a key, held MS ms (default 100). KEY: a character or ArrowLeft, Space, Enter, Shift, Escape
hold KEY+KEY [MS]     hold keys together for MS ms (default 500), then release; MouseLeft / MouseRight hold a
                      mouse button at the pointer, e.g. move 500 300; hold MouseLeft+ArrowUp 800 (aim, fire, fly)
click X Y [NAME]      left click; rclick X Y for a right click; NAME: what the click should hit
move X Y              move the pointer without clicking (aiming, hovering)
drag X1 Y1 X2 Y2 [NAME] press at X1 Y1, slide to X2 Y2, release (sliders); NAME: what the drag grabs
wait MS               do nothing
scroll X Y DY         mouse wheel at X Y; DY > 0 scrolls down, < 0 up, 100 = one notch (maps, lists, zoom)
keydown KEY           press KEY and keep it held while the chain plays and you think, until keyup KEY or a
                      chain that does not hold it (steer, accelerate, keep firing)
keyup KEY             release a key held by keydown, e.g. keyup ArrowLeft; keydown ArrowRight; wait 300
Commands joined with ; play one after another while you think, e.g. hold ArrowRight 500; press Space.
repeat N first on the line plays the whole chain N times, e.g. repeat 20 press 2; wait 250 (instead of writing it 20 times)
Keep a chain to at most 12 commands; a longer one is cut off (use repeat N, or send the rest next time).
scroll stands alone: one per ACTION line, not joined with ;'''
WHEN_EXAMPLES = [   # condition, then the action as json, as commands and as a sentence
    ('the player stands at the edge of the platform', '{"tool":"press_key","params":{"key":"Space"}}', 'press Space',
     'I press Space'),
    ('the money shown is at least the price of the next upgrade', '{"tool":"click","params":{"x":850,"y":200}}',
     'click 850 200', 'I click at 850, 200'),
    ('the flower is on the tile right of the player', '{"tool":"press_key","params":{"key":"ArrowRight"}}',
     'press ArrowRight', 'I press ArrowRight'),
    ('an enemy ship is straight above the player', '{"tool":"press_key","params":{"key":"Space"}}', 'press Space',
     'I press Space'),
    ('the gap in the wall is in front of the bird', '{"tool":"press_key","params":{"key":"Space"}}', 'press Space',
     'I press Space'),
]


def player_prompt(v=None, slow=False):
    line = (v or VARIANT)['proto'] == 'line'
    action = 'ACTION: <commands>' if line else 'one action as JSON on one line, from the tools above'
    if slow:   # bloat audit: a game that waits needs no watcher, controllers or real-time advice (SLOW says how to move)
        return f'''You play a browser game from screenshots, as the player of a team. This game waits for your input: think each move through, then act.

{COMMANDS if line else TOOLS}

Your reply is these lines and nothing else: no explanation, no reasoning, no text before or after them.
Progress: <just the number of the current metric (below) on this screen, e.g. 120 (read it on the enlarged progress display when one is shown); or unknown>
{STATE_LINE}
Note: <only if a line of the game note is wrong: the corrected line, e.g. "Progress display: 0,930,999,999">
{action}
Work toward the next milestone not reached yet (listed above, if any). If a menu or game-over screen shows, start
the game the way the brief or the screen says: click the button itself (a box with its label, often below the
title), never the title text. If something did not help, try something different. {SURVIVE}'''
    examples = '\n'.join(f'                   WHEN: {condition} | {forms[1] if line else forms[0]}'
                         for condition, *forms in WHEN_EXAMPLES)
    # run 5: four waits at the start of a dodging game, hit after 1.7 s -> "never only wait"
    return f'''You play a real-time browser game from screenshots, as the fast player of a team. The game keeps
running while you think: answer quickly and keep the game moving.

{COMMANDS if line else TOOLS}

Your reply is these lines and nothing else: no explanation, no reasoning, no text before or after them.
Progress: <just the number of the current metric (below) on this screen, e.g. 120 (read it on the enlarged progress display when one is shown); or unknown>
{STATE_LINE}
Note: <only if a line of the game note is wrong: the corrected line, e.g. "Progress display: 0,930,999,999">
Then exactly one of:
- {action}
- WHEN: <condition> | <one action in the same form>
                   a conditional action: it is kept ready and played the moment the screen shows the condition
                   (a watcher looks every few hundred ms, for up to 10 s). Use it whenever the right moment
                   matters: a too early or too late action fails while the right one at the right time scores.
                   Examples, one per kind of game:
{examples}
- KEEP             while a controller plays and works
- REUSE #<id>      restart a controller from the library
- WRITE: <goal>    a writer writes a controller for this goal (what it should find on screen and what it
                   should do) in about 10 s while you keep playing; it starts by itself when ready.
                   Ask for one when the game needs fast reactions (dodging, aiming, steering, timing).
                   To play now and order one at once, put WRITE: <goal> on its own line after the ACTION line.
Work toward the next milestone not reached yet (listed above, if any); a sequence can do several steps at once.
Prefer a sequence for fixed routes and menu paths. If a menu or game-over screen shows, start the game the
way the brief or the screen says: click the button itself (a box with its label, often below the title), never
the title text. If something did not help, try something different. Never repeat what
the library lists as failed. {SURVIVE} While the game plays, never only wait: move, dodge or act until a
controller takes over.'''


CONTROLLER = '''A controller is Python code that plays every 200 ms from the screen:
```python
# skill: <one line: what this controller does>
P = {"target": [255, 0, 0], "tolerance": 60, "fire": "Space"}
ASK = {"lined_up": "is an enemy straight in front of the gun?"}
def control(frame, mem):
    # frame: numpy uint8 array (1000, 1000, 3), RGB: the screen scaled to the 0-999 grid, so frame[y, x]
    #        is grid point (x, y). np.argwhere returns (y, x). np is numpy.
    # mem: a dict kept between calls.
    # Return one action dict from the tools, in grid coordinates as they come from frame,
    # or set mem["handoff"] = "<why>" and return None to give control back.
    ...
```
Rules:
- The first line is "# skill: <one line>"; it is the only comment. No other comments, docstrings or blank lines.
- The second line is P = {...} on one line: every color, threshold, distance, speed and key the code uses.
  The code reads them from P and has no other such numbers, so a teammate can tune it by changing P alone.
- The third line is ASK = {...} on one line, always: 1 to 3 yes/no questions about the screen that pixels cannot
  answer well, e.g. ASK = {"danger": "is an enemy shot about to hit the player?", "lined_up": "is an enemy
  straight in front of the gun?"}. A watcher answers them in turn while the controller plays (each answer is a few
  hundred ms old); read mem.get("jeff", {}).get("danger"): True, False, or None before the first answer. Decide
  with pixels every call and with these answers where they help: dodge while danger, fire while lined_up.
  A controller without ASK, or one that never reads mem["jeff"], is rejected.
- Use the coordinates from frame as they are: frame already is the grid, never rescale them.
- Motion: objects(frame, mem) lists what moves: [{"x", "y", "w", "h", "vx", "vy", "ax", "ay", "color", "age",
  "kind"}] (grid units, velocity per second, acceleration per second squared, color [r, g, b]). kind: "self" (what the keys steer),
  "own" (your own shots), "static" (never moved), the kind the brief gives that color (mem["brief_kinds"], e.g.
  {"orange": "hazard"}; mostly empty), else "unknown": nothing names enemies or pickups for you. mem["self"] is
  the player's own thing, kept while it stands still, with "blocked": directions it was steered but did not move
  (a wall). mem["area"] = [x0, y0, x1, y1]: where things moved so far. mem["now"] is the game time in s,
  mem["dt"] the s since the last call, mem["prev"] the last frame.
  Prediction, after objects() in the same call: ahead(thing, s) -> (x, y) where it will be in s seconds;
  threats(mem, horizon=2.0) -> the dangerous things (the brief's kind hazard; unknown moving things too
  while the note names dangers) that will touch you if you stay, soonest first, each with "t" (seconds) and "side"; best_move(mem, horizon=1.0) -> {"move": "left"/"right"/"up"/"down"/"stay",
  "keys": [the key that moved you that way], "room": {move: closest gap}}: the move that keeps the most room,
  from how fast your keys moved you so far. Dodge with best_move while threats() is not empty.
  Find yourself by kind "self"; tell targets from dangers by color and size (in P, from the measured list where
  there is one), by kind only where mem["brief_kinds"] names one, and by ASK where pixels cannot; never aim at self.
  Lead moving targets and dodge by where things will be; never dodge into a blocked side or the area's edge: go
  the other way or along the edge.
- Act on what you detect: aim at the targets you found, move away from the threats you found.
- Serve what counts in this game (the game note): survive, score, go fast or get far. ''' + SURVIVE + '''
- Fast, well under 0.1 s per call: numpy color masks, never Python loops over pixels.
- Give control back when something happens it cannot handle.
Reply with one python block only.'''

WRITER = f'''You write controllers for a real-time browser game, for a teammate who plays meanwhile.

{TOOLS}

{CONTROLLER}'''

REPAIR = '''Below is the controller playing now; it crashed with the error shown. Fix only the cause of that error and
change nothing else: keep control(frame, mem) as it is. Reply with the whole fixed controller.'''

CHECKER = '''You check a controller that plays a real-time browser game. The images show the last seconds, oldest
first; the last image is now. Reply in exactly five lines:
Progress: <the current metric's number on the last image (read it on the enlarged progress display when one is shown), or unknown>
''' + STATE_LINE.replace('this screen', 'the last image') + '''
Dead: yes or no (the player visibly died or lost a life on these images; a round that simply ended is no)
Verdict: KEEP or REPLACE
Reason: <one line: what the controller does well or wrong, and what a better one should do>
REPLACE only when it clearly fails at what counts; while it works, KEEP. Restarting after a game over and
clicking menus is not the controller's job: never REPLACE for that.'''

GENRES = '''What usually matters, by kind of game (a guide; the brief and the screen decide):
  shooter: dodge shots and enemies, then destroy enemies; aim where they will be
  platformer, runner: do not fall or touch hazards, then get further and collect
  dodger, survival, arcade: avoid everything that hurts; time alive is the score
  racing, driving: stay on the track, then go faster
  puzzle, board, card: make legal moves that bring the solution or win closer; avoid moves you cannot undo
  strategy, builder, idle, simulation, management: grow resources and production, build and upgrade what
    produces more, defend what you have
  clicker: click what pays, then buy what pays more over time
A number labelled Score or Points on screen, or the one the brief says the score is, is the metric. A supply that
the game uses up and you refill (battery, fuel, energy, health, ammo, oxygen) is a limit or a danger, never the
metric. Not every game shows a score. Then pick what shows getting better: resources, production, population, money,
level, distance, items, or with nothing else, time alive.'''

NOTE = '''Look at the screen and the brief, then write a short game note, exactly these ten lines:
Type: <the kind of game, e.g. shooter, platformer, puzzle, racing, strategy, idle, card>
Goal: <what you must do to win or do well>
Controls: <the keys and mouse actions that matter, and what each does>
Progress display: <x0,y0,x1,y1: the box on the 0-999 grid around the score, lives, level, money, timer or
  bar, usually at a screen edge; or none if this screen shows none>
What counts: <what to maximize: survival, points, time, distance, levels, money, or what else>
Dangers: <what can hurt you or end a run (enemies, shots, obstacles, falling, a draining bar), or none>
Metric: <the NAME of the number on screen that measures it, not its value> | direction: higher, lower or
  survive | prediction: if <you
  do or see something>, then <how that number changes>
Metric 2: <a second guess at the metric, in the same form, in case the prediction of the first fails>
Strategy: <from the direction: survive -> take few risks, never restart on purpose; higher or lower -> try
  many approaches, a restart is cheap; and your first plan>
Rules shown: <the instructions this screen itself shows about how to play or score, word for word; or none>
''' + SURVIVE

REVISE = NOTE + '''
The game is running now: the images show its last seconds, oldest first, the last one is now. Your note so far is
below; it was written before the game was seen playing, from the brief and the first screen. Decide every line
again from what these screens show, above all Type, What counts and Metric: which number, bar or count on screen
changes while the game is played, and which way when it goes well. Copy a line only if the screens confirm it.
Then add two more lines, read once and kept for the whole game:
Waits: <yes if the game stands still until you put something in (a move, a turn, a click), even if decoration
  flickers; no if things move, fall or count down on their own>
Stages: <3 to 5 milestones of getting further in this game, in the order they come, separated by " ; ". Each is
  a lasting state that stays on screen once reached, so any later screenshot still shows it and a yes/no look
  can confirm it: a new level, area or wave shows, a gate stands open, a building or item is owned. Never a
  single hit, catch, shot or other action (it is over before a look comes), never the game merely starting,
  never movement, and not the score changing: the score is counted on its own. E.g.: level 2 shows ; the first
  gate stands open ; level 3 shows>

''' + GENRES

PROBE = '''The game is running. Plan a quick control check: one test action for each control the brief names
(each key, each mouse action), so you see what each one does. Skip any that restart, pause, quit, or open
settings or menus. For a key, add a target: an object or a free spot where the key could act (many keys act
only where the pointer is, or on what is selected); the check then also tries the key after moving the
pointer there and after clicking there. At most 8 lines, each:
<control>: <one JSON action from the tools> | at: <x>,<y>
Example:
Q (build): {"tool":"press_key","params":{"key":"q"}} | at: 430,520
left click (select): {"tool":"click","params":{"x":500,"y":500}}'''

VERIFY = '''You test an assumption about a real-time browser game. The images show the last seconds, oldest
first; the last image is now. Reply in one line:
Holds: yes or no - whether the screen and the numbers read agree with the prediction below'''

LESSON = '''A run of a real-time browser game just ended (or a level changed). The images show the last seconds
before it, oldest first; the last image is now. Reply in one line:
Lesson: <what ended the run - a death, or the round or level simply ending - and what would score more next time>; first: <the concrete commands to play in the first 5 s of the next run>
If the lessons from earlier runs already named this cause, their advice did not change the outcome: name a
different concrete action, not the same advice again (a strategy or control not yet used, or rules shown on
the screen).'''
# F64 B1 (review v40: off_line 31 of 32 lessons said the same, cavebots dug the same row after its lesson; Sentry
# 2610.02994, Experience Rot 2611.20922: advice in context that does not change behavior): a repeated cause asks for
# a different action, and each lesson ends with the first commands of the next run

DEVELOP = '''You develop the controller for this game between short attempts; the next attempt starts it the moment play
shows, and the score above is the only measure that counts. ''' + SURVIVE + ''' Keep what raised the score, change what lost it or did
nothing. Build on the controller of the best attempt, not on the last one. A question the watcher answers always yes
or always no tells nothing: ask a better one. Take colors from the measured list. The screenshots are
the last attempt, oldest first: one every 5 s, then its last seconds; the last one is now. Reply with the whole
improved controller.'''
DEVELOP_SLOW = '''This game waits for input, so the next attempt is played by the player, a language model that sees
the screen and thinks before each move, not by a controller. Write its playbook: at most 12 short lines on how to
start, what the screen shows and where (x, y on a 0-999 grid), the rules the attempts showed, a strategy that raises
the score, and the mistakes to avoid. ''' + SURVIVE + ''' Keep what raised the score, change what lost it or did
nothing; build on the best attempt. The screenshots are the last attempt, oldest first: one every 5 s, then its last
seconds; the last one is now. Reply with the playbook lines only.'''
# Handwritten, not learned (one strategy game in train): general rules of each kind of game, no positions, so they
# carry over to unseen games. Keyed by the note's Type, since hidden games come without a genre. Unsure until phase C.
PRINCIPLES = {
    'strategy': """Principles for strategy games:
- Find how a turn ends (End turn, Next, Done) and end every turn after 1-3 actions: a turn never ended scores nothing.
- An action button often needs a selection first: select your own unit or region, then the action, then the target.
- Read the numbers before acting: your resources and armies, and those of your neighbours.
- Spend what you have each turn; grow your economy early, then expand.
- Attack only with a clear advantage, the weakest neighbour first; keep your home defended.""",
    'puzzle': """Principles for puzzle games:
- One test move first: see what a move changes before planning many.
- Every move must change the board; if it did not, the input missed: change it, never repeat it.
- Lock in what is easiest first (corners, the first row, the edges) and do not disturb it again.
- Keep moving: the score often counts time or moves, and a still board scores nothing.
- In a dead end, undo or restart rather than shuffle.""",
}


def kind_of(note):
    kind = re.search(r'Type:.*?(strateg|tactic|turn|board|card|puzzle)', note or '', re.I)
    return kind and ('puzzle' if kind.group(1).lower() == 'puzzle' else 'strategy')


def principles(note):
    return PRINCIPLES.get(kind_of(note))


def world_of(reply):
    """A: the world model lines of a reply (the first line for each label), or None."""
    lines = [m.group(0).strip()[:200] for label in WORLD_LABELS
             for m in [re.search(rf'^\s*{label}:\s*\S.*$', reply, re.M)] if m]
    return '\n'.join(lines) or None


def board_of(reply):
    """The rows after a 'Board:' line, up to the next labelled line or a blank one."""
    lines = reply.splitlines()
    start = next((i for i, line in enumerate(lines) if re.match(r'\s*Board:', line)), None)
    if start is None:
        return None
    rows = [lines[start].split(':', 1)[1].strip()]
    for line in lines[start + 1:start + 13]:
        if not line.strip() or re.match(r'\s*([A-Z][A-Za-z ]*:|\{|KEEP|REUSE)', line):
            break
        rows.append(line.strip())
    return '\n'.join(r for r in rows if r)[:300] or None


COACH = 'You coach the player of a browser game between short attempts. Plain text, no code.'
SLOW = ('This game waits for your input: there is time to think, but keep it short: at most 5 sentences on the screen '
        f'(numbers, whose turn, what each choice leads to), then decide. Play one move of at most {TURN_MOVES} inputs and look at '
        'its result before the next: each input a short press of about 100 ms, then a pause of about 250 ms, since many '
        'games ignore input while a move still plays. Name what each click should hit '
        'after its coordinates, e.g. click 700 505 Send army button: a helper then places it exactly.\n')
# v7: 1500 cut 22 of 60 thoughts; v16 at 2200: glitched cut 18 of 43, losing 138 of its 240 s: a cut thought costs
# its whole time and is thrown away, so cap it low and let the no-thinking reply come sooner (~7 s at most)
# F64 D1 (review v40: blarglike 15 thoughts at the cap, 144 s): since plan 31 c a cut thought is carried, not lost,
# so a lower cap costs less thinking than before and gives ~4 s back per cut
SLOW_THINK_TOKENS = 800
# plan 31 c: the end of a cut thought (its last part holds the newest conclusions) goes into the no-thinking reply
THOUGHT_KEPT = 3000   # characters, ~750 tokens
CUT_THOUGHT = ("Your thinking about this move so far (cut short by the time limit):\n{thought}\n"
               "Considering the limited time, give your reply now based on this thinking.\n")
THINK_CUTS = 2   # v19: glitched cut 13 of 17 thoughts (125 s lost): after this many cut in a row, the game plays without
                 # thinking (a cut thought costs ~10 s and is thrown away)
# lmgame-Bench (arXiv 2505.15146): the board as text helped grid puzzles most; here the player reads it itself
BOARD = ('Before deciding, write the board as you see it now: a line "Board:", then one line per row, cells separated '
         'by spaces, _ for an empty cell, at most 12 rows of at most 16 cells (a bigger board: only the part around '
         'you and your goal). Compare it with the board you wrote before your last move: did that move do '
         'what you meant? A strip of small blocks or a bar along an edge that changes every move is a timer or move '
         'counter, not part of the board: leave it out and never click through it.\n')   # E: from the ARC-AGI-3 winner's prompt
# A (ARC-AGI-3 milestone 1 winner, F38): a world model the player rewrites each move and gets back on the next
# F70 5b (v42 blarglike: the five lines were 18-31 % of the output, ~43-74 s a game): three lines; 'World model'
# and 'Goal' went (the goal is in the note, the state on the screen), the Action model line was the useful one
WORLD_LABELS = ('Action model', 'Open questions', 'Plan')
WORLD_OLD_LABELS = ('World model', 'Goal')   # still kept out of the log if a reply writes them
# v21 petty: written before the action, the five lines ended 16 replies (temperature 0) with no ACTION line at all
WORLD = ('After your ACTION line, update your notes, one short line each (at most 15 words):\n'
         'Action model: <what each input you tried did, and what did nothing>\n'
         'Open questions: <the one thing you do not know yet, and the move that would tell>\n'
         'Plan: <the next 1-3 moves>\n')
WORLD_TOKENS = 100   # the three lines, on top of the 300 a reply gets
DEVELOP_THINK_TOKENS = 10500   # run B: 2500 (+1500 code) ran out mid-thought in 36 of 39 calls; offline, time is cheap

MISSING_ASK = '''
Your controller below breaks a rule: every controller needs the ASK = {...} line (1 to 3 yes/no questions) and
must read the answers from mem["jeff"] to decide. Reply with the whole controller again, fixed.'''

NOT_YES_NO = '''
Your controller below asks Jeff a question he cannot answer: {questions}
Jeff answers only yes or no; mem["jeff"][name] is True or False, never a word like "water". Split such a question
into yes/no questions, one per case (e.g. "what element is falling?" -> "is the falling element water?", "is the
falling element fire?"; at most 3 questions), and decide from those True/False answers. Reply with the whole
controller again, fixed.'''

ZOOM_LOCATE = '''The image is an enlarged part of a game screen. Find the named thing in it. Reply with its centre as
x,y on a 0-999 grid over this image (x: left to right, y: top to bottom), e.g. 412,230, or none if it is not in the
image, and nothing else.'''
ZOOM = 0.3          # C2: the crop around a named click, as a share of the screen's width and height (about 2.5x zoom)
ZOOM_FINE = 0.15    # F70 4: the second, narrow crop of a relook, about 6.7x
ZOOM_MENU = 0.7     # F57: on a menu, before any lock: start clicks hit the title 240-260 px above the button (v26)
MERGE_APART = 0.005  # F61: two named clicks at least this share of the screen diagonal apart ...
MERGE_ONTO = 0.002   # ... that the lookup puts within this share of each other were merged by it, not found
ZOOM_CLICKS = 5     # ... at most this many clicks of one reply are looked up (three calls each, ~0.6 s)

JEFF = '''You watch a real-time browser game for a teammate who holds an action ready. Look at the screenshot and
answer with one word, Yes or No: does it show the condition below right now?'''
# Jev-style yes/no (TypeSafe's Jev returns a probability, not a word): Jeff says yes only when P(Yes) among the first
# token's top choices reaches this. shortcut: 0.7 is a guess, tune it from the 'p' in Jeff's logged replies after a test run
JEFF_YES = 0.7
# F78: the state judge (a test variant)
JUDGE_SYSTEM = ("You watch a browser game for a player and say what state it is in. A game that waits for the player's "
                'move (a puzzle, a board) is still playing when nothing moves. A title, start or menu screen can move on '
                'its own and is still a menu. What tells play from a menu is whether the game answers the input.')
JUDGE_ASK = ('Which state shows now? Answer with one word: playing (the game itself runs or waits for a move), menu '
             '(title, start, options, pause, a screen to press start on), game_over (the run ended: game over, results, '
             'you died), loading, or unclear.\nAnswer:')
JUDGE_WORDS = {'playing': 'play', 'menu': 'menu', 'game_over': 'game', 'loading': 'load', 'unclear': 'unclear'}
JEFF_AUDIT = 3      # Jeff check (learning runs): questions kept per p band for a slower judge after the attempt
JUDGE = '''You check a teammate's quick yes/no answer about a browser game. Look closely at the screenshot and decide
whether it shows the condition below right now. Think briefly, then end with one line: Answer: Yes or Answer: No'''


# F70 A: Qwen's own tool-call format, which it sometimes appends (v42: 39 player replies; 30 copied the ACTION line,
# 9 asked the writer next to an action, all ignored then). Read as input, never required.
XML_CALL = re.compile(r'<tool_call>\s*<function=([^>\s]+)>(.*?)(?:</function>|</tool_call>|$)', re.S)
XML_PARAM = re.compile(r'<parameter=([^>\s]+)>\s*(.*?)\s*(?:</parameter>|(?=<parameter=)|</function>|$)', re.S)
XML_BLOCK = re.compile(r'<tool_call>.*?(?:</tool_call>|$)', re.S)
XML_TEXT_KEYS = ('cmd', 'command', 'action', 'commands', 'text', 'input')


def xml_calls(reply):
    """Qwen's tool format -> [(function, {parameter: value})], a JSON value unpacked ({"action": "..."})."""
    calls = []
    for fn, body in XML_CALL.findall(reply):
        params = {k.lower(): v for k, v in XML_PARAM.findall(body)} or ({'text': body.strip()} if body.strip() else {})
        for k, v in list(params.items()):
            if v.lstrip().startswith('{'):
                try:
                    inner = json.loads(v)
                except ValueError:
                    # F72 (review tests; v42: '{"action": "..."}' closed by a stray </invoke> or </parameter>, 4 of 37
                    # real bodies): the JSON object alone, from its first { to its last }
                    try:
                        inner = json.loads(v[v.find('{'):v.rfind('}') + 1])
                    except ValueError:
                        continue
                if isinstance(inner, dict):
                    params.pop(k)
                    params.update({str(a).lower(): str(b) for a, b in inner.items()})
        calls.append((fn.lower(), params))
    return calls


def xml_text(params, keys=XML_TEXT_KEYS):
    return next((params[k].strip() for k in keys if params.get(k, '').strip()), '')


def parse(reply, width, height):
    """The player's reply -> a decision for autopilot.Agent (actions in pixels). Raises ValueError if none.
    F70: an ACTION line and a WRITE line (or a write call in Qwen's tool format) both count: the action plays and
    the decision carries 'also_write'; a reply with nothing but a tool call plays the command in it."""
    code = python_block(reply)
    if code:
        return {'controller': code}
    calls = xml_calls(reply)
    reply = XML_BLOCK.sub('', reply)   # the tool calls are read above; their bodies are not lines of this reply
    also = None
    write = re.search(r'^\s*(?:ACTION:\s*)?WRITE:\s*(.+)$', reply, re.M)   # run 6: 'ACTION: WRITE: ...' 12x
    if write and re.search(r'^\s*(?:ACTION:\s*(?!\s*(?:WRITE|KEEP|REUSE)\b)\S|WHEN:)', reply, re.M):
        also = {'also_write': write.group(1).strip()[:400], 'write_from': 'line'}
        reply = reply[:write.start()] + reply[write.end():]
    elif write:
        return {'write': write.group(1).strip()}
    if also is None:
        goal = next((xml_text(p, ('goal',) + XML_TEXT_KEYS) for fn, p in calls if fn == 'write'), '')
        if goal:
            also = {'also_write': goal[:400], 'write_from': 'xml'}
    try:
        decision = parse_lines(reply, width, height)
    except ValueError:
        command = next((xml_text(p) or (fn + ' ' + ' '.join(p.values()) if re.fullmatch(VERBS, fn) else '')
                        for fn, p in calls if fn != 'write'), '')
        if command:
            decision = {**parse_lines('ACTION: ' + command, width, height), 'from_xml': True}
        elif also:
            return {'write': also['also_write']}   # only a write call: as a WRITE line
        else:
            raise
    if also and 'tool' in decision:
        decision.update(also)
    return decision


def parse_lines(reply, width, height):
    """parse() for the reply's lines: WHEN, ACTION chains, REUSE, KEEP, a JSON tool."""
    # P5, v12: 'ACTION: wait 2000; WHEN: <condition> | press Space' failed 8x: waits before WHEN are dropped (the
    # condition waits anyway); other commands before it still fail, as they would be lost
    when = re.search(r'^\s*(?:ACTION:\s*)?(?:wait\s+\d+\s*;\s*)*WHEN:\s*(.+?)\s*\|\s*(.+)$', reply, re.M)
    # F64 A3 (review v40, asteroid 85.8 s: 'ACTION: click 498 627 Play; wait 1500; REUSE #1' plus 'WHEN: ... | REUSE #1'
    # failed as 'no ACTION line', the right click lost): a WHEN whose action is REUSE/KEEP yields to an ACTION line
    if when and re.match(r'\s*(REUSE|KEEP)\b', when.group(2)) and re.search(r'^\s*ACTION:', reply, re.M):
        when = None
    if when:
        choice = action_of(when.group(2), VARIANT['proto'])
        params = to_pixels(choice.get('params') or {}, width, height)
        named(params)   # a WHEN action plays later, on another screen: its names are not looked up
        return {'when': when.group(1)[:200], 'tool': choice['tool'], 'params': params}
    # F64 A3: commands before a REUSE/KEEP in one chain play first; the REUSE/KEEP itself is dropped (it follows
    # anyway once the screen is back to play)
    chain = re.search(r'^(\s*ACTION:.*?)\s*;\s*(?:REUSE\s*#?\d+|KEEP)\b.*$', reply, re.M)
    if chain:
        reply = reply[:chain.start()] + chain.group(1) + reply[chain.end():]
    try:
        choice = action_of(reply, VARIANT['proto'])
    except ValueError:
        reuse = re.search(r'\bREUSE\s*#?(\d+)', reply)
        if reuse:
            return {'reuse': int(reuse.group(1))}
        if re.search(r'\bKEEP\b', reply):
            return {'keep': True}
        raise
    params = choice.get('params') or {}
    # the player's own commands written as a JSON tool: run 31 {"tool": "write"} 69x, run 33 {"tool": "REUSE #2"} 171x
    own = re.match(r'\s*(write|keep|reuse)\b\s*#?\s*(\d+)?', str(choice['tool']), re.I)
    if own:
        kind = own.group(1).lower()
        return ({'write': str(params.get('goal') or params.get('text') or '')} if kind == 'write' else {'keep': True}
                if kind == 'keep' else {'reuse': int(own.group(2) or params.get('id', 0))})
    params = to_pixels(params, width, height)
    targets = named(params)
    return {'tool': choice['tool'], 'params': params, **({'targets': targets} if targets else {})}


def named(params):
    """Takes the click names out of a sequence's steps: [(step index, name)]."""
    return [(i, step.pop('target')) for i, step in enumerate(params.get('steps') or []) if 'target' in step]


VERBS = r'press|tap|hold|rclick|click|move|drag|wait|scroll|keydown|keyup|repeat'
KEY_NAMES = {'up': 'ArrowUp', 'down': 'ArrowDown', 'left': 'ArrowLeft', 'right': 'ArrowRight', 'space': 'Space',
             'enter': 'Enter', 'return': 'Enter', 'esc': 'Escape', 'escape': 'Escape', 'shift': 'Shift',
             'ctrl': 'Control', 'control': 'Control', 'tab': 'Tab', 'backspace': 'Backspace',
             **{f'arrow{d}': f'Arrow{d.title()}' for d in ('up', 'down', 'left', 'right')}}


MOUSE_BUTTONS = {'mouseleft': 'left', 'leftmouse': 'left', 'mouse1': 'left', 'lmb': 'left', 'mouse': 'left',
                 'leftclick': 'left', 'mouseright': 'right', 'rightmouse': 'right', 'mouse2': 'right', 'rmb': 'right'}


def key_name(word):
    word = word.strip('\'".,!')
    return KEY_NAMES.get(word.lower(), word)


def action_of(text, proto):
    """One action dict (grid coordinates) from text written in the reply form `proto`. ValueError if none."""
    if proto == 'json':
        start = text.find('{')
        if start < 0:
            raise ValueError('reply had no JSON action, KEEP, REUSE or WRITE')
        return action_json(text[start:])
    found = (re.search(rf'^\s*(?:ACTION:\s*)?((?:{VERBS})\b.*)$', text, re.M | re.I)
             or re.search(r'^\s*ACTION:\s*(?!(?:KEEP|REUSE)\b)(\S.*)$', text, re.M))   # an unknown verb: told the known ones
    if not found:
        raise ValueError("no ACTION line: end with a line such as 'ACTION: press Space' or 'ACTION: click 500 300; "
                         "wait 200', or 'WHEN: <condition> | press Space', 'WRITE: <goal>', 'KEEP', 'REUSE #2'")
    return commands(found.group(1))


USAGE = {   # T1: what a failed command is told, the right form with an example
    'press': 'press KEY [MS], the key first, e.g. press Space or press 2 100',
    'hold': 'hold KEY+KEY [MS], e.g. hold ArrowRight 500 or hold MouseLeft+ArrowUp 800',
    'click': 'click X Y on the 0-999 grid, e.g. click 500 300', 'rclick': 'rclick X Y, e.g. rclick 500 300',
    'move': 'move X Y, e.g. move 500 300', 'drag': 'drag X1 Y1 X2 Y2 [NAME], e.g. drag 100 500 800 500 volume slider',
    'wait': 'wait MS, e.g. wait 500', 'scroll': 'scroll X Y DY, e.g. scroll 500 500 100',
    'keydown': 'keydown KEY, e.g. keydown ArrowRight; wait 500', 'keyup': 'keyup KEY, e.g. keyup ArrowRight',
    'repeat': 'repeat N first on the line, e.g. ACTION: repeat 10 press 2; wait 250'}
USAGE['tap'] = USAGE['press']
REPEAT_STEPS = 200   # a sequence holds at most 200 steps
DRAG_MOVES = 6       # a drag slides through this many moves, as a hand does (some sliders ignore one jump)


def commands(text):
    """'press Space; hold ArrowRight+Space 500; click 412 230' -> one sequence action in grid coordinates.
    scroll is a tool of its own, which a sequence cannot hold: it comes alone. keydown / keyup alone are the
    key_down / key_up tools; inside a chain they hold a key in every later step (a step is the complete set of keys
    held), and the last step keeps what is still down."""
    alone = re.fullmatch(r'\s*(scroll|keydown|keyup)\b([^;]*);?\s*', text, re.I)
    if alone:
        verb, rest = alone.group(1).lower(), alone.group(2).split()
        try:
            if verb == 'scroll':
                x, y, dy = (int(float(a)) for a in rest[:3])
                return {'tool': 'scroll', 'params': {'x': x, 'y': y, 'dy': dy}}
            return {'tool': {'keydown': 'key_down', 'keyup': 'key_up'}[verb], 'params': {'key': key_name(rest[0])}}
        except (ValueError, IndexError):
            raise ValueError(f'not a command: {text.strip()[:60]}; use {USAGE[verb]}') from None
    # T2: 'repeat 20 press 2; wait 250' plays the chain 20 times (run 6: 16 replies cut at max_tokens, mostly such chains)
    times = re.match(r'\s*repeat\s+(\d+)\s*[x:]?\s*', text, re.I)
    if times:
        text = text[times.end():]
    steps, down = [], []   # down: keys held by keydown, in every later step
    for cmd in filter(None, (c.strip() for c in text.split(';'))):
        start = len(steps)
        verb, *args = cmd.split()
        if re.fullmatch(r'(WHEN|WRITE|KEEP|REUSE)\b.*', cmd, re.S):
            raise ValueError(f'{verb.rstrip(":")} goes on a line of its own, not inside a command chain: '
                             'WHEN: <condition> | press Space; WRITE: <goal>; KEEP; REUSE #2')
        if verb.lower() == 'repeat':
            raise ValueError(f'not a command: {cmd[:60]}; use {USAGE["repeat"]}')
        nums = [int(float(a)) for a in args if re.fullmatch(r'-?\d+(?:\.\d+)?', a)]
        words = [a for a in args if not re.fullmatch(r'-?\d+(?:\.\d+)?', a)]
        if verb.lower() == 'scroll':
            raise ValueError('scroll stands alone: send it as the only command of an ACTION line')
        try:
            v = verb.lower()
            if v in ('press', 'tap', 'hold'):   # run 33: 'hold MouseLeft+ArrowUp 500' (73x): mouse buttons go to buttons
                # the first word is the key even if it is a digit: rainbow_dash's 'press 2' failed 37x in run 6
                words, nums = [args[0]], [int(float(a)) for a in args[1:2]]
                names = [key_name(k) for k in words[0].split('+')]
                held = {'keys': [k for k in names if k.lower() not in MOUSE_BUTTONS],
                        'buttons': [MOUSE_BUTTONS[k.lower()] for k in names if k.lower() in MOUSE_BUTTONS],
                        'duration_ms': nums[0] if nums else 100 if v != 'hold' else 500}
                steps += [held, {'duration_ms': 50}] if v != 'hold' else [held]
            elif v in ('click', 'rclick'):
                named = {'target': ' '.join(words)[:60]} if words else {}   # C2: 'click 700 505 Send army'
                steps += [{'buttons': ['left' if v == 'click' else 'right'], 'x': nums[0], 'y': nums[1], 'duration_ms': 100, **named},
                          {'x': nums[0], 'y': nums[1], 'duration_ms': 50}]
            elif v == 'move':
                steps.append({'x': nums[0], 'y': nums[1], 'duration_ms': 100})
            elif v == 'drag':   # C2b: v9, petty_kingdoms' sliders did not take a press and one jump to the end
                x1, y1, x2, y2 = nums[:4]
                named = {'target': ' '.join(words)[:60]} if words else {}
                steps += [{'buttons': ['left'], 'x': x1, 'y': y1, 'duration_ms': 100, **named}] + [
                    {'buttons': ['left'], 'x': round(x1 + (x2 - x1) * k / DRAG_MOVES),
                     'y': round(y1 + (y2 - y1) * k / DRAG_MOVES), 'duration_ms': 50} for k in range(1, DRAG_MOVES)] + [
                    {'buttons': ['left'], 'x': x2, 'y': y2, 'duration_ms': 200}]
            elif v == 'keyup' and not args:   # F67: v42 off_line, 19 chains ending in a bare 'keyup' all failed
                down = []                     # it releases every key this chain still holds
            elif v in ('keydown', 'keyup'):   # K1: v9 failed 56x on 'keyup ArrowLeft; press ArrowRight'
                key = key_name(args[0])
                down = [k for k in down if k.lower() != key.lower()] + ([key] if v == 'keydown' else [])
            elif v == 'wait':
                steps.append({'duration_ms': nums[0] if nums else 500})
            else:
                raise ValueError
        except (ValueError, IndexError):
            usage = USAGE.get(verb.lower(), 'one of press, hold, click, rclick, move, drag, wait, scroll, keydown, '
                                            'keyup, e.g. press Space')
            raise ValueError(f'not a command: {cmd[:60]}; use {usage}') from None
        for st in steps[start:]:
            st['keys'] = st.get('keys', []) + [k for k in down if k not in st.get('keys', [])]
    if not steps and not down:
        raise ValueError("no command: write one, e.g. 'ACTION: press Space'")
    if times:
        n = max(1, min(int(times.group(1)), (REPEAT_STEPS - 1) // len(steps)))   # room for the final release step
        steps = steps * n
    steps.append({'keys': down, 'duration_ms': 50})   # the last step stays held: release all but keydown keys
    return {'tool': 'sequence', 'params': {'steps': [{'keys': [], 'buttons': [], **st} for st in steps]}}


def action_json(text):
    """The JSON action at the start of text. A sequence cut off mid-reply keeps its complete steps (run 30: 16% of
    the player's replies ended inside a long sequence); anything else that does not parse raises ValueError."""
    decoder = json.JSONDecoder()
    try:
        return decoder.raw_decode(text)[0]
    except ValueError:
        steps_at = re.search(r'"steps"\s*:\s*\[', text)
        if not (steps_at and re.match(r'\{\s*"tool"\s*:\s*"sequence"', text)):
            raise
    steps, i = [], steps_at.end()
    while True:
        i += len(text[i:]) - len(text[i:].lstrip(' ,\n'))
        try:
            step, i = decoder.raw_decode(text, i)
        except ValueError:
            break
        steps.append(step)
    if not steps:
        raise ValueError('a sequence cut off before its first complete step')
    return {'tool': 'sequence', 'params': {'steps': steps}}


def parse_probe(reply, width, height):
    """'<label>: {json} | at: x,y' lines -> [(label, action in pixels, target in pixels or None)], watching the
    screen alone first."""
    probes = [('no input (the screen alone)', None, None)]
    for line in reply.splitlines():
        label, _, rest = line.partition(':')
        start = rest.find('{')
        if start < 0:
            continue
        try:
            action, end = json.JSONDecoder().raw_decode(rest[start:])
            at = re.search(r'at:\s*\(?(\d+)\s*,\s*(\d+)', rest[start + end:])
            target = at and to_pixels({'x': int(at.group(1)), 'y': int(at.group(2))}, width, height)
            probes.append((label.strip()[:40] + (f' [target {at.group(1)},{at.group(2)}]' if at else ''),
                           {'tool': action['tool'], 'params': to_pixels(action.get('params') or {}, width, height)},
                           target and (target['x'], target['y'])))
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    return probes[:9]


STATES = ('menu', 'playing', 'paused', 'game_over', 'level_end', 'loading')


def state_of(reply):
    found = re.search(r'^\s*State:\s*([a-z_ ]+)', reply, re.M | re.I)
    state = found and found.group(1).strip().lower().replace(' ', '_')
    return state if state in STATES else None


def metrics_of(note):
    """'Metric: m | direction: d | prediction: p' lines -> [{metric, direction, prediction}], first guess first."""
    metrics = []
    for line in re.findall(r'^\s*Metric(?: \d)?:\s*(.+)$', note, re.M):
        parts = [p.strip() for p in line.split('|')]
        fields = {k.strip().lower(): v.strip() for k, _, v in (p.partition(':') for p in parts[1:])}
        direction = fields.get('direction', 'higher').split()[0].lower() if fields.get('direction') else 'higher'
        metrics.append({'metric': parts[0][:80], 'direction': direction if direction in ('higher', 'lower', 'survive')
                        else 'higher', 'prediction': fields.get('prediction', '')[:160]})
    return metrics


def stages_of(note):
    """'Stages: a ; b ; c' -> ['a', 'b', 'c'] (F52's milestones), or []."""
    found = re.search(r'^\s*Stages:\s*(.+)$', note, re.M)
    if not found or found.group(1).strip().lower().startswith(('none', '<')):
        return []
    return [s.strip(' .')[:120] for s in found.group(1).split(';') if s.strip(' .')]


def display_box(text):
    """The 'Progress display: x0,y0,x1,y1' box of a note, or None."""
    found = re.findall(r'Progress display:\s*\(?(\d+)\D+(\d+)\D+(\d+)\D+(\d+)', text)
    if not found:
        return None
    x0, y0, x1, y1 = (min(int(v), 999) for v in found[-1])   # the last one: a correction overrides the note
    return (x0, y0, x1, y1) if x0 < x1 and y0 < y1 else None


# plan 31 a (F62: blarglike's 'Score: 1' in a 30 px top bar read as 0 on the 768 px screen the model gets): the
# progress display the note located, cut from the full-size screen and enlarged, sent as one more image.
# Lit: ViCrop, MLLMs Know Where to Look (2502.17422): a crop of the right region lifts small-detail reading.
ZOOM_TEXT = 'The progress display, cut from this screen and enlarged: read numbers there:'
ZOOM_MAX_SHARE = 0.25     # a box larger than this share of the screen is no display: not sent
ZOOM_SCALE = 3            # enlarged at most this much, and to at most ZOOM_MAX_W x ZOOM_MAX_H pixels
ZOOM_MAX_W, ZOOM_MAX_H = 1536, 240
ZOOM_PAD = 0.01           # the located box is approximate: this share of the screen added on each side


def display_crop(jpeg, box):
    """The progress display box (0-999 grid x0, y0, x1, y1) cut from the full-size screen and enlarged, as JPEG
    bytes; None for a box too large to be a display or too small to cut."""
    frame = Image.open(io.BytesIO(jpeg)).convert('RGB')
    w, h = frame.size
    x0, y0, x1, y1 = box
    if (x1 - x0) * (y1 - y0) > ZOOM_MAX_SHARE * GRID * GRID:
        return None
    left, top = max(0, round((x0 / GRID - ZOOM_PAD) * w)), max(0, round((y0 / GRID - ZOOM_PAD) * h))
    right, bottom = min(w, round(((x1 + 1) / GRID + ZOOM_PAD) * w)), min(h, round(((y1 + 1) / GRID + ZOOM_PAD) * h))
    if right - left < 4 or bottom - top < 4:
        return None
    crop = frame.crop((left, top, right, bottom))
    scale = min(ZOOM_SCALE, ZOOM_MAX_W / crop.width, ZOOM_MAX_H / crop.height)
    crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.LANCZOS)
    out = io.BytesIO()
    crop.save(out, 'JPEG', quality=95)
    return out.getvalue()


def lives_text(lives):
    """plan 31 b (F62 off_line: the player died every ~8 s while the number rose inside each life, so the checker kept
    the controller 4 times): the game overs while this controller played, for the checker."""
    if not lives:
        return 'No game over while it played.\n'
    return (f"Game overs while it played: {len(lives)}, lives of {', '.join(f'{s:.0f}' for s in lives[-6:])} s. "
            'A controller whose lives stay short fails at survival, even if the number rises inside each life.\n')


def first_number(text):
    found = re.search(r'-?\d[\d,]*\.?\d*', text or '')
    return float(found.group(0).replace(',', '')) if found else None


def metric_number(reply, line, metric):
    """F74 5a (v43: 'Progress: 23' was the battery while the same reply said 'Score 1'): the number written right after
    the metric's own name in the reply wins over the first number of its Progress line."""
    name = ((metric or {}).get('metric') or '').strip()
    if name and len(name.split()) <= 4:
        named = re.search(rf'\b{re.escape(name)}\b\s*[:=]?\s*(-?\d[\d,]*\.?\d*)', reply, re.I)
        if named:
            return float(named.group(1).replace(',', '').rstrip('.'))
    return first_number(line)


def palette(jpegs, shown=20, least=0.0002):
    """The colors of the screens as control() gets them (frame: 0-999 grid, NEAREST), for the developer, who would
    otherwise guess them from small JPEG previews (run 4: a player color it never checked). Bins of 32 per channel."""
    count, total, sums = np.zeros(512), 0, np.zeros((512, 3))
    low, high = np.full((512, 2), GRID), np.zeros((512, 2), int)
    for jpeg in jpegs[::max(1, len(jpegs) // 6)]:   # 6 screens over the attempt are enough
        frame = np.asarray(Image.open(io.BytesIO(jpeg)).convert('RGB').resize((GRID, GRID), Image.NEAREST)).reshape(-1, 3)
        bins = (frame[:, 0] // 32) * 64 + (frame[:, 1] // 32) * 8 + frame[:, 2] // 32
        count += np.bincount(bins, minlength=512)
        sums += np.stack([np.bincount(bins, frame[:, c], minlength=512) for c in range(3)], axis=1)
        y, x = np.divmod(np.arange(GRID * GRID), GRID)
        for axis, v in enumerate((x, y)):
            np.minimum.at(low[:, axis], bins, v)
            np.maximum.at(high[:, axis], bins, v)
        total += len(frame)
    if not total:
        return ''
    lines = []
    for b in np.argsort(-count)[:shown]:
        if count[b] / total < least:
            break
        r, g, bl = (sums[b] / count[b]).round().astype(int)
        lines.append(f'  [{r}, {g}, {bl}]: {100 * count[b] / total:.2f}% of the screen, '
                     f'x {int(low[b][0])}-{int(high[b][0])}, y {int(low[b][1])}-{int(high[b][1])}')
    return ('Colors on the screens as control() gets them (mean RGB of each group of similar colors, share, where; '
            'use these values with a tolerance, not guessed ones):\n' + '\n'.join(lines) + '\n')


def motion(seen, calls, shown=10):
    """What objects() tracked in an attempt (things tracked 3 calls or more, over `calls` calls), grouped by color
    (32 per channel), for the developer: how big each kind of thing is, where, and how it moves."""
    groups = {}
    for o in seen:
        groups.setdefault(tuple(v // 32 for v in o['color']), []).append(o)
    lines = []
    for g in sorted(groups.values(), key=len, reverse=True)[:shown]:
        if len(g) < 5:
            break
        med = lambda k: float(np.median([o[k] for o in g]))
        speed = np.hypot([o['vx'] for o in g], [o['vy'] for o in g])
        xs, ys = [o['x'] for o in g], [o['y'] for o in g]
        color = [round(float(np.mean([o['color'][c] for o in g]))) for c in range(3)]
        kind = Counter(o.get('kind', 'unknown') for o in g).most_common(1)[0][0]
        lines.append(f"  {color} ({kind}): {len(g)} sightings ({100 * len(g) / max(calls, 1):.0f} per 100 screens), size ~"
                     f"{med('w'):.0f}x{med('h'):.0f}, velocity vx {med('vx'):.0f}, vy {med('vy'):.0f} (median; speed "
                     f"{np.percentile(speed, 10):.0f}-{np.percentile(speed, 90):.0f}), x {np.percentile(xs, 5):.0f}-"
                     f"{np.percentile(xs, 95):.0f}, y {np.percentile(ys, 5):.0f}-{np.percentile(ys, 95):.0f}")
    if not lines:
        return 'Moving things tracked by objects() in the last attempt: none\n'
    return ('Moving things tracked by objects() in the last attempt (grid units, per second; y grows downwards):\n'
            + '\n'.join(lines) + '\n')


def to_jpeg(image):
    out = io.BytesIO()
    image.save(out, 'JPEG', quality=90)
    return out.getvalue()


RE_ASK = ('Your last reply ran out of room before its ACTION line. Reply in at most 4 short lines, no board, no '
          'list: Progress, State, then the ACTION line.\n')


def has_action(reply, obs):
    """Whether a reply holds a command the parser takes (an action, WHEN, WRITE, KEEP or REUSE)."""
    try:
        parse(reply, obs.info['width'], obs.info['height'])
        return True
    except Exception:
        return False


# F66 2b (v41 cavebots aimed ~280 grid units above the tunnel; Lost in the Grid, 2611.34152: Qwen3-VL-8B-Thinking
# placed positions right 23.3 % of the time, 75.4 % with a ruler printed on the image, no training): a 0-999 ruler on
# the top and left edges, outside the screen so it hides nothing. Not on the zoomed crops (locate, Jeff).
RULER_PX = 22
LAST_SCALE = 0.71            # F70 3: the screen's second copy in a request, about half the pixels
FULL_LAST_ROLES = ('locate',)   # ... except where a click is placed off the picture
RULED_ROLES = ('player', 'checker', 'analyst')
RULER_TEXT = ('The screenshots carry a ruler on their top and left edges: the 0-999 grid numbers every 100. Read '
              'positions off it and write them as it shows them: no pixel arithmetic, the white margin is not part '
              'of the screen.\n')   # user after F68: the ruler's numbers are the commands' numbers, nothing to convert


def with_ruler(frame):
    """The frame with a white margin on the top and left, ticks every 50 and labels every 100 of the 0-999 grid."""
    w, h = frame.size
    out = Image.new('RGB', (w + RULER_PX, h + RULER_PX), (255, 255, 255))
    out.paste(frame, (RULER_PX, RULER_PX))
    draw = ImageDraw.Draw(out)
    for g in range(0, GRID, 50):
        x, y = RULER_PX + g * (w - 1) // (GRID - 1), RULER_PX + g * (h - 1) // (GRID - 1)
        long = g % 100 == 0
        draw.line((x, RULER_PX - (10 if long else 5), x, RULER_PX - 1), fill=(0, 0, 0))
        draw.line((RULER_PX - (10 if long else 5), y, RULER_PX - 1, y), fill=(0, 0, 0))
        if long and g:
            draw.text((x + 2, 0), str(g), fill=(0, 0, 0))
            draw.text((0, y + 1), str(g), fill=(0, 0, 0))
    return out


def trim_cut(reply):
    """F54 A2: a player reply cut at max_tokens. Its ACTION line, if last, loses the unfinished command after its last
    ';' (v25 rainbow: '...; wait 500; press' failed the whole line, the PLAY NOW click first in it included).
    Returns (reply, whether a command was dropped)."""
    lines = reply.rstrip().splitlines()
    if lines and re.match(r'\s*ACTION:', lines[-1]) and ';' in lines[-1]:
        lines[-1] = lines[-1][:lines[-1].rindex(';')]
        return '\n'.join(lines), True
    return reply, False


def python_block(reply):
    code = re.search(r'```python\n(.*?)(```|$)', reply, re.S)
    return code and code.group(1)


def yes_probability(top):
    """P(Yes) / (P(Yes) + P(No)) from the first token's top logprobs [{token, logprob}], or None if neither is there."""
    p = {'yes': 0.0, 'no': 0.0}
    for t in top or []:
        word = t['token'].strip().lower()
        for k in p:
            if word and (word.startswith(k) or k.startswith(word)):   # 'Yes', ' yes', 'Y' all count
                p[k] += math.exp(t['logprob'])
    return p['yes'] / (p['yes'] + p['no']) if p['yes'] + p['no'] else None


def fingerprint(text):
    """F74 4b: length and a short hash, to tell 'the lead changed' from 'the server kept no state' in the log."""
    return f"{len(text)}/{zlib.crc32(text.encode()):08x}" if text else ''


CACHED = threading.local()    # .tokens: this thread's last call's prompt tokens served from the prefix cache
THOUGHT = threading.local()   # .text: this thread's last thinking (reasoning_content), '' without thinking


def chat(messages, max_tokens, priority=0, think=False, top=0):
    """One reply from the SGLang server: (text, tokens generated, prompt tokens, how it ended). The end is the
    finish reason ('stop', or 'length' at max_tokens) and, with thinking, the length of the thinking in characters,
    which the server's reasoning parser keeps out of the text. Lower priority is served first
    (the server runs with --schedule-low-priority-values-first). Thinking is off for every role in play; only the
    developer of learning runs thinks, between attempts, and the player in a game that waits for input (D1).
    top > 0: also the first token's top logprobs, as a fifth value (None if the server sends none)."""
    body = json.dumps({'model': 'qwen', 'messages': messages, 'max_tokens': max_tokens, 'temperature': 0,
                       'priority': priority, 'chat_template_kwargs': {'enable_thinking': think},
                       **({'logprobs': True, 'top_logprobs': top} if top else {})}).encode()
    request = urllib.request.Request(SERVER, body, {'Content-Type': 'application/json'})
    # thinking runs between attempts, where no 90 s decision limit applies: 12000 tokens take about 75 s at 160/s
    with urllib.request.urlopen(request, timeout=300 if think else 85) as response:
        out = json.load(response)
    choice = out['choices'][0]
    end = choice.get('finish_reason') or '?'
    THOUGHT.text = choice['message'].get('reasoning_content') or '' if think else ''   # plan 31 c: a cut thought is kept
    if think:
        end += f", thought {len(THOUGHT.text)} chars"
    first = ((choice.get('logprobs') or {}).get('content') or [{}])[0].get('top_logprobs')
    # F70 2: what the prefix cache served (the server runs with --enable-cache-report); None if it does not say
    CACHED.tokens = (out['usage'].get('prompt_tokens_details') or {}).get('cached_tokens')
    return choice['message']['content'] or '', out['usage']['completion_tokens'], out['usage'].get('prompt_tokens'), end, first


class Agent(AutoPilot):
    local = threading.local()   # per thread: .end of its last call
    replies = []   # every call: (game time, role: event, reply, seconds, tokens, role, calls at once, prompt tokens, end)
    in_flight = 0
    lock = threading.Lock()

    def _reset(self):
        super()._reset()
        self.jeff_samples, self.jeff_seen = {}, Counter()   # Jeff check: p band -> kept (t, image, brief, condition, p)

    def ask(self, obs, role, event, system, text, max_tokens, images=(), lead='', think=False, yes=False, zoom=None,
            moves=''):
        """lead: text that changes seldom (brief, note, checks, lessons); moves: what changes every move (board,
        world model, measured clicks); text: this call's question; images: older screens, oldest first.
        Order (F70 2): system, lead, screen, older screens, moves, display zoom, question, screen. The lead before
        the first screen lets the server's prefix cache serve it (v42: 1088 of 3686 player tokens cached, the cache
        ended at the first screen). The current screen goes first and last, so the model reads everything with it
        in view and answers right after seeing it again; the last copy goes at about half the pixels (F70 3).
        yes=True: returns (reply, P(Yes) or None)."""
        # F66 2b, on in the defaults since F68. The ruler's labels are the 0-999 grid of the screen itself, so a
        # position read off it goes into the command as it is; parse() maps grid to screen pixels as without it.
        ruled = VARIANT.get('ruler') and role in RULED_ROLES
        if ruled:
            self.stats['ruler images'] += 1
            text = RULER_TEXT + text
        def picture(frame):
            out = io.BytesIO()
            frame.save(out, 'JPEG', quality=90)
            return {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,'
                                                              + base64.b64encode(out.getvalue()).decode()}}
        pictures = []
        for jpeg in [*images, obs.image]:
            frame = Image.open(io.BytesIO(jpeg)).convert('RGB')
            frame.thumbnail((768, 768))
            if ruled:
                frame = with_ruler(frame)
            pictures.append(picture(frame))
        *older, now = pictures
        # F70 3 (SLP-half, 2611.30909: the repeated screen at half the token budget did as well, at less latency;
        # -1.1 points on pure grounding there, so the click roles keep the full copy)
        last = now
        if role not in FULL_LAST_ROLES:
            last = picture(frame.resize((max(1, round(frame.width * LAST_SCALE)), max(1, round(frame.height * LAST_SCALE)))))
            self.stats['half last screens'] += 1
        if VARIANT.get('primer') and role == 'player' and lead and fingerprint(lead) != getattr(self, 'primed', None):
            # F74 4c, a test variant: a 1-token request with only the system prompt and the new lead, low priority, so
            # the server holds a state where the next player calls branch off (Jeff hit to 704 where a request ended)
            self.primed = fingerprint(lead)
            self.stats['primer calls'] += 1
            def prime():
                try:
                    chat([{'role': 'system', 'content': system},
                          {'role': 'user', 'content': [{'type': 'text', 'text': lead}]}], 1, priority=2)
                except Exception:
                    pass   # a lost primer costs only the cache it would have made
            threading.Thread(target=prime, daemon=True).start()
        enlarged = display_crop(obs.image, zoom) if zoom else None   # plan 31 a
        if enlarged:
            self.stats['display zoom sent'] += 1
        content = [*([{'type': 'text', 'text': lead}] if lead else []), now, *older,
                   *([{'type': 'text', 'text': moves}] if moves else []),
                   *([{'type': 'text', 'text': ZOOM_TEXT}, {'type': 'image_url', 'image_url': {
                       'url': 'data:image/jpeg;base64,' + base64.b64encode(enlarged).decode()}}] if enlarged else []),
                   {'type': 'text', 'text': text}, last]
        with Agent.lock:
            Agent.in_flight += 1
            together = Agent.in_flight
        began = time.time()
        try:
            reply, tokens, prompt_tokens, end, top = chat([{'role': 'system', 'content': system}, {'role': 'user', 'content': content}],
                                 max_tokens, priority=0 if role in ('player', 'jeff', 'locate') else 1,   # play goes first
                                 think=think, top=5 if yes else 0)
        finally:
            with Agent.lock:
                Agent.in_flight -= 1
        self.local.end = end   # how this thread's last call ended ('stop', 'length', ...): F54 A2
        p = yes_probability(top) if yes else None
        Agent.replies.append((obs.elapsed_s, f'{role}: {event}', reply + (f' (p {p:.2f})' if p is not None else ''),
                              time.time() - began, tokens, role, together, prompt_tokens, end,
                              getattr(CACHED, 'tokens', None), (fingerprint(system), fingerprint(lead))))
        return (reply, p) if yes else reply

    @staticmethod
    def brief(obs):
        return f"Brief: {obs.info['description']} Controls: {obs.info['controls']}\n"

    @staticmethod
    def note_text(view):
        if view['note'] is None:
            return 'not written yet'
        return view['note'] + ''.join(f'\nCorrection: {fix}' for fix in view['fixes'][-3:])

    def context(self, obs, view):
        return self.context_static(obs, view) + self.context_moves(view)

    @staticmethod
    def context_moves(view):
        """F70 2: what changes every move; it goes after the screen, the rest before it (cached)."""
        return ((f"Board you wrote before your last move:\n{view['board']}\n" if view.get('board') else '')
                + (f"Your notes from your last move:\n{view['world']}\n" if view.get('world') else '')
                + ('Named clicks measured this game, x y on the 0-999 grid (did the screen answer?):\n'
                   + '\n'.join(view['clicks']) + '\n' if view.get('clicks') else ''))

    def context_static(self, obs, view):
        """F70 2: what stays the same for many moves: the brief, note, metric, checks, rules, lessons, playbooks."""
        metric = view['metric']
        return (self.brief(obs) + f"Game note:\n{self.note_text(view)}\n"
                + (f"Current metric assumption: {metric['metric']} (direction {metric['direction']}); "
                   f"prediction: {metric['prediction']}\n" if metric else '')
                + ('Hint: the screen keeps still while nothing is put in, so the game may wait for input: think each '
                   'move through; controllers are seldom needed.\n' if view['mode'] == 'turn-based'
                   else 'Hint: the screen moves on its own: the game runs in real time.\n' if view['mode'] else '')
                + ('Control check, what each control changed on screen:\n' + '\n'.join(view['probes']) + '\n'
                   if view['probes'] else '')
                + self.stages_text(view)
                # F66 1b (2611.06863: a fixed task hint from the start lifts first success 19.3 -> 36.9 %): the rules the
                # game's own screen showed, kept from the first note on (later screens in play rarely show them)
                + (f"Rules the game's screen showed: {view['rules']}\n" if view.get('rules') else '')
                + ('Lessons from earlier runs: ' + ' | '.join(view['lessons'][-3:]) + '\n' if view['lessons'] else '')
                + ''.join(c + '\n' for c in view.get('constraints') or [])
                + ('Measured: you play this game better yourself than the controllers so far: play with actions and '
                   'sequences; write a controller only if you clearly need one.\n' if view.get('prefer') == 'player'
                   else 'Measured: the controllers play this game better than single actions so far: let them play and '
                   'improve them.\n' if view.get('prefer') == 'controller' else '')
                + (f"Playbook from earlier attempts at this game:\n{view['playbook']}\n" if view.get('playbook') else '')
                + (principles(view['note']) + '\n' if view.get('principles') and principles(view['note']) else '')
                + (f"Playbook from a similar game ({view['template']['game']}; its positions differ here):\n"
                   f"{view['template']['playbook']}\n" if (view.get('template') or {}).get('playbook') else ''))

    @staticmethod
    def stages_text(view):
        """F52's milestones for every role; F54 C5: they are also the plan, the first one not reached is NEXT."""
        stages = view.get('stages') or []
        nxt = next((i for i, st in enumerate(stages) if st['t'] is None), None)
        return ('Milestones that count as getting further (fixed for this game, checked on the screen; your plan): '
                + ' ; '.join(f"{i + 1}. {st['text']}" + (f" [reached at {st['t']:.0f} s]" if st['t'] is not None
                                                         else ' [NEXT]' if i == nxt else '')
                             for i, st in enumerate(stages)) + '\n') if stages else ''

    # --- the roles ---

    def think(self, obs, event, view):
        # F77 3: did the screen answer the player's last move (by the next decision)? Counted in games that wait
        self.move_times.append(obs.elapsed_s)
        if self.move_preview is not None and view.get('slow'):
            self.stats['slow moves'] += 1
            changed = (np.abs(preview(Image.open(io.BytesIO(obs.image))) - self.move_preview) > NOVEL_PIXEL).mean()
            self.stats['slow moves answered'] += int(changed >= C2_CHANGED)
        self.move_preview = preview(Image.open(io.BytesIO(obs.image)))
        playing = view['playing']
        box = view.get('display box') if view.get('metric') else None   # plan 31 a: the display, enlarged
        text = (f"Time left: {obs.info['remaining_s']:.0f} s.\n"
                f"What just happened: {event}.\n"
                f"Result of the last action: {obs.last_action}\n"
                f"Measured on screen: {view['signals']}\n"
                "Numbers read so far for the metric, by you and the checker (game time: number): "
                + (', '.join(f'{pt:.0f} s: {v:g}' for pt, v in view['numbers']) or 'none') + '\n'
                + (f"Playing now: controller #{playing['id']} ({playing['desc']}), for {playing['seconds']:.0f} s.\n"
                   if playing else 'No controller is playing.\n')
                + f"Controller library:\n{view['library']}\n"
                + (f"The writer is writing: {view['writing']}\n" if view['writing'] else '')
                + "Your recent replies, oldest first:\n"
                + ('\n'.join(view['log'][-6:]) or 'none') + '\n')
        # 300, from run 31 (no cap): every reply outside long sequences fit (max 189 tokens); a sequence step costs
        # ~27 tokens, so a cut sequence keeps ~10 steps, the 5 moves + pauses a turn-based game plays (TURN_MOVES).
        # Latency ~0.42 s + 4.4 ms per token: at most ~1.7 s.
        # F58: not where a role said 'menu' (v27 terraform#2: 'Board: Water:0 ... Easy Medium Hard', then no ACTION
        # line, 7 failed replies); not view['menu']: its scene guess calls every new puzzle screen a menu
        if kind_of(view['note']) == 'puzzle' and not view.get('said menu'):
            text += BOARD
        if view.get('slow'):   # D1: petty_kingdoms, glitched_15 never thought and spammed one click 30 times
            text += SLOW + WORLD
            out = 300 + WORLD_TOKENS
            # F68 4 (v42 blarglike: 16 of 17 thoughts cut at 1300 tokens, ~10 s each; the carried thought nearly always
            # gave a command, so the rule below never held): after THINK_CUTS cut in a row, one move without thinking
            rest = self.cuts_in_row >= THINK_CUTS
            if rest:
                self.cuts_in_row = 0
                self.stats['moves without thinking after cuts'] += 1
            thinking = self.cut_thoughts < THINK_CUTS and not rest
            THOUGHT.text = ''
            reply = '' if not thinking else self.ask(
                obs, 'player', event, player_prompt(slow=True), text + 'Your reply:', out + SLOW_THINK_TOKENS, (),
                lead=self.context_static(obs, view), moves=self.context_moves(view), think=True,
                zoom=box)
            cut = thinking and not reply.strip()   # thought until max_tokens
            thought = getattr(THOUGHT, 'text', '') if cut else ''
            if not reply.strip():   # thought until max_tokens: play without thinking rather than not at all
                # F60: v38 blarglike, 205 of 207 failed replies were these, the board written without thinking ran
                # away ('_ _ _' rows until max_tokens, no ACTION line): no board here
                # plan 31 c (F62: blarglike still cut 2 thoughts, then no thinking for 200 s and 92 moves into walls):
                # the cut thought goes into this reply, with the Qwen3 budget stop (2505.09388 sec. 4.3), not lost
                carried = (CUT_THOUGHT.format(thought=thought[-THOUGHT_KEPT:]) if thought.strip() else '')
                if carried:
                    self.stats['cut thoughts carried'] += 1
                reply = self.ask(obs, 'player', event + (' (cut thought carried)' if carried else ' (no thinking)'),
                                 player_prompt(slow=True), text.replace(BOARD, '') + carried + 'Your reply:', out, (),
                                 lead=self.context_static(obs, view), moves=self.context_moves(view), zoom=box)
            if thinking:   # a cut counts only if not even the carried thought gave a command
                self.cut_thoughts = 0 if has_action(reply, obs) else self.cut_thoughts + 1
                self.cuts_in_row = self.cuts_in_row + 1 if cut else 0
                if self.cut_thoughts == THINK_CUTS:
                    self.events.append((obs.elapsed_s, f'{THINK_CUTS} thoughts in a row gave no command: no more thinking this game'))
        else:
            reply = self.ask(obs, 'player', event, player_prompt(), text + 'Your reply:', 300, (),
                             lead=self.context_static(obs, view), moves=self.context_moves(view), zoom=box)
        # F64 E1 (review v40: 45 re-asks, 53 s): a cut reply whose trimmed chain holds a command is played, not re-asked
        if getattr(self.local, 'end', '').startswith('length') and not has_action(trim_cut(reply)[0], obs):
            # F60: cut at max_tokens before any command (a runaway board or list): one short re-ask at once, without
            # the board and the world model, instead of a lost turn (~2 s each in v38)
            self.stats['player cut re-asked'] += 1
            short = text.replace(BOARD, '').replace(WORLD, '')
            reply = self.ask(obs, 'player', event + ' (cut, asked again)', player_prompt(slow=bool(view.get('slow'))),
                             short + RE_ASK + 'Your reply:', 300, (), lead=self.context_static(obs, view),
                             moves=self.context_moves(view), zoom=box)
        if getattr(self.local, 'end', '').startswith('length'):   # F54 A2: cut at max_tokens: last command unfinished
            reply, dropped = trim_cut(reply)
            self.stats['player cut'] += 1
            self.stats['player tail dropped'] += dropped
        progress = re.search(r'^\s*Progress:\s*(.+)$', reply, re.M)
        fix = re.search(r'^\s*Note:\s*(.+)$', reply, re.M)
        decision = parse(reply, obs.info['width'], obs.info['height'])
        self.c2_outcome(obs)
        targets = decision.pop('targets', None)
        # F61: the reply's own State line decides whether this is a menu (v38 cavebots: the scene guess called the
        # play screen a menu while the player wrote 'State: playing'; the menu crop moved 35 dig clicks onto the core)
        # F63 (v40): a game-over or results screen has buttons too (asteroid, cavebots: 'State: game_over' and the
        # same click 4 % off the button for 20-30 s; the first 'State: menu' reply got it refined onto the button)
        said = state_of(reply)
        on_menu = said in ('menu', 'game_over', 'level_end') if said else bool(view.get('menu'))
        if self.judging():   # F78: the judge's state, not the reply's State line, decides the menu crop
            on_menu = bool(view.get('menu'))
        # F69 (user): with the ruler C2 moved clicks ~15 px, without it ~75 px (v42); a test round turns it off
        # F70 4: in a real-time play field only after an input there did nothing (the effect check), and only the
        # first named click, coarse then fine (2611.26904: objects gain most at 6-12x)
        relook = bool(view.get('relook')) and not view.get('slow') and not on_menu
        if targets and (view.get('slow') or on_menu or relook) and VARIANT.get('refine', True):   # C2: there is time to place each named click exactly
            menu = on_menu and not view.get('slow')   # F57: menus too, a wider crop, never the control arm
            self.refine(obs, decision['params']['steps'], targets[:1] if relook else targets[:ZOOM_CLICKS], menu,
                        fine=relook)
        if targets and decision.get('tool') == 'sequence':   # Z4: the conductor measures whether each click worked
            steps, w, h = decision['params']['steps'], obs.info['width'], obs.info['height']
            decision['named'] = [(name[:40], round(steps[i]['x'] * GRID / w), round(steps[i]['y'] * GRID / h))
                                 for i, name in targets if 'x' in steps[i]]
        decision['updates'] = {
            'state': state_of(reply),
            'log': f'[{event[:60]}] ' + ' '.join(' '.join(line for line in reply.splitlines()   # these are kept apart
                                                          if not re.match(r'\s*(Progress|State|Note|' + '|'.join(WORLD_LABELS + WORLD_OLD_LABELS)
                                                                          + r'):', line)).split())[:200],
            'progress': progress and (progress.group(1).strip()[:40], metric_number(reply, progress.group(1), view.get('metric'))),
            'note_fix': fix and fix.group(1).strip()[:200],
            'board': board_of(reply),
            'world': view.get('slow') and world_of(reply),
            'display_box': fix and display_box(fix.group(0)),
        }
        return decision

    def refine(self, obs, steps, targets, menu=False, fine=False):
        """C2 (GUI-Lens, arXiv 2608.03270): v8, glitched_15: 'playbook coords were too low/right, so earlier
        clicks missed'. Each named click or drag start is looked for in an enlarged crop around it; Jeff checks a ring
        drawn at the spot. C2 check (v9: no visible gain): every other move keeps the player's spots (control arm);
        c2_outcome counts how often the screen answered a move, per arm."""
        arm = 'relook' if fine else 'menu' if menu else 'refined' if self.c2_moves % 2 == 0 else 'control'
        self.c2_moves += not (menu or fine)
        found = []
        for i, name in targets:
            x, y = steps[i]['x'], steps[i]['y']
            spot = self.pinpoint(obs, x, y, name, ZOOM_MENU if menu or fine else ZOOM)
            if fine and spot:   # F70 4: the wide crop finds the thing, a narrow one around it places the click
                spot = self.pinpoint(obs, *spot, name, ZOOM_FINE) or spot
            found.append((i, name, x, y, spot))
        # F61: clicks the player put apart that the lookup puts on one spot lost their own target (v38 cavebots: ten
        # 'dig block' clicks 18 px apart all went to one spot 200-300 px away): those keep the player's spots
        width, height = Image.open(io.BytesIO(obs.image)).size
        diag = (width ** 2 + height ** 2) ** 0.5
        def near(a, b, share):
            return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 <= share * diag
        merged = {i for i, _, x, y, spot in found for j, _, x2, y2, spot2 in found
                  if i != j and spot and spot2 and not near((x, y), (x2, y2), MERGE_APART) and near(spot, spot2, MERGE_ONTO)}
        for i, name, x, y, spot in found:
            step = steps[i]
            if spot and i in merged:
                self.stats['C2 merged kept'] += 1
                self.events.append((obs.elapsed_s, f'C2 {arm}: {name[:40]} {x},{y} kept (the lookup put several clicks on one spot)'))
                spot = None
            if not spot:
                self.stats['clicks kept'] += 1
                continue
            shift = round(((spot[0] - x) ** 2 + (spot[1] - y) ** 2) ** 0.5)
            self.stats['clicks refined'] += 1
            self.stats['C2 shift px'] += shift
            self.events.append((obs.elapsed_s, f'C2 {arm}: {name[:40]} {x},{y} -> {spot[0]},{spot[1]} ({shift} px)'))
            if arm in ('refined', 'menu', 'relook'):
                for later in steps[i:i + 2]:   # the click and the release step after it
                    if (later.get('x'), later.get('y')) == (x, y):
                        later['x'], later['y'] = spot
        self.c2_open = (arm, preview(Image.open(io.BytesIO(obs.image))))


    def c2_outcome(self, obs):
        """C2 check: did the screen answer the last move with named clicks? Read at the next player call."""
        if self.c2_open:
            arm, before = self.c2_open
            self.c2_open = None
            changed = (np.abs(preview(Image.open(io.BytesIO(obs.image))) - before) > NOVEL_PIXEL).mean() >= C2_CHANGED
            self.stats[f'C2 {arm} moves'] += 1
            self.stats[f'C2 {arm} answered'] += int(changed)

    def pinpoint(self, obs, x, y, name, zoom=ZOOM):
        """(x, y) in pixels of the named thing near x, y, or None. C2b: v9 Jeff said yes to 85 of 85 rings, so it
        also sees a decoy ring half a crop away: yes to the spot and no to the decoy confirms; yes to both means
        Jeff cannot tell here and the locate answer is taken alone; no to the spot keeps the player's."""
        screen = Image.open(io.BytesIO(obs.image)).convert('RGB')
        width, height = screen.size
        cw, ch = max(2, int(width * zoom)), max(2, int(height * zoom))
        x0, y0 = min(max(x - cw // 2, 0), width - cw), min(max(y - ch // 2, 0), height - ch)
        crop = screen.crop((x0, y0, x0 + cw, y0 + ch))
        crop = crop.resize((round(cw * 768 / max(cw, ch)), round(ch * 768 / max(cw, ch))), Image.LANCZOS)
        zoomed = types.SimpleNamespace(elapsed_s=obs.elapsed_s, image=to_jpeg(crop), info=obs.info)
        reply = self.ask(zoomed, 'locate', f'zoom: {name[:50]}', ZOOM_LOCATE, f'Find: {name}\nAnswer:', 12)
        found = re.search(r'(\d+)\D+(\d+)', reply)
        if not found or 'none' in reply.lower():
            return None
        gx, gy = (min(int(v), GRID - 1) for v in found.groups())
        cx, cy = gx * (crop.width - 1) // (GRID - 1), gy * (crop.height - 1) // (GRID - 1)

        def ringed(rx, ry):
            ring, r = crop.copy(), max(8, crop.width // 40)
            ImageDraw.Draw(ring).ellipse((rx - r, ry - r, rx + r, ry + r), outline=(255, 0, 255), width=max(3, r // 3))
            check = types.SimpleNamespace(elapsed_s=obs.elapsed_s, image=to_jpeg(ring), info=obs.info)
            return self.trigger(check, f'the magenta ring sits on {name}')

        on_spot = ringed(cx, cy)
        on_decoy = on_spot and ringed((cx + crop.width // 2) % crop.width, (cy + crop.height // 2) % crop.height)
        self.stats['jeff ring ' + ('no' if not on_spot else 'blind' if on_decoy else 'confirmed')] += 1
        if not on_spot:
            return None
        return x0 + gx * (cw - 1) // (GRID - 1), y0 + gy * (ch - 1) // (GRID - 1)

    def effect_check(self, obs, before, x, y, name, view):
        """F66 2a: the crops around (x, y) before and after an input there, side by side with a ring on the spot;
        Jeff says whether something there changed."""
        crops = []
        for jpeg in (before, obs.image):
            screen = Image.open(io.BytesIO(jpeg)).convert('RGB')
            width, height = screen.size
            cw, ch = max(2, int(width * ZOOM)), max(2, int(height * ZOOM))
            x0, y0 = min(max(x - cw // 2, 0), width - cw), min(max(y - ch // 2, 0), height - ch)
            crop = screen.crop((x0, y0, x0 + cw, y0 + ch))
            r = max(6, cw // 30)
            ImageDraw.Draw(crop).ellipse((x - x0 - r, y - y0 - r, x - x0 + r, y - y0 + r), outline=(255, 0, 255),
                                         width=max(2, r // 3))
            crops.append(crop)
        pair = Image.new('RGB', (crops[0].width * 2 + 8, crops[0].height), (255, 255, 255))
        pair.paste(crops[0], (0, 0))
        pair.paste(crops[1], (crops[0].width + 8, 0))
        check = types.SimpleNamespace(elapsed_s=obs.elapsed_s, image=to_jpeg(pair), info=obs.info)
        self.stats['effect checks asked'] += 1
        what = f'the input meant for {name}' if name else 'the input'
        return self.trigger(check, f'left is before, right is after {what} at the magenta ring: the thing at the '
                                   'ring changed (it moved, appeared, was removed, was built or was opened)')

    def judging(self):
        return bool(VARIANT.get('judge'))   # F78: a test variant, off in the defaults

    def judge_state(self, obs, before, refs, measured, view):
        """F78: the one place that names the game state, in one token with its probability. It sees the reference
        screens (the game's first screen, the last confirmed game over), its previous look and the screen now, and
        what was measured between them; the question is whether the game answers input, not whether pixels move."""
        def pic(jpeg):
            frame = Image.open(io.BytesIO(jpeg)).convert('RGB')
            frame.thumbnail((512, 512))
            out = io.BytesIO()
            frame.save(out, 'JPEG', quality=85)
            return {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(out.getvalue()).decode()}}
        note = view.get('note') or ''
        lines = [ln for ln in note.splitlines() if re.match(r'\s*(Type|Goal|Controls|Rules shown|Waits):', ln)]
        content = [{'type': 'text', 'text': self.brief(obs) + ('\n'.join(lines) + '\n' if lines else '')}]
        for name, jpeg in refs.items():
            content += [{'type': 'text', 'text': f'Reference, the {name} screen of this game:'}, pic(jpeg)]
        if before:
            content += [{'type': 'text', 'text': 'Your previous look:'}, pic(before)]
        said = ('an input was given before this look, and the screen around it '
                + ('answered' if measured.get('answered') else 'did not answer beyond its own motion')) if measured.get('input') \
            else 'no input to read the answer of'
        content += [{'type': 'text', 'text': f"Measured: {said}; the game's score counter "
                                              f"{'moved' if measured.get('counter') else 'did not move'}.\nNow:"}, pic(obs.image),
                    {'type': 'text', 'text': JUDGE_ASK}]
        began = time.time()   # F80 4: its seconds (v30 wrote 0.0)
        reply, tokens, prompt_tokens, end, top = chat([{'role': 'system', 'content': JUDGE_SYSTEM},
                                                       {'role': 'user', 'content': content}], 1, priority=0, top=5)
        Agent.replies.append((obs.elapsed_s, 'judge: state', reply, time.time() - began, tokens, 'state judge', 1, prompt_tokens, end,
                              getattr(CACHED, 'tokens', None)))
        probs = {}
        for t in top or []:
            word = t['token'].strip().lower()
            for state, start in JUDGE_WORDS.items():
                if word and (start.startswith(word) or word.startswith(start)):
                    probs[state] = probs.get(state, 0.0) + math.exp(t['logprob'])
                    break
        if not probs:
            word = reply.strip().lower()
            state = next((s for s, start in JUDGE_WORDS.items() if word.startswith(start)), 'unclear')
            return state, None
        total = sum(probs.values())
        state = max(probs, key=probs.get)
        return state, probs[state] / total

    def trigger(self, obs, condition):
        if self.controller is not None:
            self.stats['jeff calls under a controller'] += 1   # F77 8
        reply, p = self.ask(obs, 'jeff', condition[:60], JEFF, 'Answer:', 1,
                            lead=self.brief(obs) + f'Condition: {condition}\n', yes=True)
        if p is None:   # the server sent no logprobs: the word decides
            return reply.strip().lower().startswith('yes')
        if reply.strip().lower().startswith('yes') and p < JEFF_YES:
            self.stats['jeff unsure yes'] += 1   # said Yes, but not sure enough: read as no
        band = 'yes' if p >= JEFF_YES else 'unsure' if p >= 0.3 else 'no'
        self.jeff_seen[band] += 1   # a random sample per band (reservoir), so the check sees the whole attempt
        kept, sample = self.jeff_samples.setdefault(band, []), (obs.elapsed_s, obs.image, self.brief(obs), condition, p)
        if len(kept) < JEFF_AUDIT:
            kept.append(sample)
        elif random.random() < JEFF_AUDIT / self.jeff_seen[band]:
            kept[random.randrange(JEFF_AUDIT)] = sample
        return p >= JEFF_YES

    def audit_jeff(self):
        """Jeff check, learning runs, after an attempt: the same model, thinking, answers each kept question again.
        Per p band (no < 0.3 <= unsure < JEFF_YES <= yes): 'judge agrees with Jeff n of m'. A proxy, not ground truth:
        the model judges itself, at the same image size; replies without an Answer line are not counted."""
        out = {}
        for band, kept in sorted(self.jeff_samples.items()):
            agree = n = 0
            for t, image, brief, condition, p in kept:
                reply = self.ask(types.SimpleNamespace(elapsed_s=t, image=image), 'judge', condition[:60], JUDGE,
                                 'Your reply:', 1200, lead=brief + f'Condition: {condition}\n', think=True)
                said = re.search(r'Answer:\s*(yes|no)', reply, re.I)
                if not said:   # F54 A3, v25: 15 of 50 thoughts cut at 1200 tokens before the Answer line: ask it plainly
                    self.stats['judge retries'] += 1
                    reply = self.ask(types.SimpleNamespace(elapsed_s=t, image=image), 'judge', condition[:60] + ' (no thinking)',
                                     JUDGE, 'Reply with one line only: Answer: Yes or Answer: No', 10,
                                     lead=brief + f'Condition: {condition}\n')
                    said = re.search(r'Answer:\s*(yes|no)', reply, re.I)
                if said:
                    n += 1
                    agree += (said.group(1).lower() == 'yes') == (p >= JEFF_YES)
            out[band] = f'{agree} of {n}'
        return out

    def write(self, obs, goal, view):
        # F66 1a: 'anew' writes from the goal, without the old code (2611.06863: editing the failing program recovers
        # 21.4 % of failures, writing fresh with a short task hint 85.3 %)
        playing = None if goal.startswith('anew') else view['playing']
        text = ((f"The controller playing now, #{playing['id']}:\n```python\n{playing['code']}```\n"
                 if playing and goal.startswith('replace') else '')
                + (f"A controller that scored well on a similar game ({view['template']['game']}); take what fits, its "
                   f"colors and positions differ here:\n```python\n{view['template']['code']}```\n"
                   if (view.get('template') or {}).get('code') else '')
                + f"Write a controller for this goal: {goal}")
        # one controller, improved step by step: in runs 20-22 module sets scored far below it
        return self.controller_code(obs, 'writer', goal[:60], text, self.context(obs, view))

    def repair(self, obs, entry, view):
        text = f"Controller #{entry['id']} ({entry['desc']}):\n```python\n{entry['code']}```\nError: {entry['error']}\n"
        return self.controller_code(obs, 'writer', f"repair #{entry['id']}", text + REPAIR, self.context(obs, view))

    def controller_code(self, obs, role, event, text, lead, think=False, images=()):
        """The writer's controller. One without an ASK line or without reading mem["jeff"] gets one more try that
        names what is missing; the conductor rejects it if it still lacks them."""
        budget = 1500 + (DEVELOP_THINK_TOKENS if think else 0)   # thinking spends tokens before the code
        code = python_block(self.ask(obs, role, event, WRITER, text, budget, images, lead=lead, think=think))
        if think and not code:   # run B: 36 of 39 developer calls thought until max_tokens and wrote no code
            code = python_block(self.ask(obs, role, event + ' (no thinking)', WRITER, text, 1500, images, lead=lead))
        if code and not JEFF_READ.search(code):
            code = python_block(self.ask(obs, role, event + ' (no Jeff check)', WRITER, text + MISSING_ASK
                                         + f'\n```python\n{code}```', budget, images, lead=lead, think=think)) or code
        elif code and not_yes_no(code):   # F58: a rewrite, not a discard: the writer splits the question
            self.stats['ask rewrites'] += 1
            code = python_block(self.ask(obs, role, event + ' (ASK not yes/no)', WRITER, text + NOT_YES_NO.format(
                questions='; '.join(not_yes_no(code))) + f'\n```python\n{code}```', budget, images, lead=lead,
                think=think)) or code
        return code

    def develop(self, obs, frames, attempts, measure=''):
        """Learning runs, between attempts at one game: the next attempt's controller, from what each attempt scored
        (the game's own score reader; measure says what it counts), how that rose, what happened, Jeff's yes rates,
        the colors the frames hold, and the controller of the best attempt so far to build on. Or None."""
        # run 4: built on its last version, it refined a losing idea 3 times (8.1 -> 5.1 -> 4.7 -> 1.7 s alive)
        best = max(range(len(attempts)), key=lambda i: (attempts[i]['raw'] is not None, attempts[i]['raw'] or 0, i))
        text = f'What the score counts: {measure}\n' if measure else ''
        for i, a in enumerate(attempts):
            text += (f"Attempt {i + 1}{' (the best so far)' if i == best else ''}: score {a['raw']} "
                     f"(read from the game's own code)\n"
                     f"  best score after s: {', '.join(f'{t:.0f} s: {v}' for t, v in a['timeline']) or 'none'}\n"
                     f"  what happened: {'; '.join(a['events'][-12:]) or 'nothing noted'}\n")
            if not a['code']:
                text += '  no controller played\n'
            elif i == best:
                text += f"  controller it played, to build on:\n```python\n{a['code']}```\n"
            else:
                text += f"  controller it played: {a['code'].splitlines()[0]}\n"
            text += f"  watcher's yes answers per ASK question: {a['jeff']}\n" if a['jeff'] else ''
            # F54 B3: the milestones and our own progress points, which judged the controllers during the attempt
            text += f"  milestones: {a['stages']}\n" if a.get('stages') else ''
            text += (f"  progress points (milestones reached + the number rising, our own measure): {a['points']}\n"
                     if a.get('points') is not None else '')
        if attempts[-1].get('note'):
            text += f"Game note of the last attempt (the analyst's):\n{attempts[-1]['note']}\n"
        if self.slow():   # D2: a pixel controller for petty_kingdoms read the map by colour and never conquered
            text += f"Playbook of the best attempt:\n{attempts[best].get('playbook') or 'none'}\n" + DEVELOP_SLOW
            reply = self.ask(obs, 'developer', f'playbook after attempt {len(attempts)}', COACH, text,
                             800 + DEVELOP_THINK_TOKENS, frames, lead=self.brief(obs), think=True)
            return reply.strip()[:1500] or None
        text += palette(frames) + attempts[-1].get('motion', '') + DEVELOP
        return self.controller_code(obs, 'developer', f'after attempt {len(attempts)}', text,
                                    self.brief(obs), think=True, images=frames)

    def check(self, obs, view):
        playing = view['playing']
        if not playing:
            return None
        read = ', '.join(f'{v:g}' for _, v in playing['readings'][-5:]) or 'none yet'
        text = (f"Controller #{playing['id']} ({playing['desc']}) has played for {playing['seconds']:.0f} s. "
                f"Numbers read so far: {read}. Measured on screen: {view['signals']}\n"
                + lives_text(view.get('lives') or [])
                + f"```python\n{playing['code']}```")
        reply = self.ask(obs, 'checker', f"#{playing['id']}", CHECKER, text, 120, view['frames'][-6:-1],
                         lead=self.context(obs, view),
                         zoom=view.get('display box') if view.get('metric') else None)   # plan 31 a
        verdict = re.search(r'Verdict:\s*(KEEP|REPLACE)', reply)
        reason = re.search(r'^\s*Reason:\s*(.+)$', reply, re.M)
        progress = re.search(r'^\s*Progress:\s*(.+)$', reply, re.M)
        return {'verdict': verdict.group(1) if verdict else 'KEEP', 'reason': reason.group(1).strip() if reason else '',
                'reading': metric_number(reply, progress.group(1), view.get('metric')) if progress else None,
                'dead': bool(re.search(r'Dead:\s*yes', reply, re.I)), 'state': state_of(reply)}

    def pick_template(self, obs, view):
        listed = '\n'.join(f"{i}. {t['game']} ({t['genre']}): {t['description'][:200]} Controls: {t['controls'][:120]}"
                           for i, t in enumerate(self.templates, 1))
        reply = self.ask(obs, 'analyst', 'pick template', 'You compare browser games.',
                         f"Games played before:\n{listed}\nWhich of them plays most like this game: the same kind of "
                         'goal and controls? Reply with its number only, or 0 if none is close.', 10,
                         lead=self.brief(obs) + f"Game note:\n{self.note_text(view)}\n")
        number = re.search(r'\d+', reply)
        return self.templates[int(number.group()) - 1] if number and 0 < int(number.group()) <= len(self.templates) else None

    def analyse(self, obs, task, view):
        width, height = obs.info['width'], obs.info['height']
        if task == 'note':
            revise = view['note'] is not None
            # revised in play, from its last seconds: the metric is read from the running game (run 35: the
            # first note's guesses were copied unchanged), not derived from the brief and a menu
            reply = self.ask(obs, 'analyst', 'note revised' if revise else 'note', REVISE if revise else NOTE,
                             'Your note so far:\n' + self.note_text(view) if revise else 'Your note:', 400,   # F54 A1
                             view['frames'][-6:-1] if revise else (), lead=self.brief(obs))
            waits = re.search(r'^\s*Waits:\s*(yes|no)', reply, re.M | re.I)
            return {'note': reply.strip(), 'display_box': display_box(reply), 'metrics': metrics_of(reply),
                    'waits': waits.group(1).lower() == 'yes' if waits else None, 'stages': stages_of(reply)}
        if task == 'probe':
            reply = self.ask(obs, 'analyst', 'control check', PROBE + '\n\n' + TOOLS,
                             'Game note:\n' + self.note_text(view), 300, lead=self.brief(obs))
            return {'probe': parse_probe(reply, width, height)}
        if task == 'verify':
            metric = view['metric']
            read = ', '.join(f'{t:.0f} s: {v:g}' for t, v in view['numbers'][-8:]) or 'none'   # F54 B1: every role's
            reply = self.ask(obs, 'analyst', 'verify metric', VERIFY,
                             f"Assumed metric: {metric['metric']} (direction {metric['direction']})\n"
                             f"Prediction: {metric['prediction']}\nNumbers read so far: {read}", 30, view['frames'][-6:-1],
                             lead=self.brief(obs))
            return {'holds': bool(re.search(r'Holds:\s*yes', reply, re.I))}
        if task == 'lesson':
            reply = self.ask(obs, 'analyst', 'lesson', LESSON, 'Your reply:', 200, view['frames'][-6:-1],
                             lead=self.context(obs, view))
            lesson = re.search(r'Lesson:\s*(.+)', reply)
            return {'lesson': (lesson.group(1) if lesson else reply).strip()[:300]}
        return None
