# Notebook cell: Qwen3.8-Flash-Next, served by SGLang (Pennyroyal) on localhost (setup cell), in every role of
# autopilot.Agent, Jeff included.
import base64
import io
import json
import re
import threading
import time
import types
import urllib.request
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw

from autopilot import GRID, JEFF_READ, NOVEL_PIXEL, NOVEL_SIZE, Agent as AutoPilot, to_pixels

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

# Test variants (play.py switches them between test rounds; the submission plays the defaults):
#   act   what one action can say:  pixel (x, y on the grid), element (click a named thing, a locate call finds it),
#         keys (keyboard only)
#   proto how the reply wraps it:   json, why (one line of reasoning, then json), line (ACTION: commands),
#         text (one plain English sentence)
#   hist  what the player sees of the past: text (the note and its last 6 replies), last3 (+ the screens of the last
#         3 s), all (+ every screen of the last 12 s, and its last 20 replies)
SURVIVE = ('Staying alive comes first in every game: a lost life or run costs more than any points it could '
           'win. Work on progress whenever nothing threatens.')
VARIANT = {'act': 'pixel', 'proto': 'line', 'hist': 'text'}   # line: run 32, no format errors, the shortest replies

MOUSE_TOOL = re.compile(r'\{"tool":"(click|move|drag|scroll)"')
TOOLS_KEYS = ('\n'.join(line for line in TOOLS.splitlines() if not MOUSE_TOOL.match(line))
              + '\nThis round you play with the keyboard only: no mouse tools, no buttons or x, y in sequence steps.')
TOOLS_ELEMENT = (TOOLS.replace('{"tool":"click","params":{"x":500,"y":500}}                     click;',
                               '{"tool":"click","params":{"target":"the PLAY button"}}   click on what you name (a helper finds it);')
                 .replace('{"tool":"move","params":{"x":500,"y":500}}                      move the pointer',
                          '{"tool":"move","params":{"target":"the red enemy ship"}}   move the pointer onto what you name,'))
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
    v = v or VARIANT
    tools = {'line': COMMANDS, 'text': COMMANDS + '\nSay them in a sentence with the same verbs.'}.get(
        v['proto'], {'keys': TOOLS_KEYS, 'element': TOOLS_ELEMENT}.get(v['act'], TOOLS))
    action, form = {'line': ('ACTION: <commands>', 2), 'text': ('one plain English sentence saying what you do, e.g. '
                                                                'I hold ArrowRight for 500 ms, then press Space.', 3)
                    }.get(v['proto'], ('one action as JSON on one line, from the tools above', 1))
    examples = []
    for condition, *forms in WHEN_EXAMPLES:
        if v['act'] == 'keys' and 'click' in forms[0]:
            continue
        example = forms[form - 1]
        if v['act'] == 'element' and 'click' in example:
            example = '{"tool":"click","params":{"target":"the BUY button of the next upgrade"}}'
        examples.append(f'                   WHEN: {condition} | {example}')
    reply = ('Your reply is these lines and nothing else: no explanation, no reasoning, no text before or after them.'
             if v['proto'] != 'why' else
             'Your reply is these lines and nothing else.\nWhy: <one short line: what the screen shows and why your '
             'next move fits it>')
    examples = '\n'.join(examples)
    intro = ('You play a browser game from screenshots, as the player of a team. This game waits for your input: '
             'think each move through, then act.' if slow else
             'You play a real-time browser game from screenshots, as the fast player of a team. The game keeps\n'
             'running while you think: answer quickly and keep the game moving.')
    last = ('' if slow else ' While the game plays, never only wait: move, dodge or act until a controller takes\n'
            'over (run 5: four waits at the start of a dodging game, hit after 1.7 s).')
    return f'''{intro}

{tools}

{reply}
Progress: <just the number of the current metric (below) on this screen, e.g. 120; or unknown>
State: <what this screen shows: menu, playing, paused, game_over, level_end or loading>
  (a screen with a result but no "game over" - "you earned", "level complete", a score summary - is level_end:
  the round ended, nobody died; so is a menu that shows the result of the run just played)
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
With a plan, work through its current subgoal; a sequence can do several steps of it at once.
When the game waits for input (see the hint), send the next 3 to 5 moves as one sequence: each move a short
step that holds its key about 100 ms, then a pause step of about 250 ms with no keys, since many games ignore
input while a move still plays. Then look again before more.
Prefer a sequence for fixed routes and menu paths. If a menu or game-over screen shows, start the game the
way the brief or the screen says. If something did not help, try something different. Never repeat what
the library lists as failed. {SURVIVE}{last}'''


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
  "kind"}] (grid units, velocity per second, acceleration per second squared, color [r, g, b]). kind: "self" (what the keys steer), "enemy", "hazard", "pickup",
  "shot", "other", or "unknown" until named. mem["self"] is the player's own thing, kept while it stands still, with
  "blocked": directions it was steered but did not move (a wall). mem["area"] = [x0, y0, x1, y1]: where things
  moved so far. mem["now"] is the game time in s, mem["dt"] the s since the last call, mem["prev"] the last frame.
  Prediction, after objects() in the same call: ahead(thing, s) -> (x, y) where it will be in s seconds;
  threats(mem, horizon=2.0) -> the enemies, hazards and shots that will touch you if you stay, soonest first, each
  with "t" (seconds) and "side"; best_move(mem, horizon=1.0) -> {"move": "left"/"right"/"up"/"down"/"stay",
  "keys": [the key that moved you that way], "room": {move: closest gap}}: the move that keeps the most room,
  from how fast your keys moved you so far. Dodge with best_move while threats() is not empty.
  Find yourself and targets by kind, never by a guessed color; never aim at self. Lead moving targets and dodge by
  where things will be; never dodge into a blocked side or the area's edge: go the other way or along the edge.
- Act on what you detect: aim at the targets you found, move away from the threats you found.
- Serve what counts in this game (the game note): survive, score, go fast or get far. ''' + SURVIVE + '''
- Fast, well under 0.1 s per call: numpy color masks, never Python loops over pixels.
- Give control back when something happens it cannot handle.
Reply with one python block only.'''

MODULES = '''Here a controller is a small team of Python functions that play every 200 ms from the screen.
Write these python blocks, in this order:

```python
# perceive: <one line: what it finds>
P = {"me": [80, 200, 80], "danger": [200, 60, 60], "tolerance": 50}
def perceive(frame, mem):
    # frame: numpy uint8 array (1000, 1000, 3), RGB: the screen on the 0-999 grid; frame[y, x] is grid point (x, y).
    # np.argwhere returns (y, x). For speed, search small = frame[::2, ::2] with color masks and multiply the
    # positions you find by 2. Return what is where, as grid positions, e.g.
    # {"me": (x, y) or None, "dangers": [(x, y), ...], "targets": [(x, y), ...], "items": [(x, y), ...]}
    ...
```
```python
# survive: <one line: how it keeps the player alive>
P = {"near": 150, "up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft", "right": "ArrowRight"}
def control(frame, mem, world):
    # world: what perceive returned. Return {"keys": [movement keys], "danger": True or False}.
    # danger is True only while a danger is close and these keys must evade it.
    # Only if the game moves the player with the mouse: also "x", "y" (grid) to move to.
    ...
```
Write the survive block only if the game note names dangers.
```python
# progress: <one line: how it makes the metric grow>
P = {"fire": "Space"}
def control(frame, mem, world):
    # Return {"keys": [keys to hold], "x": x, "y": y, "buttons": ["left"]}: aim, shoot, collect, act.
    ...
```
Rules:
- Each block starts with its "# perceive:", "# survive:" or "# progress:" line, the only comment, then P = {...}
  on one line with every color, threshold, distance and key it uses; nothing else is hard-coded.
- No other comments, docstrings or blank lines. Grid coordinates as they come from frame, never rescaled.
- Act on what perceive finds. Fast: all three together well under 0.1 s; numpy masks, no Python loops over pixels.
Reply with the python blocks only.'''

WRITER = f'''You write controllers for a real-time browser game, for a teammate who plays meanwhile.

{TOOLS}

{CONTROLLER}'''

MODULE_WRITER = f'''You write controllers for a real-time browser game, for a teammate who plays meanwhile.

{TOOLS}

{MODULES}'''

VARY = '''Below is the controller playing now. Improve it step by step, do not rewrite it: keep everything that
works and change only what should make it clearly better at what counts (e.g. add dodging, better aim, a control it
ignores, or what is wrong below), at most about 10 lines. Reply with the whole edited controller.'''

REPAIR = '''Below is the controller playing now; it crashed with the error shown. Fix only the cause of that error and
change nothing else: keep control(frame, mem) as it is. Reply with the whole fixed controller.'''

PATCH = '''Below is a controller that works. Tune it to do clearly better at what counts by changing only its P
values (colors, thresholds, distances, keys). Reply with one line only: P = {...}'''

CHECKER = '''You check a controller that plays a real-time browser game. The images show the last seconds, oldest
first; the last image is now. Reply in exactly five lines:
Progress: <the current metric's number on the last image, or unknown>
State: <what the last image shows: menu, playing, paused, game_over, level_end or loading>
  (a screen with a result but no "game over" - "you earned", "level complete", a score summary - is level_end:
  the round ended, nobody died; so is a menu that shows the result of the run just played)
Dead: yes or no (the player visibly died or lost a life on these images; a round that simply ended is no)
Verdict: KEEP or REPLACE
Reason: <one line: what the controller does well or wrong, and what a better one should do>
REPLACE only when it clearly fails at what counts; while it works, KEEP. Restarting after a game over and
clicking menus is not the controller's job: never REPLACE for that.'''

PLANNER = '''You plan for a teammate who plays a strategy, puzzle or turn-based browser game in real time.
Write 3 to 5 subgoals in order, each small enough to reach within a minute and checkable on the screen.
One per line, exactly: <n>. <subgoal> | check: <what the screen shows once it is reached>'''

PLAN_CHECK = '''Below is a plan of subgoals. The images show the last seconds of the game, the last one is now.
Reply with one line: Done: <the numbers of the subgoals the screen shows as reached, e.g. 1, 2; or none>'''

GENRES = '''What usually matters, by kind of game (a guide; the brief and the screen decide):
  shooter: dodge shots and enemies, then destroy enemies; aim where they will be
  platformer, runner: do not fall or touch hazards, then get further and collect
  dodger, survival, arcade: avoid everything that hurts; time alive is the score
  racing, driving: stay on the track, then go faster
  puzzle, board, card: make legal moves that bring the solution or win closer; avoid moves you cannot undo
  strategy, builder, idle, simulation, management: grow resources and production, build and upgrade what
    produces more, defend what you have
  clicker: click what pays, then buy what pays more over time
Not every game shows a score. Then pick what shows getting better: resources, production, population, money,
level, distance, items, or with nothing else, time alive.'''

NOTE = '''Look at the screen and the brief, then write a short game note, exactly these nine lines:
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
''' + SURVIVE

REVISE = NOTE + '''
The game is running now: the images show its last seconds, oldest first, the last one is now. Your note so far is
below; it was written before the game was seen playing, from the brief and the first screen. Decide every line
again from what these screens show, above all Type, What counts and Metric: which number, bar or count on screen
changes while the game is played, and which way when it goes well. Copy a line only if the screens confirm it.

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
before it, oldest first; the last image is now. Reply in two lines:
Lesson: <what ended the run - a death, or the round or level simply ending - and what would score more next time>
Cause: hit by danger, overwhelmed / too slow progress, round ended, or other'''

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
COACH = 'You coach the player of a browser game between short attempts. Plain text, no code.'
SLOW = ('This game waits for your input: there is time to think, but keep it short: a few sentences on the screen '
        '(numbers, whose turn, what each choice leads to), then decide. Play one move of at most 5 inputs and look at '
        'its result before the next. Do not repeat a move the screen did not answer. Name what each click should hit '
        'after its coordinates, e.g. click 700 505 Send army button: a helper then places it exactly.\n')
SLOW_THINK_TOKENS = 2200   # v7: 1500 cut 22 of 60 thoughts; 90% of the rest fit 1380. ~15 s at most, ~3 s median
DEVELOP_THINK_TOKENS = 10500   # run B: 2500 (+1500 code) ran out mid-thought in 36 of 39 calls; offline, time is cheap

MISSING_ASK = '''
Your controller below breaks a rule: every controller needs the ASK = {...} line (1 to 3 yes/no questions) and
must read the answers from mem["jeff"] to decide. Reply with the whole controller again, fixed.'''

KINDS = '''You name what moves in a real-time browser game. The first and the last image are the screen now; the
images between are crops, in order, each around one thing that moves. For each crop write one line, exactly:
<n>: self, enemy, hazard, pickup, shot or other
self = what the player steers; enemy = an opponent to shoot or that attacks; hazard = something to avoid;
pickup = something to collect; shot = a projectile; other = background, effects, text. Use the brief.'''

ZOOM_LOCATE = '''The image is an enlarged part of a game screen. Find the named thing in it. Reply with its centre as
x,y on a 0-999 grid over this image (x: left to right, y: top to bottom), e.g. 412,230, or none if it is not in the
image, and nothing else.'''
ZOOM = 0.3          # C2: the crop around a named click, as a share of the screen's width and height (about 2.5x zoom)
ZOOM_CLICKS = 5     # ... at most this many clicks of one reply are looked up (three calls each, ~0.6 s)
C2_CHANGED = 0.005  # C2 check: a move counts as answered if this share of a 64x64 gray preview changed by > NOVEL_PIXEL

LOCATE = '''Find the named thing on the screenshot. Reply with its centre as x,y on a 0-999 grid (x: left to right,
y: top to bottom), e.g. 412,230, and nothing else.'''

JEFF = '''You watch a real-time browser game for a teammate who holds an action ready. Look at the screenshot and
answer with one word, Yes or No: does it show the condition below right now?'''


def parse(reply, width, height):
    """The player's reply -> a decision for autopilot.Agent (actions in pixels). Raises ValueError if none."""
    code = python_block(reply)
    if code:
        return {'controller': code}
    write = re.search(r'^\s*(?:ACTION:\s*)?WRITE:\s*(.+)$', reply, re.M)   # run 6: 'ACTION: WRITE: ...' 12x
    if write:
        return {'write': write.group(1).strip()}
    when = re.search(r'^\s*(?:ACTION:\s*)?WHEN:\s*(.+?)\s*\|\s*(.+)$', reply, re.M)
    if when:
        choice = action_of(when.group(2), VARIANT['proto'])
        params = to_pixels(choice.get('params') or {}, width, height)
        named(params)   # a WHEN action plays later, on another screen: its names are not looked up
        return {'when': when.group(1)[:200], 'tool': choice['tool'], 'params': params}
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
    if proto in ('json', 'why'):
        start = text.find('{')
        if start < 0:
            raise ValueError('reply had no JSON action, KEEP, REUSE or WRITE')
        return action_json(text[start:])
    if proto == 'line':
        found = (re.search(rf'^\s*(?:ACTION:\s*)?((?:{VERBS})\b.*)$', text, re.M | re.I)
                 or re.search(r'^\s*ACTION:\s*(?!(?:KEEP|REUSE)\b)(\S.*)$', text, re.M))   # an unknown verb: told the known ones
        if not found:
            raise ValueError("no ACTION line: end with a line such as 'ACTION: press Space' or 'ACTION: click 500 300; "
                             "wait 200', or 'WHEN: <condition> | press Space', 'WRITE: <goal>', 'KEEP', 'REUSE #2'")
        return commands(found.group(1))
    words = ' '.join(line for line in text.splitlines() if not re.match(r'\s*(Progress|State|Note|Why)\s*:', line))
    said = sentence_commands(words)
    if not said:
        raise ValueError('the sentence names no action (press, hold, click, move, drag or wait)')
    return commands(said)


def sentence_commands(text):
    """'I hold ArrowRight for 500 ms, then press Space.' -> 'hold ArrowRight 500; press Space', the line form."""
    # shortcut: a few patterns, not language understanding; the test measures how often they suffice
    out = []
    verb_ahead = rf'(?=\s*(?:{VERBS}|right[- ]click|left[- ]click))'
    for clause in re.split(rf'\bthen\b|;|\.\s|\band\b{verb_ahead}|,{verb_ahead}', text, flags=re.I):
        found = re.search(rf'\b(right[- ]click|{VERBS})\w*\b(.*)', clause, re.I)
        if not found:
            continue
        verb, rest = ('rclick' if found.group(1).lower().startswith('right') else found.group(1).lower()), found.group(2)
        if verb in ('press', 'tap', 'hold'):
            if re.match(r'\s*(the\s+)?(left|right|middle)?\s*mouse', rest, re.I):
                continue   # "hold the left mouse button": not a key
            keys, bare = [], None
            for word in re.findall(r"[A-Za-z0-9']+|[+,]", rest):   # the keys right after the verb, up to another word
                if word.lower() in ('the', 'key', 'keys', 'arrow', 'and', '+', ',', "'"):
                    continue
                if keys and word.isdigit() and len(word) > 1:   # 'hold ArrowLeft 200'
                    bare = word
                    break
                name = key_name(word)
                if not (word.lower() in KEY_NAMES or (len(word.strip("'")) == 1 and word != 'a')):
                    break
                if name not in keys:
                    keys.append(name)
            ms = re.search(r'(\d+(?:\.\d+)?)\s*(ms|milli\w*|s\b|sec\w*)', rest, re.I)
            duration = bare or ms and str(round(float(ms.group(1)) * (1 if ms.group(2).lower().startswith('m') else 1000)))
            out.append(' '.join(filter(None, [verb, '+'.join(keys), duration])))
        else:
            nums = re.findall(r'\d+', rest)
            if verb == 'wait' or len(nums) >= {'drag': 4}.get(verb, 2):   # 'I click the door': no position, skipped
                out.append(' '.join([verb, *nums]))
    return '; '.join(out)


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
    for line in re.findall(r'^\s*Metric(?: 2)?:\s*(.+)$', note, re.M):
        parts = [p.strip() for p in line.split('|')]
        fields = {k.strip().lower(): v.strip() for k, _, v in (p.partition(':') for p in parts[1:])}
        direction = fields.get('direction', 'higher').split()[0].lower() if fields.get('direction') else 'higher'
        metrics.append({'metric': parts[0][:80], 'direction': direction if direction in ('higher', 'lower', 'survive')
                        else 'higher', 'prediction': fields.get('prediction', '')[:160]})
    return metrics


def display_box(text):
    """The 'Progress display: x0,y0,x1,y1' box of a note, or None."""
    found = re.findall(r'Progress display:\s*\(?(\d+)\D+(\d+)\D+(\d+)\D+(\d+)', text)
    if not found:
        return None
    x0, y0, x1, y1 = (min(int(v), 999) for v in found[-1])   # the last one: a correction overrides the note
    return (x0, y0, x1, y1) if x0 < x1 and y0 < y1 else None


def first_number(text):
    found = re.search(r'-?\d[\d,]*\.?\d*', text or '')
    return float(found.group(0).replace(',', '')) if found else None


def modules_of(reply):
    """The writer's blocks -> {"perceive": code, "survive": code, "progress": code} (survive optional), by the
    first line of each block; None if perceive or both modules are missing."""
    found = {}
    for code in re.findall(r'```python\n(.*?)(?:```|$)', reply, re.S):
        kind = re.match(r'\s*#\s*(perceive|survive|progress)\b', code)
        if kind:
            found[kind.group(1)] = code
    return found if 'perceive' in found and ({'survive', 'progress'} & set(found)) else None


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


def python_block(reply):
    code = re.search(r'```python\n(.*?)(```|$)', reply, re.S)
    return code and code.group(1)


def chat(messages, max_tokens, priority=0, think=False):
    """One reply from the SGLang server: (text, tokens generated, prompt tokens, how it ended). The end is the
    finish reason ('stop', or 'length' at max_tokens) and, with thinking, the length of the thinking in characters,
    which the server's reasoning parser keeps out of the text. Lower priority is served first
    (the server runs with --schedule-low-priority-values-first). Thinking is off for every role in play; only the
    developer of learning runs thinks, between attempts, and the player in a game that waits for input (D1)."""
    body = json.dumps({'model': 'qwen', 'messages': messages, 'max_tokens': max_tokens, 'temperature': 0,
                       'priority': priority, 'chat_template_kwargs': {'enable_thinking': think}}).encode()
    request = urllib.request.Request(SERVER, body, {'Content-Type': 'application/json'})
    # thinking runs between attempts, where no 90 s decision limit applies: 12000 tokens take about 75 s at 160/s
    with urllib.request.urlopen(request, timeout=300 if think else 85) as response:
        out = json.load(response)
    choice = out['choices'][0]
    end = choice.get('finish_reason') or '?'
    if think:
        end += f", thought {len(choice['message'].get('reasoning_content') or '')} chars"
    return choice['message']['content'] or '', out['usage']['completion_tokens'], out['usage'].get('prompt_tokens'), end


class Agent(AutoPilot):
    replies = []   # every call: (game time, role: event, reply, seconds, tokens, role, calls at once, prompt tokens, end)
    in_flight = 0
    lock = threading.Lock()

    def ask(self, obs, role, event, system, text, max_tokens, images=(), lead='', think=False):
        """lead: text that changes seldom (brief, note, checks, lessons); text: this call's question; images: older
        screens, oldest first. The current screen goes both first and last, so the model reads everything with it in
        view and answers right after seeing it again. Cost: its image tokens twice, and the prefix cache ends at the
        system prompt, since the screen changes every call."""
        pictures = []
        for jpeg in [*images, obs.image]:
            frame = Image.open(io.BytesIO(jpeg)).convert('RGB')
            frame.thumbnail((768, 768))
            out = io.BytesIO()
            frame.save(out, 'JPEG', quality=90)
            pictures.append({'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,'
                                                                       + base64.b64encode(out.getvalue()).decode()}})
        *older, now = pictures
        content = [now, *([{'type': 'text', 'text': lead}] if lead else []), *older, {'type': 'text', 'text': text}, now]
        with Agent.lock:
            Agent.in_flight += 1
            together = Agent.in_flight
        began = time.time()
        try:
            reply, tokens, prompt_tokens, end = chat([{'role': 'system', 'content': system}, {'role': 'user', 'content': content}],
                                 max_tokens, priority=0 if role in ('player', 'jeff', 'locate') else 1,   # play goes first
                                 think=think)
        finally:
            with Agent.lock:
                Agent.in_flight -= 1
        Agent.replies.append((obs.elapsed_s, f'{role}: {event}', reply, time.time() - began, tokens, role, together,
                              prompt_tokens, end))
        return reply

    @staticmethod
    def brief(obs):
        return f"Brief: {obs.info['description']} Controls: {obs.info['controls']}\n"

    @staticmethod
    def note_text(view):
        if view['note'] is None:
            return 'not written yet'
        return view['note'] + ''.join(f'\nCorrection: {fix}' for fix in view['fixes'][-3:])

    def context(self, obs, view):
        metric = view['metric']
        return (self.brief(obs) + f"Game note:\n{self.note_text(view)}\n"
                + (f"Current metric assumption: {metric['metric']} (direction {metric['direction']}); "
                   f"prediction: {metric['prediction']}\n" if metric else '')
                + ('Hint: the screen keeps still while nothing is put in, so the game may wait for input: think each '
                   'move through; controllers are seldom needed.\n' if view['mode'] == 'turn-based'
                   else 'Hint: the screen moves on its own: the game runs in real time.\n' if view['mode'] else '')
                + ('Control check, what each control changed on screen:\n' + '\n'.join(view['probes']) + '\n'
                   if view['probes'] else '')
                + ('Lessons from earlier runs: ' + ' | '.join(view['lessons'][-3:]) + '\n' if view['lessons'] else '')
                + ''.join(c + '\n' for c in view.get('constraints') or [])
                + ('Measured: you play this game better yourself than the controllers so far: play with actions and '
                   'sequences; write a controller only if you clearly need one.\n' if view.get('prefer') == 'player' else '')
                + (f"Playbook from earlier attempts at this game:\n{view['playbook']}\n" if view.get('playbook') else ''))

    @staticmethod
    def plan_text(view):
        if not view['plan']:
            return ''
        current = next((i for i, g in enumerate(view['plan']) if not g['done']), None)
        return 'Plan:\n' + '\n'.join(
            f"{i + 1}. [{'done' if g['done'] else 'NOW' if i == current else 'later'}] {g['goal']} (check: {g['check']})"
            for i, g in enumerate(view['plan'])) + '\n'

    # --- the roles ---

    def think(self, obs, event, view):
        playing = view['playing']
        text = (f"Time left: {obs.info['remaining_s']:.0f} s.\n"
                f"What just happened: {event}.\n"
                f"Result of the last action: {obs.last_action}\n"
                f"Measured on screen: {view['signals']}\n"
                "Progress you read so far (game time: progress): "
                + (', '.join(f'{pt:.0f} s: {p}' for pt, p in view['progress'][-10:]) or 'none') + '\n'
                + (f"Playing now: controller #{playing['id']} ({playing['desc']}), for {playing['seconds']:.0f} s.\n"
                   if playing else 'No controller is playing.\n')
                + f"Controller library:\n{view['library']}\n"
                + (f"The writer is writing: {view['writing']}\n" if view['writing'] else '')
                + self.plan_text(view)
                + "Your recent replies, oldest first:\n"
                + ('\n'.join(view['log'][-20 if VARIANT['hist'] == 'all' else -6:]) or 'none') + '\n')
        older = {'last3': view['frames'][-3:], 'all': view['frames']}.get(VARIANT['hist'], [])
        if older:
            text += f'Before your reply come the screens of the last {len(older)} s, one per second, oldest first.\n'
        # 300, from run 31 (no cap): every reply outside long sequences fit (max 189 tokens); a sequence step costs
        # ~27 tokens, so a cut sequence keeps ~10 steps, the 5 moves + pauses a turn-based game plays (TURN_MOVES).
        # Latency ~0.42 s + 4.4 ms per token: at most ~1.7 s.
        if view.get('slow'):   # D1: petty_kingdoms, glitched_15 never thought and spammed one click 30 times
            text += SLOW
            reply = self.ask(obs, 'player', event, player_prompt(slow=True), text + 'Your reply:', 300 + SLOW_THINK_TOKENS,
                             older, lead=self.context(obs, view), think=True)
            if not reply.strip():   # thought until max_tokens: play without thinking rather than not at all
                reply = self.ask(obs, 'player', event + ' (no thinking)', player_prompt(slow=True), text + 'Your reply:', 300,
                                 older, lead=self.context(obs, view))
        else:
            reply = self.ask(obs, 'player', event, player_prompt(), text + 'Your reply:', 300, older,
                             lead=self.context(obs, view))
        progress = re.search(r'^\s*Progress:\s*(.+)$', reply, re.M)
        fix = re.search(r'^\s*Note:\s*(.+)$', reply, re.M)
        decision = parse(reply, obs.info['width'], obs.info['height'])
        if VARIANT['act'] == 'keys' and (decision.get('tool') in ('click', 'move', 'drag', 'scroll') or any(
                st.get('buttons') or 'x' in st for st in (decision.get('params') or {}).get('steps') or [])):
            raise ValueError('this round is keys only: no click, move, drag, scroll, buttons or x, y')
        self.c2_outcome(obs)
        targets = decision.pop('targets', None)
        if targets and view.get('slow'):   # C2: there is time to place each named click exactly
            self.refine(obs, decision['params']['steps'], targets[:ZOOM_CLICKS])
        if (decision.get('params') or {}).get('target'):   # element test: a locate call turns the name into x, y
            decision['params'] = self.locate(obs, decision['params'])
        decision['updates'] = {
            'state': state_of(reply),
            'log': f'[{event[:60]}] ' + ' '.join(' '.join(line for line in reply.splitlines()   # these are kept apart
                                                          if not re.match(r'\s*(Progress|State|Note):', line)).split())[:200],
            'progress': progress and (progress.group(1).strip()[:40], first_number(progress.group(1))),
            'note_fix': fix and fix.group(1).strip()[:200],
            'display_box': fix and display_box(fix.group(0)),
        }
        return decision

    def refine(self, obs, steps, targets):
        """C2 (GUI-Lens, arXiv 2608.03270): v8, glitched_15: 'playbook coords were too low/right, so earlier
        clicks missed'. Each named click or drag start is looked for in an enlarged crop around it; Jeff checks a ring
        drawn at the spot. C2 check (v9: no visible gain): every other move keeps the player's spots (control arm);
        c2_outcome counts how often the screen answered a move, per arm."""
        arm = 'refined' if self.c2_moves % 2 == 0 else 'control'
        self.c2_moves += 1
        for i, name in targets:
            step = steps[i]
            x, y = step['x'], step['y']
            spot = self.pinpoint(obs, x, y, name)
            if not spot:
                self.stats['clicks kept'] += 1
                continue
            shift = round(((spot[0] - x) ** 2 + (spot[1] - y) ** 2) ** 0.5)
            self.stats['clicks refined'] += 1
            self.stats['C2 shift px'] += shift
            self.events.append((obs.elapsed_s, f'C2 {arm}: {name[:40]} {x},{y} -> {spot[0]},{spot[1]} ({shift} px)'))
            if arm == 'refined':
                for later in steps[i:i + 2]:   # the click and the release step after it
                    if (later.get('x'), later.get('y')) == (x, y):
                        later['x'], later['y'] = spot
        self.c2_open = (arm, self.preview(obs))

    @staticmethod
    def preview(obs):
        return np.asarray(Image.open(io.BytesIO(obs.image)).convert('L').resize((NOVEL_SIZE, NOVEL_SIZE)), np.float32)

    def c2_outcome(self, obs):
        """C2 check: did the screen answer the last move with named clicks? Read at the next player call."""
        if self.c2_open:
            arm, before = self.c2_open
            self.c2_open = None
            changed = (np.abs(self.preview(obs) - before) > NOVEL_PIXEL).mean() >= C2_CHANGED
            self.stats[f'C2 {arm} moves'] += 1
            self.stats[f'C2 {arm} answered'] += int(changed)

    def pinpoint(self, obs, x, y, name):
        """(x, y) in pixels of the named thing near x, y, or None. C2b: v9 Jeff said yes to 85 of 85 rings, so it
        also sees a decoy ring half a crop away: yes to the spot and no to the decoy confirms; yes to both means
        Jeff cannot tell here and the locate answer is taken alone; no to the spot keeps the player's."""
        screen = Image.open(io.BytesIO(obs.image)).convert('RGB')
        width, height = screen.size
        cw, ch = max(2, int(width * ZOOM)), max(2, int(height * ZOOM))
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

    def locate(self, obs, params):
        target = str(params.pop('target'))
        reply = self.ask(obs, 'locate', target[:60], LOCATE, f'Find: {target}\nAnswer:', 12)
        found = re.search(r'(\d+)\D+(\d+)', reply)
        if not found:
            raise ValueError(f'could not find on the screen: {target[:60]}')
        return to_pixels({**params, 'x': int(found.group(1)), 'y': int(found.group(2))},
                         obs.info['width'], obs.info['height'])

    def trigger(self, obs, condition):
        # shortcut: a plain Yes/No token; read logprobs for a tunable threshold once replays show false yeses
        reply = self.ask(obs, 'jeff', condition[:60], JEFF, 'Answer:', 1,
                         lead=self.brief(obs) + f'Condition: {condition}\n')
        return reply.strip().lower().startswith('yes')

    def write(self, obs, goal, view):
        playing = view['playing']
        text = ((f"The controller playing now, #{playing['id']}:\n```python\n{playing['code']}```\n"
                 if playing and goal.startswith('replace') else '')
                + f"Write a controller for this goal: {goal}")
        # one controller, improved step by step: in runs 20-22 module sets scored far below it
        return self.controller_code(obs, 'writer', goal[:60], text, self.context(obs, view))

    def vary(self, obs, entry, view):
        text, lead = f"Controller #{entry['id']} ({entry['desc']}):\n```python\n{entry['code']}```\n", self.context(obs, view)
        if entry.get('symptom'):   # a diagnosis found this module at fault
            text += f"What is wrong: {entry['symptom']}\n"
        old = re.search(r'^P\s*=\s*\{.*\}\s*$', entry['code'], re.M)
        if entry.get('kind') in ('perceive', 'survive', 'progress') and not old:
            return None   # a module is only ever patched through its P values
        if old and (entry.get('kind') in ('perceive', 'survive', 'progress') or not (entry.get('tries') or entry.get('symptom'))):   # first a patch of its values: a few tokens instead of a whole controller
            new = re.search(r'^\s*P\s*=\s*\{.*\}', self.ask(obs, 'variant', f"P of #{entry['id']}", WRITER, text + PATCH, 150, lead=lead), re.M)
            return new and entry['code'].replace(old.group(0), new.group(0).strip())
        return self.controller_code(obs, 'variant', f"of #{entry['id']}", text + VARY, lead)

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
        if self.slow():   # D2: a pixel controller for petty_kingdoms read the map by colour and never conquered
            text += f"Playbook of the best attempt:\n{attempts[best].get('playbook') or 'none'}\n" + DEVELOP_SLOW
            reply = self.ask(obs, 'developer', f'playbook after attempt {len(attempts)}', COACH, text,
                             800 + DEVELOP_THINK_TOKENS, frames, lead=self.brief(obs), think=True)
            return reply.strip()[:1500] or None
        text += palette(frames) + attempts[-1].get('motion', '') + DEVELOP
        return self.controller_code(obs, 'developer', f'after attempt {len(attempts)}', text,
                                    self.brief(obs), think=True, images=frames)

    def classify(self, obs, crops, names, view):
        listed = '; '.join(f'crop {i}: the {n} thing' for i, n in enumerate(names, 1))
        reply = self.ask(obs, 'classifier', f'{len(crops)} things', KINDS, f'{listed}. Your lines:',
                         8 * len(crops) + 8, crops, lead=self.brief(obs))
        named = {int(n): k.lower() for n, k in re.findall(r'(\d+)\s*[:.)]\s*(self|enemy|hazard|pickup|shot|other)',
                                                          reply, re.I)}
        return [named.get(i, 'other') for i in range(1, len(crops) + 1)]

    def check(self, obs, view):
        playing = view['playing']
        if not playing:
            return None
        read = ', '.join(f'{v:g}' for _, v in playing['readings'][-5:]) or 'none yet'
        text = (f"Controller #{playing['id']} ({playing['desc']}) has played for {playing['seconds']:.0f} s. "
                f"Numbers read so far: {read}. Measured on screen: {view['signals']}\n"
                f"```python\n{playing['code']}```")
        reply = self.ask(obs, 'checker', f"#{playing['id']}", CHECKER, text, 120, view['frames'][-6:-1],
                         lead=self.context(obs, view))
        verdict = re.search(r'Verdict:\s*(KEEP|REPLACE)', reply)
        reason = re.search(r'^\s*Reason:\s*(.+)$', reply, re.M)
        progress = re.search(r'^\s*Progress:\s*(.+)$', reply, re.M)
        return {'verdict': verdict.group(1) if verdict else 'KEEP', 'reason': reason.group(1).strip() if reason else '',
                'reading': first_number(progress.group(1)) if progress else None,
                'dead': bool(re.search(r'Dead:\s*yes', reply, re.I)), 'state': state_of(reply)}

    def plan(self, obs, view):
        done = [g['goal'] for g in view['plan'] if g['done']]
        reply = self.ask(obs, 'planner', 'plan', PLANNER, ('Already reached: ' + '; '.join(done) + '\n' if done else '')
                         + 'Your plan:', 300, lead=self.context(obs, view))
        plan = []
        for line in reply.splitlines():
            found = re.match(r'\s*\d+[.)]\s*(.+?)\s*(?:\|\s*check:\s*(.+))?$', line)
            if found:
                plan.append({'goal': found.group(1).strip()[:150], 'check': (found.group(2) or '').strip()[:150]})
        return {'plan': plan[:5]} if plan else None

    def check_plan(self, obs, view):
        reply = self.ask(obs, 'checker', 'plan', PLAN_CHECK, self.plan_text(view), 40, view['frames'][-4:-1],
                         lead=self.brief(obs))
        found = re.search(r'Done:\s*(.*)', reply)
        return {'done': [int(n) for n in re.findall(r'\d+', found.group(1))] if found else []}

    def analyse(self, obs, task, view):
        width, height = obs.info['width'], obs.info['height']
        if task == 'note':
            revise = view['note'] is not None
            # revised in play, from its last seconds: the metric is read from the running game (run 35: the
            # first note's guesses were copied unchanged), not derived from the brief and a menu
            reply = self.ask(obs, 'analyst', 'note revised' if revise else 'note', REVISE if revise else NOTE,
                             'Your note so far:\n' + self.note_text(view) if revise else 'Your note:', 250,
                             view['frames'][-6:-1] if revise else (), lead=self.brief(obs))
            return {'note': reply.strip(), 'display_box': display_box(reply), 'metrics': metrics_of(reply)}
        if task == 'probe':
            reply = self.ask(obs, 'analyst', 'control check', PROBE + '\n\n' + TOOLS,
                             'Game note:\n' + self.note_text(view), 300, lead=self.brief(obs))
            return {'probe': parse_probe(reply, width, height)}
        if task == 'verify':
            metric = view['metric']
            read = ', '.join(f'{t:.0f} s: {p}' for t, p in view['progress'][-8:]) or 'none'
            reply = self.ask(obs, 'analyst', 'verify metric', VERIFY,
                             f"Assumed metric: {metric['metric']} (direction {metric['direction']})\n"
                             f"Prediction: {metric['prediction']}\nNumbers read so far: {read}", 30, view['frames'][-6:-1],
                             lead=self.brief(obs))
            return {'holds': bool(re.search(r'Holds:\s*yes', reply, re.I))}
        if task == 'lesson':
            reply = self.ask(obs, 'analyst', 'lesson', LESSON, 'Your reply:', 150, view['frames'][-6:-1],
                             lead=self.context(obs, view))
            lesson = re.search(r'Lesson:\s*(.+)', reply)
            cause = (re.search(r'Cause:\s*(.+)', reply) or re.search('$', '')).group(0).lower()
            return {'lesson': (lesson.group(1) if lesson else reply).strip()[:200],
                    'cause': 'round' if 'round' in cause or 'level' in cause else 'danger' if 'hit' in cause or 'danger' in cause else
                             'progress' if 'overwhelm' in cause or 'slow' in cause else 'other'}
        return None
