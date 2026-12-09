"""AutoPILOT-style agent for the Generalist Gaming Agent competition: a Python conductor and model roles.

step() never waits for a model. It is the conductor: the only code that changes memory and the controller
library. Model roles run in threads and only return results, each tagged with the screen it was meant for:
- player   (one at a time, fast): an action, KEEP, REUSE #id, or WRITE: <goal> for the writer
- writer   (background): a controller for a goal; it starts by itself if its screen still shows,
           otherwise it goes into the library
- checker  (background, every CHECK_S while a controller plays): KEEP or REPLACE, with the number it reads.
           The conductor lets REPLACE through only if the number stayed or fell between the last two
           checks, or on a visible death; it then sends the writer a goal.
Controllers, the player-vs-controller credit (B) and the checker's REPLACE all judge by one progress signal (F52):
stages of the analyst's frozen milestone list that Jeff confirms, and the number the roles read; image signals
only tell whether play is stuck.
- analyst  (background): the game note and its revisions, the control check plan, the lesson after a game over
- jeff     (one at a time, beside the player): the player may arm an action with a condition (WHEN); Jeff looks at
           the newest screen and says yes or no, and on yes the conductor plays it. It is dropped after JEFF_S or
           on a change of situation. Conditions that pixels can decide belong in a controller instead.
           A controller may also hand Jeff up to JEFF_ASK_MAX yes/no questions (ASK = {...}): Jeff answers them in
           turn while it plays, into mem["jeff"], so control() decides with pixels and Jeff's last answers.
At most MAX_BACKGROUND background calls run at once; the player runs beside them.

Without a model, about once a second, the conductor measures image signals: new screen content against
the last NOVEL_WINDOW_S, changes in the progress display the analyst located (unless it ticks like a
clock), repeated actions. Nothing for STUCK_S makes the checker look at a running controller, or else
wakes the player. A decision counter rises with every change of situation (a controller starts, the scene
changes, a control check or a replay starts); a player reply from an older count is dropped. A play screen is one a controller played
on or the agent stayed on for PLAY_S; leaving one ends an attempt. Menus remember the actions that led off
them and the conductor replays them; a play screen that shows again restarts its best controller.
"""
import ast
import bisect
import io
import json
import math
import re
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from gga.protocol import Action

CHECK_S = 10               # while a controller plays, the checker looks at it this often
CONTROLLER_MAX_S = 0.1     # a controller call slower than this is switched off
SCENE_DIFF = 0.5           # share of pixels that must differ from ~1 s ago for a scene change
SCENE_COOLDOWN_S = 1       # frames are kept meanwhile, so a quick return still counts
SCENE_MATCH = 12           # mean abs difference of 16x16 gray thumbnails under which two screens are one scene
NOVEL_SIZE = 64            # new screen content: 64x64 gray previews, measured on the 8 videos of runs 10 and 11
NOVEL_PIXEL = 20           # a preview pixel changed if its gray value moved more than this
C2_CHANGED = 0.005         # a move counts as answered if this share of the preview changed by > NOVEL_PIXEL
CLICKS_KEPT = 8            # Z4: the latest measured named clicks the player and the developer see
DEAD_AFTER = 3             # D (ARC-AGI-3 2nd place's dead signature): clicks on one color that changed nothing this often,
                           # and never anything, on this screen: further clicks on it are refused
NOVEL_SHARE = 0.005        # new if at least this share of pixels differs from every screen of the window
NOVEL_WINDOW_S = 30        # new against the screens of the last this many seconds, not the whole game
DISPLAY_DIFF = 6           # mean abs change in the progress display box that counts as the display changing
STUCK_S = 15               # no progress signal this long: wake the player
SAME_ACTIONS = 3           # the player's same input this often on a still menu: tell it
MENU_STUCK_S = 10          # the same menu scene this long despite input: the conductor tries other inputs ...
MENU_TRY_S = 1.5           # ... one every this many seconds
NOTE_KEYS_TRIED = 4        # F64 B2: at most this many unused note keys pressed per no-progress wake
SAME_LIVES = 3             # F66 1a: this many alike, short lives of one controller: written anew, not restarted
SAME_SPREAD = 0.25         # ... alike: within this share of their mean
SAME_SHORT = 0.8           # ... short: their mean below this share of the game's longest attempt
JUDGE_EVERY_S = 1.0        # F78 state judge (a test variant): at most one look this often (F80 E6: also after an input)
JUDGE_CHANGE = 0.03        # ... a 'clear screen change': this share of preview pixels moved since its last look
JUDGE_AFTER_INPUT_S = 0.6  # F80 E2/E6: an input's answer is read this long after it (v30: at once it showed nothing)
JUDGE_LOCAL = 0.25         # ... around the click or the self: this share of the screen's width and height
JUDGE_ANSWER = 0.02        # ... answered: the local change exceeds the screen's own motion there by this share
JUDGE_BOX = 0.05           # F80 E1: the progress display box changed: this share of its pixels moved
JUDGE_SMOOTH = 3           # F80 E3: verdicts summed by their p over this many looks
JUDGE_PROBATION_S = 12     # F80 E4 (logged only, E5): play named without evidence for this long would fall back
JUDGE_LOG = 80             # ... verdicts kept per game with a small picture, for the test run's review
JEFF_YES_STATE = 0.8       # F78: without a measurement for or against, a verdict this sure switches at once
RELOOK_S = 20              # F70 4: after an input in play did nothing (Jeff), named clicks are looked up this long
OUTLIER_X, OUTLIER_MIN = 5, 10   # F74 5b: a reading this many times the best and this far above it waits
OUTLIER_CONFIRM = 0.5      # ... for a second one at least this share of it
DEATH_LOOP_LIVES = 2       # F68 3: lives a controller lost before the checker judges it by its best per life
EFFECT_BIN = 60            # F66 2a: inputs aimed within the same cell of this many grid units count as one spot
EFFECT_WAIT_S = 1.5        # ... Jeff compares the spot this long after the input
EFFECT_EVERY_S = 4         # ... at most one check this often
EFFECT_NOS = 2             # ... this many checks in a row saw no change: the spot is refused for DEAD_SPOT_S
DEAD_SPOT_S = 30
RULES_CHARS = 400          # F66 1b: the screen's rule text kept for every role
OVER_RECENT_S = 30         # F64 A2: this soon after a game over a stuck menu gets help after MENU_STUCK_S / 2
KIND_AGE = 5               # a thing tracked this many calls without moving is static
COLORS = {'black': (0, 0, 0), 'white': (255, 255, 255), 'gray': (128, 128, 128), 'red': (220, 40, 40),
          'orange': (250, 150, 30), 'yellow': (240, 220, 40), 'green': (60, 190, 60), 'cyan': (40, 200, 220),
          'blue': (40, 100, 230), 'purple': (140, 60, 200), 'pink': (240, 120, 190), 'brown': (130, 80, 40)}


def color_name(rgb):
    """The nearest of a few plain color names, as a brief would say it ('avoid the orange squares')."""
    return min(COLORS, key=lambda n: sum((a - b) ** 2 for a, b in zip(rgb, COLORS[n])))
DANGER = ('hazard',)       # kinds that hurt; F44: kinds come only from the brief, which names hazard and pickup
PROBE_WAIT = 4             # decision points (200 ms) to watch after each control-check action
PROBE_PREP = 2             # decision points to wait after the move or click that sets up a situation
PROBE_EFFECT = 0.01        # a control works if it changes this much more of the screen (or of the area round
                           # the pointer) than the screen changes on its own
PROBE_BUDGET_S = 10        # the whole control check, at most: it must not eat play time
PROBE_BUSY = 0.05          # a screen changing this much on its own makes a control's effect unclear
VERIFY_S = 30              # the analyst tests the metric's prediction this long after the note names it
VERIFY_FAILS = 2           # failed tests in a row before the next metric assumption is even considered
MOVING_S = 60              # ... and only if the number read has not moved the predicted way for this long
RESTART_WAIT_S = 3         # a replayed restart gets this long to leave the start screen before the player is asked
MODE_WINDOW = 30           # idle seconds the mode is judged on, kept rolling: a game may wait at its start
MODE_MIN = 5               # idle seconds needed before the mode is named at all
MODE_STILL = 0.2           # turn-based if the screen changed in fewer than this share of idle seconds
TURN_MOVES = 3             # in a game that waits for input, at most this many moves per sequence: a wrong
                           # move there is often for good, so look again after a few (v16 glitched: 8 blind clicks)
SERVER_DOWN = re.compile(r'Connection ?refused|ConnectionRefusedError|RemoteDisconnected|Connection reset', re.I)
SERVER_RETRY_S = 2.0       # plan 31 d: while the model server does not answer, the player is asked again this often
START_MATCH = 0.03         # the start screen shows again if fewer than this share of preview pixels differ
START_LEFT = 0.10          # ... once the screen had differed from it by more than this share, so a menu that is a
                           # small overlay on the play field does not read as game over during play
HELP_S = 12                # at game start the code tries likely start inputs this long, without the model (F57:
                           # its click column takes ~10 s)
HELP_EVERY_S = 0.4         # ... one every this often, so each gets a moment to show its effect
# Package A-E (brainstorming, run 29): one switch each, so each can be turned off alone
HELP_VERIFY = True         # A: a start input counts only if play follows; a still menu after it is backed out of
LAYERS = True              # B: credit controller vs player per window of play; the clearly better one gets priority
LAYER_WINDOW_S = 30        # ... a window is filed under the layer that played most of it (F52; per attempt it decided
                           #     0 times in v22-v24: 2-min runs rarely hold 2 game overs per layer)
LAYER_MIN = 3              # ... windows per layer before choosing
LAYER_EDGE = 1.2           # ... how much better counts as clearly
# F52, the evaluator: ONE progress signal (self.gains) for every judgement of play: B layers, the best controller,
# the checker's REPLACE, the stuck signal. Its events: a stage of the analyst's milestone list
# reached, the number read rising or falling, a death where no number is read.
STAGES_MAX = 5             # milestones the analyst may list; frozen once written (InterEvolve 2610.02196: the
                           # evaluator stays fixed, so nothing it judges can ease its own grade)
STAGE_CHECK_S = 5          # Jeff asks about one unreached stage this often, in turn (F53: in order only blocked)
STAGE_CONFIRM = 2          # yes answers in a row before a stage counts (D&A 2611.03622: asked straight, models lean to yes)
STAGE_POINTS = 1.0         # a stage reached; the number's first climb from 0 counts the same (see _read)
REPEAT_W = 0.25            # a rise up to the game's best so far counts this much (EARN 2611.11565 discounts repeated
                           # progress; 0.25 is chosen, not measured)
DEATH_POINTS = -1.0        # a death where no number is read (EARN penalizes terminal failure; a number shows it itself)
MOTION = re.compile(r'\b(mov\w*|motion|animat\w*)\b', re.I)   # D&A: models reward motion as progress; no such stage
PREFETCH_S = 0.5           # C: wake the player when the sequence playing has this little left (0: when it ends)
CONSTRAINTS = True         # D: a resource two lessons name as run out becomes a constraint in the note
UNSTICK_S = 6              # E: a screen frozen this long despite inputs gets click, Enter, Space, Escape (0: off)
UNSTICK_EVERY_S = 30       # ... at most this often
REPLAY_GAP_S = 0.6         # between replayed restart actions
REPAIRS = 2                # a controller that crashes is fixed this often, then given up
SETTLE_S = 3               # after a controller starts, what shows is still the last one's doing: not its own
BEST_MIN_S = 5             # a controller must have played this long to be restarted as the best
PLAY_S = 20                # a screen the agent stays on this long is a play screen, not a menu
TICKING = 8                # a display that changed in this many of the last 10 seconds is a clock
NOTE_RECHECK_S = 20        # the analyst revises the note once at this game time
MAX_BACKGROUND = 2         # background model calls at once
JEFF_S = 10                # an armed action waits this long for its condition, then the player is asked again
JEFF_ASK_MAX = 3           # yes/no questions a controller may hand Jeff (its ASK dict); Jeff answers them in turn
JEFF_REQUIRED = True       # every controller must ask Jeff at least one question and read his answers
JEFF_READ = re.compile(r'^ASK\s*=\s*\{.*?mem\s*(\.get\(|\[)\s*["\']jeff["\']', re.M | re.S)   # ASK line + a read
# F58: Jeff answers yes or no only. v27 terraform: ASK 'what type of element is falling (water, ...)?' got True/False,
# the controller compared it with 'water' and waited all attempt. 1 of 193 v27 questions did not start like this.
YES_NO = re.compile(r'\s*(is|are|am|was|were|does|do|did|can|could|will|would|should|has|have|had|may|might|must|shall)\b',
                    re.I)


SUPPLY = re.compile(r'\b(battery|batteries|fuel|energy|health|hp|ammo|ammunition|oxygen|air|stamina|mana|lives?)\b', re.I)


def supplies_last(metrics):
    """F61: guesses that name a supply the game uses up go after the others (v38 blarglike: 'Battery' was the metric,
    so the full battery, 50, was read as the score; the screen showed Score: 2), unless more of it is the aim
    (direction higher: the energy a builder produces). Order kept otherwise."""
    return sorted(metrics, key=lambda m: bool(SUPPLY.search(m.get('metric') or '')) and m.get('direction') != 'higher')


METRIC_LINE = re.compile(r'^\s*Metric(?: \d)?:')


def with_metrics(note, metrics):
    """F62: the note's Metric lines rewritten in the order in force, first the one in force, so the player's Progress
    line reads that number (v39 blarglike: Battery was moved last, but the note still listed it first and the
    player wrote the battery as Progress). The lines go where the note's first Metric line was."""
    lines = note.split('\n')
    at = next((i for i, line in enumerate(lines) if METRIC_LINE.match(line)), len(lines))
    rest = [line for line in lines if not METRIC_LINE.match(line)]
    new = [f"Metric{'' if i == 0 else f' {i + 1}'}: {m['metric']} | direction: {m.get('direction', 'higher')}"
           + (f" | prediction: {m['prediction']}" if m.get('prediction') else '') for i, m in enumerate(metrics)]
    at = min(at, len(rest))
    return '\n'.join(rest[:at] + new + rest[at:])


def not_yes_no(ask):
    """The questions of an ASK dict (or of the ASK = {...} line in code) that are not yes/no questions."""
    if isinstance(ask, str):
        line = re.search(r'^ASK\s*=\s*(\{.*\})\s*$', ask, re.M)
        try:
            ask = ast.literal_eval(line.group(1)) if line else {}
        except (ValueError, SyntaxError):
            return []
    return [str(q) for q in (ask.values() if isinstance(ask, dict) else ()) if not YES_NO.match(str(q))]


XY = {'x', 'y', 'x2', 'y2'}
GRID = 1000                # the model's coordinates: 0-999 over the screen, in actions and controllers alike


def to_pixels(params, width, height):
    """0-999 grid coordinates -> the game's pixels, for an action's params and its sequence steps."""
    for target in [params, *params.get('steps', [])]:
        for key, size in (('x', width), ('y', height), ('x2', width), ('y2', height)):
            if target.get(key) is not None:
                target[key] = min(max(int(target[key]), 0), GRID - 1) * (size - 1) // (GRID - 1)
    return params


ARROWS = {'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'}


TRACK_CELL = 5             # objects(): one sample per 5 x 5 grid units, 200 x 200 cells
TRACK_DIFF = 60            # ... a cell differs from the background by this much (sum over R, G, B)
TRACK_ALPHA = 0.1          # ... the background follows the screen by this share a call (~2 s at 5 calls a second)
TRACK_SHIFT = 3            # ... a scrolling screen is followed up to this many cells a call
TRACK_MAX = 30             # ... the largest this many things are reported
SELF_AFTER = 3             # ... a thing that moved with the keys this many calls more often than against is "self"
KIND_BIN = 32              # ... things are classified by color, in bins of this many values per channel
STEER = {'arrowleft': (-1, 0), 'a': (-1, 0), 'keya': (-1, 0), 'arrowright': (1, 0), 'd': (1, 0), 'keyd': (1, 0),
         'arrowup': (0, -1), 'w': (0, -1), 'keyw': (0, -1), 'arrowdown': (0, 1), 's': (0, 1), 'keys': (0, 1)}


DIRECTIONS = {'left': (-1, 0), 'right': (1, 0), 'up': (0, -1), 'down': (0, 1)}
HIT_GAP = 10               # threats()/best_move(): boxes closer than this many grid units count as touching
LOOK_STEP = 0.1            # ... predicted every this many seconds
OWN_S = 0.5                # O2: a thing that appears this soon after a non-steering key, next to self, is self's own shot
OWN_GAP = 3 * HIT_GAP      # ... this close to self (grid units)
OWN_BIN = 3                # ... a color seen spawning so this often: all things of that color are own shots
TELEPORT_MIN = 3           # P4: this many moving things tracked 3+ calls lost at once, and ...
TELEPORT_SHARE = 0.7       # ... this share of them: the scene was reset (a death that reloads the page), not things moving
SELF_TEST_S = 5.0          # S1: in play with self unknown this long, the conductor steers left and right once
SELF_TESTS = 2             # ... at most this often a game
SELF_TEST_MS = 300         # ... each press this long; steering keys twice each, other moving keys ACD_QUICK times
SELF_TEST_KEYS = 6         # ... at most this many keys from the brief
MOVE_WORDS = r'jump|jumps|fly|flap|move|moves|steer|walk|run|swim|hop|dash|climb|thrust|drive|turn|roll|step|go|navigate'
SELF_FRESH_S = 0.4         # O2: own shots only next to a self seen at most this long ago (v12, cat_out: 36 colors "own" by a stale self)
ACD_MIN = 20               # O6: calls with a key held (and without it) before its effect on a thing counts (PlaySmith)
ACD_QUICK = 5              # ... for a key S1 presses on purpose: this many calls held are enough
ACD_EFFECT = 3             # ... mean move with the key minus without, grid units a call; also the mean quantile gap (KS test)
ACD_KEEP = 120             # ... the last this many calls' moves a thing keeps for the KS test
ACD_KS = 0.25              # ... KS distance floor (PlaySmith appendix C), at family level 0.01
ACD_KS_QUICK = 0.8         # ... for a key S1 presses on purpose: this floor, no eta (v24: 5 presses need 0.87, so all 5
                           #     outside, boing's Space never found). Offline: 0.8 gives 1/500 false effects on noise
                           #     (0.5: 140/500), finds a clean jump 85%, a noisy one 40%
MENU_CHECKS = 2            # v24, rainbow: a controller the checker sees on a menu this often in a row is stopped


def ahead(o, s):
    """W1: where thing o will be in s seconds (x, y), from its velocity and acceleration."""
    return (o['x'] + o.get('vx', 0) * s + 0.5 * o.get('ax', 0) * s * s,
            o['y'] + o.get('vy', 0) * s + 0.5 * o.get('ay', 0) * s * s)


def _gap(a, ax, ay, b, bx, by):
    """Grid units between the boxes of a at (ax, ay) and b at (bx, by); <= 0 when they overlap."""
    return max(abs(ax - bx) - (a['w'] + b['w']) / 2, abs(ay - by) - (a['h'] + b['h']) / 2)


def _danger(o, mem):
    """Dangerous: enemy, hazard, shot; E2 fallback: also a tracked unknown thing while the note names dangers and no
    kind is known yet (v9, dodge_that_shit: no kinds at all, so threats() and best_move() saw nothing)."""
    return o.get('kind') in DANGER or bool(mem.get('unknown_danger') and o.get('kind') == 'unknown'
                                                and o.get('age', 0) >= 3)   # O3: "static" and "own" never count


def threats(mem, horizon=2.0):
    """W1: the dangerous things that will touch self within horizon seconds if self stays: [{**thing, "t": seconds,
    "side": left/right/above/below}], soonest first. Dangerous: enemy, hazard, shot. [] without a self."""
    me, out = mem.get('self'), []
    if not me:
        return out
    for o in (mem.get('_track') or {}).get('last') or []:
        if not _danger(o, mem):
            continue
        for k in range(int(horizon / LOOK_STEP) + 1):
            x, y = ahead(o, k * LOOK_STEP)
            if _gap(o, x, y, me, me['x'], me['y']) <= HIT_GAP:
                side = (('left' if o['x'] < me['x'] else 'right') if abs(o['x'] - me['x']) >= abs(o['y'] - me['y'])
                        else 'above' if o['y'] < me['y'] else 'below')
                out.append({**o, 't': round(k * LOOK_STEP, 1), 'side': side})
                break
    return sorted(out, key=lambda o: o['t'])


def best_move(mem, horizon=1.0):
    """W2: try each direction self was seen to move in (and staying), predict self and every dangerous thing
    horizon seconds ahead, and pick the move that keeps the most room; pickups pull a little. Never a blocked side,
    never past the area's edge. {"move": "left"/.../"stay", "keys": [key], "room": {move: closest gap}} or None
    without a self. Speeds come from what the steering keys did so far (mem["_track"]["speed"])."""
    me, tr = mem.get('self'), mem.get('_track') or {}
    if not me:
        return None
    things = [o for o in tr.get('last') or [] if _danger(o, mem) or o.get('kind') == 'pickup']
    area = mem.get('area') or [0, 0, 999, 999]
    moves = {'stay': (0, 0)}
    for name, speed in (tr.get('speed') or {}).items():
        if name not in (me.get('blocked') or []):
            dx, dy = DIRECTIONS[name]
            moves[name] = (dx * speed, dy * speed)
    room, pull = {}, {}
    for name, (vx, vy) in moves.items():
        closest, pickup = 1e9, 1e9
        for k in range(1, int(horizon / LOOK_STEP) + 1):
            s = k * LOOK_STEP
            mx, my = min(max(me['x'] + vx * s, area[0]), area[2]), min(max(me['y'] + vy * s, area[1]), area[3])
            for o in things:
                gap = _gap(o, *ahead(o, s), me, mx, my)
                if o['kind'] == 'pickup':
                    pickup = min(pickup, gap)
                else:
                    closest = min(closest, gap)
        room[name], pull[name] = round(closest, 1), pickup
    move = max(room, key=lambda n: (min(room[n], 200) - 0.1 * min(pull[n], 1000), n == 'stay'))
    key = (tr.get('dirkey') or {}).get(move)
    return {'move': move, 'keys': [key_case(key)] if key else [], 'room': room}


def ks_moved(held, free, quick=False):
    """PlaySmith appendix C: does an axis move differently with a key held? Two-sample KS distance at least
    max(ACD_KS, eta) (eta: the DKW bound at level 0.01, one pair; ACD_KS_QUICK for a key pressed on purpose) and a
    mean gap over 19 quantiles of ACD_EFFECT."""
    both = np.concatenate([held, free])
    d = np.max(np.abs(np.searchsorted(np.sort(held), both, 'right') / len(held)
                      - np.searchsorted(np.sort(free), both, 'right') / len(free)))
    eta = math.sqrt(math.log(4 / 0.01) / 2 * (1 / len(held) + 1 / len(free)))
    q = np.linspace(0.05, 0.95, 19)
    return d >= (ACD_KS_QUICK if quick else max(ACD_KS, eta)) and np.mean(np.abs(np.quantile(held, q) - np.quantile(free, q))) >= ACD_EFFECT


def key_effects(o, quick=()):
    """O6 (PlaySmith's action-conditioned displacement): {key: (dx, dy)}, how far thing o moves a call more with
    that key held than without, on the axes the KS test (ks_moved) flags, else 0; keys held and not held at least
    ACD_MIN calls each of o's last ACD_KEEP, keys in quick (S1 tests them on purpose) need only ACD_QUICK held.
    shortcut: a thing that chases self also gets one (its moves follow the keys too)"""
    moves, out = o.get('acd') or [], {}
    for k in {k for _, _, keys in moves for k in keys}:
        held = np.array([(x, y) for x, y, keys in moves if k in keys], float)
        free = np.array([(x, y) for x, y, keys in moves if k not in keys], float)
        if len(held) >= (ACD_QUICK if k in quick else ACD_MIN) and len(free) >= ACD_MIN:
            d = [round(held[:, a].mean() - free[:, a].mean(), 1) if ks_moved(held[:, a], free[:, a], k in quick) else 0.0
                 for a in (0, 1)]
            if any(d):
                out[k] = tuple(d)
    return out


def move_keys(text):
    """S1: the keys a brief names for moving the player, at most SELF_TEST_KEYS: arrows (left/right only if it says
    so) or else WASD, Space and single letters, each only from a sentence with a moving word. Keys to build, fire
    or scroll the camera ("press Q, W, E or R to build", cavebots' "Arrow keys scroll") are left out."""
    keys = []
    for sentence in re.split(r'[.;\n]', text):
        low = sentence.lower()
        if not re.search(rf'\b(?:{MOVE_WORDS})\b', low):
            continue
        if 'arrow' in low:
            keys += ['ArrowLeft', 'ArrowRight']
            if not re.search(r'left (?:and|or|/) ?right', low) or re.search(r'\b(?:up|down)\b', low):
                keys += ['ArrowUp', 'ArrowDown']
        elif 'wasd' in low:   # with arrows too, WASD only repeats them
            keys += ['a', 'd', 'w', 's']
        if re.search(r'\bspace(?:bar)?\b', low):
            keys.append('Space')
        for group in re.findall(r'\b(?i:press|key|keys|hold|use)\s+([A-Z](?:\s*(?:,|/|and|or)\s*[A-Z])*)\b', sentence):
            keys += [k.lower() for k in re.findall(r'\b[A-Z]\b', group)]   # 'press J', 'use A and D'
    return list(dict.fromkeys(keys))[:SELF_TEST_KEYS]


HURT_WORDS = r'avoid|dodge|hurt|hurts|kill|kills|damage|drain|drains|deadly|enemy|enemies|hazard|lose|dies|die'
GET_WORDS = r'collect|pick up|grab|gather|eat|heal|healing|coin|coins|reward|bonus'
STEP_GAP_MS = 400          # B6: a game that ignores presses while a step animates gets this much between presses (unsicher)


def brief_facts(description, controls):
    """B1-B6: what the competition's brief states, read once a game without the model.
    kinds: {color name: hazard|pickup} from a clause that names a color with an avoid/collect word (off_line:
    'collect blue healing squares, and avoid orange squares'); metric: the brief's 'Score is ...' sentence as one
    more metric guess; step_gap: presses made while a step animates are ignored (blarglike)."""
    text, kinds = f'{description} {controls}', {}
    for clause in re.split(r'[.;,\n]|\band\b', text):
        low = clause.lower()
        kind = ('hazard' if re.search(rf'\b(?:{HURT_WORDS})\b', low) else
                'pickup' if re.search(rf'\b(?:{GET_WORDS})\b', low) else None)
        for name in COLORS:
            if kind and re.search(rf'\b{name}\b', low):
                kinds.setdefault(name, kind)
    score = re.search(r'\bscore is (?:the )?([^.;:]+)', description, re.I)
    metric = None
    if score:
        what = score.group(1).strip()
        direction = ('survive' if re.search(r'\b(?:alive|surviv\w*|time|seconds|long)\b', what, re.I) else
                     'lower' if re.search(r'\b(?:minimi[sz]e|fewest|lowest)\b', description, re.I) else 'higher')
        metric = {'metric': what[:80], 'direction': direction,
                  'prediction': f'if you play well, then the {what[:40]} {"keeps counting" if direction == "survive" else "grows"}',
                  'from': 'brief'}
    gap = bool(re.search(r'ignor\w*.{0,60}(?:animat|still mov|step)|(?:animat|step).{0,60}ignor', text, re.I))
    return {'kinds': kinds, 'metric': metric, 'step_gap': gap}


def key_case(key):
    """'arrowleft' -> 'ArrowLeft', 'keya' -> 'a': the steering keys are kept in lower case."""
    return ('Arrow' + key[5:].title()) if key.startswith('arrow') else key[3:] if key.startswith('key') and len(key) == 4 else key


def objects(frame, mem):
    """The things that move on the screen, for controllers: a list of {"x", "y", "w", "h", "vx", "vy", "color",
    "age", "kind"} on the 0-999 grid, velocity in grid units per second, color [r, g, b], age = calls tracked.
    kind: "self" (moved with the steering keys, mem["_track"]["keys"]), else what the brief names its color (mem["brief_kinds"])
    (hazard, pickup), else "unknown". Things are what differs from a background that follows
    the screen slowly (one standing still fades into it in a few seconds); a scrolling screen is followed first.
    Also sets mem["self"] (the last self seen, with "blocked": steered directions it did not move in) and
    mem["area"] (x0, y0, x1, y1 where things moved so far). State lives in mem["_track"]; time from mem["now"].
    shortcut: where a thing stood at the first call shows as a still ghost for ~2 s; filter by age or speed if needed"""
    tr, now = mem.setdefault('_track', {}), mem.get('now', 0.0)
    if tr.get('t') == now and 'last' in tr:
        mem['self'], mem['area'] = tr.get('self'), tr.get('area')
        return tr['last']   # asked twice in one call
    c = TRACK_CELL
    small = frame[c // 2::c, c // 2::c].astype(np.float32)
    bg, prev = tr.get('bg'), tr.get('prev')
    dt = now - tr['t'] if 't' in tr and now > tr['t'] else 0.2
    tr['t'], tr['prev'] = now, small
    if bg is None or bg.shape != small.shape:
        tr['bg'], tr['objs'], tr['last'] = small.copy(), [], []
        return []
    fg = np.abs(small - bg).sum(2) > TRACK_DIFF
    if fg.mean() > 0.3:   # much changed: a scrolling screen? follow the shift that matches the last screen best
        k, a, b = TRACK_SHIFT, small.sum(2), prev.sum(2)   # every cell: pixel art aliases on a coarser grid
        cost = {(dy, dx): np.abs(a[k:-k, k:-k] - b[k + dy:b.shape[0] - k + dy, k + dx:b.shape[1] - k + dx]).mean()
                + 0.01 * (abs(dy) + abs(dx)) for dy in range(-k, k + 1) for dx in range(-k, k + 1)}
        dy, dx = min(cost, key=cost.get)
        if (dy, dx) != (0, 0) and cost[(dy, dx)] < 0.7 * cost[(0, 0)]:
            bg = np.roll(bg, (-dy, -dx), axis=(0, 1))
            for axis, d in ((0, dy), (1, dx)):   # the strip that scrolled in: no background known yet, take it as is
                strip = (slice(None),) * axis + (slice(-d, None) if d > 0 else slice(None, -d),)
                if d:
                    bg[strip] = small[strip]
            fg = np.abs(small - bg).sum(2) > TRACK_DIFF
    tr['bg'] = bg + TRACK_ALPHA * (small - bg)
    if fg.mean() > 0.5:   # a new screen, not things moving: start over
        tr['bg'], tr['objs'], tr['last'], tr['reset_t'] = small.copy(), [], [], now   # O5: also a reload after a death
        return []
    label = np.where(fg, np.arange(1, fg.size + 1).reshape(fg.shape), 0)
    for _ in range(40):   # connected cells share the largest label (4-neighbours)
        grown = label.copy()
        grown[1:] = np.maximum(grown[1:], label[:-1])
        grown[:-1] = np.maximum(grown[:-1], label[1:])
        grown[:, 1:] = np.maximum(grown[:, 1:], label[:, :-1])
        grown[:, :-1] = np.maximum(grown[:, :-1], label[:, 1:])
        grown *= fg
        if np.array_equal(grown, label):
            break
        label = grown
    ys, xs = np.nonzero(label)
    ids, inv, size = np.unique(label[ys, xs], return_inverse=True, return_counts=True)
    found = []
    for i in np.argsort(-size)[:TRACK_MAX]:
        if size[i] < 2:
            break
        at = inv == i
        y, x = ys[at], xs[at]
        found.append({'x': round(float(x.mean()) * c + c // 2), 'y': round(float(y.mean()) * c + c // 2),
                      'w': int(x.max() - x.min() + 1) * c, 'h': int(y.max() - y.min() + 1) * c,
                      'color': [int(v) for v in np.median(small[y, x], 0)], 'vx': 0.0, 'vy': 0.0, 'age': 1})   # median: edges blur
    pairs = sorted((abs(o['x'] - p['x']) + abs(o['y'] - p['y']), i, j)
                   for i, o in enumerate(found) for j, p in enumerate(tr['objs'])
                   if sum(abs(u - v) for u, v in zip(o['color'], p['color'])) < 90)
    used, taken = set(), set()
    for dist, i, j in pairs:   # greedy: nearest same-colored thing of the last call, at most 1500 units a second away
        if i in used or j in taken or dist > max(60.0, 1500 * dt):
            continue
        used.add(i), taken.add(j)
        o, p = found[i], tr['objs'][j]
        o['vx'] = round(0.5 * (o['x'] - p['x']) / dt + 0.5 * p['vx'], 1)
        o['vy'] = round(0.5 * (o['y'] - p['y']) / dt + 0.5 * p['vy'], 1)
        o['ax'] = round(0.5 * (o['vx'] - p['vx']) / dt + 0.5 * p.get('ax', 0.0), 1) if p['age'] > 1 else 0.0
        o['ay'] = round(0.5 * (o['vy'] - p['vy']) / dt + 0.5 * p.get('ay', 0.0), 1) if p['age'] > 1 else 0.0
        o['age'], o['px'], o['py'], o['steered'] = p['age'] + 1, p['x'], p['y'], p.get('steered', 0)
        for k in ('acd', 'own', 'roamed', 'was_self'):
            if k in p:
                o[k] = p[k]
    known = [j for j, p in enumerate(tr['objs']) if p['age'] >= 3 and p.get('roamed')]   # moving things only
    lost = [j for j in known if j not in taken]
    if len(lost) >= TELEPORT_MIN and len(lost) >= TELEPORT_SHARE * len(known):
        tr['reset_t'] = now   # P4, dodge_that_shit: a death reloads the page and every sprite jumps to its start at once
    keys = set(tr.get('keys', ()))
    steer = [STEER[k] for k in keys if k in STEER]
    ex, ey = sum(d[0] for d in steer), sum(d[1] for d in steer)
    pressed = keys - set(STEER) - tr.get('prev_keys', set())
    tr['prev_keys'] = keys
    if pressed:   # O2: a key that does not steer may fire: what appears at self soon after is its shot. P3, v12:
        tr['fire_t'], tr['fire_keys'] = now, sorted(pressed)   # only when pressed, not every call it is held
    me_last = tr.get('self') if now - tr.get('self_t', -9) <= SELF_FRESH_S else None   # P3: not a self seen long ago
    own_bins, brief = tr.setdefault('own_bins', Counter()), mem.get('brief_kinds', {})
    for o in found:
        moved = o['_moved'] = (o['x'] - o.pop('px', o['x']), o['y'] - o.pop('py', o['y']))
        b = tuple(v // KIND_BIN for v in o['color'])
        if o['age'] > 1:
            o['roamed'] = o.get('roamed') or abs(moved[0]) + abs(moved[1]) > 2
            acd = o.setdefault('acd', [])   # O6: (move x, y, keys held) a call, the last ACD_KEEP
            acd.append((moved[0], moved[1], frozenset(keys)))
            del acd[:-ACD_KEEP]
            if ex or ey:   # with the keys or against them, on the steered axes
                agree = [np.sign(m) == np.sign(e) and abs(m) > 2 for m, e in zip(moved, (ex, ey)) if e]
                against = any(np.sign(m) == -np.sign(e) and abs(m) > 2 for m, e in zip(moved, (ex, ey)) if e)
                # O3 permanence: self standing at a wall stays self; only moving against the keys counts against it
                o['steered'] = o.get('steered', 0) + (1 if all(agree) else 0 if o.get('was_self') and not against else -1)
        elif (me_last and now - tr.get('fire_t', -9) <= OWN_S and b != tuple(v // KIND_BIN for v in me_last['color'])
              and _gap(o, o['x'], o['y'], me_last, me_last['x'], me_last['y']) <= OWN_GAP):
            o['own'] = True
            own_bins[b] += 1
        # O2/O3: own shots never count as dangers; a thing that never moved in KIND_AGE calls is static, not unknown
        # F44: kinds only from the brief (B1); the VLM classifier and E2 (kinds from touches) never got reliable
        o['kind'] = ('own' if o.get('own') or own_bins[b] >= OWN_BIN else brief.get(color_name(o['color']))
                     or ('static' if o['age'] >= KIND_AGE and not o.get('roamed') else 'unknown'))
        area = tr.get('area') or [o['x'], o['y'], o['x'], o['y']]
        tr['area'] = [min(area[0], o['x']), min(area[1], o['y']), max(area[2], o['x']), max(area[3], o['y'])]
    quick = tr.get('quick_keys', ())
    # self: steered with the keys (or self before and not steered against: permanence), else the thing a key moves
    # (O6, any key, not only arrows/WASD); one self only (uniqueness), the strongest evidence wins
    effects = {id(o): key_effects(o, quick) for o in found if o['kind'] != 'own'}
    rank = {id(o): ((2, o.get('steered', 0)) if o.get('steered', 0) >= SELF_AFTER or (o.get('was_self') and o.get('steered', 0) > 0)
                    else (1, max(abs(dx) + abs(dy) for dx, dy in effects[id(o)].values())) if effects[id(o)]
                    else None) for o in found if o['kind'] != 'own'}
    me = max((o for o in found if rank.get(id(o))), key=lambda o: rank[id(o)], default=None)
    if me:
        moved = me['_moved']
        me['kind'], me['was_self'] = 'self', True
        me['blocked'] = [name for name, (dx, dy) in DIRECTIONS.items()
                         if (dx and np.sign(ex) == dx and abs(moved[0]) <= 2) or (dy and np.sign(ey) == dy and abs(moved[1]) <= 2)]
        tr['self'], tr['self_t'], tr['effects'] = me, now, effects[id(me)]
        for name, (dx, dy) in DIRECTIONS.items():
            if (dx and np.sign(ex) == dx) or (dy and np.sign(ey) == dy):
                speed = abs(moved[0] if dx else moved[1]) / dt
                if speed > 0:   # blocked moves say nothing about speed
                    old = tr.setdefault('speed', {}).get(name)
                    tr['speed'][name] = round(speed if old is None else 0.5 * old + 0.5 * speed, 1)
                tr.setdefault('dirkey', {})[name] = next((k for k in keys if STEER.get(k) == (dx, dy)), None)
    for o in found:
        del o['_moved']
    tr['objs'] = tr['last'] = found
    mem['self'], mem['area'] = tr.get('self'), tr.get('area')
    return found


START_WORDS = r'(?:start|play|begin|restart|continue)'
# F57 (Playwright, v26): rainbow's PLAY NOW spans grid y 619-665, petty's Start 408-442; the old column (300, 400, ...,
# 800, 100 apart) missed both. Every 25 grid units, below the usual title first (titles sat at 277-390), then above.
START_YS = list(range(400, 851, 25)) + list(range(375, 249, -25))


def start_candidates(controls, width, height):
    """Likely inputs that start a game: keys the controls name for starting, then Space and Enter, then clicks
    down the middle of the screen, where play buttons usually are."""
    keys = []
    # B3: quoted keys too (blarglike: "press 'R' to restart")
    for m in re.finditer(r'\b(space(?:bar)?|enter|return|[a-z0-9])\b[\'"]?(?:\s+key)?\s*(?:to|=|:|-)\s*' + START_WORDS, controls, re.I):
        word = m.group(1).lower()
        keys.append('Space' if word.startswith('space') else 'Enter' if word in ('enter', 'return') else word)
    keys = list(dict.fromkeys(keys + ['Space', 'Enter']))
    clicks = [to_pixels({'x': 500, 'y': y}, width, height) for y in START_YS]
    return ([Action('press_key', {'key': k, 'hold_ms': 100}) for k in keys]
            + [Action('click', c) for c in clicks])


def held_as_sequence(choice, stats=None):
    """F74 1 (v43 asteroid: 4 controllers stopped on "hold_keys has no parameter 'buttons'"): a hold_keys with mouse
    buttons or a position becomes the sequence it means, held then released (a sequence's last step stays held, as
    qwen.commands knows). Returns the params; choice['tool'] is changed in place. Other actions pass unchanged."""
    params = choice.get('params') or {}
    if choice.get('tool') != 'hold_keys' or not ({'buttons', 'x', 'y'} & set(params)):
        return params
    step = {'keys': list(params.get('keys') or []), 'buttons': list(params.get('buttons') or []),
            'duration_ms': params.get('duration_ms') or 100,
            **{k: params[k] for k in ('x', 'y') if k in params}}
    named = [str(b) for b in step['buttons']]   # 'left', 'MouseLeft', 'rmb' ... are buttons; anything else a key
    step['buttons'] = ['right' if re.search(r'right|rmb|2$', b, re.I) else 'middle' if re.search(r'middle', b, re.I)
                       else 'left' for b in named if re.search(r'left|right|middle|mouse|lmb|rmb|click|^[12]$', b, re.I)]
    step['keys'] += [b for b in named if not re.search(r'left|right|middle|mouse|lmb|rmb|click|^[12]$', b, re.I)]
    choice['tool'] = 'sequence'
    if stats is not None:
        stats['controller actions repaired'] += 1
    return {'steps': [step, {'keys': [], 'buttons': [], 'duration_ms': 50}]}


def unshadow(code, helpers):
    """F68 2 (v42: 'threats = threats(mem, horizon=1.5)' crashed 2 controllers with UnboundLocalError): a local
    variable in a function that takes a helper's name is renamed name_, so the helper stays callable there.
    F72 (review tests): scope by scope. A parameter with a helper's name is a plain local and keeps its name (the
    rename broke 'def dodge(threats): threats = [...]' with UnboundLocalError), a nested function is renamed in its own
    pass, and it shares a renamed name of the enclosing function unless it binds the name itself."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code   # exec reports it as before
    scopes = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
    changed = False

    def own(node):
        """The nodes of this function's own scope; nested functions and classes are left to their own pass."""
        for child in ast.iter_child_nodes(node):
            yield child
            if not isinstance(child, scopes + (ast.ClassDef,)):
                yield from own(child)

    def fix(fn, inherited):
        nonlocal changed
        a = fn.args
        params = {x.arg for x in [*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg] if x}
        nodes = list(own(fn))
        stored = {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} & set(helpers)
        names = (stored | inherited) - params
        called = {id(c.func) for c in nodes if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}
        for n in nodes:
            if isinstance(n, ast.Name) and n.id in names and id(n) not in called:
                n.id, changed = n.id + '_', True
        for n in nodes:
            if isinstance(n, scopes):
                fix(n, names)

    def top(node):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, scopes):
                fix(child, set())
            else:
                top(child)

    top(tree)
    return ast.unparse(tree) if changed else code


def pointer_spot(action):
    """F66 2a: where an input acts: the click's spot, or the last pointer spot of a sequence step that presses a
    button or key there. None for inputs without one."""
    p = action.params if action else {}
    if action is not None and action.tool == 'click' and 'x' in p:
        return p['x'], p['y']
    spot, pressed = None, False
    for st in p.get('steps') or []:
        if 'x' in st:
            spot = (st['x'], st['y'])
        if spot and (st.get('buttons') or st.get('keys')):
            pressed = True
    return spot if pressed else None


def note_keys(controls):
    """F64 B2 (review v40: cavebots' note says 'Press Q, W, E, or R to build structures', none pressed in 300 s):
    single letter and digit keys the Controls text names, not in a clause about starting, pausing or menus."""
    keys = []
    for clause in re.split(r'[.;]', controls):
        if re.search(START_WORDS + r'|reset|pause|quit|exit|menu|mute|sound|fullscreen', clause, re.I):
            continue
        for m in re.finditer(r'(?<![\w-])([A-Z0-9])(?![\w-])', clause):
            if m.group(1) in 'AI' and re.match(r'\s+[a-z]', clause[m.end():]):   # the article or the pronoun
                continue
            keys.append(m.group(1).lower())
    return list(dict.fromkeys(keys))


NOT_RESOURCES = {'the', 'a', 'an', 'my', 'its', 'his', 'time', 'lives', 'life', 'bounds', 'screen', 'control', 'it',
                 'them', 'reach', 'range', 'sight', 'view', 'place', 'line', 'track', 'order', 'luck', 'moves', 'turns'}


def resource_of(lesson):
    """D: the resource a lesson names as run out or missing ('battery reached 0', 'not enough iron'), or None."""
    for pattern in (r'(\w+)\s+(?:reached|hit|dropped to|fell to|ran down to|went to|was at)\s+(?:0|zero)\b',
                    r'\b(?:ran|run|running) out of (?:the |your )?(\w+)',
                    r'\b(?:not enough|no more|lack of|too little|out of) (?:the |your )?(\w+)',
                    r'(\w+) (?:was|is|ran|got|became) (?:empty|depleted|exhausted|used up|drained)'):
        m = re.search(pattern, lesson, re.I)
        if m and m.group(1).lower() not in NOT_RESOURCES and not m.group(1).isdigit():
            return m.group(1).lower()
    return None


def signature(action):
    """The inputs of an action, positions to 30 px: two tries at one spot are the same move."""
    steps = action.params.get('steps') or [] if action.tool == 'sequence' else [action.params]
    return action.tool, tuple((tuple(s.get('keys') or ()), tuple(s.get('buttons') or ()), s.get('key'),
                               round((s.get('x') or 0) / 30), round((s.get('y') or 0) / 30))
                              for s in steps if action.tool != 'sequence' or s.get('keys') or s.get('buttons'))


def click_bins(action, image):
    """D: {color bin (KIND_BIN): color name} under the spots an action clicks, in pixels: a click, or sequence steps
    with a button."""
    p = action.params
    spots = ([(p.get('x'), p.get('y'))] if action.tool == 'click' else
             [(s.get('x'), s.get('y')) for s in p.get('steps') or [] if s.get('buttons')] if action.tool == 'sequence' else [])
    colors = [np.median(np.asarray(image.crop((x - 2, y - 2, x + 3, y + 3))).reshape(-1, 3), 0)
              for x, y in spots if x is not None and y is not None]
    return {tuple(int(v) // KIND_BIN for v in c): color_name(c) for c in colors}


# F58, v27 terraform#2 (Playwright): 'Easy' started the game, whose play screen shows only a 'Restart' link; the
# player took it for the start and went Easy -> Restart -> menu for 60 s. A click named like this, right after a
# named click that changed the screen and with no game over seen, is refused once with the reason; asked again, it goes.
RESET_NAME = re.compile(r'\b(restart|retry|try again|reset|menu|back|quit|exit|home|give up)\b', re.I)


def preview(image):
    """The 64x64 gray preview that screen changes are measured on."""
    return np.asarray(image.convert('L').resize((NOVEL_SIZE, NOVEL_SIZE)), np.float32)


def thumb(image):
    return np.asarray(image.convert('L').resize((16, 16)), dtype=np.float32).ravel()


class Agent:
    seed = None       # learning runs: controller code started once play first shows (None in real play)
    playbook = None   # learning runs: the developer's text for a game that waits for input (D2; None in real play)
    templates = ()    # phase C: the train games' best phase-B attempts; the agent picks one in the run (none in real play)
    principles = False   # phase C: genre principles for strategy and puzzle notes (qwen.PRINCIPLES), until measured
    stages = ()       # learning runs: the milestones of the game's first attempt with any, kept for later attempts (F54 B4)

    def __init__(self):
        self.pool = ThreadPoolExecutor(1)                        # the player
        self.background = ThreadPoolExecutor(MAX_BACKGROUND)     # writer, checker, analyst
        self.jeff_pool = ThreadPoolExecutor(1)                   # Jeff, so a slow yes/no never holds up the player
        self.judge_pool = ThreadPoolExecutor(1)                  # F78: the state judge, one look at a time
        self.last_t = float('inf')
        self._reset()

    # --- the model roles: override them. Each gets a snapshot `view` (see _view) and returns a result. ---

    def think(self, obs, event, view):
        """The player. Returns a decision:
        {"tool": ..., "params": {...}}         an action, in pixels
        {"keep": True}                        the running controller plays on
        {"reuse": <library id>}               restart a stored controller
        {"write": "<goal>"}                   ask the writer for a controller; keep playing meanwhile
        {"when": "<condition>", "tool": ..., "params": {...}}   arm the action; Jeff plays it once the screen shows it
        {"controller": "<code>"} or {"probe": [(label, action or None, (x, y) pixels or None)]} too.
        Optional "updates": {"progress": (text, number or None), "state": str, "note_fix": str, "log": str}.
        state is one of menu, playing, paused, game_over, level_end, loading.
        """
        return {'tool': 'skip', 'params': {}}

    def trigger(self, obs, condition):
        """Jeff: True if the screen in obs shows `condition` now. One short call; it must answer quickly."""
        return False

    def write(self, obs, goal, view):
        """The writer: code defining control(frame, mem) -> action dict (grid coordinates) or None to hand
        back, for `goal`. frame is the screen scaled to GRID x GRID, RGB numpy. Or None."""
        return None

    def repair(self, obs, entry, view):
        """The repairer: `entry` (id, desc, code, error) with only the cause of its crash fixed, or None."""
        return None

    def check(self, obs, view):
        """The checker: {"verdict": "KEEP" | "REPLACE", "reason": str, "reading": number or None, "dead": bool,
        "state": str}, or None.
        view['frames'] holds the last seconds as jpegs, view['playing'] the running controller."""
        return None

    def pick_template(self, obs, view):
        """Phase C: the one of self.templates that plays most like this game, or None."""
        return None

    @staticmethod
    def wants_plan(note):
        """A plan helps where the next move needs thought more than speed."""
        return bool(re.search(r'Type:.*(strateg|puzzle|turn|board|card|tactic)', note or '', re.I))

    def slow(self):
        """D1: a game that waits for input, where thinking beats speed: as locked (F44); real-time until the lock
        (F50, v23/v24: the screen's guess on rainbow's menu read turn-based at 9.4 s). It also caps a sequence's moves
        and refuses repeated moves (v16 glitched_15: read as real-time from its glitch effects, moves went uncapped)."""
        return bool(self.locked)

    def _careful(self):
        """For helpers that press keys on their own (self test, unstick): as locked, before the lock by the screen
        and the note (v16 glitched: arrows slid rows; Escape opened the help)."""
        return self.locked if self.locked is not None else self._screen_slow()

    def _screen_slow(self):
        """The lock's fallback when the note has no Waits line: turn-based by the screen, or a strategy or puzzle
        note until the screen shows it runs on its own (terraform: a 'puzzle' whose pieces fall)."""
        m = self.memory
        return m['mode'] == 'turn-based' or (m['mode'] != 'real-time' and self.wants_plan(m['note']))

    def judging(self):
        """F78: whether the state judge decides the game state (qwen: VARIANT['judge']). Off here."""
        return False

    def judge_state(self, obs, before, refs, measured, view):
        """F78: the state judge's one-word verdict on obs (playing, menu, game_over, loading, unclear) and its
        probability, or None without a model. before: the jpeg of its last look; refs: {'start': jpeg, 'game over': jpeg}."""
        return None

    def effect_check(self, obs, before, x, y, name, view):
        """F66 2a: whether something at (x, y) changed between the jpeg before and this screen after an input aimed
        there (named name, or ''). True, False, or None without a model."""
        return None

    def analyse(self, obs, task, view):
        """The analyst. task 'note' -> {"note": str, "display_box": (x0, y0, x1, y1) or None};
        'probe' -> {"probe": [(label, action or None, (x, y) target in pixels or None)]};
        'lesson' -> {"lesson": str}; 'verify' -> {"holds": bool} for the current metric's prediction. Or None.
        The note result may carry "metrics": [{"metric", "direction" (higher|lower|survive), "prediction"}] and
        "stages": [str] (F52's milestones, in order; the first list a note brings is kept for the game)."""
        return None

    # --- state ---

    def _reset(self):
        self.future = None                  # shortcut: calls still running from the last game delay this one
        self.jobs = []                      # background calls: {key, role, scene, future, ...}
        self.memory = {'note': None, 'fixes': [], 'probes': [], 'lessons': [], 'log': [],
                       'display_box': None, 'signals': 'nothing yet', 'board': None, 'clicks': [],
                       'world': None,   # A: the slow player's world model, carried from move to move
                       'stages': []}    # F52: the analyst's milestones [{text, t reached or None}], frozen once set
        self.library = []
        self.last_frames = deque(maxlen=12)   # (game time, jpeg), one a second
        self.attempts = []                    # durations of ended attempts
        self.deaths = []                      # ... of those that ended in a death, not a round's end
        self.controller = self.entry = None
        self.probes, self.queue, self.queue_t = [], [], 0
        self.wake = 'new game'
        self.writing = None                   # the writer's current goal
        self.notes_due, self.notes_done, self.probed = [], set(), False
        self.events = []                      # (game time, event) log, for debugging
        self.scenes = deque()
        self.scene_t = -SCENE_COOLDOWN_S
        self.scene_thumbs, self.scene_id, self.scene_actions, self.exits = [], None, [], {}
        self.play_scenes, self.scene_entered_t = set(), 0.0
        self.display_ticks, self.ticking = deque(maxlen=10), False
        self.signal_t, self.recent_thumbs, self.box = -1, deque(), None
        self.novel_t = self.display_t = self.stuck_t = self.attempt_t = 0.0
        self.recent = deque(maxlen=10)        # the player's last actions, as (tool, key) patterns
        self.same = (None, None, 0)           # the player's last input (rounded), its screen, how often in a row
        self.stuck_menu = None                # C1: since when this menu scene shows despite input
        self.recent_cells, self.effect_due, self.effect_t = [], None, -float('inf')   # F66 2a: effect checks
        self.effect_nos, self.dead_spots = {}, {}
        # F72 (review tests): one Agent plays every game and _reset starts each; a relook window opened late in one
        # game (t up to ~300 s) would otherwise stay open for most of the next, whose clock starts at 0
        self.relook_until = 0.0
        self.life_log = []                    # F77: one entry per ended life, see diagnostics()
        # F78 state judge: its state, a verdict waiting for a second one, its job, its last look, reference pictures
        self.judged, self.judge_pending, self.judge_job, self.judge_seen = None, None, None, None
        self.start_ref = self.over_ref = None   # jpegs: the very first screen, the last confirmed game over
        self.judge_log = []                     # (t, verdict, p, measured, new state, small jpeg) for the review
        self.judge_inputs, self.judge_quiet = [], []   # F80 E2: inputs to read the answer of; own motion without input
        self.judge_recent, self.judge_box = [], []     # F80 E3: last verdicts with p; E1: the display box's last two looks
        self.probation = None                   # F80 E4: since when play was named without evidence (logged only)
        self.move_times, self.move_preview = [], None   # F77 3: when the player decided, the screen then
        self.outlier = None                   # F74 5b: a reading far above the best, waiting for a second one
        self.track_mem = {'_track': {}}       # objects() every step, shared with controllers
        self.facts = None                     # B1-B6: brief_facts() of this game, read at its first step
        self.template, self.picked = None, False   # phase C: the template the agent picked for this game
        self.last_move = None                 # Z4: the last player move in a thinking game, to measure and compare
        self.dead = {}                        # D: (screen, color bin) -> [clicks that changed nothing, that changed it]
        self.moving, self.held, self.warned_danger = [], set(), False
        self.key_plan = []                    # P2: (from, to, keys) of the input playing, game time
        self.screen_size = None               # R1: the screenshot's size in pixels
        self.self_tests, self.self_test_t = 0, 0.0   # S1: steering wiggles done; when the last one began
        self.c2_moves, self.c2_open = 0, None  # C2 check in qwen.refine: move count, (arm, preview) awaiting its answer
        self.cut_thoughts = 0                 # qwen.think: slow thoughts cut at max_tokens in a row (THINK_CUTS)
        self.cuts_in_row = 0                  # ... cut, whether or not the carried thought gave a command (F68 4)
        self.restart_t, self.restart_delays = None, []
        self.over_times = []                  # when attempts ended
        self.stops = []                       # (game time, status, reason) whenever a controller stopped
        self.resume_t = None                  # a game over waiting for play to resume, to time the restart
        self.verdicts, self.stats = Counter(), Counter()
        self.first_scene_t = self.first_play_delay = None
        self.epoch = self.hard_epoch = 0      # the decision counter; its last rise not caused by a game over
        self.probe_keys, self.used_keys = [], Counter()   # keys the control check tried / keys played outside it
        self.pending_probes, self.probe_t0 = [], 0.0
        self.probe_results = {}               # control label -> [(situation, screen share, share round the pointer)]
        self.memory.update(metrics=[], metric_i=0, mode=None, states=[])
        self.verify_t, self.over_seen, self.was_playing = None, False, False
        self.last_named, self.reset_warned = None, None   # F58: the last named click and its screen; a reset refused once
        self.ever_played = False              # the game was seen playing at least once
        self.idle_moves = deque(maxlen=MODE_WINDOW)   # per idle second: did the screen change on its own?
        self.seen_real_time = False                   # once real-time, turn-based again only after a whole still window
        # F44: thinking game or not, locked at the first note revision (its Waits line, else the screen's mode then);
        # before that slow() reads mode and note. v19-v21: mode flips swung captain 3100 <-> 100
        self.locked, self.lock_retry, self.menu_checks = None, False, 0
        self.prev_small = self.start_small = None     # last second's preview; the very first screen's
        self.left_start = self.on_start = self.restart_pending = False
        self.helper, self.helper_t, self.left_start_t = None, 0.0, None   # the start helper; when play first showed
        self.helper_exit, self.helper_last = False, None   # the start exit is the helper's guess; its last input
        self.help_until, self.help_back, self.left_at, self.help_prev = HELP_S, None, None, None   # A
        self.layers, self.prefer, self.att_steps = {'controller': [], 'player': []}, None, Counter()   # B
        self.read_in_play = False             # F52: a number was read in play this game: a death then shows in it
        self.memory['constraints'], self.resources = [], Counter()   # D
        self.still_small, self.still_t, self.unstick_t, self.unstick_pending = None, 0.0, -UNSTICK_EVERY_S, False   # E
        self.start_actions, self.start_exit = [], []   # actions taken on the first screen / the ones that left it
        self.verify_fails = 0
        self.down_since = self.retry_t = None   # plan 31 d: when the model server stopped answering; next ask
        self.memory['numbers'] = []                    # (game time, number) read for the current metric, by anyone
        self.last_input_t, self.program_left = -1.0, 0.0
        self.armed = None                     # {when, action, until, epoch, jeff: future}: an action Jeff watches for
        self.sense = None                     # {entry, name, t, future}: Jeff's current answer for a controller's ASK
        self.seeded = False                   # the seed controller was started this game
        self.gains = []                       # F52: (from, to, points, what): the one progress signal, see gain_between
        self.record = self.last_read = None   # the best sign-adjusted play number so far (EARN's frontier); the last
                                              # play number read: (attempt, value, time)
        self.stage_job, self.stage_check_t, self.stage_last = None, -STAGE_CHECK_S, -1
        self.stage_yes, self.stage_first = {}, {}   # per stage index: yes in a row, the time of the first of them
        self.progress_t = 0.0                 # the latest progress event, for the stuck signal
        self.window_t = 0.0                   # B: the current window of play began
        if self.stages:   # F54 B4: later attempts of a learning run are judged by the same milestones (InterEvolve)
            self.memory['stages'] = [{'text': s, 't': None} for s in self.stages]
            self.stats['stages carried'] = 1
            self.events.append((0.0, 'evaluator stages carried over (frozen): ' + ' ; '.join(self.stages)))

    def _view(self, t, **extra):
        """A snapshot for a model role: copies, so threads never see memory change under them."""
        m = self.memory
        e = self.entry
        return {'note': m['note'], 'fixes': list(m['fixes']), 'probes': list(m['probes']),
                'lessons': list(m['lessons']), 'rules': m.get('rules'), 'numbers': list(m['numbers'][-10:]), 'log': list(m['log']),
                'signals': m['signals'], 'library': self.library_text(t), 'writing': self.writing,
                'playing': e and {'id': e['id'], 'desc': e['desc'], 'code': e['code'],
                                  'seconds': t - self.controller_start, 'readings': list(e['readings'])},
                'frames': [jpeg for _, jpeg in self.last_frames],
                'mode': m['mode'],
                'metric': self.metric(), 'constraints': list(m['constraints']), 'prefer': self.prefer,
                'stages': [dict(s) for s in m['stages']],
                'board': m['board'], 'clicks': list(m['clicks']), 'world': m['world'],
                'relook': getattr(self, 'relook_until', 0) > t, 'judged': self.judged if self.judging() else None,
                'slow': self.slow(), 'menu': self._menu_now(), 'said menu': self._said_menu(), 'playbook': self.playbook, 'template': self.template,
                'principles': self.principles,
                'display box': m.get('display_box'),   # plan 31 a
                'lives': [round(length, 1) for at, length in zip(self.over_times, self.attempts)   # plan 31 b
                          if e and at >= e.get('made', 0.0)],
                **extra}

    def library_text(self, t):
        lines = []
        for e in self.library:
            if e['status'] == 'part':
                continue   # shown through its set
            if e['status'] in ('ok', 'running', 'stored') or e['status'].startswith('worse'):
                read = e['readings']
                lines.append(f"#{e['id']} [screen {e['scene']}] {e['desc']}: played {self.runtime(e, t):.0f} s, "
                             f"progress {self.gain(e):+.2f} points/min"
                             + (f" (number read {read[0][1]:g} -> {read[-1][1]:g})" if len(read) > 1 else '')
                             + f", {e['status']}")
            else:
                lines.append(f"#{e['id']} {e['desc']}: FAILED ({e['status']}: {e['reason'][:100]})")
        return '\n'.join(lines[-12:]) or 'empty'

    # --- the conductor ---

    def step(self, obs, tools):
        try:
            return self._step(obs)
        except Exception as e:   # never raise: the harness plays skip and may start a fresh agent without memory
            self.events.append((getattr(obs, 'elapsed_s', None), f'agent error: {e!r}'))
            self.stats['agent errors'] += 1   # F81 C: counted, so a broken step shows in the numbers at once (v31)
            return Action('skip')

    def _step(self, obs):
        t = obs.elapsed_s
        if t < self.last_t:   # the clock started again: a new game
            self._reset()
        self.last_t, self._obs = t, obs   # _obs: for jobs started deep inside the conductor
        self.program_left = obs.program_left_s
        image = Image.open(io.BytesIO(obs.image)).convert('RGB')
        self.screen_size = image.size   # R1: logged per game: are model images (<= 768 px a side) shrunk at all?
        if self.facts is None:
            info = getattr(obs, 'info', None) or {}
            self.facts = brief_facts(str(info.get('description', '')), str(info.get('controls', '')))
            self.track_mem['brief_kinds'] = self.facts['kinds']
            self.events.append((t, f"brief: kinds {self.facts['kinds']}, metric {(self.facts['metric'] or {}).get('metric')}, "
                                   f"step gap {self.facts['step_gap']}"))
        self.track_mem['now'] = t   # what moves, every step: for the player's signals and controllers
        # NEAREST: no blended colors at edges; once per step: the controller reads the same (read-only) frame
        self.frame = (image, np.asarray(image.resize((GRID, GRID), Image.NEAREST)))
        self.moving = objects(self.frame[1], self.track_mem)
        if (t - self.scene_entered_t >= PLAY_S and not self.on_start) or self.was_playing:
            self.play_scenes.add(self.scene_id)   # v10/v11: without a controller the first play scene counted as a
                                                  # menu until it gave way, so the classifier never ran there
        self._dangers(t)
        self._check_scene(t, np.asarray(image), image)
        self._signals(t, image, obs.image)
        if self.judging():
            self._judge_tick(t, obs, image)
        if self.signal_t != t and self.left_start and not self.over_seen and self.start_small is not None:
            # plan 31 b (F62 off_line: Space restarted at once, the start screen showed between the 1 s signals and
            # only 2 of ~35 deaths were counted): every step looks for the start screen, not only once a second
            small = preview(image)
            if (np.abs(small - self.start_small) > NOVEL_PIXEL).mean() < START_MATCH:
                self.stats['start screen between signals'] += 1
                self._start_screen(t, small)
        if self.controller and obs.last_action.get('ok') is False:   # the game refused its last action
            error = obs.last_action.get('error')
            self._stop(t, 'refused', error, wake=f"the game refused the controller's action: {error}")

        action = None
        if (self.future and self.future.done() and self._helping(t) and not self.future.exception() and not self.judging()
                and (self.future.result().get('updates') or {}).get('state') == 'playing'):   # F78: else the judge says
            self.help_until = t   # run 5: the game ran from 0.2 s while the helper clicked on until 3.8 s, hit at 1.7 s
            self.events.append((t, 'the player sees play: the start helper stops'))
        if self.future and self.future.done() and not self._helping(t):   # the helper's turn: the reply waits
            future, self.future = self.future, None
            try:
                decision = future.result()
                self._update(decision.pop('updates', None) or {}, t, current=self.future_epoch == self.epoch,
                             seen=self.future_t)
                self.stats['player replies'] += 1
                # a reply from before a change of situation is dropped, unless it was decided on a menu that
                # still shows (a game over must not void the restart key chosen on the game-over screen)
                kept = (self.future_epoch >= self.hard_epoch and self.future_screen == self._screen() and self._on_menu())
                if self.future_epoch != self.epoch and not kept:
                    self.stats['player replies dropped'] += 1
                    self.events.append((t, f'dropped a player reply from decision #{self.future_epoch} (now #{self.epoch})'))
                else:
                    action = self._apply(decision, t, image)
            except Exception as e:   # bad model reply: tell the player on its next call
                if SERVER_DOWN.search(repr(e)):
                    self._server_down(t, e)
                else:
                    self._wake(t, f'your last reply failed: {e!r}')
            else:
                if self.down_since is not None:
                    self.stats['server down s'] += round(t - self.down_since, 1)
                    self.events.append((t, f'the model server answers again after {t - self.down_since:.0f} s'))
                    self.down_since = None
        if self.retry_t is not None and t >= self.retry_t and self.future is None:
            self.retry_t = None
            self._wake(t, 'the model server did not answer: asking again')
        self._collect(obs, t)
        if action is None and not self.left_start and t < self.help_until and not self.controller and not self.queue:
            action = self._help_start(t, obs, image)
        if self.pending_probes and not self.controller and not self.queue and not self.probes:
            self._start_probes(t)
        if action is None:
            self._self_test(t)
        probing = bool(self.probes)
        if action is None and self.probes:
            action = self._probe(t, image)
        elif action is None and self.queue and t >= self.queue_t:
            action, self.queue_t = self.queue.pop(0), t + REPLAY_GAP_S
        # as soon as play shows (run 5: the game ran from 0.2 s, the seed waited for HELP_S, hit at 1.7 s)
        if (self.seed and not self.seeded and not self.controller and (self.judged == 'playing' if self.judging()   # F78
                else self.left_start or self.ever_played or t >= HELP_S)):
            self.seeded = True
            try:
                self._start(self._new_entry(self.seed, t, goal='seed'), t)
                self.events.append((t, 'seed controller started'))
            except Exception as e:   # a seed that does not load: the agent plays as usual, the developer hears why
                self.events.append((t, f'seed controller failed to load: {e!r}'))
        if self.controller and self.entry.get('ask'):
            self._sense(obs, t)
        if self.memory['stages']:
            self._check_stage(obs, t)
        if action is None and self.controller:
            action = self._run_controller(t, image)
        if action is None and self.armed:
            action = self._watch(obs, t, image)
        action = self._menu_stuck(t, action, image)
        restarting = self.restart_pending and t - self.restart_t < RESTART_WAIT_S
        busy = (self.controller or self.probes or self.queue or obs.program_left_s > PREFETCH_S or restarting
                or self.armed)
        waiting = self.retry_t is not None   # plan 31 d: the model server is down; the next ask is at retry_t
        if not busy and self.future is None and not self.wake and not waiting:
            self._wake(t, 'ready')   # nothing is playing: ask the player for the next move
        if self.wake and self.future is None and not waiting:
            self.future = self.pool.submit(self.think, obs, self.wake, self._view(t))
            self.future_epoch, self.future_screen, self.future_t, self.wake = self.epoch, self._screen(), t, None
        self._schedule(obs, t)
        self._measure(t, action, obs, probing)
        if LAYERS:
            self._layer_window(t)
        self.track_mem['_track']['keys'] = self._steering(action, t)
        return action or Action('skip')   # skip lets running inputs play on

    def _self_test(self, t):
        """S1 (E1; the agent's own action-object binding, arXiv 2409.13886), v14: dodge's controllers waited for
        Jeff's "about to hit?" and never steered, so self was never found (0 of ~590 steps) and E2 learned nothing.
        In play, with self unknown SELF_TEST_S, the conductor presses the keys that move the player by the brief and
        the note's Controls line (move_keys), each a few times; objects() then sees which thing followed: steering
        keys by the steering test, others (Space to jump) by key_effects with ACD_QUICK calls."""
        tr = self.track_mem['_track']
        if (self.self_tests >= SELF_TESTS or self.queue or self.probes or self._menu_now() or self._careful()
                or t - max(tr.get('self_t', -1e9), self.self_test_t) < SELF_TEST_S):
            return
        note = re.findall(r'^\s*Controls:\s*(.*)$', self.memory.get('note') or '', re.M)
        keys = move_keys(str((getattr(self._obs, 'info', None) or {}).get('controls', '')) + '. ' + ' '.join(note))
        if not keys:
            return
        self.self_tests, self.self_test_t = self.self_tests + 1, t
        self.stats['S1 self tests'] += 1
        tr['quick_keys'] = {k.lower() for k in keys if k.lower() not in STEER}
        self.queue = [Action('press_key', {'key': k, 'hold_ms': SELF_TEST_MS})
                      for k in keys * 2 + [k for k in keys if k.lower() not in STEER] * (ACD_QUICK - 2)]
        self.queue_t = t
        self.events.append((t, f'self unknown: pressing {"/".join(keys)} to find it'))

    def _steering(self, action, t):
        """The keys down while the next screen comes, lower case: what objects() checks "self" against. P2, v12: the
        keys of a sequence or a held press counted at its first step only, so self was known in 0-17 of ~240 play
        steps; now each input's steps are laid out in time (the last step of a sequence stays held)."""
        if action is not None and action.tool not in ('skip', 'wait'):
            p, plan, at = action.params, [], t
            if action.tool == 'key_down':
                self.held.add(str(p.get('key', '')).lower())
            elif action.tool == 'key_up':
                self.held.discard(str(p.get('key', '')).lower())
            elif action.tool == 'press_key':
                plan.append((t, t + (p.get('hold_ms') or 100) / 1000, {str(p.get('key', '')).lower()}))
            for st in p.get('steps') or []:
                plan.append((at, at + (st.get('duration_ms') or 0) / 1000, {str(k).lower() for k in st.get('keys') or []}))
                at = plan[-1][1]
            if p.get('steps'):
                plan[-1] = (plan[-1][0], float('inf'), plan[-1][2])
            self.key_plan = plan   # shortcut: assumes a new input replaces the one still playing, unverified
        return self.held | {k for a, b, ks in self.key_plan if a < t + 0.2 and b > t for k in ks if k}

    def _dangers(self, t):
        """B1: the player hears once when things the brief says hurt move on screen; and whether unknown things
        count as dangers (the note names dangers and the brief names none)."""
        dangers = re.search(r'^\s*Dangers:\s*(.*)$', self.memory.get('note') or '', re.M | re.I)
        brief = self.track_mem.get('brief_kinds') or {}
        named = sorted({color_name(o['color']) for o in self.moving if o['age'] >= KIND_AGE
                        and brief.get(color_name(o['color'])) in DANGER})
        if named and not self.controller and self.writing is None and not self.warned_danger and not self._menu_now():
            self.warned_danger = True   # run 35, off_line: the player dodged itself, 1-2 s late, and was hit
            self._wake(t, f'things the brief says hurt move on the screen ({", ".join(named)}): ask the writer for a '
                          'controller that dodges them (WRITE); a player answering every second is too slow to dodge')
        self.track_mem['unknown_danger'] = bool(dangers and dangers.group(1).strip()[:4].lower() not in ('', 'none')
                                                and not any(k in DANGER for k in brief.values()))

    def _wake(self, t, event):
        self.events.append((t, event))
        self.wake = self.wake or event

    def _screen(self):
        return 'start' if self.on_start else self.scene_id

    def _on_menu(self):
        # P1, v12: dodge's play screen matched its start screen (on_start) all game although the player said
        # "playing" 56x: a menu all game, so no classifier, no E2, and C1 pressed Escape into the running game
        return (self.on_start and not self.was_playing) or self.scene_id not in self.play_scenes

    def _bump(self, game_over=False):
        self.epoch += 1
        if not game_over:
            self.hard_epoch = self.epoch

    @staticmethod
    def keys_of(action):
        p = action.params if action else {}
        found = [p.get('key'), *(p.get('keys') or []), *(k for st in p.get('steps') or [] for k in st.get('keys') or [])]
        return [str(k).lower() if len(str(k)) == 1 else str(k) for k in found if k]

    def _measure(self, t, action, obs, probing):
        self.stats['steps'] += 1
        play = not self._on_menu()   # B: a menu is nobody's play; an idle player in play is the player's doing
        if self.controller:
            self.stats['controller steps'] += 1
            self.att_steps['controller'] += play
        else:
            self.stats['steps without controller'] += 1
            self.att_steps['player'] += play
        if action is not None:
            self.last_input_t = t
            if self.judging():   # F80 E2: what the screen looked like at the input, and where it aimed
                image = self.frame[0]   # this step's screen (v31: 'image' was undefined here: every input was lost)
                spot = pointer_spot(action)   # pixels -> the 0-999 grid
                at = spot and (spot[0] * GRID / image.size[0], spot[1] * GRID / image.size[1])
                if not self.judge_inputs:   # F80 review 1: the oldest open input waits for its answer (by time, not count)
                    self.judge_inputs.append({'t': t, 'small': preview(image), 'at': at})
        if not probing:
            self.used_keys.update(self.keys_of(action))
        if action is None and not self.controller and not obs.program_left_s:   # nothing plays: idle
            self.stats['idle steps'] += 1
        if any(j['key'] == 'writer' for j in self.jobs):   # how much play goes on while the writer works
            self.stats['steps while writing'] += 1
            self.stats['skips while writing'] += action is None
        if self.first_scene_t is not None and self.first_play_delay is None and action is not None:
            self.first_play_delay = round(t - self.first_scene_t, 1)

    def _update(self, updates, t, current=True, seen=None):
        """Results a role reported about the game, merged here in the conductor. seen: when its screenshot was taken."""
        seen = t if seen is None else seen
        m = self.memory
        if updates.get('log'):
            m['log'] = (m['log'] + [updates['log']])[-20:]
        if updates.get('progress'):
            text, number = updates['progress']
            if number is not None:   # F54 B2: every role's numbers go to memory['numbers'], which all roles see
                self._read(seen, number, updates.get('state'), self.entry if current else None)
        self._state(t, updates.get('state'), 'player')
        if updates.get('board'):
            m['board'] = updates['board']
        if updates.get('world'):
            m['world'] = updates['world']
        if updates.get('note_fix'):
            m['fixes'].append(updates['note_fix'])
            if updates.get('display_box'):
                m['display_box'], self.box = updates['display_box'], None

    # --- background jobs ---

    def _job(self, key, role, fn, obs, *args, **info):
        """Start a background call unless one with this key still runs. The pool caps how many run at once."""
        if any(j['key'] == key for j in self.jobs):
            return False
        t = obs.elapsed_s
        future = self.background.submit(fn, obs, *args, self._view(t))
        states = self.memory['states']   # F74 3: what the screen was when the job looked at it, not when it answers
        off_play = bool(states) and states[-1][1] in ('menu', 'game_over', 'level_end')
        self.jobs.append({'key': key, 'role': role, 'scene': self.scene_id, 'future': future, 't': t,
                          'off_play': off_play, **info})
        return True

    def _schedule(self, obs, t):
        m = self.memory
        due = self.effect_due
        if due and t >= due['t']:
            self.effect_due, self.effect_t = None, t
            self._job('jeff:effect', 'jeff', self.effect_check, obs, due['before'], due['x'], due['y'], due['name'],
                      cell=due['cell'], grid=due['grid'], name=due['name'])
        if m['note'] is None and 'start' not in self.notes_done:
            self.notes_done.add('start')
            self._job('analyst:note', 'analyst', self.analyse, obs, 'note', why='start')
        if t >= NOTE_RECHECK_S and 'time' not in self.notes_done:
            self.notes_done.add('time')
            self.notes_due.append('time')
        if self.lock_retry and m['note'] is not None and not self._said_menu():
            self.lock_retry = False
            self.notes_due.append('lock')
        if self.notes_due and m['note'] is not None and self._job('analyst:note', 'analyst', self.analyse, obs, 'note',
                                                                    why=self.notes_due[0]):
            self.notes_due.pop(0)
        e = self.entry
        if e and t - self.controller_t >= CHECK_S and self._job('checker', 'checker', self.check, obs, entry=e['id']):
            self.controller_t = t
        if self.verify_t is not None and t >= self.verify_t and self.metric() and self._job(
                'analyst:verify', 'analyst', self.analyse, obs, 'verify', metric_i=m['metric_i']):
            self.verify_t = None
            self.stats['verify calls'] += 1                                  # F54 B1: the numbers it sees
            self.stats['verify numbers given'] += len(m['numbers'][-8:])

    def _collect(self, obs, t):
        for job in [j for j in self.jobs if j['future'].done()]:
            self.jobs.remove(job)
            try:
                result = job['future'].result()
            except Exception as e:
                self.events.append((t, f"{job['role']} failed: {e!r}"))
                if job['key'] == 'writer':
                    self.writing = None
                continue
            here = job['scene'] == self.scene_id
            try:
                getattr(self, '_got_' + job['key'].replace(':', '_'))(job, result, here, obs, t)
            except Exception as e:
                self.events.append((t, f"{job['role']} result failed: {e!r}"))

    def _got_writer(self, job, code, here, obs, t):
        goal, self.writing = self.writing, None
        if not code:
            return
        try:
            entry = self._new_entry(code, t, scene=job['scene'], goal=goal)
        except Exception as e:
            self._wake(t, f'the controller written for "{goal}" failed to load: {e!r}')
            return
        if here:
            self._start(entry, t)
            self.events.append((t, f"writer's #{entry['id']} for \"{goal}\" started"))
        else:   # meant for another screen: keep it for later
            entry['status'] = 'stored'
            self.events.append((t, f"writer's #{entry['id']} stored (written for screen #{job['scene']})"))

    def _got_checker(self, job, verdict, here, obs, t):
        if not verdict:
            return
        entry = next((e for e in self.library if e['id'] == job['entry']), None)
        trend = 'unknown'
        if entry is not None:
            if verdict.get('reading') is not None:
                self._read(job['t'], verdict['reading'], verdict.get('state'), entry)
            # F52: progress since this controller's last check: stages reached and the number's change
            since, entry['check_t'] = entry.get('check_t'), job['t']
            if since is not None and (self.memory['numbers'] or self.memory['stages']):
                trend = 'rising' if self.gain_between(since, job['t']) > 0 else 'flat or falling'
            # F68 3 (v42 off_line: 7 REPLACE overruled, every 7 s life rises until it ends): once this controller has
            # lost DEATH_LOOP_LIVES lives, only a reading above its earlier lives' best counts as rising
            overs = [o for o in self.over_times if o >= entry.get('made', 0.0)]
            if since is not None and len(overs) >= DEATH_LOOP_LIVES and entry['readings']:
                before = [self.sign() * v for s, v in entry['readings'] if s <= overs[-1]]
                now = [self.sign() * v for s, v in entry['readings'] if s > overs[-1]]
                if before:
                    trend = 'rising' if now and max(now) > max(before) else 'flat or falling'
        # REPLACE only if no progress came since the last check, or on a visible death
        flat = trend == 'flat or falling'
        self._state(t, verdict.get('state'), 'checker')
        # a death counts only when the state confirms the run ended; a rising number is never replaced otherwise
        dead = verdict.get('dead') and (self.judged if self.judging() else verdict.get('state')) in ('game_over', 'menu')   # F78
        kind = 'REPLACE' if verdict.get('verdict') == 'REPLACE' and (flat or dead) else 'KEEP'
        if verdict.get('verdict') == 'REPLACE' and kind == 'KEEP':
            self.verdicts['REPLACE overruled'] += 1
        self.verdicts[f'{kind} when {trend}'] += 1
        self.events.append((t, f"checker on #{job['entry']}: {kind} ({verdict.get('reason', '')[:80]})"))
        # v24, rainbow: a seed controller started on the menu stood there 2 min; menus are the player's job
        self.menu_checks = self.menu_checks + 1 if self.entry is entry and verdict.get('state') == 'menu' else 0
        if self.menu_checks >= MENU_CHECKS:
            self.menu_checks = 0
            self._stop(t, 'menu', 'stood on a menu', wake=f"controller #{entry['id']} stood on a menu for "
                       f"{MENU_CHECKS} checks and was stopped: start the game yourself")
            return
        if kind == 'REPLACE' and self.entry is entry and self.writing is None:   # F50: variants gone (0 of 7 better)
            self.writing = f"replace #{job['entry']}: {verdict.get('reason', '')}"
            self._job('writer', 'writer', self.write, obs, self.writing)

    def _got_repair(self, job, code, here, obs, t):
        old = self.library[job['entry'] - 1]
        if not code:
            return
        try:
            entry = self._new_entry(code, t, scene=job['scene'], parent=old['id'], goal=old.get('goal'))
        except Exception as e:
            self.events.append((t, f"repair of #{old['id']} failed to load: {e!r}"))
            return
        entry['repairs'] = old.get('repairs', 0) + 1
        if here and self.controller is None:
            self._start(entry, t)
            self.events.append((t, f"repaired #{old['id']} as #{entry['id']}, started"))
        else:
            entry['status'] = 'stored'
            self.events.append((t, f"repaired #{old['id']} as #{entry['id']}, stored"))

    def _got_analyst_note(self, job, result, here, obs, t):
        if not result:
            return
        self.memory['note'], self.memory['fixes'] = result['note'], []
        rules = re.search(r'^\s*Rules shown:\s*(.+)$', result['note'], re.M)
        if rules and not self.memory.get('rules') and not re.fullmatch(r'\W*none\W*', rules.group(1), re.I):
            self.memory['rules'] = rules.group(1).strip()[:RULES_CHARS]   # F66 1b: the first rules seen are kept
        self.memory['display_box'], self.box = result.get('display_box'), None
        brief = (self.facts or {}).get('metric')
        if brief:   # B2: the brief's 'Score is ...' as one more guess, after the analyst's own
            result['metrics'] = [*(result.get('metrics') or []), brief][:3]
        if result.get('metrics'):   # the metric is an assumption: the analyst tests its prediction later
            result['metrics'] = supplies_last(result['metrics'])
            old, new = (self.metric() or {}).get('metric'), result['metrics'][0]['metric']
            self.memory['metrics'], self.memory['metric_i'] = result['metrics'], 0
            self.memory['note'] = with_metrics(self.memory['note'], result['metrics'])
            if old is not None and old.strip().lower() == new.strip().lower():
                self.stats['metric kept'] += 1   # F54 A4: the same metric again keeps its numbers, frontier and tests
            else:
                self._keep_best(old)
                self.verify_t, self.memory['numbers'], self.verify_fails = t + VERIFY_S, [], 0
                self.record = self.last_read = None   # a new metric: a new frontier
                self.stats['metric reset'] += 1
        stages = [s for s in result.get('stages') or [] if not MOTION.search(s)][:STAGES_MAX]
        if stages and not self.memory['stages']:   # F52: frozen once written; no later note can change it
            self.memory['stages'] = [{'text': s, 't': None} for s in stages]
            self.events.append((t, 'evaluator stages (frozen): ' + ' ; '.join(stages)))
        self.events.append((t, f"analyst wrote the note ({job['why']})"))
        if self.templates and not self.picked:   # phase C: chosen from what this game is, not from a fixed list
            self.picked = True
            self._job('picker', 'analyst', self.pick_template, obs)
        # F74 3 (v43 off_line: a note revised on the start screen after a death said 'Waits: yes' and locked a
        # real-time game into thinking, 2.2 s a move): a note written on a menu or result screen does not lock
        if job['why'] != 'start' and self.locked is None and (self._said_menu() or job.get('off_play')):
            self.lock_retry = True   # v24, rainbow: a menu always waits; lock from the note revised once play shows
            self.events.append((t, 'thinking lock put off: a menu shows'))
        elif job['why'] != 'start' and self.locked is None:
            waits = result.get('waits')   # F44 stays: the Waits line beats the screen (animated turn-based games)
            self.locked = waits if waits is not None else self._screen_slow()
            self.stats['thinking locked'] = int(self.locked)
            self.events.append((t, f"thinking game locked: {'yes' if self.locked else 'no'} "
                                   f"({'Waits line' if waits is not None else 'no Waits line: the screen'})"))
        if job['why'] != 'start' and not self.probed:   # the game itself runs now: plan the control check
            self.probed = True
            self._job('analyst:probe', 'analyst', self.analyse, obs, 'probe')

    def _got_picker(self, job, result, here, obs, t):
        self.template = result
        self.events.append((t, f"template: {result['game'] if result else 'none fits'}"))

    def _got_analyst_probe(self, job, result, here, obs, t):
        """The control check never stops a controller: it waits until none plays (and is dropped if one starts)."""
        if result and here and len(result.get('probe', [])) > 1:
            plan = []
            for label, action, *at in result['probe']:
                act = action and Action(action['tool'], action.get('params') or {})
                plan.append({'label': label, 'action': act, 'situation': 'alone', 'prep': None})
                at = at[0] if at else None
                if act and at and act.tool not in ('click', 'move', 'drag', 'scroll'):
                    # a key may act only where the pointer is or on what is selected: try it there too, but only
                    # if alone it showed nothing (skipped in _probe otherwise)
                    xy = {'x': at[0], 'y': at[1]}
                    plan += [{'label': label, 'action': act, 'situation': 'after a move to the target',
                                     'prep': Action('move', dict(xy)), 'at': at},
                                    {'label': label, 'action': act, 'situation': 'after a click on the target',
                                     'prep': Action('click', dict(xy)), 'at': at}]
            self.probe_keys = list({p['label']: self.keys_of(p['action']) for p in plan if p['action']}.items())
            self.pending_probes = plan
            if not self.controller:
                self._start_probes(t)

    def _start_probes(self, t):
        self.probes, self.pending_probes, self.probe_t0 = self.pending_probes, [], t
        self.queue, self.memory['probes'], self.probe_results = [], [], {}
        self._bump()

    def _got_analyst_verify(self, job, result, here, obs, t):
        """Switching the metric is costly when wrong, and the test is noisy: switch only after VERIFY_FAILS failed
        tests in a row, only if the number read has not moved the predicted way for MOVING_S, and never from a
        readable number to plain survival."""
        m = self.memory
        if not result or result.get('holds') or job['metric_i'] != m['metric_i']:
            self.verify_fails = 0
            self.events.append((t, f"metric prediction {'holds' if result and result.get('holds') else 'not tested'}"))
            return
        self.verify_fails += 1
        recent = [(s, v) for s, v in m['numbers'] if s >= t - MOVING_S]
        moving = self.gain_between(t - MOVING_S, t, 'number') > 0   # F54 C4: the number's own progress events
        following = m['metrics'][m['metric_i'] + 1] if m['metric_i'] + 1 < len(m['metrics']) else None
        if self.verify_fails < VERIFY_FAILS or moving:
            self.verify_t = t + VERIFY_S
            self.events.append((t, f'metric prediction failed {self.verify_fails}x; kept'
                                   + (': the number moves the predicted way' if moving else ', tested again')))
        elif following is None:
            self.events.append((t, 'metric prediction failed; no other assumption'))
        elif following['direction'] == 'survive' and recent:
            self.events.append((t, 'metric prediction failed; kept: a number is readable, survival would drop it'))
        else:   # the next assumption takes over
            self._keep_best((self.metric() or {}).get('metric'))
            m['metric_i'] += 1
            if m.get('note'):   # F62: the one in force first in the note too, the failed ones after it
                m['note'] = with_metrics(m['note'], m['metrics'][m['metric_i']:] + m['metrics'][:m['metric_i']])
            m['numbers'], self.verify_fails, self.verify_t = [], 0, t + VERIFY_S
            self.record = self.last_read = None
            self.stats['metric switches'] += 1
            self.events.append((t, f"metric prediction failed {VERIFY_FAILS}x: now {self.metric()['metric']}"))

    def _got_analyst_lesson(self, job, result, here, obs, t):
        if result and result.get('lesson'):
            self.memory['lessons'].append(result['lesson'])
            self.events.append((t, f"lesson: {result['lesson'][:150]}"))   # F77: when each lesson came
            resource = CONSTRAINTS and resource_of(result['lesson'])
            if resource:
                self.resources[resource] += 1
                line = (f'Constraint: keep {resource} above about 30 %; refill or collect it before it runs low. '
                        f'If you need {resource} to act, collect it first.')
                if self.resources[resource] == 2 and line not in self.memory['constraints']:
                    self.memory['constraints'].append(line)
                    self.events.append((t, f'two lessons name {resource} as run out: a constraint now'))

    # --- the player's decisions ---

    def _sense(self, obs, t):
        """Jeff as the running controller's sensor: its ASK questions in turn, one call at a time, the answers in
        mem["jeff"] (True/False) and their screen's game time in mem["jeff_t"], for control() to read."""
        s, e = self.sense, self.entry
        if s and s['entry'] is e and s['future'].done():
            try:
                yes = bool(s['future'].result())
                self.controller_mem.setdefault('jeff', {})[s['name']] = yes
                self.controller_mem.setdefault('jeff_t', {})[s['name']] = s['t']
                e.setdefault('jeff_asked', Counter())[s['name']] += 1   # how often Jeff says yes to each question:
                e.setdefault('jeff_yes', Counter())[s['name']] += yes  # always or never yes means a useless question
            except Exception as err:
                self.events.append((t, f'jeff failed: {err!r}'))
        if s and not s['future'].done():
            return   # one call at a time; a stale controller's call just finishes unread
        names = list(e['ask'])
        name = names[(names.index(s['name']) + 1) % len(names)] if s and s['entry'] is e else names[0]
        self.sense = {'entry': e, 'name': name, 't': t,
                      'future': self.jeff_pool.submit(self.trigger, obs, e['ask'][name])}
        self.stats['jeff sensor calls'] += 1

    def _watch(self, obs, t, image):
        """Jeff's turn: play the armed action once Jeff sees its condition; drop it when it is stale."""
        a = self.armed
        if a['epoch'] != self.epoch or t > a['until']:
            self.armed = None
            self.stats['jeff expired'] += 1
            self._wake(t, f"the condition did not show within {JEFF_S} s: {a['when'][:80]}")
            return None
        if a.get('jeff') and a['jeff'].done():
            try:
                seen = a.pop('jeff').result()
            except Exception as e:
                seen = False
                self.events.append((t, f'jeff failed: {e!r}'))
            if seen:
                self.armed = None
                self.stats['jeff fired'] += 1
                self.events.append((t, f"jeff fired: {a['when'][:80]}"))
                return self._apply(a['action'], t, image)
        if not a.get('jeff'):   # asks about the newest screen, one call at a time
            a['jeff'] = self.jeff_pool.submit(self.trigger, obs, a['when'])
            self.stats['jeff calls'] += 1
        return None

    def _apply(self, decision, t, image):
        if decision.get('keep'):
            return None
        self.armed = None   # any new decision replaces an armed action
        if decision.get('also_write'):   # F70 A/B: the player plays and orders a controller in one reply
            source = decision.get('write_from', 'line')
            self.stats['xml writes' if source == 'xml' else 'line writes with an action'] += 1
            if self.writing is None:
                self.writing = decision['also_write']
                self._job('writer', 'writer', self.write, self._obs, self.writing)
                self.events.append((t, f"writer asked ({source}, the action plays too): {self.writing[:80]}"))
        if decision.get('from_xml'):
            self.stats['xml commands'] += 1
        if 'when' in decision:
            self._stop(t, 'ok', 'replaced by an armed action')
            self.probes, self.queue = [], []
            self.armed = {'when': decision['when'], 'action': {'tool': decision['tool'], 'params': decision.get('params') or {}},
                          'until': t + JEFF_S, 'epoch': self.epoch}
            self.stats['jeff armed'] += 1
            self.events.append((t, f"armed until it shows: {decision['when'][:80]}"))
            return None
        if 'write' in decision:
            if self.writing is None:
                self.writing = decision['write']
                self._job('writer', 'writer', self.write, self._obs, self.writing)
                self.events.append((t, f'writer asked: {self.writing[:80]}'))
            return None
        if 'probe' in decision:
            self._got_analyst_probe(None, decision, True, None, t)
            return self._probe(t, image) if self.probes else None
        if 'reuse' in decision:
            entry = next((e for e in self.library if e['id'] == decision['reuse'] and 'fn' in e), None)
            if entry is None:
                raise ValueError(f"there is no working controller #{decision['reuse']}")
            self._start(entry, t)
            return self._run_controller(t, image)
        if 'controller' in decision:
            self._start(self._new_entry(decision['controller'], t), t)
            return self._run_controller(t, image)
        self._stop(t, 'ok', 'replaced by an action')
        self.probes, self.queue = [], []
        action = Action(decision['tool'], decision.get('params') or {})
        if action.tool == 'sequence' and self.slow():
            self._cap_moves(t, action)
        if self.slow() and self._repeat(decision, action, t, image):
            return None
        if self._resets_run(decision, t, image):
            return None
        if self._dead_spot(decision, action, t, image):
            return None
        if action.tool == 'sequence' and (self.facts or {}).get('step_gap'):
            steps = action.params.get('steps') or []
            for prev, st in zip(steps, steps[1:]):   # B6: the pause after a press lasts STEP_GAP_MS
                if prev.get('keys') and not st.get('keys'):
                    st['duration_ms'] = max(st.get('duration_ms') or 0, STEP_GAP_MS)
        self.recent.append((action.tool, str(action.params.get('key') or action.params.get('keys') or '')))
        action = self._same_again(t, action, image)
        self.scene_actions.append(action)
        if self.on_start:   # what is done on the first screen leads off it: kept to restart without the player
            self.start_actions = (self.start_actions + [action])[-4:]
        return action

    def _moving_text(self):
        """What moves now, by kind, for the player: run 35 (off_line) never used that orange hurts."""
        kinds = Counter(o['kind'] for o in self.moving if o['age'] >= 3)
        tr = self.track_mem['_track']
        me, effects = tr.get('self'), tr.get('effects') or {}
        soon = threats(self.track_mem, 1.5)[:2]   # W1: what will hit, not only what is there
        fire = [k for k in tr.get('fire_keys') or [] if tr.get('own_bins')]   # O2: own shots seen after these keys
        return ((('; moving now: ' + ', '.join(f'{n} {k}' for k, n in kinds.most_common())) if kinds else '')
                + (f"; you (self) were last seen at {me['x']},{me['y']}" if me else '')
                + ''.join(f"; {k} moves you {' and '.join(w for w, v in (('right', dx), ('left', -dx), ('down', dy), ('up', -dy)) if v >= ACD_EFFECT)}"
                          for k, (dx, dy) in list(effects.items())[:3])
                + (f"; your own shots appear after {'/'.join(fire)} (harmless to you)" if fire else '')
                + ''.join(f"; a {o['kind']} hits you in {o['t']:.1f} s from {'the ' * (o['side'] in ('left', 'right'))}{o['side']} if you stay" for o in soon))

    def _same_again(self, t, action, image):
        """Run 35: on menus the player clicked the same spot 67 times (asteroid_capitalist) and for 2 min
        (cavebots), just off the button. The same input on the same menu screen SAME_ACTIONS times: tell the player
        (_menu_stuck tries other inputs itself once the screen stays the same)."""
        pattern = action.tool + re.sub(r'\d+', lambda m: str(round(int(m[0]), -1)), json.dumps(action.params, sort_keys=True))
        last, screen, n = self.same
        n = n + 1 if pattern == last and screen == self._screen() and self._menu_now() and action.tool not in ('wait', 'skip') else 1
        self.same = (pattern, self._screen(), n)
        if n == SAME_ACTIONS:
            self._wake(t, f'{action.tool} {json.dumps(action.params)[:80]} went in {n} times on this screen and '
                          'changed nothing: it does not hit what you mean. Aim at the middle of the button you mean, '
                          'or use other input (a key, Escape, another button)')
        now = preview(image) if image is not None and n >= SAME_ACTIONS and self.over_times else None
        before, self.same_preview = getattr(self, 'same_preview', None), now
        still = now is not None and before is not None and (np.abs(now - before) > NOVEL_PIXEL).mean() < C2_CHANGED
        # only after a game over (the results screens of v40); a dialogue that pages on with each Enter changes the screen
        if n > SAME_ACTIONS and still and self.over_times:
            # F64 A1 (review v40: asteroid 40x and cavebots 26x the same click after that warning): refused, the
            # conductor tries another input instead ('Feedback That Backfires', 2610.30205: a warning alone is ignored)
            self.stats['same input refused'] += 1
            return self._menu_other(t, image, f'the same {action.tool} again on this menu')
        return action

    def _menu_now(self):
        if self.judging():   # F78: the judge's state alone (before its first verdict the game is on its start screen)
            return self.judged in (None, 'menu', 'game_over')
        states = self.memory['states']
        return self._on_menu() or bool(states and states[-1][1] in ('menu', 'game_over', 'level_end'))

    def _said_menu(self):
        """The last state a role named is a menu (not the scene guess of _on_menu: a new play scene reads as one)."""
        if self.judging():   # F78
            return self.judged == 'menu'
        states = self.memory['states']
        return bool(states) and states[-1][1] == 'menu'

    def _menu_stuck(self, t, action, image):
        """C1, run 36: in cavebots' credits the player varied its clicks (y 197, 215, 332, 557) for 2 min, all off
        the OK button. Stuck is judged by the screen, as VideoGameBench does: the same menu scene for MENU_STUCK_S
        although inputs went in. Then the conductor tries Escape and the likely start inputs, one every
        MENU_TRY_S, until the scene changes. F63 (v40 asteroid): four controllers in a row sat on the results
        screen for 120 s and this stayed off because a controller ran. Now it acts under a controller too, once a
        role said menu, game_over or level_end after that controller started (an older State line may be stale)."""
        if self.controller:
            states = self.memory['states']
            menu = bool(states) and states[-1][1] != 'playing' and states[-1][0] >= self.controller_start
        else:
            menu = self._menu_now()
        if not menu:
            self.stuck_menu = None
            return action
        s = self.stuck_menu
        if s is None or s['screen'] != self._screen():
            s = self.stuck_menu = {'screen': self._screen(), 't': t, 'inputs': 0, 'tried': 0, 'last': -float('inf')}
        if action is not None and action.tool not in ('skip', 'wait'):
            s['inputs'] += 1
        # F64 A2: right after a game over the results screen is the likely menu: help after half the time
        stuck_s = MENU_STUCK_S / 2 if self.over_times and t - self.over_times[-1] < OVER_RECENT_S else MENU_STUCK_S
        if t - s['t'] < stuck_s or s['inputs'] < SAME_ACTIONS or t - s['last'] < MENU_TRY_S:
            return action
        return self._menu_other(t, image, f'menu screen unchanged {t - s["t"]:.0f} s despite input')

    def _menu_other(self, t, image, why):
        """The next input the conductor tries on a stuck menu. F64 A2 (review v40): first the inputs that left a menu
        earlier in this game (asteroid's results screen took 28 s down the column to its PLAY), then Escape and the
        likely start inputs."""
        s = self.stuck_menu
        if s is None or s['screen'] != self._screen():
            s = self.stuck_menu = {'screen': self._screen(), 't': t, 'inputs': 0, 'tried': 0, 'last': -float('inf')}
        learned = [a for exit in [*self.exits.values(), self.start_exit] for a in exit
                   if a is not None and a.tool in ('click', 'press_key')]
        tries = list({json.dumps([a.tool, a.params], sort_keys=True): a for a in learned}.values())
        tries += [Action('press_key', {'key': 'Escape', 'hold_ms': 100})] + start_candidates(
            (getattr(self._obs, 'info', None) or {}).get('controls', ''), *image.size)
        other = tries[s['tried'] % len(tries)]
        s['tried'] += 1
        s['last'] = t
        self.stats['menu stuck tries'] += 1
        self.events.append((t, f'{why}: trying {other.tool} {other.params}'))
        return other

    def _repeat(self, decision, action, t, image):
        """True if this move repeats the last one and the screen did not answer that one: refused. After 'Feedback
        That Backfires' (arXiv 2610.30205): a "do not repeat" line does not stop a model from repeating a failed move,
        and quoting the move makes it likelier, so the conductor refuses it and says so without the move (v16 glitched:
        one 8-click sequence twice). Z4: also records whether the screen answered each named click of the last move.
        D: a click on a color that changed nothing DEAD_AFTER times on this screen, and never anything, is refused too.
        shortcut: dead colors are kept per screen id, so a level that looks like the last one keeps them"""
        now, last, bins = preview(image), self.last_move, click_bins(action, image)
        changed = bool(last is not None and (np.abs(now - last["screen"]) > NOVEL_PIXEL).mean() >= C2_CHANGED)
        if last is not None and not last.get('measured'):   # measured once, however often its successors are refused
            last['measured'] = True
            for name, x, y in last['named']:
                line = f"{name} at {x} {y}: {'the screen changed' if changed else 'nothing changed'}"
                self.memory['clicks'] = (self.memory['clicks'] + [line])[-CLICKS_KEPT:]
                self.events.append((t, f'click measured: {line}'))
            for b, name in last['bins'].items():
                self.dead.setdefault((last['scene'], b), [0, 0, name])[changed] += 1
            # v20 glitched: one tile slid back and forth ~10 times, each move changing the screen: an undo, not progress
            if changed and last['before'] is not None and (np.abs(now - last['before']) > NOVEL_PIXEL).mean() < C2_CHANGED:
                self.stats['undos seen'] += 1
                self._wake(t, 'your last move undid the one before it: the screen is back where it was two moves ago')
        if last is not None and not changed and signature(action) == last['sig']:
            self.stats['repeats refused'] += 1
            self._wake(t, 'your last input changed nothing on the screen: try another input or another spot')
            return True
        dead = next((d for d in (self.dead.get((self.scene_id, b)) for b in bins) if d and d[0] >= DEAD_AFTER and not d[1]), None)
        if dead:
            self.stats['dead clicks refused'] += 1
            self._wake(t, f'clicks on {dead[2]} here changed nothing {dead[0]} times: click something of another color, '
                          'or use a key')
            return True
        self.last_move = {'sig': signature(action), 'screen': now, 'named': decision.get('named') or [], 'bins': bins,
                          'scene': self.scene_id, 'before': last and last['screen']}   # before: two moves ago
        return False

    def _resets_run(self, decision, t, image):
        """F58: True if this move clicks a Restart/Menu/Back-like name right after a named click that changed the
        screen (a start that worked), with no game over seen: refused once, with the reason; asked again, it goes."""
        names = [n for n, _, _ in decision.get('named') or []]
        if not names or image is None:
            return False
        last, now = self.last_named, preview(image)
        reset = next((n for n in names if RESET_NAME.search(n)), None)
        self.last_named = {'names': names, 'screen': now}
        if reset is None:
            self.reset_warned = None
            return False
        started = (last is not None and not any(RESET_NAME.search(n) for n in last['names'])
                   and (np.abs(now - last['screen']) > NOVEL_PIXEL).mean() >= C2_CHANGED)
        if not started or self.over_seen or self.reset_warned == reset.lower():
            self.stats['reset clicks let through'] += bool(started)
            self.reset_warned = None
            return False
        self.reset_warned = reset.lower()
        self.last_named = last   # the start click stays the reference for the next try
        self.stats['reset clicks refused'] += 1
        self._wake(t, f"not clicked: '{reset}' would end or reset the game. Your last click ({', '.join(last['names'])[:60]}) "
                      'changed the screen and no game over showed: the game has most likely started. Play it with its '
                      'controls (things may need a moment to appear). Ask again only if the game is really over.')
        return True

    def _cap_moves(self, t, action):
        """Keep the first TURN_MOVES moves (steps that hold a key or button) and the pause right after the last."""
        steps, kept, moves = action.params.get('steps') or [], [], 0
        for step in steps:
            if moves == TURN_MOVES and (step.get('keys') or step.get('buttons')):
                break
            kept.append(step)
            moves += bool(step.get('keys') or step.get('buttons'))
        if len(kept) < len(steps):
            action.params['steps'] = kept
            self.events.append((t, f'sequence cut to {TURN_MOVES} moves: the game waits for input'))

    # --- controllers and their library ---

    def _new_entry(self, code, t, scene=None, parent=None, goal=None):
        first = code.strip().splitlines()[0] if code.strip() else ''
        entry = {'id': len(self.library) + 1, 'scene': self.scene_id if scene is None else scene, 'code': code,
                 'parent': parent, 'goal': goal,
                 'desc': first.lstrip('#').replace('skill:', '').strip() if first.startswith('#') else first[:60],
                 'runtime': 0.0, 'readings': [], 'status': 'new', 'reason': '', 'made': t}
        self.library.append(entry)
        namespace = {'np': np, 'objects': objects, 'ahead': ahead, 'threats': threats, 'best_move': best_move}
        try:
            fixed = unshadow(code, namespace)
            self.stats['helper names unshadowed'] += fixed != code
            code = fixed
            exec(code, namespace)   # trusted: only our own model writes this code
            entry['fn'] = namespace['control']
            ask = namespace.get('ASK')
            if isinstance(ask, dict) and ask:
                entry['ask'] = {str(k): str(v)[:200] for k, v in list(ask.items())[:JEFF_ASK_MAX]}
            if JEFF_REQUIRED and not (entry.get('ask') and JEFF_READ.search(code)):
                raise ValueError('a controller needs ASK = {...} with 1 to 3 yes/no questions and must read the '
                                 'answers from mem["jeff"]')
            if JEFF_REQUIRED and entry.get('ask') and not_yes_no(entry['ask']):   # F58: still not yes/no after the writer's one more try
                raise ValueError(f'ASK questions must be yes/no questions, Jeff answers only yes or no (True/False in '
                                 f'mem["jeff"]); not yes/no: {not_yes_no(entry["ask"])}')
        except Exception as e:
            entry['status'], entry['reason'] = 'crashed', repr(e)
            raise
        return entry

    def runtime(self, entry, t):
        return entry['runtime'] + (t - entry['since'] if entry['status'] == 'running' else 0)

    def metric(self):
        """The metric assumption in force: {metric, direction, prediction}, or None."""
        m = self.memory
        return m['metrics'][m['metric_i']] if m['metric_i'] < len(m['metrics']) else None

    def sign(self):
        return -1 if (self.metric() or {}).get('direction') == 'lower' else 1   # lower is better: falling is gain

    def gain(self, entry):
        """F52: progress points per minute while `entry` played, its first SETTLE_S after each start left out
        (that is still the last one's doing); 0 if it never played."""
        now = self.last_t if math.isfinite(self.last_t) else 0.0
        spans = [(a + SETTLE_S, now if b is None else b) for a, b in entry.get('spans', ())]
        spans = [(a, b) for a, b in spans if b > a]
        seconds = sum(b - a for a, b in spans)
        return sum(self.gain_between(a, b) for a, b in spans) * 60 / seconds if seconds else 0.0

    def gain_between(self, start, end, what=''):
        """F52: the progress points of (start, end]. A number's change is spread over the time between its two
        readings (EARN credits the stretch before a rise), so a window or controller gets only its own share.
        what: only events whose name starts so ('number', 'stage', 'death')."""
        total = 0.0
        for a, b, points, name in self.gains:
            if not name.startswith(what):
                continue
            if b <= a:
                total += points if start < b <= end else 0.0
            else:
                total += points * max(0.0, min(b, end) - max(a, start)) / (b - a)
        return total

    def _gain(self, a, b, points, what):
        self.gains.append((a, b, points, what))
        if points > 0:
            self.progress_t = max(self.progress_t, b)

    def _read(self, seen, number, state, entry=None):
        """F52: every number a role read comes here: the metric's list, and in play the controller's readings and a
        progress event for the change since the last play reading of this attempt. Up to the game's best so far
        (EARN's frontier) a change counts REPEAT_W, past it fully; scaled by the larger of that best and the new
        number, so units do not matter (a doubling past the best counts half a stage)."""
        # F74 5b (v43: a full battery read as the score, 50 after a best of 2): a number far above the best so far counts
        # only once a second reading near it confirms it; a first climb from 0 is not held (every score starts there)
        known = [v for _, v in self.memory['numbers']]
        top = max(known) if known else None
        if self.sign() > 0 and top is not None and top > 0 and number > OUTLIER_X * top and number >= top + OUTLIER_MIN:
            held, self.outlier = self.outlier, (seen, number)
            if held is None or number < OUTLIER_CONFIRM * held[1]:
                self.stats['readings held'] += 1
                return
            self.memory['numbers'].append(held)   # confirmed: the held reading counts too
            self.stats['readings confirmed'] += 1
        self.outlier = None
        self.memory['numbers'].append((seen, number))
        if state not in ('playing', 'paused', None):
            return   # a menu's number is no play
        self.read_in_play = True
        if entry is not None and self._settled(entry, seen):
            entry['readings'].append((seen, number))   # shown to the checker; the ranking is by gain()
        attempt, value, last = bisect.bisect(self.over_times, seen), self.sign() * number, self.last_read
        if last and (attempt, seen) < (last[0], last[2]):
            return   # older than the last play reading (a slow role's screenshot): its change is already in
        self.last_read = (attempt, value, seen)
        best = value if self.record is None else self.record
        if last and last[0] == attempt and seen > last[2]:   # a new attempt's first number: its reset is no loss
            change = (max(value, best) - max(last[1], best)) + REPEAT_W * (min(value, best) - min(last[1], best))
            if change:
                self._gain(last[2], seen, STAGE_POINTS * change / max(abs(best), abs(value), 1), f'number {number:g}')
        self.record = max(best, value)

    def _check_stage(self, obs, t):
        """F52/F53: Jeff asks about the unreached stages in turn, every STAGE_CHECK_S, so one he never confirms blocks
        none after it (v25: a level end seen while stage 1 waited). After a yes he asks the same stage again at once,
        so a screen shown for 2 s can still be confirmed. STAGE_CONFIRM yes in a row for one stage reach it, dated
        at its first yes's screen; each stage keeps its own count. A stage counts once per game (EARN)."""
        stages = self.memory['stages']
        job = self.stage_job
        if job and job['future'].done():
            self.stage_job = None
            try:
                yes = bool(job['future'].result())
            except Exception as e:
                yes = False
                self.events.append((t, f'jeff failed on a stage: {e!r}'))
            st, i = job['stage'], stages.index(job['stage'])
            if st['t'] is None:
                self.stage_yes[i] = self.stage_yes.get(i, 0) + 1 if yes else 0
                if self.stage_yes[i] == 1:
                    self.stage_first[i] = job['t']
                if self.stage_yes[i] >= STAGE_CONFIRM:
                    st['t'], self.stage_yes[i] = self.stage_first[i], 0
                    self._gain(st['t'], st['t'], STAGE_POINTS, f"stage {i + 1}")
                    self.stats['stages reached'] += 1
                    self.events.append((t, f"stage {i + 1} reached: {st['text'][:80]}"))
        open_ = [i for i, s in enumerate(stages) if s['t'] is None]
        if not open_ or self.stage_job:
            return
        pending = [i for i in open_ if self.stage_yes.get(i, 0)]   # a yes waits for its confirmation: ask it now
        if pending:
            i = pending[0]
        elif t - self.stage_check_t < STAGE_CHECK_S:
            return
        else:   # the next unreached stage after the last one asked, round the list
            i = next((k for k in open_ if k > self.stage_last), open_[0])
            self.stage_check_t = t
        self.stage_last = i
        self.stage_job = {'stage': stages[i], 't': t, 'future': self.jeff_pool.submit(self.trigger, obs, stages[i]['text'])}
        self.stats['stage checks'] += 1

    def _best(self, scene, t):
        good = [e for e in self.library if e['scene'] == scene and e['status'] == 'ok'
                and self.gain(e) > 0 and self.runtime(e, t) >= BEST_MIN_S]
        return max(good, key=self.gain, default=None)

    def _start(self, entry, t):
        if self.entry is not entry:
            self._stop(t, 'ok', f"replaced by #{entry['id']}")
        if self.probes:   # a controller has priority over the control check: keep what it found so far
            self.probes = []
            self._probe_summary(t)
        self.pending_probes = []
        spans = entry.setdefault('spans', [])   # F52: when it played, for gain()
        if spans and spans[-1][1] is None:
            spans[-1][1] = t
        spans.append([t, None])
        self.controller, self.entry, self.controller_mem = entry['fn'], entry, {}
        self.armed, self.sense = None, None   # a controller takes over from an armed action and starts sensing anew
        self._bump()
        self.play_scenes.add(self.scene_id)
        self.controller_start = self.controller_t = entry['since'] = t
        entry['status'], self.probes, self.queue = 'running', [], []

    def _stop(self, t, status, reason, wake=None):
        e = self.entry
        if e:
            self.stops.append((round(t, 1), status, str(reason)[:50]))
            e['runtime'] = self.runtime(e, t)
            if e.get('spans') and e['spans'][-1][1] is None:
                e['spans'][-1][1] = t
            e['status'], e['reason'] = status, reason
            if status == 'ok' and e.get('stuck'):
                e['status'] = 'no progress'
        self.controller = self.entry = None
        if wake:
            self._wake(t, wake)

    def _run_controller(self, t, image):
        frame = (self.frame[1] if getattr(self, 'frame', (None,))[0] is image   # this step's, see _step
                 else np.asarray(image.resize((GRID, GRID), Image.NEAREST)))
        mem = self.controller_mem   # time for speeds: calls are about, not exactly, 200 ms apart
        mem['dt'] = round(t - mem['now'], 3) if 'now' in mem and t > mem['now'] else 0.2
        mem['now'] = t
        mem['_track'] = self.track_mem['_track']   # this step's objects(), already found
        start = time.time()
        try:
            # shortcut: an endless loop in control() hangs step(); move it to a subprocess if models write those
            choice = self.controller(frame, self.controller_mem)
            if choice is not None:   # numpy -> plain numbers, coordinates -> ints, no empty keys: as the game requires
                choice = json.loads(json.dumps(choice, default=lambda o: o.item()), object_hook=lambda d: {
                    k: round(v) if k in XY and isinstance(v, float) else [x for x in v if x != ''] if k == 'keys'
                    and isinstance(v, list) else v for k, v in d.items()})
                choice['params'] = to_pixels(choice.get('params') or {}, *image.size)
        except Exception as e:
            crashed = self.entry
            self._stop(t, 'crashed', repr(e), wake=f'controller crashed: {e!r}')
            if crashed.get('repairs', 0) < REPAIRS:
                self._job('repair', 'writer', self.repair, self._obs, {'id': crashed['id'], 'desc': crashed['desc'],
                          'code': crashed['code'], 'error': repr(e)}, entry=crashed['id'])
            return None
        took = time.time() - start
        mem['prev'] = frame   # the screen of this call, for the next one
        if took > CONTROLLER_MAX_S:
            self._stop(t, 'too slow', f'{took:.2f} s per call', wake=f'controller too slow ({took:.2f} s per call), stopped')
            return None
        if choice is None:
            reason = self.controller_mem.get('handoff', 'controller handed control back')
            self._stop(t, 'ok', reason, wake=reason)
            return None
        params = held_as_sequence(choice, self.stats)   # may turn the tool into a sequence
        return Action(choice['tool'], params)

    def _settled(self, entry, t):
        """Whether what shows at t is the doing of `entry`: SETTLE_S after its latest start."""
        return 'since' not in entry or t >= entry['since'] + SETTLE_S

    # --- control check ---

    def _probe_works(self, label):
        own = next((rs[0][1] for lb, rs in self.probe_results.items() if lb.startswith('no input')), 0.0)
        return any(max(r[1], r[2]) - own >= PROBE_EFFECT for r in self.probe_results.get(label, []))

    def _probe(self, t, image):
        while self.probes and self.probes[0]['situation'] != 'alone' and self._probe_works(self.probes[0]['label']):
            self.probes.pop(0)   # it already works alone: no further situations needed
        if not self.probes or t - self.probe_t0 > PROBE_BUDGET_S:
            self.probes = []
            self._probe_summary(t)
            return None
        small = np.asarray(image.convert('L').resize((100, 100), Image.NEAREST), np.float32)
        probe = self.probes[0]
        if probe['prep'] is not None and 'prepped' not in probe:   # set up the situation first
            probe['prepped'], probe['n'] = True, -PROBE_PREP
            return probe['prep']
        if probe.get('n', 0) < 0:
            probe['n'] += 1
            return None
        if 'before' not in probe:
            probe['before'], probe['n'] = small, 0
            return probe['action']   # None: watch the screen without input, for its own motion
        probe['n'] += 1
        if probe['n'] < PROBE_WAIT:
            return None
        changed = np.abs(small - probe['before']) > 30
        near = changed.mean()
        if probe.get('at'):   # the area round the pointer, a tenth of the screen each way
            x, y = probe['at'][0] * 100 // image.size[0], probe['at'][1] * 100 // image.size[1]
            near = changed[max(0, y - 10):y + 11, max(0, x - 10):x + 11].mean()
        self.probe_results.setdefault(probe['label'], []).append((probe['situation'], float(changed.mean()), float(near)))
        self.probes.pop(0)
        if not self.probes:
            self._probe_summary(t)
        return None

    def _probe_summary(self, t):
        """Per control: works / not seen in these situations / unclear. Never a flat "nothing": a control the
        check did not see act may still act in a situation it did not try."""
        results = dict(self.probe_results)
        alone = [r for label, rs in results.items() for r in rs if label.startswith('no input')]
        own = alone[0][1] if alone else 0.0   # how much the screen changes on its own
        lines = []
        for label, rs in results.items():
            if label.startswith('no input'):
                continue
            hits = [r for r in rs if max(r[1], r[2]) - own >= PROBE_EFFECT]
            if hits:
                s, whole, near = max(hits, key=lambda r: max(r[1], r[2]))
                lines.append(f'{label}: works ({s}: {whole:.0%} of the screen, {near:.0%} round the pointer changed)')
            elif own >= PROBE_BUSY:
                lines.append(f'{label}: unclear, the screen changes {own:.0%} on its own')
            else:
                lines.append(f"{label}: not seen in these situations: {', '.join(r[0] for r in rs)}; try it in others")
        self.memory['probes'] = lines
        self._wake(t, 'control check done: see its results')

    # --- image signals, about once a second ---

    def _signals(self, t, image, jpeg):
        if t - self.signal_t < 1:
            return
        self.signal_t = t
        self.last_frames.append((t, jpeg))
        small = preview(image)
        self._mode(t, small)
        self._start_screen(t, small)
        if UNSTICK_S:
            self._unstick(t, small, image)
        while self.recent_thumbs and self.recent_thumbs[0][0] < t - NOVEL_WINDOW_S:
            self.recent_thumbs.popleft()
        if not self.recent_thumbs or min((np.abs(th - small) > NOVEL_PIXEL).mean()
                                         for _, th in self.recent_thumbs) >= NOVEL_SHARE:
            self.novel_t = t
        self.recent_thumbs.append((t, small))
        box = self.memory.get('display_box')   # the progress display the analyst located, grid x0, y0, x1, y1
        if box:
            px = to_pixels({'x': box[0], 'y': box[1], 'x2': box[2], 'y2': box[3]}, *image.size)
            crop = np.asarray(image.convert('L').crop((px['x'], px['y'], px['x2'] + 1, px['y2'] + 1))
                              .resize((32, 8)), np.float32)
            changed = bool(self.box is not None and np.abs(crop - self.box).mean() > DISPLAY_DIFF)
            self.display_ticks.append(changed)
            self.ticking = bool(sum(self.display_ticks) >= TICKING)   # a clock or timer, not progress
            if changed and not self.ticking:
                self.display_t = t
            self.box = crop
        pattern, count = Counter(self.recent).most_common(1)[0] if self.recent else (None, 0)
        unused = [label for label, keys in self.probe_keys if keys and not any(k in self.used_keys for k in keys)]
        repeating = count >= 8
        self.memory['signals'] = (
            f'new screen content {t - self.novel_t:.0f} s ago; '
            + ('the progress display changes every second like a clock, not counted; ' if box and self.ticking
               else f'progress display changed {t - self.display_t:.0f} s ago; ' if box else 'no progress display located; ')
            + (f'{count} of your last 10 actions were {pattern[0]} {pattern[1]}; ' if repeating else '')
            + (f"controls tried only in the control check: {', '.join(unused)}; " if unused else '')
            + (f'last progress (a stage or the number rising) {t - self.progress_t:.0f} s ago; '
               if any(p > 0 for *_, p, _ in self.gains) else '')
            + f'attempt {len(self.attempts) + 1}, running {t - self.attempt_t:.0f} s'
            + (', earlier attempts lasted ' + ', '.join(f'{a:.0f} s' for a in self.attempts[-5:]) if self.attempts else '')
            + self._moving_text())
        # a changing progress display always counts as progress, repeated actions or not
        quiet = (t - self.novel_t >= STUCK_S and (not box or self.ticking or t - self.display_t >= STUCK_S)
                 and t - self.progress_t >= STUCK_S)   # F52: a stage or a rising number is progress too
        if quiet and t - self.stuck_t >= STUCK_S and not self.probes:
            self.stuck_t = t
            if self.entry:   # a controller plays: the checker judges it now, the player is left alone
                self.entry['stuck'] = self.entry.get('stuck', 0) + 1
                self.controller_t = -float('inf')
                self.events.append((t, f"no progress signal for #{self.entry['id']}: the checker looks now"))
            else:
                note = ' '.join(re.findall(r'^\s*Controls:\s*(.*)$', self.memory.get('note') or '', re.M))
                fresh = [k for k in note_keys(note) if k not in self.used_keys][:NOTE_KEYS_TRIED]
                if fresh and not self.queue and not self._menu_now():   # F64 B2: the conductor tries them itself
                    self.queue, self.queue_t = [Action('press_key', {'key': k, 'hold_ms': 100}) for k in fresh], t
                    self.used_keys.update(fresh)
                    self.stats['note keys tried'] += len(fresh)
                    self.events.append((t, f"no progress: pressing the note's unused keys {', '.join(fresh)}"))
                    unused = [*unused, *(f'{k} (just pressed once, look what changed)' for k in fresh)]
                self._wake(t, f"no progress signal: {self.memory['signals']}. Try something fundamentally different"
                              + (f", e.g. these controls you have not used yet: {', '.join(unused)}" if unused
                                 else ', e.g. controls from your note you have not used yet')
                              # F64 C1 (review v40: cavebots 'can't dig here', blarglike 'run into a wall' never
                              # counted as failed): a game message about the last input is read as a failure
                              + '. A message the game shows after your input (an error, "can\'t", "unreachable", '
                                '"blocked", a wall) means that input failed: do not send it again')

    def _unstick(self, t, small, image):
        """E: a screen that has not changed at all for UNSTICK_S although inputs went in, with nothing else
        playing: click the middle, Enter, Space, Escape, then the player is asked. At most every UNSTICK_EVERY_S."""
        if self.still_small is None or (np.abs(small - self.still_small) > 4).any():
            self.still_small, self.still_t = small, t
            if self.unstick_pending:
                self.unstick_pending = False
                self.stats['unstick changed the screen'] += 1
            return
        self.stats['frozen s'] += 1
        # U1: not in a game that waits for input: v8, glitched_15: its Escape opened the help, and Space resets that puzzle
        if (t - self.still_t >= UNSTICK_S and self.last_input_t > self.still_t and not self.controller
                and not self._careful()
                and not self.program_left and not self.queue and not self._helping(t)
                and t - self.unstick_t >= UNSTICK_EVERY_S):
            self.unstick_t, self.unstick_pending = t, True
            self.stats['unstick runs'] += 1
            self.queue, self.queue_t = [Action('click', to_pixels({'x': 500, 'y': 500}, *image.size))] + [
                Action('press_key', {'key': k, 'hold_ms': 100}) for k in ('Enter', 'Space', 'Escape')], t
            self._wake(t, f'the screen has not changed for {t - self.still_t:.0f} s although you gave inputs; '
                          'tried a click in the middle, Enter, Space and Escape')

    def _mode(self, t, small):
        """Turn-based or real-time, from the seconds in which nothing was put in: a game that keeps still then
        waits for input. Judged on a rolling window, since many games wait at their start, and only a hint."""
        if self.prev_small is not None and not self.controller and not self.program_left and t - self.last_input_t >= 1:
            self.idle_moves.append(bool((np.abs(small - self.prev_small) > NOVEL_PIXEL).mean() >= NOVEL_SHARE))
            if len(self.idle_moves) >= MODE_MIN:
                still = sum(self.idle_moves) / len(self.idle_moves) < MODE_STILL
                if still and self.seen_real_time:   # v19/v20: captain_katamov rested and read turn-based for 2 min
                    still = len(self.idle_moves) == MODE_WINDOW and not any(self.idle_moves)   # a whole still window
                mode = 'turn-based' if still else 'real-time'
                self.seen_real_time = self.seen_real_time or mode == 'real-time'
                if mode != self.memory['mode']:
                    self.memory['mode'] = mode
                    self.events.append((t, f'the game looks {mode}'))
        self.prev_small = small

    def _helping(self, t):
        """Whether the start helper still has the first screen: then only its inputs reach the game, so the one
        that left the screen is known."""
        return not self.left_start and t < self.help_until and (self.helper is None or bool(self.helper) or t < self.helper_t)

    def _help_start(self, t, obs, image):
        """Until play first shows: one likely start input every HELP_EVERY_S, the model's turn meanwhile."""
        if self.helper is None:
            self.helper = start_candidates((getattr(obs, 'info', None) or {}).get('controls', ''), *image.size)
        if t < self.helper_t or not self.helper:
            return None
        self.helper_t = t + HELP_EVERY_S
        action = self.helper.pop(0)
        self.start_actions, self.helper_last = [action], action   # if the screen leaves now, this is what left it
        self.events.append((t, f'start helper: {action.tool} {action.params}'))
        return action

    def _verify_help(self, t, small):
        """A: the helper's input left the start screen. If what shows keeps still and the model calls it a menu
        (credits, settings, help), it was the wrong input: Escape back, else the same input again; the helper
        then tries its next candidate."""
        still = self.help_prev is not None and (np.abs(small - self.help_prev) > NOVEL_PIXEL).mean() < NOVEL_SHARE
        menu = next((s for when, s, _ in reversed(self.memory['states']) if when >= self.left_at), None) == 'menu'
        if self.help_back is None and still and menu:
            self.help_back = t
            self.queue, self.queue_t = [Action('press_key', {'key': 'Escape', 'hold_ms': 100})], t
            self.help_until = max(self.help_until, t + 3)   # time for the next candidates
            self.stats['helper back-outs'] += 1
            self.events.append((t, 'start helper: a still menu, not play; backing out with Escape'))
        elif self.help_back is not None and self.help_back > 0 and t - self.help_back >= 1:
            self.help_back = -1   # Escape did not bring the start screen back: the same input once more
            self.queue, self.queue_t = [self.helper_last], t

    def _start_screen(self, t, small):
        """Many games return to their first screen when a run ends; a model-free way to see it, even when the
        pixel change is too small for a scene change."""
        if self.start_small is None:
            self.start_small, self.on_start = small, True   # the first screen is, by definition, the start screen
            return
        differ = (np.abs(small - self.start_small) > NOVEL_PIXEL).mean()
        self.on_start = differ < START_MATCH
        if differ > START_LEFT and not self.left_start:   # play shows: what was done on the first screen led here
            self.left_start = True
            if self.left_start_t is None:
                self.left_start_t = round(t, 1)
            self.helper_exit = bool(self.start_actions) and self.start_actions[-1] is self.helper_last
            self.left_at, self.help_back = t, None
            self.start_exit = self.start_actions or self.start_exit
            self.start_actions = []
            self._resumed(t)
            if self.restart_pending:   # a restart without the player: the play screen's controller plays again
                self.restart_pending = False
                self.attempt_t, self.over_seen = t, False
                self._restart_controller(t)
        elif self.left_start and self.on_start and not self.over_seen and not self.ever_played and self.helper_exit:
            self.left_start, self.start_exit, self.helper_exit, self.help_back = False, [], False, None
            self.events.append((t, 'back on the start screen before any play: the input that left it is forgotten'))
        elif (HELP_VERIFY and self.left_start and self.helper_exit and not self.ever_played and not self.over_seen
              and not self.on_start):
            self._verify_help(t, small)
        elif self.left_start and self.on_start and not self.over_seen:
            self.left_start = False
            self._stop(t, 'ok', 'the start screen shows again')
            self._bump(game_over=True)
            self._end_attempt(t, 'the start screen shows again', 'start screen')
        self.help_prev = small

    # --- scenes: screen changes, game over, restart ---

    def _scene_of(self, small):
        if self.scene_thumbs:
            dist = np.abs(np.array(self.scene_thumbs) - small).mean(axis=1)
            if dist.min() < SCENE_MATCH:
                return int(dist.argmin()), True
        self.scene_thumbs.append(small)
        return len(self.scene_thumbs) - 1, False

    def _check_scene(self, t, frame, image):
        if self.scene_id is None:
            self.scene_id = self._scene_of(thumb(image))[0]
        small = frame[::8, ::8].mean(axis=2)
        self.scenes.append((t, small))
        while self.scenes[0][0] < t - 1:
            if t - self.scene_t < SCENE_COOLDOWN_S:
                break   # keep the frames: a change right after a change (a quick restart) must still be seen
            old = self.scenes.popleft()[1]
            if len(self.scenes) < 2:
                continue
            changed = (np.abs(small - old) > 24).mean()
            holds = (np.abs(small - self.scenes[-2][1]) > 24).mean() < 0.05
            if changed > SCENE_DIFF and holds:
                self.scene_t = t
                self._new_scene(t, image)

    def _state(self, t, state, source):
        """A role named the game state. Two game_over in a row end the attempt, even when the pixels barely
        changed (an overlay, a small text line)."""
        if not state:
            return
        if self.judging() and source != 'judge':   # F78: only the judge sets the state; the others are hints
            if state != self.judged:
                self.stats[f'{source} said {state}, judge {self.judged}'] += 1
            return
        states = self.memory['states']
        states.append((round(t, 1), state, source))
        ended = ('game_over', 'menu', 'level_end')
        if state == 'playing':
            resumed = self.over_seen
            self.over_seen, self.was_playing, self.ever_played = False, True, True
            self._resumed(t)
            if resumed and self.controller is None and not self.queue:   # play again after a game over the
                self._restart_controller(t)                                # pixels missed: the best plays on
        elif (state in ended and len(states) > 1 and (states[-2][1] in ended or source == 'judge') and self.was_playing
              and not self.over_seen):   # F78: the judge says a state once, when it changes   # back on a menu or game-over screen after play: the run ended
            self.was_playing = False
            self._stop(t, 'ok', f'the model saw {state}')
            self._bump(game_over=True)
            round_end = 'level_end' in (state, states[-2][1])   # a round that simply ended: nobody died
            self._end_attempt(t, f'the model saw {states[-2][1]} and {state} after play',
                              'round end' if round_end else 'state')
        elif state in ended and self.was_playing and not self.over_seen and self.entry:
            self.controller_t = t - CHECK_S   # one sighting: the checker looks again at once, not in CHECK_S

    def _resumed(self, t):
        """A restart counts once play shows again (state playing, the start screen left, a menu left), not when
        a controller merely acts: it may act on a menu."""
        if self.resume_t is not None:
            self.restart_delays.append(round(t - self.resume_t, 1))
            self.resume_t = None

    def best_reading(self):
        """The best number read for the metric in force (lowest if lower is better), or None. F66 4a: with the best
        kept from earlier spells of that metric (v41 off_line switched away and back: 'best reading None')."""
        name = ((self.metric() or {}).get('metric') or '').strip().lower()
        values = [v for _, v in self.memory['numbers']] + ([self.memory['bests'][name]] if name in self.memory.get('bests', {}) else [])
        return (min if self.sign() < 0 else max)(values) if values else None

    def _keep_best(self, metric):
        """F66 4a: before the numbers of a metric are reset, its best is kept by name."""
        bests, name = self.memory.setdefault('bests', {}), (metric or '').strip().lower()
        values = [v for _, v in self.memory['numbers']] + ([bests[name]] if name in bests else [])
        if name and values:   # by the numbers alone: the metric in force may already be the next one here
            bests[name] = (min if self.sign() < 0 else max)(values)

    def _server_down(self, t, error):
        """plan 31 d (F60 2, F62 1: Qwen not up for the first 48 / 83 s of the first game, 218 / 390 failed replies,
        one each 0.2 s): ask again once per SERVER_RETRY_S, one event per outage; the start helper, the self test
        and a playing controller go on meanwhile."""
        self.stats['server down replies'] += 1
        if self.down_since is None:
            self.down_since = t
            self.events.append((t, f'the model server does not answer ({error!r}): asking again every {SERVER_RETRY_S} s'))
        self.retry_t = t + SERVER_RETRY_S

    def _judge_tick(self, t, obs, image):
        """F78: collect the judge's verdict, and ask again after an input, a clear change, or JUDGE_EVERY_S."""
        if self.start_ref is None:
            self.start_ref = obs.image
        job = self.judge_job
        if job and job['future'].done():
            self.judge_job = None
            try:
                result = job['future'].result()
            except Exception as e:
                result = None
                self.events.append((t, f'judge failed: {e!r}'))
            if result:
                self._got_judge(t, job, *result)
        if self.judge_job is not None:
            return
        small = preview(image)
        seen = self.judge_seen
        moved = None if seen is None else float((np.abs(small - seen['small']) > NOVEL_PIXEL).mean())
        due = [i for i in self.judge_inputs if t - i['t'] >= JUDGE_AFTER_INPUT_S]
        waiting = bool(self.judge_inputs) and not due
        gap = None if seen is None else t - seen['t']
        # F80 E6: at most one look per JUDGE_EVERY_S; after an input only once its answer can show; review 1: never
        # longer than 2 x JUDGE_EVERY_S without a look, so steady input cannot starve the judge
        if (seen is not None and gap < 2 * JUDGE_EVERY_S and (gap < JUDGE_EVERY_S or waiting)
                and not (moved >= JUDGE_CHANGE and gap >= JUDGE_EVERY_S / 2)):
            return
        if seen is not None and not self.last_input_t > seen['t']:   # review 4: one quiet pair per look interval
            self.judge_quiet = (self.judge_quiet + [(small, seen['small'])])[-6:]
        nums = self.memory['numbers']
        answered, where = self._answered(due, small) if due else (None, None)
        self.judge_inputs = []
        box = self._box_moved(image)
        measured = {
            'change': None if moved is None else round(moved, 3),
            'input': bool(due),
            'answered': answered, 'where': where, 'quiet': len(self.judge_quiet),
            'gap': None if gap is None else round(gap, 1),
            'start': None if self.start_small is None else round(float((np.abs(small - self.start_small) > NOVEL_PIXEL).mean()), 3),
            'over': None if self.over_ref is None else round(float((np.abs(small - preview(Image.open(io.BytesIO(self.over_ref))))
                                                                     > NOVEL_PIXEL).mean()), 3),
            # review 2: the model's numbers may veto a menu or game over; the box only supports play
            'counter': bool(len(nums) >= 2 and nums[-1][1] != nums[-2][1] and seen is not None and nums[-1][0] > seen['t']),
            'box': box,
        }
        refs = {k: v for k, v in (('start', self.start_ref), ('game over', self.over_ref)) if v is not None}
        before = seen and seen['jpeg']
        self.judge_seen = {'t': t, 'small': small, 'jpeg': obs.image}
        self.stats['judge calls'] += 1
        self.judge_job = {'t': t, 'measured': measured, 'image': obs.image,
                          'future': self.judge_pool.submit(self.judge_state, obs, before, refs, measured, self._view(t))}

    def _window(self, at, size):
        """F80 E2: the preview cells around a 0-999 grid point (or the whole preview without one)."""
        if at is None:
            return slice(None), slice(None)
        half = max(1, round(size * JUDGE_LOCAL / 2))
        cx, cy = round(at[0] / GRID * (size - 1)), round(at[1] / GRID * (size - 1))
        return slice(max(0, cy - half), cy + half + 1), slice(max(0, cx - half), cx + half + 1)

    def _answered(self, due, small):
        """F80 E2: did the screen answer the oldest due input, JUDGE_AFTER_INPUT_S or more later, beyond its own motion
        in the same window? Review 5: around the click, around the self, or anywhere (a click may act elsewhere, the
        mouse may steer a hero). Review 4: without 2 quiet pairs to know the own motion, unknown (None).
        Returns (answered, the windows that answered)."""
        if len(self.judge_quiet) < 2:
            return None, None
        first = due[0]
        me = (self.track_mem['_track'].get('self') or {})
        windows = {'click': first['at'], 'self': (me['x'], me['y']) if 'x' in me else None, 'all': None}
        where = []
        for name, at in windows.items():
            if at is None and name != 'all':
                continue
            rows, cols = self._window(at, small.shape[0])
            change = float((np.abs(small[rows, cols] - first['small'][rows, cols]) > NOVEL_PIXEL).mean())
            own = sorted(float((np.abs(a[rows, cols] - b[rows, cols]) > NOVEL_PIXEL).mean()) for a, b in self.judge_quiet)
            if change - own[len(own) // 2] >= JUDGE_ANSWER:
                where.append(name)
        return bool(where), where

    def _box_moved(self, image):
        """F80 E1: the note's progress display box, from the pixels (v30: the model's read numbers never moved,
        goblin scored 110 / 240). True if it changed since the judge's last look, None without a box."""
        box = self.memory.get('display_box')
        if not box:
            return None
        w, h = image.size
        x0, y0, x1, y1 = box
        if (x1 - x0) * (y1 - y0) > 0.25 * GRID * GRID or x1 <= x0 or y1 <= y0:
            return None   # no display, as display_crop sees it
        crop = image.crop((x0 * w // GRID, y0 * h // GRID, max(x0 * w // GRID + 2, (x1 + 1) * w // GRID),
                           max(y0 * h // GRID + 2, (y1 + 1) * h // GRID)))
        now = np.asarray(crop.convert('L').resize((48, 12)), dtype=np.float32)
        self.judge_box = (self.judge_box + [now])[-3:]
        if len(self.judge_box) < 3:
            return None
        # review 3: a counter steps and then stays (A != B, B == C); background drifting through the box (falling_down's
        # bubbles over 'POINTS') changes it at every look and is no step
        a_, b_, c_ = self.judge_box
        differ = lambda x, y: float((np.abs(x - y) > NOVEL_PIXEL).mean())
        return differ(a_, b_) >= JUDGE_BOX and differ(b_, c_) < JUDGE_BOX / 2

    def _measure_agrees(self, verdict, m):
        """F78: whether the measurement allows the judge's verdict (None: it cannot tell). A screen like the first
        one is no play; an input the screen did not answer on such a screen is no play; a counter that moved is play."""
        on_start = m['start'] is not None and m['start'] < START_MATCH
        answered = bool(m.get('answered'))   # F80 E2: read later and locally, beyond the screen's own motion
        if verdict == 'playing':
            if on_start or (m['input'] and m.get('answered') is False and self.judged in (None, 'menu', 'game_over')):
                return False
            return True if (m['counter'] or m.get('box') or (m['input'] and answered) or (m['start'] or 0) >= START_LEFT) else None
        if verdict in ('menu', 'game_over'):
            if m['counter']:
                return False
            if on_start or (m['over'] is not None and m['over'] < START_MATCH):
                return True
            return None
        return None

    def _got_judge(self, t, job, verdict, p):
        m = job['measured']
        raw = verdict
        # F80 E3 (v30 hyperspace: 7 flips in 8 s): the verdict is the state with the largest summed p of the last looks
        self.judge_recent = (self.judge_recent + [(verdict, p if p is not None else 0.5)])[-JUDGE_SMOOTH:]
        sums = Counter()
        for v, q in self.judge_recent:
            sums[v] += q
        verdict = max(sums, key=sums.get)
        p = sums[verdict] / len(self.judge_recent)
        agrees = self._measure_agrees(verdict, m)
        new = None
        if verdict in ('playing', 'menu', 'game_over') and verdict != self.judged:
            sure = agrees is None and (p or 0) >= JEFF_YES_STATE and self.judged != 'playing'   # leaving play needs proof
            if agrees is True or sure:
                new = verdict
            elif self.judge_pending == verdict:   # a second verdict alike overrides the measurement
                new = verdict
                self.stats['judge switches after a second verdict'] += 1
            else:
                self.judge_pending = verdict
                self.stats['judge vs measurement disagreed' if agrees is False else 'judge unsure, waits'] += 1
        elif verdict == self.judged:
            self.judge_pending = None
        evidence = bool(m['counter'] or m.get('box') or (m['input'] and m.get('answered')) or (m['start'] or 0) >= START_LEFT)
        if new == 'playing' and not evidence:   # F80 E4, logged only (E5): play named without evidence starts probation
            self.probation = t
        if self.probation is not None and (evidence or (self.judged != 'playing' and not new)):
            self.probation = None
        elif self.probation is not None and t - self.probation >= JUDGE_PROBATION_S:
            self.stats['judge probation would fall back'] += 1
            self.events.append((t, f'judge probation: play since {self.probation:.1f} s without evidence: would fall back now'))
            self.probation = None
        if new:
            self.judge_pending, self.judged = None, new
            self.stats['judge switches'] += 1
            if new == 'game_over':
                self.over_ref = job['image']
            if new == 'playing' and self._helping(t):
                self.help_until = t
                self.events.append((t, 'the judge sees play: the start helper stops'))
            self._state(job['t'], new, 'judge')
        self.events.append((t, f"judge: {raw} -> {verdict} (p {p if p is None else round(p, 2)}) {m} -> "
                               f"{'now ' + new if new else 'stays ' + str(self.judged)}"))
        if len(self.judge_log) < JUDGE_LOG:
            self.judge_log.append((round(job['t'], 1), f'{raw}-to-{verdict}' if raw != verdict else verdict, p, m, self.judged, job['image']))

    def diagnostics(self, end_t):
        """F77 (user, before the overnight run: data for every open baustelle, read from the logs the next day).
        Plain numbers and short lists only; each key names the baustelle it serves (reviews/baustellen-v44.md)."""
        ev = [(t, e) for t, e in self.events if e != 'ready']
        def norm(e):
            return re.sub(r'[0-9][0-9.,]*', '#', e)[:80]
        states = self.memory['states']
        first_play = next((t for t, s, _ in states if s == 'playing'), None)
        failures = Counter(norm(e) for _, e in ev if e.startswith((
            'refused', 'your last reply failed', 'controller crashed', 'jeff failed', 'the game refused'))
            or ' failed: ' in e)
        lives = self.life_log
        restarts = []   # 4: from a life's end to the next controller or player input in play
        for life in lives:
            nxt = next((t for t, e in ev if t > life['t'] and e.startswith(('controller #', "writer's #", 'repaired #'))
                        and ('plays again' in e or 'started' in e or "writer's" in e)), None)
            restarts.append(None if nxt is None else round(nxt - life['t'], 1))
        lessons = [(round(t), e[8:90]) for t, e in ev if e.startswith('lesson: ')]
        half = len(lives) // 2
        mean = lambda xs: round(sum(xs) / len(xs), 1) if xs else None
        s = self.stats
        return {
            '1 start: first playing at s / ever played / start helper inputs / menu stuck tries / back on start':
                (first_play, self.ever_played, sum(e.startswith('start helper') for _, e in ev), s['menu stuck tries'],
                 sum('start screen shows again' in e for _, e in ev)),
            '1 failures by kind': dict(failures.most_common(12)),
            '3 slow moves / answered by the screen / seconds between player replies (median)':
                (s['slow moves'], s['slow moves answered'], self._median_gap()),
            '3 frozen s / cut thoughts carried / moves without thinking after cuts':
                (s.get('frozen s', 0), s['cut thoughts carried'], s['moves without thinking after cuts']),
            '4 lives (end s, length s, cause, controller)': [(l['t'], l['s'], l['why'], l['controller']) for l in lives][:60],
            '4 seconds from a death to the next controller start': restarts[:60],
            '4 player replies dropped / controller stops': (s.get('player replies dropped', 0), len(self.stops)),
            '5 lessons (s, text)': lessons[:12],
            '5 distinct lessons / mean life before vs after the first lesson': (
                len({l for _, l in lessons}),
                mean([l['s'] for l in lives if l['lessons before'] == 0]),
                mean([l['s'] for l in lives if l['lessons before'] > 0])),
            '5 mean life first half vs second half': (mean([l['s'] for l in lives[:half]]), mean([l['s'] for l in lives[half:]])),
            '6 controller writes / repairs / repaired actions / stop reasons':
                (sum(e.startswith("writer's #") for _, e in ev), sum(e.startswith('repaired #') for _, e in ev),
                 s['controller actions repaired'], dict(Counter(norm(f'{st}: {r}')[:50] for _, st, r in self.stops).most_common(8))),
            '7 stages reached at s / milestone checks': ([(st['text'][:40], st['t'] and round(st['t'])) for st in self.memory['stages']],
                                                         s['stage checks']),
            '8 jeff calls / under a controller / sensor calls': (s['jeff calls'], s['jeff calls under a controller'], s['jeff sensor calls']),
            '9 controller actions refused (by the game)': sum('refused' in st for _, st, _ in self.stops),
            'metric: model / readings held / confirmed / best': ((self.metric() or {}).get('metric'), s['readings held'],
                                                                 s['readings confirmed'], self.best_reading()),
        }

    def _median_gap(self):
        """F77 3: median seconds between the player's decisions (turn-based games: the pace of play)."""
        ts = sorted(self.move_times)
        gaps = sorted(b - a for a, b in zip(ts, ts[1:]))
        return round(gaps[len(gaps) // 2], 1) if gaps else None

    def _end_attempt(self, t, why, source):
        if self.over_seen:                # one game over, however many signals report it, until play resumes
            self.events.append((t, f'game over already counted ({why})'))
            return
        ended = t - self.attempt_t        # measured before the next attempt's clock starts
        self.over_seen, self.was_playing = True, False   # P1: the start screen is a menu again until play is reported
        self.attempts.append(ended)
        if source == 'round end':   # A: a new level may work otherwise (the ARC-AGI-3 winner clears it there too)
            self.memory['world'] = None   # shortcut: kept over a game over, since the same level starts again
        if source != 'round end':
            self.deaths.append(ended)
            if not self.read_in_play:   # F52: with a number read, the death shows in it already
                self._gain(t, t, DEATH_POINTS, 'death')
        if LAYERS:
            self._layer_window(t, ended=True)
        self.over_times.append(t)
        if self.judging() and self.judged == 'playing':   # F78: a measured game over is the judge's state too
            self.judged, self.judge_pending = 'game_over', None
            self.memory['states'].append((round(t, 1), 'game_over', 'judge'))
            self.stats[f'judge state set by {source}'] += 1
        # F77 (data for baustellen 4-6): each life's end, length, cause and the controller that played it
        self.life_log.append({'t': round(t, 1), 's': round(ended, 1), 'why': source,
                              'controller': self.entry and self.entry['id'], 'lessons before': len(self.memory['lessons'])})
        self.attempt_t = self.restart_t = self.resume_t = t
        self.stats[f'game over by {source}'] += 1
        replay = self.exits.get(self.scene_id) or (self.start_exit if self.on_start else [])
        self.queue, self.queue_t = list(replay), t   # restart at once, without waiting for the player
        self.restart_pending = bool(replay) and self.on_start
        self._job('analyst:lesson', 'analyst', self.analyse, self._obs, 'lesson')   # beside the restart
        message = f'game over or next level: {why} after {ended:.0f} s'
        if replay:
            self.events.append((t, message + f'; replaying the {len(replay)} actions that led off this screen'))
        else:
            self._wake(t, message)

    def _layer_window(self, t, ended=False):
        """B: every LAYER_WINDOW_S of play (and at a game over) the window goes to the layer that played most of it,
        with F52's progress points in it. Once both have LAYER_MIN windows, the one whose points per minute are
        clearly higher (LAYER_EDGE: by a fifth of the larger magnitude, so a noisy tie decides nothing) gets priority."""
        if not ended and t - self.window_t < LAYER_WINDOW_S:
            return
        start, self.window_t = self.window_t, t
        steps, self.att_steps = self.att_steps, Counter()
        if not sum(steps.values()):
            return   # all menu: nobody's play
        layer = 'controller' if steps['controller'] > steps['player'] else 'player'
        self.layers[layer].append((round(t - start, 1), round(self.gain_between(start, t), 3)))
        c, p = self.layers['controller'], self.layers['player']
        if len(c) < LAYER_MIN or len(p) < LAYER_MIN:
            return
        def rate(windows):
            return sum(pts for _, pts in windows) * 60 / max(sum(s for s, _ in windows), 1)
        rc, rp = rate(c), rate(p)
        def beats(a, b):
            return a > b and a - b >= (LAYER_EDGE - 1) * max(abs(a), abs(b))
        prefer = 'player' if beats(rp, rc) else 'controller' if beats(rc, rp) else self.prefer
        if prefer != self.prefer:
            self.prefer = prefer
            self.events.append((t, f"{prefer} plays better here (progress points/min: controller {rc:.2f}, "
                                   f"player {rp:.2f}): it gets priority"))

    def _new_scene(self, t, image):
        old = self.scene_id
        new, known = self._scene_of(thumb(image))
        if new == old:
            return
        if self.first_scene_t is None:
            self.first_scene_t = t
            self.notes_due.append('scene')    # the game itself likely shows now: revise the note
        # F64 A2: a screen a role last called menu, game_over or level_end is no play scene however long it stayed
        # (v40 cavebots: the Defeat screen, 33 s, counted as play, so its exit was never learned)
        said = [st for when, st, _ in self.memory['states'] if when >= self.scene_entered_t]
        long_menu = bool(said) and said[-1] in ('menu', 'game_over', 'level_end')
        played = old in self.play_scenes or (t - self.scene_entered_t >= PLAY_S and not long_menu)
        if played:
            self.play_scenes.add(old)
        elif self.scene_actions:          # a menu our actions led off: replay them when it shows again
            self.exits[old] = self.scene_actions[-4:]
        self.scene_actions = []
        self._stop(t, 'ok', 'the scene changed')
        self.queue = []                   # a replay that worked stops here, before it clicks into the next screen
        self.scene_id, self.scene_entered_t = new, t
        self._bump()                      # also covers the replay that may start below
        if played:                        # a play screen gave way: the attempt ended (game over or next level)
            self._end_attempt(t, f'play screen #{old} gave way to screen #{new}', 'pixels')
            return
        self.attempt_t, self.over_seen = t, False   # leaving a menu: a new attempt can end again
        self._resumed(t)
        best = self._restart_controller(t)
        self._wake(t, f"the scene changed (screen #{new}, {'seen before' if known else 'new'})"
                      + (f"; your best controller for it, #{best['id']}, is playing again" if best else ''))

    def _dead_spot(self, decision, action, t, image):
        """F66 2a (v41 cavebots: 'move 470 248; press Q' 483x, the tunnel at y ~527, nothing built; only slow games
        and menus measured whether an input worked): in play, an input aimed again at a spot it was aimed at just
        before is checked by Jeff, before against after (Right Click, Wrong Box, 2610.36831: judge a click by its
        effect). EFFECT_NOS checks without change: the spot is refused for DEAD_SPOT_S. True if refused now."""
        spot = pointer_spot(action)
        if spot is None or self._menu_now() or image is None:
            return False
        w, h = image.size
        gx, gy = round(spot[0] * GRID / w), round(spot[1] * GRID / h)
        cell = (gx // EFFECT_BIN, gy // EFFECT_BIN)
        if self.dead_spots.get(cell, -1.0) > t:
            self.stats['dead spot refused'] += 1
            self._wake(t, f'refused: the input at {gx} {gy} went to a spot where {EFFECT_NOS} checks saw nothing '
                          'change after it; aim at another spot (look again where the thing you mean really is) '
                          'or do something else')
            return True
        name = next((n for n, _, _ in decision.get('named') or []), '')
        again = cell in self.recent_cells
        self.recent_cells = (self.recent_cells + [cell])[-6:]
        if again and self.effect_due is None and t - self.effect_t >= EFFECT_EVERY_S and getattr(self, '_obs', None) is not None:
            self.effect_due = {'t': t + EFFECT_WAIT_S, 'cell': cell, 'x': spot[0], 'y': spot[1], 'grid': (gx, gy),
                               'name': name, 'before': self._obs.image}
        return False

    def _got_jeff_effect(self, job, changed, here, obs, t):
        if changed is None:
            return
        cell, gx, gy = job['cell'], *job['grid']
        self.stats['effect checks'] += 1
        if changed:
            self.effect_nos.pop(cell, None)
            return
        self.stats['effect none'] += 1
        self.relook_until = t + RELOOK_S   # F70 4: the player's next named clicks in play are looked up again
        self.effect_nos[cell] = self.effect_nos.get(cell, 0) + 1
        if self.effect_nos[cell] >= EFFECT_NOS:
            self.effect_nos.pop(cell)
            self.dead_spots[cell] = t + DEAD_SPOT_S
            self.events.append((t, f'inputs at {gx} {gy} changed nothing there {EFFECT_NOS}x (Jeff): spot refused '
                                   f'for {DEAD_SPOT_S} s'))
            self._wake(t, f"your inputs at {gx} {gy}{' (' + job['name'][:40] + ')' if job['name'] else ''} changed "
                          f'nothing there {EFFECT_NOS} times: that spot is wrong or the input does nothing there. '
                          'Look again where the thing you mean is, or try another input')

    def _lives(self, entry):
        """Lengths of the attempts that ended since this controller was made."""
        return [length for at, length in zip(self.over_times, self.attempts) if at >= entry.get('made', 0.0)]

    def _same_lives(self, entry):
        """F66 1a: the last SAME_LIVES lives since this controller was made are alike (within SAME_SPREAD of their
        mean, or 1 s) and shorter than SAME_SHORT of the longest attempt of this game (a timer that ends every life
        alike is no failure)."""
        lives = self._lives(entry)[-SAME_LIVES:]
        if len(lives) < SAME_LIVES:
            return False
        mean = sum(lives) / len(lives)
        return (all(abs(x - mean) <= max(SAME_SPREAD * mean, 1.0) for x in lives)
                and mean < SAME_SHORT * max(self.attempts))

    def _restart_controller(self, t):
        """The best controller of this screen by the number read, else the last one that played here without
        failing, however short: a short life still deserves the controller that played it."""
        if self.prefer == 'player':   # B: the player plays better here; a controller only when it asks for one
            return None
        # F61: the fallback needs no minimum run time: a death cut it short, which says nothing against it (v38
        # off_line: #1 started 0.6 s before a death and never played again)
        best = self._best(self.scene_id, t) or next(
            (e for e in reversed(self.library) if e['scene'] == self.scene_id and e['status'] == 'ok'
             and 'fn' in e), None)
        if best and self._same_lives(best):
            # F66 1a (v41 off_line: #1 restarted after 60 deaths, every life ended at score 13 after ~4 s): lives this
            # alike and short say the controller fails the same way: no restart; one written anew instead
            best['status'] = 'same lives'
            lives = self._lives(best)[-SAME_LIVES:]
            self.stats['same lives rewrites'] += 1
            self.events.append((t, f"controller #{best['id']} not restarted: its last lives lasted "
                                   f"{', '.join(f'{x:.0f}' for x in lives)} s, all alike and short"))
            if self.writing is None:
                self.writing = (f"anew, not an edit of #{best['id']}: it ended {len(lives)} lives in a row the same "
                                f"way after {', '.join(f'{x:.0f}' for x in lives)} s; " + (best.get('goal') or ''))
                self._job('writer', 'writer', self.write, self._obs, self.writing)
            return None
        if best:
            checked = getattr(self, "controller_t", None)
            self._start(best, t)
            # F65 (v41 off_line: #1 died every 4 s, 60 times; each restart reset the checker's clock, so after 23 s
            # it never looked again): a restart keeps the checker's clock running
            if checked is not None:
                self.controller_t = min(self.controller_t, checked)
            self.events.append((t, f"controller #{best['id']} plays again"))
        return best
