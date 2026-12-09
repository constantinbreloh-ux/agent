"""Self-check for autopilot.py and qwen.py without the competition harness or a GPU: python test_agent.py"""
import io
import sys
from pathlib import Path
import time
from collections import Counter
import json
import types
from dataclasses import dataclass, field

from PIL import Image

protocol = types.ModuleType('gga.protocol')   # stand-in for the harness's gga.protocol


@dataclass
class Action:
    tool: str
    params: dict = field(default_factory=dict)


protocol.Action = Action
sys.modules['gga'] = types.ModuleType('gga')
sys.modules['gga.protocol'] = protocol

import autopilot  # noqa: E402
from autopilot import Agent  # noqa: E402
autopilot.SETTLE_S = 0   # the tests play seconds, not minutes; 7g tests the settling time itself
autopilot.HELP_S = 0     # no start helper in the tests that check what the player does; 7k tests it
autopilot.JEFF_REQUIRED = False   # the tests' controllers ask Jeff nothing; 12b tests the rule

CONTROLLER = '''
def control(frame, mem):
    mem['n'] = mem.get('n', 0) + 1
    if mem['n'] > 5:
        mem['handoff'] = 'done dodging'
        return None
    assert frame.shape == (1000, 1000, 3)
    x = frame[:, :, 0].mean(axis=0).argmax()   # brightest red column, a numpy int as models write it
    return {"tool": "click", "params": {"x": x, "y": 500.4}}   # grid coordinates
'''
MOVE = '# skill: hold the pointer mid-screen\ndef control(frame, mem): return {"tool": "move", "params": {"x": 500, "y": 500}}'


class FakeModel(Agent):
    """Every role answers from the test: player replies (a list or a function), the others from attributes."""
    def __init__(self, replies):
        self.replies, self.seen = (replies if callable(replies) else list(replies)), []
        self.write_code = self.repair_code = self.verdict = self.repaired = None
        self.note = self.probe_plan = self.metrics = None
        self.holds = True
        self.write_s, self.think_s = 0.3, 0.3
        super().__init__()

    def think(self, obs, event, view):
        self.seen.append(event)
        time.sleep(self.think_s)   # a slow model
        if callable(self.replies):
            return self.replies(self, event)
        return self.replies.pop(0) if self.replies else {'tool': 'skip', 'params': {}}

    def write(self, obs, goal, view):
        time.sleep(self.write_s)
        return self.write_code

    def repair(self, obs, entry, view):
        self.repaired = entry
        return self.repair_code

    def check(self, obs, view):
        return self.verdict(view) if callable(self.verdict) else self.verdict

    def analyse(self, obs, task, view):
        if task == 'note' and self.note:
            return {'note': self.note, 'display_box': None, 'metrics': self.metrics}
        if task == 'verify':
            return {'holds': self.holds}
        if task == 'probe' and self.probe_plan:
            return {'probe': self.probe_plan}
        return None


def obs(t, red_x=30, color=(0, 0, 0), program_left_s=0.0, last_action=None):
    img = Image.new('RGB', (64, 48), color)
    img.paste((255, 0, 0), (red_x, 0, red_x + 1, 48))
    buf = io.BytesIO()
    img.save(buf, 'JPEG', quality=95)
    return types.SimpleNamespace(elapsed_s=t, image=buf.getvalue(), program_left_s=program_left_s,
                                 last_action=last_action or {})


def play(agent, seconds, start=0.0, **kw):
    actions, t, spikes = [], start, 0
    while t < start + seconds:
        began = time.time()
        actions.append(agent.step(obs(t, **kw), []))
        # waiting on a fake model or Jeff takes >= 0.1 s; one scheduling spike over 50 ms (old and new code alike, rare)
        # is no block
        took = time.time() - began
        spikes += took >= 0.05
        assert took < 0.1 and spikes < 2, f'step() blocked ({took * 1000:.0f} ms, {spikes} slow steps)'
        time.sleep(0.2)
        t += 0.2
    return actions


def texts(agent):
    return [e for _, e in agent.events]


# 1. The controller plays without the model, hands back, then a crash wakes the player.
agent = FakeModel([{'controller': CONTROLLER}, {'controller': 'def control(frame, mem): 1/0'}])
actions = play(agent, 2.4)
clicks = [a for a in actions if a.tool == 'click']
assert len(clicks) == 5 and all(type(a.params['x']) is int and a.params['y'] == 23 and abs(a.params['x'] - 30) <= 1 for a in clicks), actions
assert agent.seen[:3] == ['new game', 'done dodging', 'controller crashed: ZeroDivisionError(\'division by zero\')'], agent.seen

# 2. A sequence keeps the player asleep until it has played out.
agent = FakeModel([{'tool': 'sequence', 'params': {'steps': [{'keys': ['a'], 'duration_ms': 1500}]}}])
play(agent, 0.4)
play(agent, 1.2, start=0.4, program_left_s=1.0)   # the game reports the sequence still playing
assert agent.seen == ['new game'], agent.seen

# 3. A new game (clock back near 0) resets per-game state and wakes the player.
agent.memory['note'] = 'old game'
play(agent, 0.4, start=0.0)
assert agent.memory['note'] is None and agent.library == [] and agent.seen[-1] == 'new game', (agent.memory, agent.seen)

# 4. A lasting scene change stops the controller; a controller played there, so it ended an attempt.
agent = FakeModel([{'controller': 'def control(frame, mem): return {"tool": "skip"}'}])
play(agent, 1.4)
play(agent, 1.6, start=1.4, color=(200, 200, 200))
assert agent.controller is None and any(e.startswith('game over or next level: play screen #0 gave way to screen #1') for e in agent.seen), agent.seen

# 5. A refused controller action stops the controller and tells the player why.
agent = FakeModel([{'controller': 'def control(frame, mem): return {"tool": "click", "params": {"x": 1, "y": 1}}'}])
play(agent, 0.6)
play(agent, 0.4, start=0.6, last_action={'tool': 'click', 'ok': False, 'error': 'x out of range'})
assert agent.controller is None and "the game refused the controller's action: x out of range" in agent.seen, agent.seen
print('core ok')

# 6. Stage 1, the writer: WRITE goes to the writer in the background, the player keeps playing meanwhile,
#    and the finished controller starts by itself because its screen still shows.
def player(agent, event):
    if not agent.library and agent.writing is None and not getattr(agent, 'asked', False):
        agent.asked = True
        return {'write': 'hold the pointer mid-screen'}
    return {'tool': 'press_key', 'params': {'key': 'a'}, 'updates': {'progress': ('score 5', 5.0)}}
agent = FakeModel(player)
agent.write_code, agent.write_s, agent.think_s = MOVE, 1.2, 0.8   # a reply is in flight when the controller starts
actions = play(agent, 3.4)
assert 'writer asked: hold the pointer mid-screen' in texts(agent), texts(agent)
assert any(e.startswith("writer's #1") and e.endswith('started') for e in texts(agent)), texts(agent)
assert agent.entry is agent.library[0] and agent.library[0]['goal'] == 'hold the pointer mid-screen', agent.library
assert agent.stats['steps while writing'] > 0 and agent.stats['skips while writing'] < agent.stats['steps while writing'], agent.stats
assert any(a.tool == 'press_key' for a in actions) and any(a.tool == 'move' for a in actions), actions   # played on
# the player's reply in flight when the controller started is from an older decision count: dropped, not played
assert agent.stats['player replies dropped'] >= 1 and agent.entry['status'] == 'running', (agent.stats, texts(agent))
assert actions[-1].tool == 'move', actions[-3:]   # the controller still plays at the end
assert agent.library[0]['readings'] == [], agent.library[0]['readings']   # the dropped reply's number is not its
print('writer ok')

# 6b. A controller finished after its screen went away is stored, not started.
agent = FakeModel(lambda agent, event: {'write': 'something'} if not agent.library and agent.writing is None
                  else {'tool': 'wait', 'params': {'duration_ms': 100}})
agent.write_code, agent.write_s = MOVE, 2.0
play(agent, 1.2)
play(agent, 2.6, start=1.2, color=(200, 200, 200))
assert agent.library and agent.library[0]['status'] == 'stored' and agent.controller is None, (agent.library, texts(agent))
print('stored ok')

# 7. Stage 2, the checker: every CHECK_S while a controller plays. Its REPLACE goes through only once the number
#    read stayed the same between two checks (the first, with one reading, is overruled); then the writer writes a
#    new one for the checker's reason (F50/F54: no variants).
autopilot.CHECK_S = 1
agent = FakeModel([{'controller': 'def control(frame, mem): return {"tool": "hold_keys", "params": {"keys": ["", "a"], "duration_ms": 200}}'}])
agent.verdict = {'verdict': 'REPLACE', 'reason': 'it never aims', 'reading': 5.0}
agent.write_code = MOVE
actions = play(agent, 3.4)
held = [a for a in actions if a.tool == 'hold_keys']
assert held and all(a.params['keys'] == ['a'] for a in held), actions   # empty key dropped
assert any(e.startswith('checker on #1: REPLACE') for e in texts(agent)), texts(agent)
assert agent.verdicts['REPLACE overruled'] >= 1 and agent.verdicts['REPLACE when flat or falling'] >= 1, agent.verdicts
assert any(e.startswith("writer's #2") for e in texts(agent)) and agent.library[1]['goal'] == 'replace #1: it never aims', texts(agent)

# 7d. A controller that crashes on its own is repaired with its error, at most REPAIRS times.
agent = FakeModel([{'controller': 'def control(frame, mem): return 1 / 0'}])
agent.repair_code = 'def control(frame, mem): return 1 / 0'
play(agent, 3.0)
assert 'ZeroDivisionError' in agent.repaired['error'] and 'repaired #1 as #2, started' in texts(agent), texts(agent)
assert [e.get('repairs', 0) for e in agent.library] == [0, 1, 2] and agent.entry is None, agent.library

# 7e. Play again after a game over seen only by the model: the best controller plays again, not a new one.
agent = FakeModel([])
agent._obs = obs(1.0)
best = agent._new_entry(MOVE, 1.0)
best.update(status='ok', readings=[(1.0, 10), (9.0, 90)], runtime=8.0)
for state in ('playing', 'menu', 'game_over'):
    agent._state(2.0, state, 'checker')
assert agent.over_seen and agent.controller is None, agent.memory['states']
agent._state(3.0, 'playing', 'player')
assert agent.entry is best and 'controller #1 plays again' in texts(agent), texts(agent)
# F61: the last working controller plays again however short its life was (a death cut it, which says nothing)
agent = FakeModel([])
agent._obs = obs(1.0)
short = agent._new_entry(MOVE, 1.0)
short.update(status='ok', runtime=0.6)
assert agent._restart_controller(2.0) is short and 'controller #1 plays again' in texts(agent), texts(agent)
# F65: a restart keeps the checker's clock: a controller that dies every few seconds is still judged
agent._stop(3.0, 'ok', 'died')
agent._restart_controller(5.0)
assert agent.controller_t == 2.0, agent.controller_t
# F66 1a: lives alike and short since the controller was made: no restart, the writer writes anew
agent = FakeModel([])
agent._obs = obs(1.0)
same = agent._new_entry(MOVE, 1.0)
same.update(status='ok', runtime=4.0)
agent.attempts, agent.over_times = [15.0, 4.0, 4.2, 3.9], [16.0, 21.0, 26.0, 31.0]
assert agent._same_lives(same) and agent._restart_controller(32.0) is None and same['status'] == 'same lives'
assert any('not restarted' in e for e in texts(agent)) and agent.writing.startswith('anew, not an edit of #1'), agent.writing
agent.attempts = [4.0, 4.0, 4.2, 3.9]   # every life alike from the start (a timer): no failure
assert not agent._same_lives(same)
agent.attempts, agent.over_times = [15.0, 4.0, 9.0, 3.9], [16.0, 21.0, 26.0, 31.0]
assert not agent._same_lives(same)
# F66 1b: the rules the first screen shows are kept for every role
agent = FakeModel([])
agent._obs = obs(1.0)
agent._got_analyst_note({'key': 'analyst:note', 'why': 'start'}, {'note': 'Type: arcade\nRules shown: Stay on the line. Avoid orange.'}, True, None, 1.0)
agent._got_analyst_note({'key': 'analyst:note', 'why': 'start'}, {'note': 'Type: arcade\nRules shown: none'}, True, None, 2.0)
assert agent.memory['rules'] == 'Stay on the line. Avoid orange.' and agent._view(2.0)['rules'] == agent.memory['rules']
# F66 2a: an input aimed at the same spot again in play is checked; two checks without change refuse the spot
assert autopilot.pointer_spot(autopilot.Action('click', {'x': 5, 'y': 6})) == (5, 6)
assert autopilot.pointer_spot(autopilot.Action('sequence', {'steps': [{'x': 7, 'y': 8, 'buttons': [], 'keys': []},
                                                                       {'keys': ['q'], 'duration_ms': 50}]})) == (7, 8)
assert autopilot.pointer_spot(autopilot.Action('press_key', {'key': 'q'})) is None
agent = FakeModel([])
agent._obs, agent._menu_now = obs(1.0), lambda: False
img = Image.new('RGB', (1000, 1000))
act = autopilot.Action('click', {'x': 470, 'y': 248})
assert not agent._dead_spot({}, act, 1.0, img) and agent.effect_due is None
assert not agent._dead_spot({'named': [('dig block', 470, 248)]}, act, 2.0, img) and agent.effect_due['name'] == 'dig block'
job = {'cell': agent.effect_due['cell'], 'grid': agent.effect_due['grid'], 'name': 'dig block'}
agent._got_jeff_effect(job, False, True, None, 4.0)
agent._got_jeff_effect(job, True, True, None, 8.0)    # a change in between: counted anew
agent._got_jeff_effect(job, False, True, None, 12.0)
assert not agent.dead_spots
agent._got_jeff_effect(job, False, True, None, 16.0)
assert agent.dead_spots and agent._dead_spot({}, act, 17.0, img) and agent.stats['dead spot refused'] == 1
assert not agent._dead_spot({}, act, 50.0, img)        # DEAD_SPOT_S later the spot is open again
# F66 4a: the best of a metric is kept when the metric switches away and back
agent = FakeModel([])
agent.memory['metrics'] = [{'metric': 'Score', 'direction': 'higher', 'prediction': ''},
                           {'metric': 'Highscore', 'direction': 'higher', 'prediction': ''}]
agent.memory['numbers'] = [(1.0, 5.0), (2.0, 13.0)]
agent._keep_best('Score')
agent.memory['numbers'], agent.memory['metric_i'] = [(3.0, 43.0)], 1
assert agent.best_reading() == 43.0
agent.memory['numbers'], agent.memory['metric_i'] = [(4.0, 2.0)], 0
assert agent.best_reading() == 13.0, agent.best_reading()
# F61: a supply the game uses up is never the first metric guess, unless more of it is the aim
battery = {'metric': 'Battery', 'direction': 'survive', 'prediction': ''}
floor = {'metric': 'Floor', 'direction': 'higher', 'prediction': ''}
energy = {'metric': 'Energy', 'direction': 'higher', 'prediction': ''}
assert autopilot.supplies_last([battery, floor]) == [floor, battery]
assert autopilot.supplies_last([energy, floor]) == [energy, floor] and autopilot.supplies_last([floor]) == [floor]

# 7f. One sighting of a menu makes the checker look again at once; two end the attempt; play again restarts the best.
agent = FakeModel([])
agent._obs = obs(1.0)
parent = agent._new_entry(MOVE, 1.0)
parent.update(status='ok', readings=[(1.0, 10), (9.0, 90)], runtime=8.0)
agent._start(parent, 10.0)
agent._state(11.0, 'playing', 'checker')
agent._state(12.0, 'menu', 'checker')
assert agent.controller_t <= 12.0 - autopilot.CHECK_S and not agent.over_seen   # one sighting: look again at once
agent._state(13.0, 'menu', 'player')
assert agent.over_seen and agent.entry is None, agent.library
agent._state(15.0, 'playing', 'player')
assert agent.entry is parent, (agent.entry, texts(agent))

# 7g. What shows right after a switch is the last controller's doing: no reading, death or game over counts
#     for the new one within SETTLE_S, and the parent is compared without its own first SETTLE_S.
autopilot.SETTLE_S = 3
agent = FakeModel([])
agent._obs = obs(1.0)
parent = agent._new_entry(MOVE, 1.0)
agent._start(parent, 10.0)
agent._got_checker({'entry': 1, 't': 11.0}, {'verdict': 'KEEP', 'reason': '', 'reading': 5}, True, None, 12.0)
agent._got_checker({'entry': 1, 't': 14.0}, {'verdict': 'KEEP', 'reason': '', 'reading': 6}, True, None, 15.0)
assert parent['readings'] == [(14.0, 6)], parent['readings']
autopilot.SETTLE_S = 0

# 7h. The gain per minute is measured per attempt: the number's reset at a game over is no loss.
# 7i. A menu's number is no play.
agent = FakeModel([])
agent._obs = obs(1.0)
parent = agent._new_entry(MOVE, 1.0)
agent._start(parent, 10.0)
agent._got_checker({'entry': 1, 't': 18.0}, {'verdict': 'KEEP', 'reason': '', 'reading': 3}, True, None, 19.0)
agent._got_checker({'entry': 1, 't': 20.0}, {'verdict': 'KEEP', 'reason': '', 'reading': 0, 'state': 'menu'}, True, None, 21.0)
assert parent['readings'] == [(18.0, 3)] and agent.read_in_play, parent['readings']

# v24: a controller the checker sees on a menu MENU_CHECKS times in a row (no play before: rainbow) is stopped; the
#      player starts the game
agent = FakeModel([])
agent._obs = obs(1.0)
agent._start(agent._new_entry(MOVE, 1.0), 2.0)
agent._got_checker({'entry': 1, 't': 5.0}, {'verdict': 'REPLACE', 'reason': 'on the menu', 'state': 'menu'}, True, None, 6.0)
agent._got_checker({'entry': 1, 't': 8.0}, {'verdict': 'KEEP', 'reason': '', 'state': 'loading'}, True, None, 9.0)
agent._got_checker({'entry': 1, 't': 11.0}, {'verdict': 'REPLACE', 'reason': 'on the menu', 'state': 'menu'}, True, None, 12.0)
assert agent.entry is agent.library[0], texts(agent)   # not in a row
agent._got_checker({'entry': 1, 't': 14.0}, {'verdict': 'REPLACE', 'reason': 'on the menu', 'state': 'menu'}, True, None, 15.0)
assert agent.entry is None and agent.library[0]['status'] == 'menu', texts(agent)

# 7j. A round that simply ends (level_end) ends the attempt but is no death.
agent = FakeModel([])
agent._obs = obs(1.0)
parent = agent._new_entry(MOVE, 1.0)
agent._start(parent, 10.0)
for when, state in ((21.0, 'playing'), (30.0, 'level_end'), (31.0, 'menu')):
    agent._state(when, state, 'checker')
assert not agent.deaths and not any(w == 'death' for *_, w in agent.gains), (agent.library, texts(agent))
assert agent.stats['game over by round end'] == 1 and len(agent.attempts) == 1, agent.stats

# 7k. The start helper tries a start input every HELP_EVERY_S until play shows, and keeps the one that left.
autopilot.HELP_S = 6
agent = FakeModel([{'tool': 'click', 'params': {'x': 1, 'y': 1}}])
agent.think_s = 0.01
actions = [agent.step(obs(i * 0.2), []) for i in range(5)]
assert not any(a.tool == 'click' and a.params == {'x': 1, 'y': 1} for a in actions), actions   # the reply waits
tried = [a for a in actions if a.tool != 'skip']
assert [a.params.get('key') for a in tried[:2]] == ['Space', 'Enter'] and len(tried) == 3, actions
agent.step(obs(1.2, color=(200, 200, 200)), [])
agent.step(obs(1.4, color=(200, 200, 200)), [])
assert agent.left_start_t is not None and agent.start_exit == [tried[-1]], (agent.left_start_t, agent.start_exit)
assert agent.step(obs(1.6, color=(200, 200, 200)), []).tool == 'skip'   # play shows: the helper is done
for i in range(9, 20):   # back on the start screen without any play seen: a menu, not a game over
    agent.step(obs(i * 0.2), [])
assert agent.start_exit == [] and not agent.attempts and not agent.queue, (agent.start_exit, agent.attempts)
autopilot.HELP_S = 0

# 7l. Package A-E.
import numpy as np
from PIL import Image
still = np.zeros((64, 64), np.float32)
# A: the helper's input led to a still screen the model calls a menu: Escape, then the same input again.
agent = Agent()
agent.left_start, agent.helper_exit, agent.left_at, agent.help_prev = True, True, 1.0, still
agent.helper_last = 'the click'
agent.memory['states'].append((2.0, 'menu', 'player'))
agent._verify_help(3.0, still)
assert agent.queue[0].params['key'] == 'Escape' and agent.stats['helper back-outs'] == 1, agent.queue
agent.queue = []
agent._verify_help(4.2, still)
assert agent.queue == ['the click'] and agent.help_back == -1, agent.queue
# B (F52): each window of play goes to the layer that played most of it, with its progress points; after LAYER_MIN
#    windows each the player's clearly higher points per minute give it priority, no controller restarts.
agent = Agent()
t = 0.0
for layer, points in [('controller', 0.0), ('player', 1.0)] * autopilot.LAYER_MIN:
    agent.att_steps[layer] = 10
    agent._layer_window(t + 10)                      # not a whole window yet: nothing filed
    assert sum(map(len, agent.layers.values())) < 2 * autopilot.LAYER_MIN and agent.att_steps[layer] == 10
    agent._gain(t + 15, t + 15, points, 'stage')
    t += autopilot.LAYER_WINDOW_S
    agent._layer_window(t)
assert agent.prefer == 'player' and agent._restart_controller(t + 1) is None, (agent.layers, agent.prefer)
assert agent.layers['player'][0] == (30.0, 1.0), agent.layers
agent._layer_window(t + autopilot.LAYER_WINDOW_S)   # a window all on menus (no play steps) is nobody's
assert len(agent.layers['player']) == len(agent.layers['controller']) == autopilot.LAYER_MIN, agent.layers
agent = Agent()                                     # a noisy tie (1.0 vs 1.1 points per window) decides nothing
for k, (layer, points) in enumerate([('controller', 1.0), ('player', 1.1)] * autopilot.LAYER_MIN):
    agent.att_steps[layer] = 10
    agent._gain(30.0 * k + 5, 30.0 * k + 5, points, 'stage')
    agent._layer_window(30.0 * (k + 1))
assert agent.prefer is None, agent.layers
# D: the same resource named twice by lessons becomes a constraint.
agent = Agent()
for _ in range(2):
    agent._got_analyst_lesson({}, {'lesson': 'The run ended because the battery reached 0'}, True, None, 5.0)
assert len(agent.memory['constraints']) == 1 and 'battery' in agent.memory['constraints'][0], agent.memory['constraints']
# E: a frozen screen despite inputs gets the fixed list once, and a change afterwards is counted.
agent = Agent()
agent.last_input_t = 2.0
image = Image.new('RGB', (64, 48))
for i in range(9):
    agent._unstick(float(i), still, image)
assert [a.tool for a in agent.queue] == ['click', 'press_key', 'press_key', 'press_key'] and agent.stats['unstick runs'] == 1
agent._unstick(9.0, still + 50, image)
assert agent.stats['unstick changed the screen'] == 1, agent.stats
agent = Agent()   # U1: not in a game that waits for input (glitched_15: Escape opened the help, Space resets it)
agent.memory['note'], agent.last_input_t = 'Type: puzzle', 2.0
for i in range(9):
    agent._unstick(float(i), still, image)
assert agent.queue == [] and agent.stats['unstick runs'] == 0
print('package ok')

agent = Agent()   # F54 C4: gain_between filters by event name (verify asks the number's own events)
agent.gains = [(0.0, 10.0, 0.5, 'number 5'), (12.0, 12.0, 1.0, 'stage 1'), (20.0, 20.0, -1.0, 'death')]
assert agent.gain_between(0, 30, 'number') == 0.5 and agent.gain_between(0, 30, 'stage') == 1.0
assert agent.gain_between(0, 30) == 0.5 and agent.gain_between(5, 30, 'number') == 0.25
print('improve ok')

# 7b. A rising number is never replaced, whatever the checker says; unknown numbers neither.
reading = iter(range(10, 1000, 10))
agent = FakeModel([{'controller': MOVE}])
agent.verdict = lambda view: {'verdict': 'REPLACE', 'reason': 'try harder', 'reading': next(reading)}
play(agent, 3.4)
assert agent.entry is agent.library[0] and agent.writing is None, texts(agent)
assert not agent.verdicts['REPLACE when rising'] and agent.verdicts['KEEP when rising'] >= 1, agent.verdicts
# F68 3: after DEATH_LOOP_LIVES lost lives, a rise within this life is not 'rising' unless it beats the earlier best
agent = Agent()
entry = agent._new_entry(MOVE, 0.0)
agent.over_times, agent.memory['numbers'] = [10.0, 20.0], [(25.0, 20.0)]
agent.gains = [(22.0, 25.0, 0.3, 'number 20')]
entry['readings'], entry['check_t'] = [(5.0, 30.0), (15.0, 40.0), (25.0, 20.0)], 22.0
agent._got_checker({'entry': entry['id'], 't': 26.0}, {'verdict': 'KEEP', 'reason': 'ok', 'reading': None}, True, None, 26.0)
assert agent.verdicts['KEEP when flat or falling'] == 1, agent.verdicts
entry['readings'].append((26.5, 45.0))
agent._got_checker({'entry': entry['id'], 't': 27.0}, {'verdict': 'KEEP', 'reason': 'ok', 'reading': None}, True, None, 27.0)
assert agent.verdicts['KEEP when rising'] == 1, agent.verdicts
# F74 1: a controller's hold_keys with a mouse button and a position plays as the sequence it means
choice = {'tool': 'hold_keys', 'params': {'keys': [], 'buttons': ['left', 'Space'], 'x': 40, 'y': 30, 'duration_ms': 200}}
stats = Counter()
params = autopilot.held_as_sequence(choice, stats)
assert choice['tool'] == 'sequence' and params['steps'][0] == {'keys': ['Space'], 'buttons': ['left'], 'x': 40, 'y': 30, 'duration_ms': 200}, params
assert params['steps'][-1] == {'keys': [], 'buttons': [], 'duration_ms': 50} and stats['controller actions repaired'] == 1
plain = {'tool': 'hold_keys', 'params': {'keys': ['ArrowUp'], 'duration_ms': 300}}
assert autopilot.held_as_sequence(plain) == {'keys': ['ArrowUp'], 'duration_ms': 300} and plain['tool'] == 'hold_keys'
# F74 3: a note revised while a menu or result screen showed does not lock thinking
agent = Agent()
agent.memory['states'] = [(1.0, 'playing', 'player'), (24.0, 'game_over', 'player')]
agent._obs = obs(25.0)
agent._job('analyst:note', 'analyst', lambda *a: None, obs(25.0), why='time')
job = agent.jobs[-1]
assert job['off_play'] is True
agent.memory['states'].append((28.0, 'playing', 'player'))
agent._got_analyst_note(job, {'note': 'Type: x\nWaits: yes', 'waits': True}, True, obs(30.0), 30.0)
assert agent.locked is None and agent.lock_retry, agent.locked
agent._got_analyst_note({**job, 'off_play': False}, {'note': 'Type: x\nWaits: yes', 'waits': True}, True, obs(40.0), 40.0)
assert agent.locked is True   # a note written in play locks as before (F44)
# F74 5b: a reading far above the best waits for a second one near it
agent = Agent()
for s_, v in ((1.0, 1.0), (2.0, 2.0)):
    agent._read(s_, v, 'playing')
agent._read(3.0, 50.0, 'playing')
assert agent.best_reading() == 2.0 and agent.stats['readings held'] == 1
agent._read(4.0, 2.0, 'playing')
agent._read(5.0, 50.0, 'playing')
assert agent.best_reading() == 2.0 and agent.stats['readings held'] == 2   # a lone outlier again: still held
agent._read(6.0, 40.0, 'playing')
assert agent.best_reading() == 50.0 and agent.stats['readings confirmed'] == 1, agent.memory['numbers']
# F77: the diagnostics of an attempt: lives with their controller, the gap to the next controller, lessons
agent = Agent()
agent._obs = obs(1.0)
agent.memory['states'] = [(2.0, 'playing', 'player')]
agent.entry, agent.controller_start = agent._new_entry(MOVE, 0.0), 2.0
agent._end_attempt(10.0, 'test', 'state')
agent.events += [(12.5, 'controller #1 plays again'), (13.0, 'lesson: dodge earlier'), (20.0, 'your last reply failed: x 12')]
agent._got_analyst_lesson({}, {'lesson': 'dodge earlier'}, True, None, 13.0)
agent.over_seen = False
agent._end_attempt(30.0, 'test', 'state')
d = agent.diagnostics(31.0)
assert d['4 lives (end s, length s, cause, controller)'][0] == (10.0, 10.0, 'state', 1), d
assert d['4 seconds from a death to the next controller start'][0] == 2.5, d
assert d['5 distinct lessons / mean life before vs after the first lesson'][0] == 1 and d['1 start: first playing at s / ever played / start helper inputs / menu stuck tries / back on start'][0] == 2.0
assert d['1 failures by kind'] == {'your last reply failed: x #': 1}, d['1 failures by kind']
json.dumps(d, default=str)   # the notebooks print it as JSON
# F78/F80: the state judge (a variant), with the v29/v30 cases. Only the judge sets the state; the others are hints.
# Its verdict is smoothed over JUDGE_SMOOTH looks (F80 E3); 'answered' is read later and locally (E2).
class Judged(Agent):
    def judging(self):
        return True
def judged(t, verdict, p=0.9, **m):
    measured = {'change': 0.0, 'input': False, 'answered': None, 'start': 0.5, 'over': None, 'counter': False, 'box': None, **m}
    agent._got_judge(t, {'t': t, 'measured': measured, 'image': b'jpeg'}, verdict, p)
agent = Judged()
agent._obs = obs(1.0)
agent._state(0.2, 'playing', 'player')   # falling_down: the player says play at 0.2 s on a still start screen
assert agent.memory['states'] == [] and agent.stats['player said playing, judge None'] == 1
judged(1.0, 'playing', input=True, answered=False, start=0.0)   # the judge, too, but the screen is the start screen
assert agent.judged is None and agent.stats['judge vs measurement disagreed'] == 1
for k in range(3):
    judged(2.0 + k, 'menu', start=0.0)
assert agent.judged == 'menu'
judged(5.0, 'playing', input=True, answered=True, start=0.4)   # one look of play after three of menu: smoothed away
assert agent.judged == 'menu'
judged(6.0, 'playing', input=True, answered=True, start=0.4)   # two of three: play, answered input as evidence
assert agent.judged == 'playing' and agent.memory['states'][-1][1:] == ('playing', 'judge') and agent.was_playing
judged(7.0, 'playing', start=0.4)
judged(8.0, 'menu', p=0.95, start=0.4)   # a still puzzle without input: one 'menu' does not leave play
assert agent.judged == 'playing'
judged(9.0, 'playing', start=0.4)
# hyperspace: game over seen twice in three looks: the run ends; its screen becomes the game-over reference
judged(20.0, 'game_over', start=0.4)
assert agent.judged == 'playing'
judged(21.0, 'game_over', start=0.4)
judged(21.5, 'game_over', start=0.4)
assert agent.judged == 'game_over' and agent.over_seen and agent.attempts and agent.over_ref == b'jpeg', agent.events[-3:]
judged(22.0, 'playing', p=0.6, start=0.4)   # a blinking 'GO' read as play once: no flip back (v30: 7 flips)
assert agent.judged == 'game_over'
assert any(e.startswith('judge: game_over') for _, e in agent.events)
# every state question reads the judge: the menu view, the 'said menu' of the lock, and a game over the pixels saw
assert agent._menu_now() and not agent._said_menu()
for k in range(3):
    judged(30.0 + k, 'playing', input=True, answered=True, start=0.4)
agent.over_seen = False
assert not agent._menu_now() and agent.judged == 'playing'
agent._end_attempt(40.0, 'the start screen shows again', 'start screen')
assert agent.judged == 'game_over' and agent.memory['states'][-1][1:] == ('game_over', 'judge') and agent._menu_now()
assert agent.stats['judge state set by start screen'] == 1
# F80 E4 (logged only): play named without evidence for JUDGE_PROBATION_S would fall back (falling_down)
agent = Judged()
agent._obs = obs(1.0)
judged(1.0, 'playing', p=0.98, start=0.05)   # sure, and nothing measured against it: play, on probation
assert agent.judged == 'playing' and agent.probation == 1.0
judged(1.0 + autopilot.JUDGE_PROBATION_S, 'playing', p=0.98, start=0.05)
assert agent.stats['judge probation would fall back'] == 1 and agent.judged == 'playing'   # logged, not acted on
# F80 E2: the answer is read around the click (or the self, or anywhere), beyond the screen's own motion there;
# review 4: without 2 quiet pairs the own motion is unknown, so is the answer
agent = Judged()
still, moving = np.zeros((32, 32), np.float32), np.zeros((32, 32), np.float32)
moving[12:20, 12:20] = 255
assert agent._answered([{'t': 0, 'small': still, 'at': (500, 500)}], moving) == (None, None)
agent.judge_quiet = [(still, still), (still, still)]
assert agent._answered([{'t': 0, 'small': still, 'at': (500, 500)}], moving) == (True, ['click', 'all'])
far = np.zeros((32, 32), np.float32)
far[0:8, 0:8] = 255   # review 5: a click that acts elsewhere is answered too (anywhere)
assert agent._answered([{'t': 0, 'small': still, 'at': (900, 900)}], far) == (True, ['all'])
agent.judge_quiet = [(moving, still), (moving, still)]   # the same motion without input: no answer
assert agent._answered([{'t': 0, 'small': still, 'at': (500, 500)}], moving) == (False, [])
# F80 E1 + review 3: the progress display box, from the pixels: a step that then stays counts, flicker does not
agent = Judged()
agent.memory['display_box'] = (0, 0, 200, 50)
dark, lit = Image.new('RGB', (400, 300)), Image.new('RGB', (400, 300))
lit.paste((255, 255, 255), (0, 0, 60, 15))
assert agent._box_moved(dark) is None and agent._box_moved(dark) is None   # fewer than three looks
assert agent._box_moved(lit) is False      # dark, dark, lit: changed, not yet stable
assert agent._box_moved(lit) is True       # dark, lit, lit: a step that stayed
for k in range(4):   # flicker: lit, dark, lit, dark ...
    assert agent._box_moved(dark if k % 2 == 0 else lit) is False
# review 2: the box supports play but never vetoes a game over (hyperspace's 'GO' blinks between the numbers)
agent = Judged()
agent._obs = obs(1.0)
agent.judged = 'playing'
for k in range(3):
    judged(10.0 + k, 'game_over', start=0.4, box=True)
assert agent.judged == 'game_over'
# v31: with the judge on, whole steps run without an agent error and inputs reach the game and the judge
agent = Judged()
agent.judge_state = lambda *a: ('menu', 0.9)
actions = play(agent, 3.0)
assert not [e for _, e in agent.events if e.startswith('agent error')], [e for _, e in agent.events if 'error' in e][:3]
assert any(a is not None for a in actions) and agent.stats['judge calls'] >= 2, agent.stats['judge calls']
# F81 B (review): the judge's paths over whole steps: menu, menu, play, play, game over, game over
class Scripted(Judged):
    def __init__(self, verdicts):
        self.script = list(verdicts)   # not 'verdicts': the agent counts the checker's verdicts under that name
        super().__init__()
    def judge_state(self, *a):
        return self.script.pop(0) if len(self.script) > 1 else self.script[0]
agent = Scripted([('menu', 0.95), ('menu', 0.95), ('playing', 0.95), ('playing', 0.95), ('playing', 0.95),
                  ('game_over', 0.95), ('game_over', 0.95), ('game_over', 0.95)])
agent.seed = 'def control(frame, mem):\n    return None\n'
play(agent, 12.0)
texts_ = [(t, e) for t, e in agent.events]
assert not [e for _, e in texts_ if e.startswith('agent error')] and not agent.stats['agent errors'], texts_[-5:]
play_t = next(t for t, e in texts_ if e.startswith('judge:') and e.endswith('now playing'))
seed_t = next((t for t, e in texts_ if e.startswith('seed controller')), None)
assert seed_t is not None and seed_t >= play_t, (seed_t, play_t)
assert not any('the player sees play' in e for _, e in texts_)   # the helper stops on the judge only
assert all(t >= play_t for t, e in texts_ if 'the judge sees play' in e)
assert agent.judged == 'game_over' and agent.attempts, (agent.judged, agent.attempts, texts_[-4:])
# ... unclear and loading in between keep the state and break nothing
agent = Scripted([('menu', 0.95), ('menu', 0.95), ('unclear', 0.9), ('loading', 0.9), ('menu', 0.95)])
play(agent, 6.0)
assert agent.judged == 'menu' and not agent.stats['agent errors'], agent.events[-3:]
# review 1: steady input every 0.1 s cannot starve the judge: it still looks at least every 2 x JUDGE_EVERY_S
agent = Judged()
agent.judge_state = lambda *a: ('playing', 0.9)
frame = Image.new('RGB', (64, 48))
for k in range(50):
    t_ = round(0.1 * k, 1)
    agent.last_input_t = t_
    if not agent.judge_inputs:
        agent.judge_inputs.append({'t': t_, 'small': autopilot.preview(frame), 'at': None})
    agent._judge_tick(t_, obs(t_), frame)
    if agent.judge_job:
        agent.judge_job['future'].result()
assert agent.stats['judge calls'] >= 3, agent.stats['judge calls']
assert any(m['input'] for _, _, _, m, _, _ in agent.judge_log), agent.judge_log[:3]
# F70 4: an input that changed nothing opens RELOOK_S of looking named clicks up again
agent = Agent()
agent._got_jeff_effect({'cell': (1, 1), 'grid': (100, 100), 'name': ''}, False, True, None, 10.0)
assert agent._view(10.0 + autopilot.RELOOK_S - 1)['relook'] and not agent._view(10.0 + autopilot.RELOOK_S + 1)['relook']
# F70 A/B: an action with an order for a controller plays and starts the writer (if none writes)
agent = Agent()
agent._obs = obs(1.0)
action = agent._apply({'tool': 'press_key', 'params': {'key': 'Space'}, 'also_write': 'dodge', 'write_from': 'xml'}, 1.0, None)
assert action.tool == 'press_key' and agent.writing == 'dodge' and agent.stats['xml writes'] == 1, (action, agent.stats)
agent._apply({'tool': 'press_key', 'params': {'key': 'Space'}, 'also_write': 'other', 'write_from': 'line'}, 2.0, None)
assert agent.writing == 'dodge' and agent.stats['line writes with an action'] == 1   # one writer at a time
agent = FakeModel([{'controller': MOVE}])
agent.verdict = {'verdict': 'REPLACE', 'reason': 'no idea', 'reading': None}
play(agent, 2.4)
assert agent.entry is agent.library[0] and agent.verdicts['KEEP when unknown'] >= 1, agent.verdicts
autopilot.CHECK_S = 10

# 7c. A checker's number is filed under the time of its screenshot, not of its arrival.
agent = Agent()
agent.library.append({'id': 1, 'readings': []})
agent._got_checker({'entry': 1, 't': 1.0}, {'verdict': 'KEEP', 'reason': '', 'reading': 9}, True, None, 3.0)
assert agent.library[0]['readings'] == [(1.0, 9)], agent.library[0]['readings']
print('checker ok')

# 7m. F52, the evaluator: ONE progress signal. The number read: a change up to the game's best counts REPEAT_W, past
#     it fully, scaled by the larger of the best and the new number, spread over the time between the readings; a new
#     attempt's first number is no loss; a menu's number is no play.
agent = Agent()
agent._read(0.0, 0, 'playing')
agent._read(10.0, 100, 'playing')                           # the first climb from 0: one stage's worth
assert abs(agent.gain_between(-1, 99) - 1.0) < 1e-9 and abs(agent.gain_between(0, 5) - 0.5) < 1e-9, agent.gains
agent.over_times.append(20.0)
agent._read(21.0, 0, 'playing')                             # a new attempt starts at 0: no event
agent._read(31.0, 50, 'playing')                            # below the best (100): REPEAT_W of 50 / 100
agent._read(32.0, 999, 'menu')                              # a menu's number: no event
assert abs(agent.gain_between(20, 40) - autopilot.REPEAT_W * 0.5) < 1e-9 and len(agent.gains) == 2, agent.gains
agent._read(41.0, 200, 'playing')                           # 50 -> 100 repeated, 100 -> 200 new: of 200
assert abs(agent.gain_between(31, 41) - (autopilot.REPEAT_W * 50 + 100) / 200) < 1e-9, agent.gains
agent._read(36.0, 7, 'playing')                             # older than the last reading (a slow role): no event
assert len(agent.gains) == 3 and agent.record == 200, agent.gains
# ... a death counts DEATH_POINTS only where no number is read; with one, the number shows it already
agent._obs = obs(50.0)
agent._end_attempt(50.0, 'test', 'state')
assert not any(w == 'death' for *_, w in agent.gains), agent.gains
agent = Agent()
agent._obs = obs(5.0)
agent._end_attempt(5.0, 'test', 'state')
assert agent.gains == [(5.0, 5.0, autopilot.DEATH_POINTS, 'death')], agent.gains
# ... stages: the first list a note brings is kept (a stage about movement is dropped), later notes change nothing;
#     F53: Jeff asks the unreached stages in turn; after a yes the same stage at once (no STAGE_CHECK_S wait);
#     STAGE_CONFIRM yes in a row for one stage reach it, dated at its first yes; a no resets that stage's count.
class Seer(Agent):
    def __init__(self, answers):
        self.answers, self.asked = answers, []
        super().__init__()

    def trigger(self, obs, condition):
        self.asked.append(condition)
        answer = self.answers(condition) if callable(self.answers) else self.answers.pop(0) if self.answers else False
        return answer
def run_stages(agent, times):
    for t in times:
        agent._check_stage(obs(t), t)
        agent.stage_job and agent.stage_job['future'].result()
agent = Seer([True, False, False, True, True])
agent._got_analyst_note({'why': 'start'}, {'note': 'x', 'stages': ['the player moves right', 'level 2 shows',
                                                                   'the boss is beaten']}, True, obs(1.0), 1.0)
agent._got_analyst_note({'why': 'start'}, {'note': 'x', 'stages': ['something else']}, True, obs(2.0), 2.0)
assert [st['text'] for st in agent.memory['stages']] == ['level 2 shows', 'the boss is beaten'], agent.memory['stages']
run_stages(agent, [0.0, 1.0, 2.0, 5.0, 10.0, 11.0, 12.0, 15.0])
# 0 yes -> 1 at once: no (reset) -> 2 too soon -> 5 boss: no -> 10 level 2: yes -> 11 at once: yes, reached at 10
assert agent.asked == ['level 2 shows'] * 2 + ['the boss is beaten'] + ['level 2 shows'] * 2 + ['the boss is beaten'], agent.asked
assert agent.memory['stages'][0]['t'] == 10.0 and agent.gains == [(10.0, 10.0, 1.0, 'stage 1')], agent.gains
assert 'stage 1 reached: level 2 shows' in texts(agent) and agent.progress_t == 10.0, texts(agent)
assert agent.stats['stage checks'] == 6, agent.stats
# ... the blocking case (v25 katamov): stage 1 never confirmed, stage 3 on screen; it is reached all the same
agent = Seer(lambda c: c == 'level 2 shows')
agent.memory['stages'] = [{'text': t, 't': None} for t in ('the first bomb is dropped', 'a crate is owned', 'level 2 shows')]
run_stages(agent, [5.0 * k for k in range(8)])
assert agent.memory['stages'][2]['t'] is not None and agent.memory['stages'][0]['t'] is None, agent.memory['stages']
assert agent.gains == [(10.0, 10.0, 1.0, 'stage 3')] and agent.asked[:4] == [
    'the first bomb is dropped', 'a crate is owned', 'level 2 shows', 'level 2 shows'], (agent.gains, agent.asked)
# ... a short screen (v25: a level end shown ~2.4 s): two steps 1 s apart confirm it; a yes for one stage does not
#     count for another, and a no on one stage leaves another's count alone
agent = Seer(lambda c: c == 'level 2 shows' and agent.asking_t < 4.0)
agent.memory['stages'] = [{'text': 'level 2 shows', 't': None}]
for t in (2.0, 3.0, 4.0, 5.0):
    agent.asking_t = t
    run_stages(agent, [t])
assert agent.gains == [(2.0, 2.0, 1.0, 'stage 1')], agent.gains
from concurrent.futures import Future
def answered(yes):
    f = Future()
    f.set_result(yes)
    return f
agent = Seer([])
agent.memory['stages'] = [{'text': 'a', 't': None}, {'text': 'b', 't': None}]
agent.stage_yes, agent.stage_first = {0: 1}, {0: 3.0}                 # stage a: one yes so far
agent.stage_job = {'stage': agent.memory['stages'][1], 't': 4.0, 'future': answered(True)}
agent._check_stage(obs(4.5), 4.5)                                   # a yes for b is b's first, not a's second
assert agent.gains == [] and agent.stage_yes == {0: 1, 1: 1} and agent.asked == ['a'], (agent.gains, agent.stage_yes)
agent.stage_job['future'].result()
agent.stage_job = {'stage': agent.memory['stages'][1], 't': 5.0, 'future': answered(False)}
agent._check_stage(obs(5.5), 5.5)                                   # a no for b leaves a's count alone
assert agent.stage_yes == {0: 1, 1: 0} and agent.stage_first[0] == 3.0, agent.stage_yes
# ... a controller's gain() is its points per minute while it played; _best restarts by it
agent = Agent()
agent._obs = obs(1.0)
e1, e2 = agent._new_entry(MOVE, 1.0), agent._new_entry(MOVE, 1.0)
agent._start(e1, 0.0)
agent._gain(30.0, 30.0, 1.0, 'stage 1')
agent._start(e2, 60.0)                                      # e1's 60 s: 1 point per minute
agent._stop(90.0, 'ok', 'test')                             # e2's 30 s: none
agent.last_t = 90.0
assert agent.gain(e1) == 1.0 and agent.gain(e2) == 0.0 and e1['spans'] == [[0.0, 60.0]], (e1, agent.gains)
assert agent._best(e1['scene'], 90.0) is e1, agent.library
# ... the checker's REPLACE goes through only when no progress came since this controller's last check: a stage
#     reached between two checks counts as rising, though no number was read
agent = FakeModel([])
agent._obs = obs(1.0)
agent.memory['stages'] = [{'text': 'level 2 shows', 't': None}]
agent._start(agent._new_entry(MOVE, 1.0), 1.0)
check = {'verdict': 'REPLACE', 'reason': 'x', 'reading': None, 'state': 'playing'}
agent._got_checker({'entry': 1, 't': 5.0}, dict(check), True, obs(5.0), 5.0)
agent._gain(7.0, 7.0, 1.0, 'stage 1')
agent._got_checker({'entry': 1, 't': 10.0}, dict(check), True, obs(10.0), 10.0)
assert agent.verdicts['KEEP when unknown'] == agent.verdicts['KEEP when rising'] == 1 and agent.writing is None, agent.verdicts
agent._got_checker({'entry': 1, 't': 15.0}, dict(check), True, obs(15.0), 15.0)
assert agent.verdicts['REPLACE when flat or falling'] == 1, agent.verdicts
# F54 A4: a revised note naming the same metric keeps its numbers, frontier and tests; another metric resets them
agent = Agent()
agent._obs = obs(1.0)
metric = lambda name: {'metric': name, 'direction': 'higher', 'prediction': ''}
agent._got_analyst_note({'why': 'start'}, {'note': 'x', 'metrics': [metric('Score')]}, True, obs(1.0), 1.0)
agent._read(2.0, 10, 'playing')
agent._read(3.0, 20, 'playing')
verify_t = agent.verify_t
agent._got_analyst_note({'why': 'start'}, {'note': 'y', 'metrics': [metric(' score ')]}, True, obs(4.0), 4.0)
assert agent.record == 20 and len(agent.memory['numbers']) == 2 and agent.verify_t == verify_t, agent.memory['numbers']
agent._got_analyst_note({'why': 'start'}, {'note': 'z', 'metrics': [metric('Coins')]}, True, obs(5.0), 5.0)
assert agent.record is None and agent.memory['numbers'] == [] and (agent.stats['metric kept'], agent.stats['metric reset']) == (1, 2)
# F54 B4: a learning run's later attempt starts with the first attempt's milestones, frozen
Agent.stages = ('level 2 shows',)
agent = Agent()
Agent.stages = ()
assert agent.memory['stages'] == [{'text': 'level 2 shows', 't': None}] and agent.stats['stages carried'] == 1
agent._got_analyst_note({'why': 'start'}, {'note': 'x', 'stages': ['something else']}, True, obs(1.0), 1.0)
assert [st['text'] for st in agent.memory['stages']] == ['level 2 shows'] and 'carried over' in texts(agent)[0]
print('F52 evaluator ok')

# 8. Stage 2, the analyst: the note at the start, a revision at the first scene change, then the control check;
#    the player is not held up meanwhile. The time from the first scene change to the first action is measured.
agent = FakeModel(lambda agent, event: {'tool': 'wait', 'params': {'duration_ms': 100}})
agent.note = 'Type: test\nProgress display: none'
agent.probe_plan = [('no input', None), ('Q', {'tool': 'press_key', 'params': {'key': 'q'}})]
play(agent, 1.4)
assert agent.memory['note'] == agent.note and 'analyst wrote the note (start)' in texts(agent), texts(agent)
actions = play(agent, 3.0, start=1.4, color=(200, 200, 200))
assert 'analyst wrote the note (scene)' in texts(agent), texts(agent)
assert any(a.tool == 'press_key' for a in actions), actions
assert agent.memory['probes'] == ['Q: not seen in these situations: alone; try it in others'], agent.memory['probes']
assert agent.first_play_delay is not None and agent.first_play_delay < 2, agent.first_play_delay
print('analyst ok')

# 8b. A key with a target is tried alone, after a move there and after a click there.
agent = FakeModel([{'probe': [('no input', None, None), ('Q', {'tool': 'press_key', 'params': {'key': 'q'}}, (10, 10))]}])
actions = play(agent, 6.0)
tools = [a.tool for a in actions if a.tool != 'skip']
assert tools[:5] == ['press_key', 'move', 'press_key', 'click', 'press_key'], tools
assert agent.memory['probes'] == ['Q: not seen in these situations: alone, after a move to the target, '
                                  'after a click on the target; try it in others'], agent.memory['probes']

# 8c. The summary: works (with the situation), unclear on a busy screen, and the mode from the screen alone.
agent = Agent()
agent.step(obs(0.0), [])
agent.probe_results = {'no input': [('alone', 0.0, 0.0)],
                       'Q': [('alone', 0.0, 0.0), ('after a move to the target', 0.002, 0.08)]}
agent._probe_summary(1.0)
assert agent.memory['probes'] == ['Q: works (after a move to the target: 0% of the screen, 8% round the pointer changed)'], agent.memory
agent.probe_results = {'no input': [('alone', 0.2, 0.2)], 'W': [('alone', 0.2, 0.2)]}
agent._probe_summary(2.0)
assert agent.memory['probes'] == ['W: unclear, the screen changes 20% on its own'], agent.memory
print('control check ok')

# 8d. Two game_over states in a row end the attempt, also without a pixel scene change; one per attempt.
agent = FakeModel(lambda agent, event: {'tool': 'wait', 'params': {'duration_ms': 100},
                                        'updates': {'state': 'game_over' if agent.last_t > 1 else 'playing'}})
play(agent, 3.0)
assert agent.stats['game over by state'] == 1 and len(agent.attempts) == 1 and agent.attempts[0] > 0.5, (agent.stats, agent.attempts)
assert any(e.startswith('game over or next level: the model saw game_over and game_over after play') for e in texts(agent)), texts(agent)

# 8e. The metric is an assumption: when its prediction fails, the second one takes over; direction lower ranks
#     a falling number as gain; a game waiting for input gets no controllers.
autopilot.VERIFY_S = 1
agent = FakeModel(lambda agent, event: {'tool': 'wait', 'params': {'duration_ms': 100}})
agent.note = 'Type: x'
agent.metrics = [{'metric': 'score', 'direction': 'higher', 'prediction': 'p'},
                 {'metric': 'time', 'direction': 'lower', 'prediction': 'q'}]
agent.holds = False
play(agent, 1.4)
play(agent, 3.0, start=1.4, color=(200, 200, 200))
assert agent.memory['metric_i'] == 1 and agent.stats['metric switches'] >= 1, (agent.memory['metric_i'], texts(agent))   # each new note renews the assumptions
agent.gains, agent.record, agent.last_read, agent.over_times = [], None, None, []   # F52: falling is progress here
agent._read(0.0, 50.0, 'playing')
agent._read(60.0, 20.0, 'playing')
assert abs(agent.gain_between(-1, 61) - 30 / 50) < 1e-9, agent.gains
autopilot.VERIFY_S = 30
agent.memory['mode'] = 'turn-based'   # only a hint: a WRITE still goes to the writer
assert agent._apply({'write': 'aim'}, 5.0, None) is None and agent.writing == 'aim'
print('state and metric ok')

# 8f. The mode comes from idle seconds during play, rolling: a still screen while nothing is put in reads
#     turn-based, a moving one real-time; a WRITE is never blocked.
agent = Agent()
for i in range(8):
    agent.step(obs(float(i)), [])   # the base Agent's player plays skip: nothing is put in
assert agent.memory['mode'] == 'turn-based', (agent.memory['mode'], list(agent.idle_moves))
for i in range(8, 30):
    agent.step(obs(float(i), red_x=5 + (7 * i) % 50), [])   # now it moves on its own
assert agent.memory['mode'] == 'real-time', (agent.memory['mode'], list(agent.idle_moves))
for i in range(30, 40):
    agent.step(obs(float(i)), [])   # a real-time game resting 10 s stays real-time (v19/v20, captain_katamov)
assert agent.memory['mode'] == 'real-time', (agent.memory['mode'], list(agent.idle_moves))
for i in range(40, 72):
    agent.step(obs(float(i)), [])   # ... a whole still window turns it
assert agent.memory['mode'] == 'turn-based', (agent.memory['mode'], list(agent.idle_moves))

# 8g. One game over per attempt on every path: the state path ends it, the pixel change after it does not count.
def states(agent, event):
    return {'tool': 'wait', 'params': {'duration_ms': 100}, 'updates': {'state': 'playing' if agent.last_t < 1 else 'game_over'}}
agent = FakeModel(states)
play(agent, 2.6)
play(agent, 2.0, start=2.6, color=(0, 0, 220))
assert len(agent.attempts) == 1 and agent.attempts[0] > 0.5, agent.attempts
assert agent.stats['game over by state'] == 1 and not agent.stats['game over by pixels'], agent.stats

# 8h. Menu twice after playing ends the attempt (a game that returns to its menu when a run ends).
agent = FakeModel(lambda agent, event: {'tool': 'wait', 'params': {'duration_ms': 100},
                                        'updates': {'state': 'playing' if agent.last_t < 1.2 else 'menu'}})
play(agent, 3.0)
assert any('the model saw menu and menu after play' in e for e in texts(agent)), texts(agent)
agent = FakeModel(lambda agent, event: {'tool': 'wait', 'params': {'duration_ms': 100}, 'updates': {'state': 'menu'}})
play(agent, 2.0)
assert not agent.attempts, agent.attempts   # a menu without play before it is no game over

# 8i. Model-free: the very first screen showing again after play ends the attempt, once.
agent = Agent()
for i, color in enumerate([(0, 0, 0)] * 2 + [(200, 200, 200)] * 3 + [(0, 0, 0)] * 3):
    agent.step(obs(float(i), color=color), [])
assert agent.stats['game over by start screen'] == 1 and len(agent.attempts) == 1, (agent.stats, agent.attempts)
# plan 31 b: a start screen shown only between the once-a-second signals (Space restarts at once) still ends it
agent = Agent()
for t, color in [(0.0, (0, 0, 0)), (1.0, (200, 200, 200)), (2.0, (200, 200, 200)), (2.3, (0, 0, 0)),
                 (3.0, (200, 200, 200)), (3.3, (200, 200, 200))]:
    agent.step(obs(t, color=color), [])
assert agent.stats['start screen between signals'] == 1 and agent.stats['game over by start screen'] == 1, agent.stats

# plan 31 d: while the model server refuses, the player is asked again every SERVER_RETRY_S, with one event
def refused(agent, event):
    if agent.last_t < 3.0:
        raise ConnectionRefusedError(111, 'Connection refused')
    return {'tool': 'wait', 'params': {'duration_ms': 100}}
agent = FakeModel(refused)
play(agent, 7.0)
down = [e for e in texts(agent) if 'model server does not answer' in e]
assert len(down) == 1 and not any(e.startswith('your last reply failed') for e in texts(agent)), texts(agent)
assert 1 <= agent.stats['server down replies'] <= 3, agent.stats['server down replies']   # 0.2 s each before: ~15
assert any('answers again' in e for e in texts(agent)) and agent.down_since is None, texts(agent)[-5:]

# 8j. The checker's "dead" lets REPLACE through only with a confirmed end state.
agent = FakeModel([{'controller': MOVE}])
autopilot.CHECK_S = 0.6
reading = iter(range(10, 1000, 10))
agent.verdict = lambda view: {'verdict': 'REPLACE', 'reason': 'x', 'reading': next(reading), 'dead': True, 'state': 'playing'}
play(agent, 2.6)
assert not agent.verdicts['REPLACE when rising'] and agent.writing is None, agent.verdicts
autopilot.CHECK_S = 10
print('block A ok')

# 8k. Block B: in a game that waits for input a sequence keeps at most 3 moves and the pause after the last;
#     in real time it stays whole, unless the note calls it a puzzle or strategy game (v16 glitched: read real-time).
move, pause = {'keys': ['ArrowRight'], 'duration_ms': 100}, {'keys': [], 'duration_ms': 250}
gray, white = Image.new('RGB', (64, 48), (90, 90, 90)), Image.new('RGB', (64, 48), (250, 250, 250))
agent = Agent()
agent.step(obs(0.0), [])
agent.locked = True   # F50: only the lock makes a thinking game
long = {'tool': 'sequence', 'params': {'steps': [move, pause] * 8}}
cut = agent._apply(long, 1.0, gray)
assert len(cut.params['steps']) == 6 and cut.params['steps'][-1] == pause, cut.params['steps']
assert 'sequence cut to 3 moves: the game waits for input' in texts(agent), texts(agent)
agent.locked, agent.last_move = None, None
agent.memory['note'] = 'Type: puzzle'   # before the lock a puzzle note plays real-time (F50)
assert len(agent._apply({'tool': 'sequence', 'params': {'steps': [move, pause] * 8}}, 2.0, gray).params['steps']) == 16
agent.locked = True
assert len(agent._apply({'tool': 'sequence', 'params': {'steps': [move, pause] * 8}}, 3.0, gray).params['steps']) == 6
# the same move again on an unchanged screen is refused, the player hears it without the move; after a change it runs
click = {'tool': 'sequence', 'params': {'steps': [{'buttons': ['left'], 'x': 300, 'y': 200, 'duration_ms': 100}, pause]},
         'named': [('Start game', 500, 400)]}
assert agent._apply(dict(click), 4.0, gray) is not None
assert agent._apply(dict(click), 5.0, gray) is None and agent.stats['repeats refused'] == 1
assert agent.wake.startswith('your last input changed nothing') and 'Start game' not in agent.wake
assert agent.memory['clicks'] == ['Start game at 500 400: nothing changed'], agent.memory['clicks']
assert agent._apply(dict(click), 6.0, white) is not None and agent.memory['clicks'] == ['Start game at 500 400: nothing changed']
agent._apply({'tool': 'sequence', 'params': {'steps': [move, pause]}}, 7.0, gray)
assert agent.memory['clicks'][-1] == 'Start game at 500 400: the screen changed', agent.memory['clicks']
# A: the world model survives a game over (the same level again) and is cleared when a round ends (a new level)
agent.memory['world'] = 'Goal: sort'
agent._end_attempt(7.5, 'dead', 'state')
assert agent.memory['world'] == 'Goal: sort'
agent.over_seen = False
agent._end_attempt(7.6, 'level done', 'round end')
assert agent.memory['world'] is None
agent.over_seen, agent.queue = False, []
# D: three clicks on gray at other spots that changed nothing make gray dead on this screen; another color still plays
agent.last_move, agent.dead, agent.wake = None, {}, None
spot = lambda x: {'tool': 'click', 'params': {'x': x, 'y': 20}}
assert all(agent._apply(spot(x), 8.0 + i, gray) is not None for i, x in enumerate((0, 35, 63)))
assert agent._apply(spot(15), 12.0, gray) is None and agent.stats['dead clicks refused'] == 1
assert agent.wake.startswith('clicks on ') and 'here changed nothing 3 times' in agent.wake, agent.wake
assert agent._apply(spot(15), 13.0, white) is not None   # white was never clicked
# a move that brings back the screen of two moves ago undid the one before: the player hears it, nothing is refused
agent.last_move, agent.wake, agent.stats['undos seen'] = None, None, 0
assert agent._apply(spot(500), 14.0, gray) is not None and agent._apply(spot(560), 14.2, white) is not None
r3 = agent._apply(spot(620), 14.4, gray)
assert r3 is not None and agent.stats['undos seen'] == 1, (r3, agent.stats['undos seen'], agent.wake, texts(agent)[-3:])
assert agent.wake.startswith('your last move undid the one before it'), agent.wake
print('block B ok')

# 8l. The metric switches only after 2 failed tests in a row, only if its number did not move the predicted way
#     for 60 s, and never from a readable number to plain survival.
agent = Agent()
agent.step(obs(0.0), [])
m = agent.memory
m['metrics'] = [{'metric': 'money', 'direction': 'higher', 'prediction': 'p'},
                {'metric': 'time', 'direction': 'lower', 'prediction': 'q'}]
fail = {'holds': False}
agent._got_analyst_verify({'metric_i': 0}, fail, True, None, 30.0)
assert m['metric_i'] == 0 and agent.verify_fails == 1, (m['metric_i'], texts(agent))
agent._read(20.0, 10.0, 'playing')   # moving up, as predicted: the number's own progress events (F54 C4)
agent._read(55.0, 40.0, 'playing')
agent._got_analyst_verify({'metric_i': 0}, fail, True, None, 60.0)
assert m['metric_i'] == 0 and 'moves the predicted way' in texts(agent)[-1], texts(agent)
m['numbers'], agent.gains = [], []
agent._got_analyst_verify({'metric_i': 0}, fail, True, None, 90.0)
assert m['metric_i'] == 1 and agent.stats['metric switches'] == 1, texts(agent)
m['metric_i'], agent.verify_fails = 0, 0
m['metrics'][1]['direction'] = 'survive'
m['numbers'] = [(100.0, 40.0), (110.0, 40.0)]   # readable, but not moving
agent._got_analyst_verify({'metric_i': 0}, fail, True, None, 115.0)
agent._got_analyst_verify({'metric_i': 0}, fail, True, None, 116.0)
assert m['metric_i'] == 0 and 'survival would drop it' in texts(agent)[-1], texts(agent)

# 8m. A run that ends on the first screen restarts without the player: the action that left that screen
#     replays at once, and when play shows again its controller plays again.
autopilot.BEST_MIN_S = 0.5
START, PLAYING = (0, 0, 0), (200, 200, 200)
def starter(agent, event):
    if agent.on_start:
        return {'tool': 'press_key', 'params': {'key': 'Space'}}
    return {'keep': True} if agent.library else {'controller': MOVE}
agent = FakeModel(starter)
play(agent, 1.6, color=START)
play(agent, 3.4, start=1.6, color=PLAYING)
assert agent.start_exit and agent.start_exit[-1].params == {'key': 'Space'} and agent.entry, (agent.start_exit, texts(agent))
seen = len(agent.seen)
actions = play(agent, 1.0, start=5.0, color=START)
overs = agent.stats['game over by start screen'] + agent.stats['game over by pixels']   # a big change: pixels see it first
assert overs == 1 and any(a.params.get('key') == 'Space' for a in actions), (agent.stats, actions)
play(agent, 2.0, start=6.0, color=PLAYING)
assert 'controller #1 plays again' in texts(agent) and agent.entry is agent.library[0], texts(agent)
assert agent.restart_delays and agent.restart_delays[-1] < 2.5, agent.restart_delays
assert not any(e.startswith('game over') for e in agent.seen[seen:]), agent.seen[seen:]   # the player was not asked
autopilot.BEST_MIN_S = 5

# 8n. A reply decided on a menu stays valid when only a game over changed the situation; any other change
#     (here a controller start) still drops it.
import concurrent.futures
def reply_after(agent, change):
    done = concurrent.futures.Future()
    done.set_result({'tool': 'press_key', 'params': {'key': 'Space'}})
    agent.future, agent.future_epoch, agent.future_screen = done, agent.epoch, agent._screen()
    change()
    return agent.step(obs(1.0), [])
agent = Agent()
agent.step(obs(0.0), [])
assert agent.on_start and agent._on_menu()
assert reply_after(agent, lambda: agent._bump(game_over=True)).params == {'key': 'Space'}
assert reply_after(agent, lambda: agent._bump()).tool == 'skip' and agent.stats['player replies dropped'] == 1

# 8o. Stage 0: a restart counts once play shows again, not when a controller acts on a menu; the best number read
#     follows the metric's direction.
agent = Agent()
agent.step(obs(0.0), [])
agent.was_playing = True
agent._end_attempt(10.0, 'test', 'state')
assert agent.restart_delays == [] and agent.resume_t == 10.0
agent._state(12.5, 'menu', 'checker')
assert agent.restart_delays == []
agent._state(13.0, 'playing', 'player')
assert agent.restart_delays == [3.0] and agent.resume_t is None, agent.restart_delays
agent.memory['numbers'] = [(1, 40.0), (2, 90.0), (3, 70.0)]
agent.memory['metrics'] = [{'metric': 'money', 'direction': 'higher', 'prediction': ''}]
assert agent.best_reading() == 90.0
agent.memory['metrics'][0]['direction'] = 'lower'
assert agent.best_reading() == 40.0
print('restart and metric ok')

# 8s. Fixes after runs 18-20: the control check never stops a controller (it waits), keeps a time budget, and
#     tries more situations only for keys that showed nothing alone; every controller stop is logged with its reason.
agent = FakeModel([{'controller': MOVE}])
play(agent, 0.8)
plan = [('no input', None, None), ('Q', {'tool': 'press_key', 'params': {'key': 'q'}}, (10, 10))]
agent._got_analyst_probe(None, {'probe': plan}, True, None, 0.8)
assert agent.entry is agent.library[0] and agent.pending_probes and not agent.probes, (agent.entry, agent.probes)
agent._stop(1.0, 'ok', 'test')
agent.replies = []   # the player stays quiet
play(agent, 1.0, start=1.0)
assert agent.probes or agent.memory['probes'], (agent.pending_probes, agent.probes)   # started once nothing played
assert agent.stops and agent.stops[0][1:] == ('ok', 'test'), agent.stops

agent = Agent()
agent.step(obs(0.0), [])
autopilot.PROBE_BUDGET_S = 0.5
agent._got_analyst_probe(None, {'probe': plan + [('W', {'tool': 'press_key', 'params': {'key': 'w'}}, None)] * 5}, True, None, 0.0)
for i in range(1, 10):
    agent.step(obs(0.2 * i), [])
assert not agent.probes and agent.memory['probes'] is not None and len(agent.probe_results) < 3, agent.probe_results
autopilot.PROBE_BUDGET_S = 10
agent.probe_results = {'no input': [('alone', 0.0, 0.0)], 'Q': [('alone', 0.2, 0.2)]}
agent.probes = [{'label': 'Q', 'situation': 'after a move to the target', 'prep': None, 'action': None}]
agent.probe_t0 = 0.0
agent._probe(1.0, Image.new('RGB', (64, 48)))
assert not agent.probes and agent.memory['probes'][0].startswith('Q: works (alone'), agent.memory['probes']

print('fixes ok')

# 9. Menu -> (action) -> play -> (action) -> game over -> (action) -> play: one game over, an attempt longer
#    than 0 s, and on the way back into play the best controller restarts without the player.
autopilot.BEST_MIN_S = 0.5
MENU, PLAY, OVER = (0, 0, 0), (200, 200, 200), (0, 0, 220)
def policy(agent, event):
    if agent.scene_id == 1:   # play: one action of its own, then a controller; later KEEP
        if not getattr(agent, 'acted', False):
            agent.acted = True
            return {'tool': 'press_key', 'params': {'key': 'a'}}
        return {'keep': True} if agent.library else {'controller': MOVE}
    return {'tool': 'click', 'params': {'x': 3 + agent.scene_id, 'y': 3}}   # menu and game over: a button
agent = FakeModel(policy)
play(agent, 1.6, color=MENU)
play(agent, 3.4, start=1.6, color=PLAY)
assert agent.entry and agent.entry['desc'] == 'hold the pointer mid-screen' and 1 in agent.play_scenes, agent.events
agent._gain(2.0, 4.0, 1.0, 'number 50')   # F52 stand-in: progress while it played, so it is the best
play(agent, 2.0, start=5.0, color=OVER)
play(agent, 2.0, start=7.0, color=PLAY)
overs = [e for e in texts(agent) if e.startswith('game over')]
assert len(overs) == 1 and 'play screen #1 gave way to screen #2' in overs[0], agent.events
assert len(agent.attempts) == 1 and agent.attempts[0] > 2, agent.attempts
assert 1 not in agent.exits and 0 in agent.exits and 2 in agent.exits, agent.exits   # only menus have exits
assert any('your best controller for it, #1, is playing again' in e for e in texts(agent)), agent.events
assert agent.entry is agent.library[0] and agent.restart_delays, (agent.entry, agent.restart_delays)
print('game over ok')

# 9b. A second death replays the button that led off the game-over screen, and the replay stops once play is back.
agent._gain(2.0, 4.0, 1.0, 'number 50')
play(agent, 1.6, start=9.0, color=OVER)
play(agent, 1.6, start=10.6, color=PLAY)
assert agent.queue == [] and agent.scene_id == 1, agent.queue
overs = [e for e in texts(agent) if e.startswith('game over')]
assert len(overs) == 2 and 'actions that led off this screen' in overs[1], overs   # up to the last 4
print('replay ok')

# 9c. A display that changes every second is a clock: not progress.
agent = FakeModel(lambda agent, event: {'tool': 'wait', 'params': {'duration_ms': 100}})
agent.step(obs(0.0), [])   # the first step starts the game and resets memory
agent.memory['display_box'] = (0, 0, 999, 999)
for i in range(1, 14):
    agent.step(obs(float(i), red_x=5 + 4 * i % 50, color=(0, 0, 0) if i % 2 else (90, 90, 90)), [])
assert agent.ticking is True and 'like a clock' in agent.memory['signals'], agent.memory['signals']   # a plain bool: json needs it
print('ticking ok')

# 10. Stage 0: new screen content counts against the last NOVEL_WINDOW_S only, so a screen comes back as new.
autopilot.NOVEL_WINDOW_S = 2
agent = Agent()
for i, color in enumerate([(0, 0, 0)] * 2 + [(200, 200, 200)] * 3 + [(0, 0, 0)]):
    agent.step(obs(float(i), color=color), [])
assert agent.novel_t == 5.0, agent.novel_t   # black again after 3 s away: new within the window
autopilot.NOVEL_WINDOW_S = 30

# 10a. Calibrated on the run videos: a thin moving line is new content, the same screen is not.
agent = Agent()
for i in range(4):
    agent.step(obs(float(i), red_x=30), [])
assert agent.novel_t == 0.0, agent.novel_t
agent.step(obs(4.0, red_x=10), [])
assert agent.novel_t == 4.0, agent.novel_t

# 10b. No progress: a static screen and repeated actions wake the player with the measurements.
autopilot.STUCK_S = 2
agent = FakeModel(lambda agent, event: {'tool': 'click', 'params': {'x': 3, 'y': 3}})
play(agent, 5.0)
stuck = [e for e in texts(agent) if e.startswith('no progress signal')]
assert stuck and 'of your last 10 actions were click' in stuck[-1] and 'no progress display located' in stuck[-1], agent.events
assert agent.stats['idle steps'] > 0 and agent.stats['idle steps'] < agent.stats['steps'], agent.stats

# 10c. While a controller plays, no progress goes to the checker, not the player.
agent = FakeModel([{'controller': MOVE}])
agent.verdict = {'verdict': 'KEEP', 'reason': 'fine', 'reading': None}
play(agent, 5.0)
assert 'no progress signal for #1: the checker looks now' in texts(agent), texts(agent)
assert not any(e.startswith('no progress signal:') for e in agent.seen), agent.seen
assert any(e.startswith('checker on #1: KEEP') for e in texts(agent)) and agent.entry is agent.library[0], texts(agent)
autopilot.STUCK_S = 15
print('signals ok')

# 10d. The stuck message names the controls the control check tried but play never used.
autopilot.STUCK_S = 2
replies = [{'probe': [('no input', None), ('Q (build)', {'tool': 'press_key', 'params': {'key': 'q'}})]}]
agent = FakeModel(lambda agent, event: replies.pop(0) if replies else {'tool': 'click', 'params': {'x': 3, 'y': 3}})
play(agent, 6.0)
stuck = [e for e in agent.seen if e.startswith('no progress signal')]
assert stuck and 'these controls you have not used yet: Q (build)' in stuck[-1], agent.seen
assert 'q' not in agent.used_keys, agent.used_keys   # the control check's own press does not count
autopilot.STUCK_S = 15

# 12. step() never raises.
agent = Agent()
bad = obs(0.0)
bad.image = b'not a jpeg'
assert agent.step(bad, []).tool == 'skip' and agent.events[-1][1].startswith('agent error'), agent.events
print('no raise ok')

# 12b. Jeff: an armed action waits for its condition, plays on Jeff's yes and not before, and the player sleeps meanwhile.
class Watcher(FakeModel):
    calls_armed = 0

    def think(self, obs, event, view):
        self.calls_armed += self.armed is not None
        return super().think(obs, event, view)

    def trigger(self, obs, condition):
        self.looks = getattr(self, 'looks', 0) + 1
        time.sleep(0.1)
        return self.looks >= 3   # the third look sees it
agent = Watcher([{'when': 'the gap is in front', 'tool': 'press_key', 'params': {'key': 'Space'}}])
actions = play(agent, 2.4)
fired = [i for i, a in enumerate(actions) if a.tool == 'press_key']
assert len(fired) == 1 and fired[0] > 3, actions   # only after Jeff's yes
assert (agent.stats['jeff armed'], agent.stats['jeff fired'], agent.stats['jeff calls']) == (1, 1, 3), agent.stats
assert agent.armed is None and 'jeff fired: the gap is in front' in texts(agent), texts(agent)
assert agent.calls_armed == 0, agent.seen   # no player call while armed

# ... and when the condition never shows, the action is dropped after JEFF_S and the player is asked again.
autopilot.JEFF_S = 1
agent = FakeModel([{'when': 'never', 'tool': 'press_key', 'params': {'key': 'Space'}}])   # the base Jeff says no
actions = play(agent, 2.4)
assert not any(a.tool == 'press_key' for a in actions) and agent.stats['jeff expired'] == 1, agent.stats
assert 'the condition did not show within 1 s: never' in agent.seen, agent.seen
autopilot.JEFF_S = 10

# ... and as a controller's sensor: the ASK questions in turn, the answers in mem["jeff"] for control() to read.
SENSED = '''# skill: fire only while lined up
P = {"fire": "Space"}
ASK = {"lined_up": "is an enemy straight above the gun?", "danger": "is a shot about to hit the ship?"}
def control(frame, mem):
    if mem.get("jeff", {}).get("lined_up"):
        return {"tool": "press_key", "params": {"key": P["fire"]}}
    return {"tool": "skip", "params": {}}
'''
class Sensor(FakeModel):
    def trigger(self, obs, condition):
        self.questions = getattr(self, 'questions', []) + [condition]
        return 'straight above' in condition
agent = Sensor([{'controller': SENSED}])
actions = play(agent, 2.4)
assert agent.entry['ask'] == {'lined_up': 'is an enemy straight above the gun?', 'danger': 'is a shot about to hit the ship?'}
assert {'is an enemy straight above the gun?', 'is a shot about to hit the ship?'} <= set(agent.questions), agent.questions
assert agent.controller_mem['jeff'] == {'lined_up': True, 'danger': False}, agent.controller_mem
assert actions[0].tool == 'skip' and any(a.tool == 'press_key' for a in actions), actions   # fires once Jeff said yes
assert agent.stats['jeff sensor calls'] >= 2, agent.stats
assert agent.entry['jeff_yes']['lined_up'] == agent.entry['jeff_asked']['lined_up'] >= 1 and agent.entry['jeff_yes']['danger'] == 0
# learning runs: a seed controller starts once play shows, without the player asking for it
agent = FakeModel(lambda agent, event: {'keep': True})   # a player that lets controllers play
agent.seed = MOVE
actions = play(agent, 1.0)
assert 'seed controller started' in texts(agent) and agent.entry['goal'] == 'seed' and actions[-1].tool == 'move', texts(agent)
# ... also when the game plays from its first screen (run 5): the player saying "playing" is enough
autopilot.HELP_S = 6
agent = FakeModel(lambda agent, event: {'keep': True, 'updates': {'state': 'playing'}})
agent.seed = MOVE
play(agent, 1.0)
assert 'seed controller started' in texts(agent) and not agent.left_start, texts(agent)
assert 'the player sees play: the start helper stops' in texts(agent), texts(agent)
agent = FakeModel(lambda agent, event: {'keep': True, 'updates': {'state': 'menu'}})
agent.seed = MOVE
play(agent, 1.0)
assert 'seed controller started' not in texts(agent), texts(agent)   # a menu: the start helper's turn
autopilot.HELP_S = 0
agent = FakeModel([])
agent.seed = 'def control(frame, mem): 1/'   # one that does not load: the agent plays on, the event says why
play(agent, 0.6)
assert any(e.startswith('seed controller failed to load') for e in texts(agent)) and agent.controller is None
# every controller must ask Jeff something and read his answers; one that does not is refused with the reason
autopilot.JEFF_REQUIRED = True
agent = FakeModel([{'controller': MOVE}, {'controller': SENSED}])
play(agent, 1.6)
assert any('a controller needs ASK' in e for e in agent.seen) and agent.entry['ask'], (agent.seen, agent.entry)
# F58: a controller whose ASK is still not yes/no after the writer's retry is refused with that reason (not run)
agent = FakeModel([{'controller': SENSED.replace('is an enemy straight above the gun?', 'where is the enemy?')}, {'controller': SENSED}])
play(agent, 1.6)
assert any('not yes/no' in e and 'where is the enemy?' in e for e in agent.seen), agent.seen
assert any('must be yes/no' in e['reason'] for e in agent.library) and agent.entry['ask']['lined_up'].startswith('is'), agent.library
autopilot.JEFF_REQUIRED = False
print('jeff ok')

# 13. Qwen: parsing.
import http.server, json, math, threading  # noqa: E401,E402
import qwen  # noqa: E402
assert qwen.VARIANT == {'proto': 'line', 'ruler': True}   # the submission's default (F68: with the ruler)
# plan 31 a: the progress display, cut from the full-size screen and enlarged; no crop for a box too large
big = Image.new('RGB', (1600, 1000), (0, 0, 0))
buf = io.BytesIO(); big.save(buf, 'JPEG')
crop = Image.open(io.BytesIO(qwen.display_crop(buf.getvalue(), (0, 0, 999, 30))))
assert crop.width <= qwen.ZOOM_MAX_W and crop.height >= 36, crop.size   # ~39 px high; the 768 px screen shows the bar ~15 px high
crop = Image.open(io.BytesIO(qwen.display_crop(buf.getvalue(), (100, 100, 200, 130))))
assert crop.width > 160 * 2 and crop.height > 30 * 2, crop.size   # a small box is enlarged
assert qwen.display_crop(buf.getvalue(), (0, 0, 999, 600)) is None
assert 'lives of 8, 9 s' in qwen.lives_text([8.0, 9.0]) and qwen.lives_text([]).startswith('No game over')
# F62: the note's Metric lines follow that order, so the player reads the metric in force
note = ('Type: puzzle\nMetric: Battery | direction: survive | prediction: moves use it\n'
        'Metric 2: Floor | direction: higher | prediction: stairs raise it\nWaits: yes')
rewritten = autopilot.with_metrics(note, autopilot.supplies_last(qwen.metrics_of(note)))
assert rewritten.split('\n') == ['Type: puzzle', 'Metric: Floor | direction: higher | prediction: stairs raise it',
                                 'Metric 2: Battery | direction: survive | prediction: moves use it', 'Waits: yes'], rewritten
assert qwen.metrics_of(rewritten)[0]['metric'] == 'Floor'
assert autopilot.with_metrics('Type: x', [{'metric': 'Floor', 'direction': 'higher', 'prediction': ''}]) == 'Type: x\nMetric: Floor | direction: higher'
qwen.VARIANT.update(proto='json')   # most tests below speak JSON; the line form is tested with the variants

assert qwen.parse('{"tool":"click","params":{"x":999,"y":0}}', 641, 481) == {'tool': 'click', 'params': {'x': 640, 'y': 0}}
seq = qwen.parse('Sure: {"tool":"sequence","params":{"steps":[{"keys":[],"buttons":[],"x":500,"y":500,"duration_ms":0}]}}', 2000, 2000)
assert seq['params']['steps'][0]['x'] == 1000, seq
assert qwen.parse('```python\ndef control(frame, mem):\n    return None\n```', 1, 1) == {'controller': 'def control(frame, mem):\n    return None\n'}
assert qwen.parse('Progress: alive, 3 lives\nKEEP', 1, 1) == {'keep': True}
assert qwen.parse('Progress: alive\nREUSE #3', 1, 1) == {'reuse': 3}
assert qwen.parse('Progress: 40\nWRITE: dodge the red shots, fire at green ships', 1, 1) == {'write': 'dodge the red shots, fire at green ships'}
assert qwen.parse('{"tool":"drag","params":{"x":0,"y":0,"x2":999,"y2":999}}', 641, 481)['params'] == {'x': 0, 'y': 0, 'x2': 640, 'y2': 480}
assert qwen.parse('Progress: 3\nWHEN: the coin box is lit | {"tool":"click","params":{"x":999,"y":0}}', 641, 481) == \
    {'when': 'the coin box is lit', 'tool': 'click', 'params': {'x': 640, 'y': 0}}
assert '{"tool":"press_key","params":{"key":"Space"}}' in qwen.player_prompt()   # the f-string kept the example's braces
# a sequence cut off mid-reply keeps its complete steps (run 30: 16% of the player's replies)
cut = 'Progress: 0\n{"tool": "sequence", "params": {"steps": [{"keys": ["a"], "duration_ms": 400}, {"keys": ["b"], "x": 999, "duration_ms": 400}, {"keys": ["c"], "x": 25'
assert qwen.parse(cut, 641, 481) == {'tool': 'sequence', 'params': {'steps': [{'keys': ['a'], 'duration_ms': 400},
                                                                              {'keys': ['b'], 'x': 640, 'duration_ms': 400}]}}
assert qwen.parse('WHEN: x | ' + cut.split('\n')[1], 1, 1)['params']['steps'][0] == {'keys': ['a'], 'duration_ms': 400}
for broken in ('{"tool": "sequence", "params": {"steps": [{"keys": ["a"', '{"tool": "click", "params": {"x": 5'):
    try:
        qwen.parse(broken, 1, 1)
        raise AssertionError('should fail: ' + broken)
    except ValueError:
        pass
try:
    qwen.parse('I will press space', 1, 1)
    raise AssertionError('should fail')
except ValueError:
    pass
probes = qwen.parse_probe('Q (build): {"tool":"press_key","params":{"key":"q"}}\nleft click: {"tool":"click","params":{"x":999,"y":0}}\nnonsense', 641, 481)
assert [p[0] for p in probes] == ['no input (the screen alone)', 'Q (build)', 'left click'] and probes[2][1]['params']['x'] == 640, probes
assert qwen.parse_probe('Q (build): {"tool":"press_key","params":{"key":"q"}} | at: 500,0', 641, 481)[1] == \
    ('Q (build) [target 500,0]', {'tool': 'press_key', 'params': {'key': 'q'}}, (320, 0))
assert qwen.state_of('Progress: 3\nState: game over\nKEEP') == 'game_over' and qwen.state_of('State: dancing') is None
assert qwen.metrics_of('Metric: money | direction: higher | prediction: if a ship explodes, then money rises\n'
                        'Metric 2: lives | direction: survive | prediction: if hit, then lives fall') == [
    {'metric': 'money', 'direction': 'higher', 'prediction': 'if a ship explodes, then money rises'},
    {'metric': 'lives', 'direction': 'survive', 'prediction': 'if hit, then lives fall'}]
assert qwen.display_box('Progress display: 0,930,999,999') == (0, 930, 999, 999)
assert qwen.stages_of('Waits: no\nStages: the game field shows ; level 2 shows ; .') == ['the game field shows', 'level 2 shows']
assert qwen.stages_of('Stages: none') == qwen.stages_of('Type: x') == []
assert qwen.display_box('Progress display: none\nCorrection: Progress display: (10, 900, 300, 990)') == (10, 900, 300, 990)
assert qwen.display_box('Progress display: none') is None
assert qwen.first_number('score 1,250 dollars') == 1250.0 and qwen.first_number('alive') is None
# digit keys (rainbow_dash: 'press 2'), and WRITE / WHEN written after ACTION:
qwen.VARIANT.update(proto='line')
steps = qwen.parse('ACTION: press 2; hold 1+ArrowUp 300', 641, 481)['params']['steps']
assert steps[0]['keys'] == ['2'] and steps[0]['duration_ms'] == 100 and steps[2]['keys'] == ['1', 'ArrowUp'] and steps[2]['duration_ms'] == 300, steps
assert qwen.parse('ACTION: WRITE: dodge the red ships', 641, 481) == {'write': 'dodge the red ships'}
assert qwen.parse('ACTION: WHEN: a ship is near | press Space', 641, 481)['when'] == 'a ship is near'
assert qwen.parse('ACTION: wait 2000; WHEN: the title shows | press Space', 641, 481)['when'] == 'the title shows'   # P5
# scroll, keydown and keyup alone: tools of their own; scaled like every other position
assert qwen.parse('ACTION: scroll 500 999 -100', 641, 481) == {'tool': 'scroll', 'params': {'x': 320, 'y': 480, 'dy': -100}}
assert qwen.parse('ACTION: keydown right', 641, 481) == {'tool': 'key_down', 'params': {'key': 'ArrowRight'}}
assert qwen.parse('State: playing\nACTION: keyup ArrowRight;', 641, 481) == {'tool': 'key_up', 'params': {'key': 'ArrowRight'}}
# K1: inside a chain keydown holds the key in every later step and at the end; keyup lets it go (v9: 56 failures)
steps = qwen.parse('ACTION: keyup ArrowLeft; keydown ArrowRight; press Space; wait 300', 641, 481)['params']['steps']
assert [st['keys'] for st in steps] == [['Space', 'ArrowRight'], ['ArrowRight'], ['ArrowRight'], ['ArrowRight']], steps
steps = qwen.parse('ACTION: keydown a; wait 200; keyup a; press b', 641, 481)['params']['steps']
assert [st['keys'] for st in steps] == [['a'], ['b'], [], []], steps
# C2b: a drag slides through DRAG_MOVES moves with the button held; its name goes with its start
decision = qwen.parse('ACTION: drag 0 500 999 500 Recruit slider', 1000, 1000)
steps = decision['params']['steps']
assert decision['targets'] == [(0, 'Recruit slider')] and len(steps) == qwen.DRAG_MOVES + 2, steps
assert all(st['buttons'] == ['left'] for st in steps[:-1]) and steps[-1]['buttons'] == []
assert [st['x'] for st in steps[:-1]] == sorted(st['x'] for st in steps[:-1]) and steps[-2]['x'] == 999, steps
for bad, why in (('ACTION: scroll 1 2 3; press x', 'stands alone'), ('ACTION: scroll 500', 'scroll X Y DY')):
    try:
        qwen.parse(bad, 641, 481)
        raise AssertionError('should fail: ' + bad)
    except ValueError as e:
        assert why in str(e), e
# T1: a failed command is told the right form with an example; T2: repeat N plays the chain N times
for bad, hint in (('ACTION: press', 'press KEY [MS], the key first'), ('ACTION: click 500', 'click X Y on the 0-999 grid'),
                  ('ACTION: jump', 'one of press, hold'), ('Progress: 1', "end with a line such as 'ACTION: press Space'"),
                  ('ACTION: click 1 2; WHEN: a ship | press Space', 'goes on a line of its own'),
                  ('ACTION: keydown', 'keydown KEY')):
    try:
        qwen.parse(bad, 641, 481)
        raise AssertionError('should fail: ' + bad)
    except ValueError as e:
        assert hint in str(e), (bad, e)
# C2: a click may name what it should hit; the name leaves the step, the game never sees it
named = qwen.parse('ACTION: click 700 505 Send army; click 10 10', 1000, 1000)
assert named['targets'] == [(0, 'Send army')] and all('target' not in st for st in named['params']['steps']), named
assert 'targets' not in qwen.parse('WHEN: a ship | click 5 5 the ship', 1000, 1000)
steps = qwen.parse('ACTION: repeat 20 press 2; wait 250', 1000, 1000)['params']['steps']
assert len(steps) == 20 * 3 + 1 and steps[0]['keys'] == ['2'] and steps[2]['duration_ms'] == 250 and steps[3]['keys'] == ['2'], steps[:4]
assert len(qwen.parse('ACTION: repeat 500 press 2', 1000, 1000)['params']['steps']) <= 200   # a sequence holds 200 steps
assert 'never only wait' in qwen.player_prompt() and 'repeat N' in qwen.player_prompt()
qwen.VARIANT.update(proto='json')
# F64 A3: commands before REUSE/KEEP play; a WHEN with REUSE yields to an ACTION line
proto_before = qwen.VARIANT['proto']
qwen.VARIANT.update(proto='line')
d = qwen.parse('State: level_end\nACTION: click 498 627 Play; wait 1500; REUSE #1\nWHEN: an enemy | REUSE #1', 1000, 1000)
assert d['tool'] == 'sequence' and d['params']['steps'][0]['y'] == 627 and 'when' not in d, d
assert qwen.parse('ACTION: REUSE #2', 1000, 1000) == {'reuse': 2}
assert qwen.parse('ACTION: click 5 5; KEEP', 1000, 1000)['tool'] == 'sequence'
assert qwen.parse('WHEN: x | press Space', 1000, 1000)['when'] == 'x'
qwen.VARIANT.update(proto=proto_before)
# F64 B2: keys the note names, not those to start, restart or pause
assert autopilot.note_keys('Click PLAY to start. Press Q, W, E, or R to build structures. Use Arrow keys to scroll.') == ['q', 'w', 'e', 'r']
assert autopilot.note_keys('Press any key to begin; use the arrow keys. Press R to restart after a run ends.') == []
assert autopilot.note_keys('A click selects. Press X to sell; P to pause.') == ['x']
# F66 2b: the ruler adds a margin on the top and left; only in the ruler variant, only for the big roles
ruled = qwen.with_ruler(Image.new('RGB', (768, 432)))
assert ruled.size == (768 + qwen.RULER_PX, 432 + qwen.RULER_PX) and ruled.getpixel((qwen.RULER_PX + 5, qwen.RULER_PX + 5)) == (0, 0, 0)
# F68 2: a local variable named like a helper is renamed, the helper call stays
code = autopilot.unshadow('def control(mem):\n    threats = threats(mem, horizon=1.5)\n    return len(threats)\n',
                          {'threats': None})
assert 'threats_ = threats(mem' in code and 'len(threats_)' in code, code
plain = 'def control(mem):\n    # keep\n    return threats(mem)\n'
assert autopilot.unshadow(plain, {'threats': None}) == plain
# user after F68: a position read off the ruler goes into the command as it is: the same screen point with or without it
variant_before = dict(qwen.VARIANT)
qwen.VARIANT.update(proto='line', ruler=False)
bare_click = qwen.parse('ACTION: click 500 530', 1280, 720)
qwen.VARIANT['ruler'] = True
assert qwen.parse('ACTION: click 500 530', 1280, 720) == bare_click, bare_click
qwen.VARIANT.clear(); qwen.VARIANT.update(variant_before)
assert 'no pixel arithmetic' in qwen.RULER_TEXT
assert "VARIANT.get('refine', True)" in open('qwen.py').read()   # F69: the 'no C2' round can switch C2 off
# F70 A/B: Qwen's own tool call is read: a write next to an action orders a controller, the action still plays
# (v42 ruler off_line 0.2 s, verbatim); a WRITE line after an ACTION line does the same; a reply with only a tool
# call plays its command; a write alone stays a write
variant_before = dict(qwen.VARIANT)
qwen.VARIANT['proto'] = 'line'
v42 = """Progress: 0
State: menu
ACTION: press Space; wait 800

I'll start the game and then request a steering controller, since staying on the moving green line needs fast reactions.

<tool_call>
<function=write>
<parameter=goal>
In the OFF LINE game, keep the player on the green line to score. The playfield is the central square. The player moves with arrow keys.
</parameter>
</function>
</tool_call>"""
d = qwen.parse(v42, 1280, 720)
assert d['tool'] == 'sequence' and d['also_write'].startswith('In the OFF LINE game') and d['write_from'] == 'xml', d
d = qwen.parse('State: playing\nACTION: press ArrowUp\nWRITE: stay on the line', 1280, 720)
assert d['tool'] == 'sequence' and d['also_write'] == 'stay on the line' and d['write_from'] == 'line', d
assert qwen.parse('State: playing\nWRITE: stay on the line', 1280, 720) == {'write': 'stay on the line'}
assert qwen.parse('State: playing\nACTION: WRITE: stay on the line', 1280, 720) == {'write': 'stay on the line'}
d = qwen.parse('State: playing\n<tool_call>\n<function=call>\n<parameter=cmd> press ArrowLeft; wait 300\n</parameter>\n</function>\n</tool_call>', 1280, 720)
assert d['tool'] == 'sequence' and d['from_xml'] and d['params']['steps'][0]['keys'] == ['ArrowLeft'], d
d = qwen.parse('<tool_call>\n<function=submit>\n<parameter=action>{"action": "click 500 300"}</parameter>\n</function>\n</tool_call>', 1000, 1000)
assert d['params']['steps'][0]['x'] == 500 and d['from_xml'], d
assert qwen.parse('<tool_call><function=write><parameter=goal>dodge orange</parameter></function></tool_call>', 1000, 1000) == {'write': 'dodge orange'}
# an ACTION line and a copy of it in the tool call: played once, from the line
d = qwen.parse('ACTION: press Space\n<tool_call>\n<function=call>\n<parameter=cmd>\nmove up the line\n</parameter></function></tool_call>', 1000, 1000)
assert d['params']['steps'][0]['keys'] == ['Space'] and 'from_xml' not in d, d
qwen.VARIANT.clear(); qwen.VARIANT.update(variant_before)
# F74 5a: the number after the metric's own name wins over the Progress line's first number
reply = 'Progress: 23\nNote: Progress display: Battery 23/50, Nutrients 1, Floor 1, Score 1'
assert qwen.metric_number(reply, '23', {'metric': 'Score'}) == 1.0
assert qwen.metric_number('Progress: 120', '120', {'metric': 'Score'}) == 120.0 and qwen.metric_number('x', '7 s', None) == 7.0
# F67: a chain that ends in a bare 'keyup' releases what it holds (v42 off_line: 19 such replies failed)
bare = qwen.commands('keydown ArrowUp; wait 1200; keyup')['params']['steps']
assert bare[0]['keys'] == ['ArrowUp'] and bare[-1]['keys'] == [], bare
print('parse ok')

# 14. Qwen's requests to the SGLang server, against a fake one: roles, priorities, images, the log, Jeff.
class FakeServer(http.server.BaseHTTPRequestHandler):
    reply = '{"tool":"click","params":{"x":0,"y":999}}'
    cut = False
    thought = ''   # plan 31 c: the reasoning_content sent with a cut thought
    ending = None   # F54 A2: a finish_reason to send ('length': cut at max_tokens), or None (no field)
    top = None   # the first token's top logprobs to send when asked for, or None (a server without logprobs)
    def do_POST(self):
        FakeServer.body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        cut = FakeServer.cut and FakeServer.body.get('chat_template_kwargs', {}).get('enable_thinking')   # thought until max_tokens
        lp = {'logprobs': {'content': [{'top_logprobs': FakeServer.top}]}} if FakeServer.top and FakeServer.body.get('top_logprobs') else {}
        fin = {'finish_reason': FakeServer.ending} if FakeServer.ending else {}
        out = json.dumps({'choices': [{'message': {'content': '' if cut else FakeServer.reply, **({'reasoning_content': FakeServer.thought} if cut else {})}, **lp, **fin}], 'usage': {'completion_tokens': 20, 'prompt_tokens': 700, 'prompt_tokens_details': {'cached_tokens': 300}}}).encode()
        self.send_response(200), self.end_headers(), self.wfile.write(out)
    def log_message(self, *args): pass

server = http.server.HTTPServer(('127.0.0.1', 0), FakeServer)
threading.Thread(target=server.serve_forever, daemon=True).start()
qwen.SERVER = f'http://127.0.0.1:{server.server_port}/v1/chat/completions'
agent = qwen.Agent()
o = obs(5.0)
o.info = {'description': 'd', 'controls': 'c', 'width': 64, 'height': 48, 'remaining_s': 9}
FakeServer.reply = 'Progress: score 1,250\nNote: Progress display: 0,900,999,999\n{"tool":"click","params":{"x":0,"y":999}}'
decision = agent.think(o, 'ready', agent._view(5.0))
assert decision['tool'] == 'click' and decision['params'] == {'x': 0, 'y': 47}, decision
assert decision['updates']['progress'] == ('score 1,250', 1250.0) and decision['updates']['display_box'] == (0, 900, 999, 999), decision
assert FakeServer.body['priority'] == 0, FakeServer.body   # the player goes first
assert FakeServer.body['model'] == 'qwen' and FakeServer.body['chat_template_kwargs'] == {'enable_thinking': False}, FakeServer.body
user = FakeServer.body['messages'][1]['content']
assert [c['type'] for c in user] == ['text', 'image_url', 'text', 'image_url'], user   # F70 2: the lead, then the screen; the screen last again
assert user[1]['image_url']['url'].startswith('data:image/jpeg;base64,') and user[1] != user[3], user   # F70 3: the last copy smaller
assert user[0]['text'].startswith('Brief: d') and 'ready' in user[2]['text'] and 'Brief' not in user[2]['text'], user
assert agent.replies[-1][5] == 'player' and agent.replies[-1][6] == 1 and agent.replies[-1][7] == 700, agent.replies[-1]
assert agent.replies[-1][9] == 300, agent.replies[-1]   # F70 2: the tokens the prefix cache served
assert agent.replies[-1][10][1] == qwen.fingerprint(user[0]['text']) and '/' in agent.replies[-1][10][0]   # F74 4b
qwen.VARIANT['primer'] = True   # F74 4c: one primer per new lead, not per call
primed_before = agent.stats['primer calls']
agent.think(o, 'ready', agent._view(5.0))
agent.think(o, 'ready', agent._view(5.0))
assert agent.stats['primer calls'] == primed_before + 1, agent.stats['primer calls']
qwen.VARIANT.pop('primer')
time.sleep(0.3)   # the primer thread's request to the fake server ends
assert decision['updates']['log'] == '[ready] {"tool":"click","params":{"x":0,"y":999}}', decision['updates']['log']
assert 'Controller library' in user[2]['text'] and FakeServer.body['max_tokens'] == 300
agent.entry = {'id': 1, 'readings': []}
agent._update(decision['updates'], 5.0)
assert agent.entry['readings'] == [(5.0, 1250.0)] and agent.memory['display_box'] == (0, 900, 999, 999), agent.memory
agent.entry = None
# plan 31 a: with a metric and a located display, the player also gets the display enlarged
agent.memory['metrics'], agent.memory['metric_i'] = [{'metric': 'Score', 'direction': 'higher', 'prediction': ''}], 0
agent.think(o, 'ready', agent._view(5.0))
user = FakeServer.body['messages'][1]['content']
assert [c['type'] for c in user].count('image_url') == 3 and any(c.get('text') == qwen.ZOOM_TEXT for c in user), user
agent.memory['metrics'], agent.memory['display_box'] = [], None

agent.last_frames.extend([(i, o.image) for i in range(8)])
FakeServer.reply = 'Lesson: a red shot hit the ship; dodge earlier\nCause: hit by danger'
assert agent.analyse(o, 'lesson', agent._view(5.0)) == {'lesson': 'a red shot hit the ship; dodge earlier'}
content = FakeServer.body['messages'][1]['content']
assert [c['type'] for c in content] == ['text', 'image_url'] + ['image_url'] * 5 + ['text', 'image_url'] \
    and FakeServer.body['priority'] == 1, content   # the lead, the current screen twice, the older ones once in between
FakeServer.reply = 'Type: shooter\nProgress display: 380,0,420,40\nWhat counts: money'
assert agent.analyse(o, 'note', agent._view(5.0)) == {'note': FakeServer.reply, 'display_box': (380, 0, 420, 40), 'metrics': [],
                                                      'waits': None, 'stages': []}
agent.memory['stages'], agent.prefer = [{'text': 'level 2 shows', 't': 12.0}, {'text': 'the boss is beaten', 't': None}], 'controller'
lead = agent.context(o, agent._view(5.0))   # F52: every role that gets the context sees the milestones and B's verdict
assert '1. level 2 shows [reached at 12 s] ; 2. the boss is beaten' in lead and 'the controllers play this game better' in lead, lead
agent.memory['stages'], agent.prefer = [], None
FakeServer.reply = '```python\n# skill: aim\ndef control(frame, mem): return None\n```'
assert agent.write(o, 'aim at ships', agent._view(5.0)).startswith('# skill: aim') and FakeServer.body['max_tokens'] == 1500
assert 'breaks a rule' in FakeServer.body['messages'][1]['content'][-2]['text']   # no ASK: a second try names it
FakeServer.reply = ('```python\n# skill: aim\nASK = {"near": "is a ship near?"}\n'
                    'def control(frame, mem): return None if mem.get("jeff") else None\n```')
agent.write(o, 'aim at ships', agent._view(5.0))
assert 'breaks a rule' not in FakeServer.body['messages'][1]['content'][-2]['text']   # with ASK: one call
# F58: an ASK question that is not yes/no goes back to the writer once, with the question and how to split it
assert qwen.not_yes_no(FakeServer.reply) == [] and qwen.not_yes_no({'a': 'Are tiles aligned?', 'b': 'which tile?'}) == ['which tile?']
FakeServer.reply = ('```python\n# skill: turn\nASK = {"kind": "what type of element is falling?"}\n'
                    'def control(frame, mem): return None if mem.get("jeff") else None\n```')
agent.write(o, 'turn the planet', agent._view(5.0))
asked = FakeServer.body['messages'][1]['content'][-2]['text']
assert agent.stats['ask rewrites'] == 1 and 'cannot answer: what type of element is falling?' in asked, asked
assert 'is the falling element water?' in asked and 'breaks a rule' not in asked, asked
FakeServer.reply = ('```python\n# skill: aim\nASK = {"near": "is a ship near?"}\n'
                    'def control(frame, mem): return None if mem.get("jeff") else None\n```')
assert agent.repair(o, {'id': 2, 'desc': 'aim', 'code': 'x', 'error': 'ValueError()'}, agent._view(5.0)).startswith('# skill: aim')
assert 'Error: ValueError()' in FakeServer.body['messages'][1]['content'][-2]['text']
agent.memory['mode'] = 'turn-based'
FakeServer.reply = '```python\n# skill: step\ndef control(frame, mem): return None\n```'
assert agent.write(o, 'step', agent._view(5.0)).startswith('# skill: step') and FakeServer.body['max_tokens'] == 1500
agent.memory['mode'] = None
assert not any('Controller library' in c.get('text', '') for c in FakeServer.body['messages'][1]['content'])   # only the player
agent.controller, agent.controller_start = True, 1.0
agent.entry = {'id': 3, 'desc': 'aim', 'code': 'def control(frame, mem): pass\n', 'readings': [(2.0, 10.0)]}
FakeServer.reply = 'Progress: 40\nVerdict: REPLACE\nReason: it shoots at asteroids, not ships'
assert agent.check(o, agent._view(5.0)) == {'verdict': 'REPLACE', 'reason': 'it shoots at asteroids, not ships', 'reading': 40.0,
                                            'dead': False, 'state': None}
FakeServer.reply = 'Holds: no'
agent.memory['metrics'] = [{'metric': 'money', 'direction': 'higher', 'prediction': 'it rises'}]
assert agent.analyse(o, 'verify', agent._view(5.0)) == {'holds': False}
FakeServer.reply = 'Progress: 40\nDead: yes\nVerdict: REPLACE\nReason: hit'
assert agent.check(o, agent._view(5.0))['dead'] is True
# F54 B1: verify sees every role's numbers (memory['numbers']), not only the player's
agent.memory['numbers'] = [(3.0, 40.0), (4.0, 55.0)]
FakeServer.reply = 'Holds: yes'
agent.analyse(o, 'verify', agent._view(5.0))
assert 'Numbers read so far: 3 s: 40, 4 s: 55' in FakeServer.body['messages'][1]['content'][-2]['text'], FakeServer.body
agent.memory['numbers'] = []
FakeServer.reply = 'Yes'
assert agent.trigger(o, 'the gap is ahead') is True
assert FakeServer.body['max_tokens'] == 1 and FakeServer.body['priority'] == 0, FakeServer.body   # one token, beside the player
jeff = FakeServer.body['messages'][1]['content']
assert 'Condition: the gap is ahead' in jeff[0]['text'] and jeff[1]['type'] == jeff[-1]['type'] == 'image_url', jeff   # F70 2: brief and condition before the screen
FakeServer.reply = 'No.'
assert agent.trigger(o, 'the gap is ahead') is False
# Jev-style: with logprobs, P(Yes) against JEFF_YES decides, not the word
assert FakeServer.body['logprobs'] is True and FakeServer.body['top_logprobs'] == 5, FakeServer.body
FakeServer.reply, FakeServer.top = 'Yes', [{'token': 'Yes', 'logprob': math.log(0.6)}, {'token': 'No', 'logprob': math.log(0.4)}]
agent.stats['jeff unsure yes'] = 0
assert agent.trigger(o, 'the gap is ahead') is False and agent.stats['jeff unsure yes'] == 1, agent.stats
assert agent.replies[-1][2] == 'Yes (p 0.60)', agent.replies[-1]
FakeServer.top = [{'token': 'Yes', 'logprob': math.log(0.85)}, {'token': ' yes', 'logprob': math.log(0.05)}, {'token': 'No', 'logprob': math.log(0.1)}]
assert agent.trigger(o, 'the gap is ahead') is True
assert qwen.yes_probability([{'token': 'Maybe', 'logprob': 0.0}]) is None and qwen.yes_probability(None) is None
# F78: the state judge answers in one token; its probability comes from the top logprobs
FakeServer.reply, FakeServer.top = 'game', [{'token': 'game', 'logprob': math.log(0.7)}, {'token': 'play', 'logprob': math.log(0.2)},
                                            {'token': 'Menu', 'logprob': math.log(0.1)}]
state, p = agent.judge_state(o, o.image, {'start': o.image}, {'change': 0.1, 'input': True, 'counter': False}, agent._view(5.0))
assert state == 'game_over' and abs(p - 0.7) < 1e-6, (state, p)
asked = FakeServer.body['messages'][1]['content']
assert sum(c['type'] == 'image_url' for c in asked) == 3 and 'the start screen' in ' '.join(c.get('text', '') for c in asked)
assert FakeServer.body['max_tokens'] == 1 and agent.replies[-1][5] == 'state judge'
FakeServer.top, FakeServer.reply = None, 'playing'
assert agent.judge_state(o, None, {}, {'change': None, 'input': False, 'counter': False}, agent._view(5.0)) == ('playing', None)
FakeServer.top = [{'token': 'Yes', 'logprob': math.log(0.85)}, {'token': ' yes', 'logprob': math.log(0.05)}, {'token': 'No', 'logprob': math.log(0.1)}]
FakeServer.reply = 'Yes'
# Jeff check: each p band keeps up to JEFF_AUDIT questions; a thinking judge answers them again after the attempt
assert sorted(agent.jeff_samples) == ['unsure', 'yes'] and agent.jeff_seen['unsure'] == 1, agent.jeff_samples.keys()
for k in range(20):
    agent.trigger(o, f'question {k}')
assert len(agent.jeff_samples['yes']) == qwen.JEFF_AUDIT and agent.jeff_seen['yes'] == 21
FakeServer.top, FakeServer.reply = None, 'The gap is there.\nAnswer: No'
assert agent.audit_jeff() == {'unsure': '1 of 1', 'yes': '0 of 3'}, agent.audit_jeff()
assert FakeServer.body['chat_template_kwargs'] == {'enable_thinking': True} and agent.replies[-1][5] == 'judge'
FakeServer.reply = 'Yes'
agent.analyse(o, 'lesson', agent._view(5.0))
assert 'logprobs' not in FakeServer.body   # only Jeff asks for them
# the developer of learning runs: thinks, sees each attempt's real score, its controller and Jeff's yes rates
FakeServer.reply = ('```python\n# skill: aim\nASK = {"near": "is a ship near?"}\n'
                    'def control(frame, mem): return None if mem.get("jeff") else None\n```')
attempt = {'raw': 5.0, 'timeline': [(10, 2.0), (40, 5.0)], 'events': ['12 s: game over'], 'code': 'def control(f, m): pass\n',
           'jeff': {'near': '0 of 9'}}
assert agent.develop(o, [o.image] * 5, [attempt]).startswith('# skill: aim')
assert FakeServer.body['chat_template_kwargs'] == {'enable_thinking': True} and FakeServer.body['max_tokens'] == 12000
asked = FakeServer.body['messages'][1]['content']
assert 'Attempt 1 (the best so far): score 5.0' in asked[-2]['text'] and "'near': '0 of 9'" in asked[-2]['text'] and '40 s: 5.0' in asked[-2]['text']
assert [c['type'] for c in asked].count('image_url') == 7, [c['type'] for c in asked]   # all 5 frames + the current twice
# thinking that ran out before the code (run B: 36 of 39 calls) gets one more try without thinking
replies = ['', FakeServer.reply]
class Ordered(FakeServer):
    def do_POST(self):
        FakeServer.reply = replies.pop(0)
        FakeServer.do_POST(self)
server.RequestHandlerClass = Ordered
assert agent.develop(o, [o.image] * 5, [attempt]).startswith('# skill: aim') and not replies
assert FakeServer.body['chat_template_kwargs'] == {'enable_thinking': False} and FakeServer.body['max_tokens'] == 1500
assert agent.replies[-2][1].endswith('after attempt 1') and agent.replies[-1][1].endswith('(no thinking)')
assert agent.replies[-1][8] == '?', agent.replies[-1]   # the fake server sends no finish_reason
server.RequestHandlerClass = FakeServer
# F54 B3: the developer also gets the milestones, our progress points and the last attempt's note
FakeServer.reply = '```python\n# skill: aim\nASK = {"near": "is a ship near?"}\ndef control(frame, mem): return None if mem.get("jeff") else None\n```'
agent.develop(o, [o.image], [{**attempt, 'stages': 'level 2 shows [reached at 58 s]', 'points': 1.5, 'note': 'Type: shooter'}])
asked = FakeServer.body['messages'][1]['content'][-2]['text']
assert 'milestones: level 2 shows [reached at 58 s]' in asked and 'progress points' in asked and 'Type: shooter' in asked, asked
# the note is revised in play from its last seconds, with the genre guide; the first note has neither
FakeServer.reply = 'Type: builder\nMetric: Energy | direction: higher | prediction: if I build, then it rises'
agent.analyse(o, 'note', {'note': None, 'fixes': [], 'frames': [o.image] * 8})
first = FakeServer.body['messages']
assert [c['type'] for c in first[1]['content']].count('image_url') == 2 and 'by kind of game' not in first[0]['content']
assert agent.analyse(o, 'note', {'note': 'Type: puzzle', 'fixes': [], 'frames': [o.image] * 8})['metrics'][0]['metric'] == 'Energy'
again = FakeServer.body['messages']
assert [c['type'] for c in again[1]['content']].count('image_url') == 7 and 'grow resources and production' in again[0]['content']
assert qwen.SURVIVE in again[0]['content'] and qwen.SURVIVE in first[0]['content']
# the developer builds on the best attempt, learns what the score counts and gets the colors as control() sees them
FakeServer.reply = '```python\n# skill: x\nASK = {"a": "b?"}\ndef control(frame, mem): return mem.get("jeff")\n```'
worse = {**attempt, 'raw': 2.0, 'code': '# skill: run left\ndef control(f, m): pass\n'}
best = {**attempt, 'code': '# skill: aim\ndef control(f, m): return 7\n'}
agent.develop(o, [o.image] * 5, [best, worse], measure='seconds alive')
asked = FakeServer.body['messages'][1]['content'][-2]['text']
assert asked.startswith('What the score counts: seconds alive') and 'Attempt 1 (the best so far)' in asked, asked
assert 'return 7' in asked and 'controller it played: # skill: run left' in asked and 'pass' not in asked, asked
assert 'Colors on the screens' in asked, asked
screen = np.zeros((480, 640, 3), np.uint8)
screen[:] = (20, 20, 40)
screen[400:430, 300:330] = (250, 150, 50)   # a small orange player
out = io.BytesIO()
Image.fromarray(screen).save(out, 'JPEG', quality=90)
began = time.time()
colors = qwen.palette([out.getvalue()] * 12)
assert time.time() - began < 3, time.time() - began
first, *rest = colors.splitlines()[1:]
assert '99.6' in first and 'x 0-999, y 0-999' in first, colors   # the background first
player = [line for line in rest if line.startswith('  [249, 150, 4') and 'x 47' in line and 'y 83' in line]
assert player and float(player[0].split(':')[1].split('%')[0]) > 0.2, colors   # 30 x 30 of 640 x 480: 0.29 %

# D1: a strategy or puzzle game, or one whose screen waits, is slow: the player thinks there and sees the playbook
agent.memory['note'], agent.memory['mode'] = 'Type: strategy', None
assert agent._screen_slow() and not agent.slow()   # F50: real-time until the lock
agent.memory['mode'] = 'real-time'   # terraform: a "puzzle" whose pieces fall
assert not agent._screen_slow()
agent.memory['note'], agent.memory['mode'] = 'Type: shooter', 'turn-based'
assert agent._screen_slow()
# F44: the first revision's Waits line locks it for the game; the screen's mode no longer flips it
FakeServer.reply = 'Type: puzzle\nWaits: yes'
agent.memory['note'] = 'Type: puzzle'
revised = agent.analyse(o, 'note', agent._view(5.0))
assert revised['waits'] is True and 'Waits:' in FakeServer.body['messages'][0]['content'], revised
agent.memory['mode'] = 'real-time'
assert not agent.slow()
agent._got_analyst_note({'why': 'time'}, revised, True, o, 5.0)
assert agent.locked is True and agent.slow() and 'thinking game locked: yes (Waits line)' in texts(agent)
agent._got_analyst_note({'why': 'scene'}, {'note': 'Type: puzzle', 'waits': False}, True, o, 6.0)
assert agent.locked is True   # read once
agent.locked = None
agent._got_analyst_note({'why': 'time'}, {'note': 'Type: shooter'}, True, o, 7.0)   # no Waits line: the screen decides
assert agent.locked is False and not agent.slow() and 'thinking game locked: no (no Waits line: the screen)' in texts(agent)
agent.locked = None
# v24: on a menu the lock waits (a menu always waits); once play shows, the note is revised again and locks
agent._state(7.5, 'menu', 'checker')
agent._got_analyst_note({'why': 'time'}, revised, True, o, 8.0)
assert agent.locked is None and agent.lock_retry and 'thinking lock put off: a menu shows' in texts(agent)
agent.controller = agent.entry = agent.verify_t = None   # _schedule here: only the note revisions
agent._schedule(o, 9.0)
assert 'lock' not in agent.notes_due and agent.lock_retry   # still the menu
agent._state(9.5, 'playing', 'checker')
agent.notes_done.add('time')
for job in agent.jobs:
    job['future'].result()
agent.jobs.clear()
agent._schedule(o, 10.0)
assert not agent.lock_retry and not agent.notes_due and agent.jobs[-1]['why'] == 'lock', agent.jobs
agent._got_analyst_note({'why': 'lock'}, revised, True, o, 11.0)
assert agent.locked is True
agent.locked = None
for job in agent.jobs:   # the probe and planner those revisions started: done before the next request is read
    job['future'].result()
agent.jobs.clear()
agent.memory['note'], agent.memory['mode'], agent.locked = 'Type: shooter', 'turn-based', True
qwen.Agent.playbook = 'Recruit first, then attack the weakest neighbour.'
FakeServer.reply = '{"tool":"click","params":{"x":0,"y":999}}'
agent.think(o, 'ready', agent._view(5.0))
assert FakeServer.body['chat_template_kwargs'] == {'enable_thinking': True} and FakeServer.body['max_tokens'] == 300 + qwen.WORLD_TOKENS + qwen.SLOW_THINK_TOKENS == 1200
assert 'waits for your input' in FakeServer.body['messages'][0]['content'] and 'never only wait' not in FakeServer.body['messages'][0]['content']
asked = ' '.join(c.get('text', '') for c in FakeServer.body['messages'][1]['content'])
assert 'there is time to think' in asked and 'Playbook from earlier attempts at this game:\nRecruit first' in asked, asked
# D2: between attempts at a slow game the developer writes the playbook, not a controller
FakeServer.reply = '1. Click Start game.\n2. Recruit in your home region.'
assert agent.develop(o, [o.image] * 5, [{**attempt, 'playbook': 'old plan'}]) == FakeServer.reply
asked = FakeServer.body['messages'][1]['content'][-2]['text']
assert 'Playbook of the best attempt:\nold plan' in asked and 'playbook lines only' in asked and 'Colors on' not in asked, asked
assert FakeServer.body['chat_template_kwargs'] == {'enable_thinking': True} and 'coach' in FakeServer.body['messages'][0]['content']
# C2: in a slow game a named click is looked for in a zoomed crop; Jeff sees a ring on the spot and one on a decoy
# (C2b). C2 check: every other move is the control arm and keeps the player's spot.
qwen.VARIANT.update(proto='line')
agent.c2_moves, agent.c2_open = 0, None
click = 'ACTION: click 700 505 Send army'
for answers, spot in (([click, '500,500', 'Yes', 'No'], (44, 22)),    # refined: confirmed
                      ([click, '500,500', 'Yes', 'Yes'], (44, 23)),   # control: Jeff blind, kept anyway
                      ([click, '500,500', 'No'], (44, 23)),           # refined: Jeff says no to the spot
                      ([click, 'none'], (44, 23)),                    # control: not found
                      ([click, '500,500', 'Yes', 'Yes'], (44, 22))):  # refined: Jeff blind, locate taken
    replies = list(answers)
    server.RequestHandlerClass = Ordered
    decision = agent.think(o, 'ready', agent._view(5.0))
    server.RequestHandlerClass = FakeServer
    steps = decision['params']['steps']
    assert (steps[0]['x'], steps[0]['y']) == spot == (steps[1]['x'], steps[1]['y']) and not replies, (answers, steps)
    assert 'targets' not in decision and 'target' not in steps[0]
assert agent.replies[-1][5] == 'jeff' and agent.stats['clicks refined'] == 3 and agent.stats['clicks kept'] == 2
assert (agent.stats['jeff ring confirmed'], agent.stats['jeff ring blind'], agent.stats['jeff ring no']) == (1, 2, 1)
assert (agent.stats['C2 refined moves'], agent.stats['C2 control moves'], agent.stats['C2 refined answered']) == (2, 2, 0)
assert any('C2 refined: Send army 44,23 -> 44,22 (1 px)' in e for _, e in agent.events), agent.events[-5:]
# F57: on a menu before any lock C2 runs too, with the wider crop (ZOOM_MENU), and never as the control arm
view = agent._view(5.0)
view.update(slow=False, menu=True)
replies = [click, '500,500', 'Yes', 'No']
server.RequestHandlerClass = Ordered
decision = agent.think(o, 'ready', view)
server.RequestHandlerClass = FakeServer
steps = decision['params']['steps']
assert (steps[0]['x'], steps[0]['y']) == (41, 23) and not replies, steps   # crop 44 x 33 px from (20, 7)
assert any('C2 menu: Send army 44,23 -> 41,23' in e for _, e in agent.events) and agent.c2_moves == 5, agent.events[-3:]
agent.c2_open = ('control', np.zeros((autopilot.NOVEL_SIZE, autopilot.NOVEL_SIZE), np.float32) + 255)   # a screen that changed
agent.c2_outcome(o)
assert agent.stats['C2 control answered'] == 1 and agent.c2_open is None
# F61: the reply's own State line decides: 'State: playing' on a screen the scene guess calls a menu gets no menu crop
view = agent._view(5.0)
view.update(slow=False, menu=True)
before = agent.stats['clicks refined'] + agent.stats['clicks kept']
FakeServer.reply = 'State: playing\nACTION: click 700 505 dig block'
decision = agent.think(o, 'ready', view)
assert agent.stats['clicks refined'] + agent.stats['clicks kept'] == before and agent.replies[-1][5] == 'player', agent.replies[-1]
assert (decision['params']['steps'][0]['x'], decision['params']['steps'][0]['y']) == (44, 23), decision
# F70 4: in play after an input did nothing, the first named click is looked up again, wide then narrow
view = agent._view(5.0)
view.update(slow=False, menu=False, relook=True)
before = agent.stats['clicks refined'] + agent.stats['clicks kept']
replies = ['State: playing\nACTION: click 700 505 Send army; click 100 100 dig block', '500,500', 'Yes', 'No', '500,500', 'Yes', 'No']
server.RequestHandlerClass = Ordered
decision = agent.think(o, 'ready', view)
server.RequestHandlerClass = FakeServer
assert not replies and agent.stats['clicks refined'] + agent.stats['clicks kept'] == before + 1, replies
assert any(e.startswith('C2 relook: Send army') for _, e in agent.events), agent.events[-3:]
qwen.VARIANT['refine'] = False   # F69's 'no C2' round: no relook either
FakeServer.reply = 'State: playing\nACTION: click 700 505 Send army'
agent.think(o, 'ready', view)
assert agent.replies[-1][5] == 'player', agent.replies[-1]
qwen.VARIANT.pop('refine')
# F63: a game-over screen has buttons too: 'State: game_over' with a named click gets the menu crop
view = agent._view(5.0)
view.update(slow=False, menu=False)
replies = ['State: game_over\n' + click, '500,500', 'Yes', 'No']
server.RequestHandlerClass = Ordered
decision = agent.think(o, 'ready', view)
server.RequestHandlerClass = FakeServer
assert not replies and any('C2 menu: Send army' in e for _, e in agent.events[-2:]), agent.events[-3:]
# F61: named clicks the player put apart that the lookup puts on one spot keep the player's spots
agent.pinpoint = lambda obs, x, y, name, zoom=None: (30, 20)
steps = [{'x': 5, 'y': 5}, {'x': 50, 'y': 40}, {'x': 10, 'y': 40}]
agent.refine(o, steps, [(0, 'block'), (1, 'block')], menu=True)
assert steps[:2] == [{'x': 5, 'y': 5}, {'x': 50, 'y': 40}] and agent.stats['C2 merged kept'] == 2, steps
agent.refine(o, steps, [(2, 'Start')], menu=True)   # one click alone is still moved
assert steps[2] == {'x': 30, 'y': 20}, steps
del agent.pinpoint
qwen.VARIANT.update(proto='json')
qwen.Agent.playbook, agent.memory['note'], agent.memory['mode'], agent.locked = None, None, None, None
FakeServer.reply = '{"tool":"click","params":{"x":0,"y":999}}'
agent.think(o, 'ready', agent._view(5.0))
# phase C: genre principles by the note's Type (off unless switched on), and a similar game's template for the writer
assert qwen.principles('Type: turn-based strategy').startswith('Principles for strategy') and 'End turn' in qwen.principles('Type: strategy')
assert qwen.principles('Type: sliding puzzle').startswith('Principles for puzzle') and qwen.principles('Type: shooter') is None
agent.memory['note'] = 'Type: strategy'
agent.think(o, 'ready', agent._view(5.0))
assert 'Principles for' not in ' '.join(c.get('text', '') for c in FakeServer.body['messages'][1]['content'])
qwen.Agent.principles = True
agent.template = {'game': 'petty_kingdoms', 'code': None, 'playbook': 'Click Recruit at (918,433).'}
agent.think(o, 'ready', agent._view(5.0))
asked = ' '.join(c.get('text', '') for c in FakeServer.body['messages'][1]['content'])
assert 'Principles for strategy' in asked and 'Playbook from a similar game (petty_kingdoms' in asked, asked
agent.template = {'game': 'boing_kat', 'code': 'def control(frame, mem):\n    return None\n', 'playbook': None}
FakeServer.reply = '```python\ndef control(frame, mem):\n    return None\n```'
agent.write(o, 'jump on the platforms', agent._view(5.0))
asked = ' '.join(c.get('text', '') for c in FakeServer.body['messages'][1]['content'])
assert 'similar game (boing_kat)' in asked and 'def control(frame, mem)' in asked, asked
# lmgame-Bench: in a puzzle the player writes the board and sees the one from its last move, and the measured clicks
assert qwen.kind_of('Type: sliding puzzle') == 'puzzle' and qwen.kind_of('Type: shooter') is None
assert qwen.board_of('Board: 1 2\n3 _\nProgress: 4\nACTION: click 1 1') == '1 2\n3 _'
assert qwen.board_of('Board:\n1 2 3\n4 _ 5\n\nACTION: x') == '1 2 3\n4 _ 5' and qwen.board_of('Progress: 1') is None
agent.memory['note'], agent.memory['board'], agent.memory['clicks'] = 'Type: puzzle', '1 2\n3 _', ['Start at 500 400: the screen changed']
FakeServer.reply = 'Board:\n1 2\n_ 3\nProgress: 1\nState: playing\n{"tool":"click","params":{"x":0,"y":999}}'
decision = agent.think(o, 'ready', agent._view(5.0))
asked = ' '.join(c.get('text', '') for c in FakeServer.body['messages'][1]['content'])
assert decision['updates']['board'] == '1 2\n_ 3' and decision['tool'] == 'click', decision
assert 'write the board as you see it now' in asked and 'Board you wrote before your last move:\n1 2\n3 _' in asked, asked
assert 'Named clicks measured this game' in asked and 'Start at 500 400' in asked
# F58: on a menu (a role said 'menu') the player is not asked for the board: v27 terraform#2 wrote one and no ACTION line
agent.memory['states'].append((5.0, 'menu', 'player'))
assert agent._view(5.0)['said menu']
agent.think(o, 'ready', agent._view(5.0))
asked = ' '.join(c.get('text', '') for c in FakeServer.body['messages'][1]['content'])
assert 'write the board as you see it now' not in asked, asked
agent.memory['states'].pop()
agent.memory['board'], agent.memory['clicks'] = None, []
# F60: a reply cut at max_tokens before any command (a runaway board) is asked again at once, without the board
class Ended(FakeServer):
    def do_POST(self):
        FakeServer.reply, FakeServer.ending = replies.pop(0)
        FakeServer.do_POST(self)
agent.memory['note'] = 'Type: puzzle'
replies = [('Board:\n' + '_ _ _ _\n' * 40, 'length'), ('Progress: 1\nState: playing\n{"tool":"press_key","params":{"key":"Space"}}', 'stop')]
server.RequestHandlerClass = Ended
decision = agent.think(o, 'ready', agent._view(5.0))
server.RequestHandlerClass, FakeServer.ending = FakeServer, None
asked = ' '.join(c.get('text', '') for c in FakeServer.body['messages'][1]['content'])
assert not replies and agent.stats['player cut re-asked'] == 1 and agent.replies[-1][1].endswith('(cut, asked again)')
assert 'ran out of room' in asked and 'write the board as you see it now' not in asked, asked
assert decision['tool'] == 'press_key' and decision['params']['key'] == 'Space', decision
FakeServer.ending = 'length'   # cut but with its command: no re-ask
FakeServer.reply = 'Board:\n1 2\n{"tool":"press_key","params":{"key":"Space"}}'
decision = agent.think(o, 'ready', agent._view(5.0))
FakeServer.ending = None
assert agent.stats['player cut re-asked'] == 1 and decision['tool'] == 'press_key', decision
# F60: a slow puzzle whose thought was cut plays without thinking, and without the board
agent.memory['mode'], agent.locked, agent.cut_thoughts = 'turn-based', True, 0
FakeServer.cut, FakeServer.reply = True, 'Progress: 1\nState: playing\n{"tool":"press_key","params":{"key":"Space"}}'
agent.think(o, 'ready', agent._view(5.0))
FakeServer.cut = False
asked = ' '.join(c.get('text', '') for c in FakeServer.body['messages'][1]['content'])
assert agent.replies[-1][1].endswith('(no thinking)') and 'write the board' not in asked, agent.replies[-1]
agent.memory['mode'], agent.locked, agent.cut_thoughts, agent.memory['note'] = None, None, 0, None
# A, F70 5b: a slow player writes three note lines; they come back next move (after the screen, F70 2), stay out
# of the reply log, a round end clears them; the old 'World model' and 'Goal' lines are no longer kept
assert qwen.world_of('World model: tiles slide\nGoal: sort 1-15\nPlan: click 8\nACTION: click 1 1') == 'Plan: click 8' \
    and qwen.world_of('ACTION: click 1 1') is None
agent.memory['mode'], agent.memory['world'], agent.locked = 'turn-based', 'Plan: click 8', True
FakeServer.reply = ('World model: a 4x4 sliding puzzle\nAction model: a click on a tile next to the hole slides it\n'
                    'Progress: 1\nState: playing\n{"tool":"click","params":{"x":0,"y":999}}')
decision = agent.think(o, 'ready', agent._view(5.0))
parts = FakeServer.body['messages'][1]['content']
asked = ' '.join(c.get('text', '') for c in parts)
assert 'update your notes' in asked and 'Your notes from your last move:\nPlan: click 8' in asked, asked
kinds = [c['type'] for c in parts]
assert kinds[0] == 'text' and kinds[1] == 'image_url' and kinds[-1] == 'image_url', kinds   # F70 2: the lead before the screen
assert 'Brief:' in parts[0]['text'] and 'Your notes from' not in parts[0]['text']   # the move's part after it
assert len(parts[-1]['image_url']['url']) < len(parts[1]['image_url']['url'])   # F70 3: the last copy smaller
assert decision['updates']['world'] == 'Action model: a click on a tile next to the hole slides it'
assert 'World model' not in decision['updates']['log'], decision['updates']['log']
assert FakeServer.body['max_tokens'] == 300 + qwen.WORLD_TOKENS + qwen.SLOW_THINK_TOKENS
agent._update(decision['updates'], 5.0)
assert agent.memory['world'].startswith('Action model: a click')
# plan 31 c: a cut thought goes into the no-thinking reply; while that reply still gives a command, thinking stays on
agent.memory['mode'] = 'turn-based'
FakeServer.cut, FakeServer.thought, agent.cut_thoughts = True, 'The stairs are left of me, so I go left.', 0
for _ in range(qwen.THINK_CUTS):
    assert agent.think(o, 'ready', agent._view(5.0))['tool'] == 'click'   # the reply with the carried thought plays
asked = ' '.join(c.get('text', '') for c in FakeServer.body['messages'][1]['content'])
assert 'The stairs are left of me' in asked and 'cut short by the time limit' in asked, asked
assert agent.replies[-1][1].endswith('(cut thought carried)') and agent.stats['cut thoughts carried'] >= 2
assert agent.cut_thoughts == 0, agent.cut_thoughts
# F68 4: THINK_CUTS thoughts cut in a row, even with commands: the next move goes without thinking, then thinking again
assert agent.cuts_in_row == qwen.THINK_CUTS, agent.cuts_in_row
agent.think(o, 'ready', agent._view(5.0))
assert FakeServer.body['chat_template_kwargs'] == {'enable_thinking': False} and agent.cuts_in_row == 0
assert agent.stats['moves without thinking after cuts'] == 1
# shorter thinking: 2 thoughts cut in a row whose replies give no command end thinking
FakeServer.thought, played = '', FakeServer.reply
FakeServer.reply = 'Progress: 1\nState: playing'   # no command
for _ in range(qwen.THINK_CUTS):
    try:
        agent.think(o, 'ready', agent._view(5.0))
    except Exception:
        pass
FakeServer.reply = played
assert agent.cut_thoughts == qwen.THINK_CUTS, agent.cut_thoughts
assert any('no more thinking this game' in e for e in texts(agent)), texts(agent)[-3:]
agent.think(o, 'ready', agent._view(5.0))
assert FakeServer.body['chat_template_kwargs'] == {'enable_thinking': False}   # thinking not even tried
FakeServer.cut, agent.cut_thoughts = False, 0
agent.memory['world'], agent.memory['mode'], agent.locked = None, None, None
# the agent picks the template in the run, from the brief and its note
qwen.Agent.templates = [{'game': 'boing_kat', 'genre': 'Platformer', 'description': 'Jump.', 'controls': 'Space'},
                        {'game': 'rainbow_dash', 'genre': 'Racing', 'description': 'Race.', 'controls': 'arrows'}]
FakeServer.reply = '2'
assert agent.pick_template(o, agent._view(5.0))['game'] == 'rainbow_dash'
assert 'rainbow_dash (Racing)' in FakeServer.body['messages'][1]['content'][-2]['text']
FakeServer.reply = '0'
assert agent.pick_template(o, agent._view(5.0)) is None
agent.picked = False
agent._got_analyst_note({'why': 'start'}, {'note': 'Type: racing'}, None, o, 5.0)
assert agent.picked and any(j['key'] == 'picker' for j in agent.jobs)   # asked once the note says what the game is
agent._got_picker({}, qwen.Agent.templates[1], None, o, 6.0)
assert agent.template['game'] == 'rainbow_dash' and agent.events[-1][1] == 'template: rainbow_dash'
qwen.Agent.principles, qwen.Agent.templates, agent.template, agent.memory['note'] = False, (), None, None
assert FakeServer.body['chat_template_kwargs'] == {'enable_thinking': False}   # real-time play stays fast

# objects(): a falling block gets its speed, a still player none; the developer reads it grouped by color
track = {}
for k in range(10):
    f = np.zeros((1000, 1000, 3), np.uint8)
    f[:] = (20, 20, 40)
    f[100 + 60 * k:140 + 60 * k, 500:540] = (120, 70, 40)   # 60 units a call, 0.2 s apart: 300 a second
    track['now'] = 0.2 * k
    began = time.time()
    found = autopilot.objects(f, track)
    assert time.time() - began < 0.05, time.time() - began
block = [o for o in found if o['color'] == [120, 70, 40]]
assert block and block[0]['y'] == 660 and 290 < block[0]['vy'] < 310 and block[0]['vx'] == 0, found
assert 'vy 299' in qwen.motion(block * 6, 10) and qwen.motion([], 10).endswith('none\n')
# a controller gets objects() and the time: mem["now"], mem["dt"], and the last frame in mem["prev"]
plain = autopilot.Agent()
entry = plain._new_entry('# skill: t\nP = {}\nASK = {"a": "b?"}\ndef control(frame, mem):\n'
                         '    mem["seen"] = (objects(frame, mem), mem["now"], mem["dt"], "prev" in mem, mem.get("jeff"))\n'
                         '    return {"tool": "skip", "params": {}}\n', 1.0)
plain._start(entry, 1.0)
plain._run_controller(1.0, Image.new('RGB', (64, 48)))
plain._run_controller(1.3, Image.new('RGB', (64, 48)))
assert plain.controller_mem['seen'] == ([], 1.3, 0.3, True, None), plain.controller_mem['seen']

# objects(): the thing that moves with the steering keys is "self"; a wall shows as "blocked"; the brief's colors get kinds
track = {'brief_kinds': {'brown': 'hazard'}}
for k in range(12):
    f = np.zeros((1000, 1000, 3), np.uint8)
    f[:] = (20, 20, 40)
    x = min(300 + 40 * k, 620)   # steered right; from k = 8 on it stands at a wall
    f[800:840, x:x + 40] = (60, 200, 60)
    f[100 + 50 * k:140 + 50 * k, 200:240] = (120, 70, 40)   # falls by itself
    track['now'] = 0.2 * k
    track.setdefault('_track', {})['keys'] = {'arrowright'}
    found = autopilot.objects(f, track)
    if k == 7:
        mine = [o for o in found if o['kind'] == 'self']
        assert len(mine) == 1 and mine[0]['color'] == [60, 200, 60], found
assert [o['kind'] for o in found if o['color'] == [120, 70, 40]] == ['hazard'], found
assert track['self']['color'] == [60, 200, 60] and track['self']['blocked'] == ['right'], track['self']
assert track['area'][2] >= 620 and track['area'][1] <= 220, track['area']
assert 'self' in qwen.motion([{**o, 'kind': 'self'} for o in mine] * 6, 10)
# E1/W2: how fast the steering keys move self is measured on the way (40 units per 0.2 s: 200 a second)
assert 190 < track['_track']['speed']['right'] < 210 and track['_track']['dirkey']['right'] == 'arrowright', track['_track'].get('speed')
# W1: ahead() with acceleration; threats() finds what falls onto self; best_move() steps aside, never into a wall
assert autopilot.ahead({'x': 0, 'y': 0, 'vx': 10, 'vy': 0, 'ay': 100}, 1.0) == (10, 50)
me = {'x': 500, 'y': 800, 'w': 40, 'h': 40, 'kind': 'self', 'blocked': []}
rock = {'x': 500, 'y': 600, 'w': 40, 'h': 40, 'vx': 0, 'vy': 300, 'kind': 'hazard', 'age': 5}
mem = {'self': me, 'area': [100, 100, 900, 900],
       '_track': {'last': [me, rock], 'speed': {'left': 200, 'right': 200}, 'dirkey': {'left': 'arrowleft', 'right': 'd'}}}
hit = autopilot.threats(mem)
assert len(hit) == 1 and 0.4 <= hit[0]['t'] <= 0.6 and hit[0]['side'] == 'above', hit
move = autopilot.best_move(mem)
assert move['move'] in ('left', 'right') and move['room']['stay'] < move['room'][move['move']], move
me['blocked'] = ['left']
assert autopilot.best_move(mem)['move'] == 'right' and autopilot.best_move(mem)['keys'] == ['d']
mem['area'] = [500, 100, 900, 900]   # at the left edge already: right
assert autopilot.best_move(mem)['move'] == 'right'
assert autopilot.best_move({}) is None and autopilot.threats({}) == []
assert autopilot.key_case('arrowleft') == 'ArrowLeft' and autopilot.key_case('keya') == 'a' and autopilot.key_case('Space') == 'Space'
plain.track_mem = mem   # the player hears what will hit it
assert 'a hazard hits you in 0.' in plain._moving_text() and 'from above if you stay' in plain._moving_text(), plain._moving_text()
entry = plain._new_entry('# skill: t\nP = {}\nASK = {"a": "b?"}\ndef control(frame, mem):\n'
                         '    mem["seen"] = (threats(mem), best_move(mem), ahead({"x": 1, "y": 2}, 1.0))\n'
                         '    return {"tool": "skip", "params": {}}\n', 2.0)
plain._start(entry, 2.0)
plain._run_controller(2.0, Image.new('RGB', (64, 48)))
assert plain.controller_mem['seen'] == ([], None, (1, 2)), plain.controller_mem['seen']
# E2 fallback: while the note names dangers and no kind is known, tracked unknown things count as dangers
rock['kind'] = 'unknown'
assert autopilot.threats(mem) == [] and len(autopilot.threats({**mem, 'unknown_danger': True})) == 1
plain.moving, plain.memory['note'], rock['kind'] = [], None, 'hazard'

track = {}
for k in range(8):   # self steered right; at k = 6 Space is held and a yellow thing appears just above self
    f = np.full((1000, 1000, 3), (20, 20, 40), np.uint8)
    f[800:840, 300 + 40 * k:340 + 40 * k] = (60, 200, 60)
    if k >= 6:
        f[770 - 60 * (k - 6):790 - 60 * (k - 6), 300 + 40 * k:320 + 40 * k] = (250, 250, 10)
    track['now'] = 0.2 * k
    track.setdefault('_track', {})['keys'] = {'arrowright', 'space'} if k >= 5 else {'arrowright'}
    found = autopilot.objects(f, track)
assert [o['kind'] for o in found if o['color'] == [250, 250, 10]] == ['own'], found
assert track['_track']['own_bins'] == {(7, 7, 0): 1} and track['self']['color'] == [60, 200, 60]
# O3: a thing that never moved is static, not unknown (the fallback does not count it as a danger)
track = {}
for k in range(8):
    f = np.full((1000, 1000, 3), (20, 20, 40), np.uint8)
    if k >= 1:
        f[400:460, 400:460] = (200, 200, 200)
    track['now'] = 0.2 * k
    found = autopilot.objects(f, track)
assert [o['kind'] for o in found] == ['static'], found
# O5: the whole screen changing at once (a reload after a death) restarts the tracker and says when
f[:] = (250, 250, 250)
track['now'] = 2.0
assert autopilot.objects(f, track) == [] and track['_track']['reset_t'] == 2.0
# O6: a thing that Space moves up (and that falls without it) is self, though no steering key is ever held
track = {}
for k in range(60):
    f = np.full((1000, 1000, 3), (20, 20, 40), np.uint8)
    f[200:240, 200:240] = (200, 60, 60)   # falls past, unmoved by the keys
    y = 500 - 30 * (k % 2)
    f[y:y + 40, 600:640] = (60, 200, 60)
    f[100 + 10 * k:140 + 10 * k, 800:840] = (60, 60, 200)
    track['now'] = 0.2 * k
    track.setdefault('_track', {})['keys'] = {'space'} if k % 2 else set()
    found = autopilot.objects(f, track)
assert track['self']['color'] == [60, 200, 60] and set(track['_track']['effects']) == {'space'}, track['_track'].get('effects')
assert track['_track']['effects']['space'][1] < -30 and [o['kind'] for o in found].count('self') == 1, found
plain.track_mem = track
assert 'space moves you up' in plain._moving_text(), plain._moving_text()
plain.track_mem = mem
# P4: most tracked things lost in one call (dodge: a death reloads the page, every sprite jumps back) = a reset
track = {}
for k in range(6):
    f = np.full((1000, 1000, 3), (20, 20, 40), np.uint8)
    for i in range(4 if k else 0):   # nothing on the first screen: no ghosts where things stood
        x = 100 + 200 * i if k < 5 else 900 - 200 * i
        y = 100 + 30 * k if k < 5 else 850
        f[y:y + 40, x:x + 40] = (200, 60, 60)
    track['now'] = 0.2 * k
    autopilot.objects(f, track)
assert track['_track']['reset_t'] == 1.0, track['_track'].get('reset_t')
# S1: in play with self unknown and arrows in the brief, the conductor steers left and right once, twice a game
plain._menu_now, plain.queue, plain.probes = (lambda: False), [], []
plain._obs = types.SimpleNamespace(elapsed_s=6.0, info={'controls': 'Use the left and right arrow keys to move.'})
plain.track_mem = {'_track': {}}
plain._self_test(6.0)
assert [a.params['key'] for a in plain.queue] == ['ArrowLeft', 'ArrowRight'] * 2 and plain.stats['S1 self tests'] == 1
plain.queue = []
plain._self_test(8.0)   # too soon after the last test
assert not plain.queue
plain._self_test(12.0)
plain.queue = []
plain._self_test(30.0)   # SELF_TESTS reached
assert not plain.queue and plain.stats['S1 self tests'] == 2
plain._obs.info = {'controls': 'Space jumps.'}   # a key that is not a steering key: ACD_QUICK presses, a quick ACD
plain.self_tests = 0
plain._self_test(40.0)
assert [a.params['key'] for a in plain.queue] == ['Space'] * autopilot.ACD_QUICK and plain.track_mem['_track']['quick_keys'] == {'space'}
plain.queue = []
plain._obs.info = {'controls': 'Hover a spot and press Q, W, E or R to build. Arrow keys scroll.'}
plain._self_test(50.0)
assert not plain.queue   # no key that moves the player
plain._obs.info, plain.self_tests, plain.memory['note'] = {'controls': 'Arrow keys move.'}, 0, 'Type: puzzle'
plain._self_test(60.0)
assert not plain.queue   # in a puzzle the keys are moves (v16 glitched: arrows slid rows)
plain.memory['note'] = None
del plain._menu_now
# S1: the moving keys of the real briefs (dodge, boing, asteroid_capitalist, cavebots, blarglike)
assert autopilot.move_keys('Use the left and right arrow keys to move the player.') == ['ArrowLeft', 'ArrowRight']
assert autopilot.move_keys('The cat moves forward by itself; Space is the only control and makes it jump') == ['Space']
assert autopilot.move_keys('Use WASD or arrow keys to fly, move the mouse to aim') == ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown']
assert autopilot.move_keys('right-click to move the Core; press Q, W, E or R to build. Arrow keys scroll.') == []
assert autopilot.move_keys('use the arrow keys for one grid step per press') == ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown']
assert autopilot.move_keys('Press J to jump and use A and D to move.') == ['j', 'a', 'd']
# B1-B6: the brief read once a game: colors with a role, the score sentence, ignored presses, quoted restart keys
facts = autopilot.brief_facts('Stay on the green line to preserve health, collect blue healing squares, and avoid orange '
                              'squares. Score is time spent on the line.', 'Press Space to start; use the arrow keys to steer.')
assert facts['kinds'] == {'blue': 'pickup', 'orange': 'hazard'} and not facts['step_gap'], facts
assert facts['metric']['metric'] == 'time spent on the line' and facts['metric']['direction'] == 'survive'
facts = autopilot.brief_facts('Score is the current floor number times the nutrients gathered.',
                              "use the arrow keys for one grid step per press (presses made while a step is still "
                              "animating are ignored). Press 'R' to restart!")
assert facts['step_gap'] and facts['metric']['direction'] == 'higher' and facts['kinds'] == {}, facts
assert autopilot.start_candidates("Press 'R' to restart!", 100, 100)[0].params['key'] == 'r'
# F57 (Playwright): the click column is 25 grid units apart: it hits rainbow's PLAY NOW (y 619-665 of 1000 px) and
# petty's Start (408-442), which the old 100-apart column missed; below the usual title first
ys = [a.params['y'] for a in autopilot.start_candidates('', 1600, 1000) if a.tool == 'click']
assert any(619 <= y <= 665 for y in ys) and any(408 <= y <= 442 for y in ys) and ys[0] == 400 and min(ys) == 250, ys
track = {'brief_kinds': {'orange': 'hazard'}}
for k in range(7):   # an orange thing: the brief names its kind
    f = np.full((1000, 1000, 3), (20, 20, 40), np.uint8)
    if k:
        f[100 + 30 * k:140 + 30 * k, 500:540] = (250, 150, 30)
    track['now'] = 0.2 * k
    found = autopilot.objects(f, track)
assert [o['kind'] for o in found if o['color'] == [250, 150, 30]] == ['hazard'], found
gap = FakeModel(lambda a, event: {'tool': 'wait', 'params': {}})
gap.facts = {'step_gap': True, 'metric': {'metric': 'floor', 'direction': 'higher', 'prediction': 'p', 'from': 'brief'}, 'kinds': {}}
out = gap._apply({'tool': 'sequence', 'params': {'steps': [{'keys': ['ArrowUp'], 'duration_ms': 100}, {'keys': [], 'duration_ms': 50},
                                                           {'keys': ['ArrowUp'], 'duration_ms': 100}, {'keys': [], 'duration_ms': 50}]}}, 1.0, None)
assert [st['duration_ms'] for st in out.params['steps']] == [100, autopilot.STEP_GAP_MS, 100, autopilot.STEP_GAP_MS]
gap._got_analyst_note({'why': 'start'}, {'note': 'Type: x', 'metrics': [{'metric': 'score', 'direction': 'higher', 'prediction': 'q'}]},
                      True, None, 2.0)
assert [m['metric'] for m in gap.memory['metrics']] == ['score', 'floor']   # B2: the brief's guess comes after the analyst's
# F58 (Playwright, terraform): Easy starts the game, its play screen shows only 'Restart', which goes back to the menu.
# A Restart right after a start click that changed the screen is refused once with the reason; asked again, it goes.
tf = FakeModel(lambda a, event: {'tool': 'wait', 'params': {}})
menu_img, play_img = Image.new('RGB', (64, 48), (0, 0, 0)), Image.new('RGB', (64, 48), (120, 80, 40))
click = lambda name: {'tool': 'sequence', 'named': [(name, 500, 425)],
                      'params': {'steps': [{'buttons': ['left'], 'x': 32, 'y': 20, 'duration_ms': 100}]}}
assert tf._apply(click('Easy'), 1.0, menu_img) is not None
assert tf._apply(click('Restart'), 2.0, play_img) is None and tf.stats['reset clicks refused'] == 1
assert any("not clicked: 'Restart'" in e for _, e in tf.events), tf.events
assert tf._apply(click('Restart'), 3.0, play_img) is not None and tf.stats['reset clicks let through'] == 1   # insisted
tf = FakeModel(lambda a, event: {'tool': 'wait', 'params': {}})
assert tf._apply(click('Easy'), 1.0, menu_img) is not None
assert tf._apply(click('Restart'), 2.0, menu_img) is not None   # the screen did not change: no start to protect
tf = FakeModel(lambda a, event: {'tool': 'wait', 'params': {}})
tf._apply(click('Play'), 1.0, menu_img)
tf.over_seen = True   # a game over: Restart is what it is for
assert tf._apply(click('Retry'), 2.0, play_img) is not None and tf.stats['reset clicks refused'] == 0
# a key pressed on purpose needs only ACD_QUICK calls to show its effect
rng = np.random.default_rng(0)
o = {'acd': [(rng.normal(0, 1), rng.normal(0, 1), frozenset()) for _ in range(40)]
     + [(rng.normal(0, 1), -20 + rng.normal(0, 1), frozenset({'space'})) for _ in range(5)]}
quick = autopilot.key_effects(o, {'space'})['space']
# v24: a jump pressed on purpose 5 times is found though the free moves are a mix (the jump goes on after the key)
o = {'acd': [(rng.normal(0, 1), rng.choice([0, -12, 12]) + rng.normal(0, 2), frozenset()) for _ in range(40)]
     + [(rng.normal(0, 1), -15 + rng.normal(0, 2), frozenset({'space'})) for _ in range(5)]}
assert autopilot.key_effects(o, {'space'})['space'][1] < -5 and not autopilot.key_effects(o), autopilot.key_effects(o, {'space'})
assert autopilot.key_effects(o) == {} and quick[0] == 0.0 and quick[1] < -15, quick
# KS test: a thing that moves on its own (big random steps) gets no key effect, though its held/free means differ
rng = np.random.default_rng(0)   # a draw whose held/free means differ by 11 units
o = {'acd': [(rng.normal(0, 30), 0.0, frozenset({'arrowup'} if k % 3 == 0 else ())) for k in range(120)]}
held = [x for x, _, keys in o['acd'] if keys]
free = [x for x, _, keys in o['acd'] if not keys]
assert abs(np.mean(held) - np.mean(free)) >= autopilot.ACD_EFFECT and autopilot.key_effects(o) == {}, (np.mean(held), np.mean(free))
# ... and one that moves 4 units more right with the key on top of the same noise only on x
o = {'acd': [(rng.normal(0, 1) + (4 if k % 3 == 0 else 0), rng.normal(0, 1), frozenset({'arrowright'} if k % 3 == 0 else ()))
             for k in range(120)]}
assert autopilot.key_effects(o)['arrowright'][1] == 0.0 and autopilot.key_effects(o)['arrowright'][0] > 3, autopilot.key_effects(o)
plain.moving, plain.track_mem = [], mem
# P1: a play screen that matches the start screen is no menu once the player reported play
plain.on_start, plain.was_playing, plain.scene_id = True, False, 0
plain.play_scenes.add(0)
assert plain._on_menu()
plain.was_playing = True
assert not plain._on_menu()
plain.on_start, plain.was_playing = False, False
# P2: the keys of a sequence count while it plays, step by step; the last step stays held
Act = autopilot.Action
seq = Act('sequence', {'steps': [{'keys': ['ArrowLeft'], 'duration_ms': 500}, {'keys': ['Space'], 'duration_ms': 300}, {'keys': [], 'duration_ms': 50}]})
assert plain._steering(seq, 10.0) == {'arrowleft'}
assert plain._steering(None, 10.4) == {'arrowleft', 'space'} and plain._steering(None, 10.6) == {'space'}
assert plain._steering(None, 11.0) == set()
assert plain._steering(Act('press_key', {'key': 'd', 'hold_ms': 600}), 12.0) == {'d'} and plain._steering(None, 12.4) == {'d'}
assert plain._steering(None, 12.8) == set()
# P3: a held key fires once (when pressed), and only next to a self seen just now
track = {'_track': {'keys': {'space'}, 'self': {'x': 500, 'y': 800, 'w': 40, 'h': 40, 'color': [60, 200, 60]}, 'self_t': 0.0}}
f = np.full((1000, 1000, 3), (20, 20, 40), np.uint8)
for k in range(4):
    track['now'] = 0.2 * k
    autopilot.objects(f, track)
assert track['_track']['fire_t'] == 0.2, track['_track']['fire_t']   # the first call only sets the background

# the same click on a still menu: the player hears it after SAME_ACTIONS; the same menu scene for MENU_STUCK_S
# despite input: the conductor tries Escape and the likely start inputs itself (C1)
autopilot.MENU_STUCK_S = 1.0
other_agent = FakeModel(lambda a, event: {'tool': 'click', 'params': {'x': 10 + int(a.last_t * 5), 'y': 10}})
actions = play(other_agent, 4.0)
others = [a for a in actions if a.tool == 'press_key' or (a.tool == 'click' and a.params['y'] != 10)]
assert others and others[0].params == {'key': 'Escape', 'hold_ms': 100}, actions
assert other_agent.stats['menu stuck tries'] >= 2 and any(e.startswith('menu screen unchanged') for e in texts(other_agent))
other_agent = FakeModel(lambda a, event: {'tool': 'click', 'params': {'x': 10, 'y': 10}})
play(other_agent, 2.0)
assert any('changed nothing' in e for e in texts(other_agent)), texts(other_agent)
autopilot.MENU_STUCK_S = 10
# F64 A1: the same click on a still menu after the warning is refused: the conductor tries another input
other_agent = FakeModel(lambda a, event: {'tool': 'wait', 'params': {'duration_ms': 100}})
other_agent._obs, other_agent._menu_now, other_agent.over_times = None, lambda: True, [0.0]
img = Image.new('RGB', (100, 80))
same = [other_agent._same_again(0.1 * i, autopilot.Action('click', {'x': 10, 'y': 10}), img) for i in range(5)]
assert [a.tool for a in same[:3]] == ['click'] * 3 and same[3].params == {'key': 'Escape', 'hold_ms': 100}, same
assert other_agent.stats['same input refused'] == 2
# ... but not where the screen changes with each input (a dialogue paging on)
other_agent.same = (None, None, 0)
same = [other_agent._same_again(0.1 * i, autopilot.Action('press_key', {'key': 'Enter'}), Image.new('RGB', (100, 80), (60 * i,) * 3))
        for i in range(5)]
assert all(a.params == {'key': 'Enter'} for a in same), same
# F64 A2: an exit learned earlier is tried first
other_agent.exits = {7: [autopilot.Action('click', {'x': 50, 'y': 60})]}
other_agent.stuck_menu = None
assert other_agent._menu_other(1.0, img, 'test').params == {'x': 50, 'y': 60}
# F63: under a controller the conductor helps too, once a role said game_over after that controller started
other_agent = FakeModel(lambda a, event: {'tool': 'wait', 'params': {'duration_ms': 100}})
other_agent.controller, other_agent.controller_start, other_agent._obs = (lambda *a: None), 0.5, None
other_agent.memory['states'].append((1.0, 'game_over', 'checker'))
other_agent._menu_now = lambda: False
assert other_agent._menu_stuck(0.0, autopilot.Action('click', {'x': 1, 'y': 1}), Image.new('RGB', (100, 80))).tool == 'click'
other_agent.stuck_menu['inputs'] = 5
tried = other_agent._menu_stuck(11.0, autopilot.Action('click', {'x': 1, 'y': 1}), Image.new('RGB', (100, 80)))
assert tried.params == {'key': 'Escape', 'hold_ms': 100}, tried
other_agent.memory['states'][-1] = (0.2, 'game_over', 'checker')   # said before this controller started: stale
assert other_agent._menu_stuck(15.0, autopilot.Action('click', {'x': 1, 'y': 1}), Image.new('RGB', (100, 80))).tool == 'click'

# B1: the brief names orange as a danger: the player hears at once when orange things move
other_agent = FakeModel(lambda a, event: {'tool': 'wait', 'params': {'duration_ms': 100}})
other_agent._menu_now = lambda: False
for k in range(12):
    img = Image.new('RGB', (64, 48), (20, 20, 40))
    img.paste((250, 150, 50), (5 + 4 * k, 20, 13 + 4 * k, 28))
    out = io.BytesIO()
    img.save(out, 'JPEG', quality=95)
    other_agent.step(types.SimpleNamespace(elapsed_s=0.2 * k, image=out.getvalue(), program_left_s=0.0, last_action={},
                                           info={'description': 'Avoid the orange squares. Watch the orange.', 'controls': 'arrows'}), [])
    time.sleep(0.05)
assert any(e.startswith('things the brief says hurt') for e in texts(other_agent)), texts(other_agent)
assert 'moving now:' in other_agent.memory['signals'] and 'hazard' in other_agent.memory['signals'], other_agent.memory['signals']
assert autopilot.color_name([20, 20, 40]) == 'black' and autopilot.color_name([110, 70, 40]) == 'brown'

# Reply forms: the command line (the submission's) and JSON; WRITE written as a JSON tool.
qwen.VARIANT.update(proto='line')
assert qwen.parse('Progress: 3\nACTION: hold ArrowRight 500; press Space', 1000, 1000)['params']['steps'] == [
    {'keys': ['ArrowRight'], 'buttons': [], 'duration_ms': 500}, {'keys': ['Space'], 'buttons': [], 'duration_ms': 100},
    {'keys': [], 'buttons': [], 'duration_ms': 50}, {'keys': [], 'buttons': [], 'duration_ms': 50}]
assert qwen.parse('WHEN: the gap shows | click 999 0', 641, 481)['params']['steps'][0] == \
    {'keys': [], 'buttons': ['left'], 'x': 640, 'y': 0, 'duration_ms': 100}
assert qwen.parse('State: menu\nKEEP', 1, 1) == {'keep': True}
for bad in ('ACTION: jump now', 'ACTION: click 5'):
    try:
        qwen.parse(bad, 1, 1)
        raise AssertionError(bad)
    except ValueError:
        pass
qwen.VARIANT.update(proto='json')
assert qwen.parse('{"tool": "write", "params": {"goal": "hold the line"}}', 1, 1) == {'write': 'hold the line'}
assert qwen.parse('{"tool":"REUSE #2","params":{}}', 1, 1) == {'reuse': 2}   # run 33: 171x refused
assert qwen.parse('{"tool":"Keep"}', 1, 1) == {'keep': True}
qwen.VARIANT.update(proto='line')   # run 33: 'hold MouseLeft+ArrowUp 800' 73x refused: the mouse goes to buttons
held = qwen.parse('ACTION: move 500 300; hold MouseLeft+ArrowUp 800', 1000, 1000)['params']['steps']
assert held[1] == {'keys': ['ArrowUp'], 'buttons': ['left'], 'duration_ms': 800}, held
assert qwen.parse('ACTION: press rmb', 1, 1)['params']['steps'][0]['buttons'] == ['right']
qwen.VARIANT.update(proto='json')
assert 'ACTION: <commands>' in qwen.player_prompt({'proto': 'line'}) and '"tool":"sequence"' in qwen.player_prompt({'proto': 'json'})
# bloat audit: a game that waits gets no watcher, controller or real-time text; both share the State line with the checker
slow = qwen.player_prompt({'proto': 'line'}, slow=True)
assert 'WHEN:' not in slow and 'WRITE:' not in slow and 'KEEP' not in slow and 'run 5' not in qwen.player_prompt()
assert qwen.STATE_LINE in slow and qwen.STATE_LINE in qwen.player_prompt() and 'is level_end' in qwen.CHECKER

# F54 A1: the note may be 400 tokens (v25: 3 of 8 revisions cut at 250 lost their Stages line, the last one)
o = obs(5.0)
o.info = {'description': 'd', 'controls': 'c', 'width': 64, 'height': 48, 'remaining_s': 9}
FakeServer.reply = 'Type: x\nStages: level 2 shows'
agent.analyse(o, 'note', {'note': 'Type: x', 'fixes': [], 'frames': [o.image] * 8})
assert FakeServer.body['max_tokens'] == 400, FakeServer.body['max_tokens']
# F54 A2: a player reply cut at max_tokens loses its unfinished last command, not the whole line
assert qwen.trim_cut('Progress: 0\nACTION: click 499 378 PLAY NOW; wait 500; press') == (
    'Progress: 0\nACTION: click 499 378 PLAY NOW; wait 500', True)
assert qwen.trim_cut('ACTION: click 1 2') == ('ACTION: click 1 2', False)
qwen.VARIANT.update(proto='line')
FakeServer.reply, FakeServer.ending = 'Progress: 0\nState: menu\nACTION: click 499 378 PLAY NOW; wait 500; press', 'length'
cut_agent = qwen.Agent()
decision = cut_agent.think(o, 'ready', cut_agent._view(5.0))
assert decision['tool'] == 'sequence' and cut_agent.stats['player cut'] == 1 and cut_agent.stats['player tail dropped'] == 1, decision
FakeServer.ending = None
try:   # not cut: the reply is parsed as it is, and an unfinished 'press' fails it, as before
    cut_agent.think(o, 'ready', cut_agent._view(5.0))
    raise AssertionError('an unfinished command must fail when the reply was not cut')
except ValueError:
    assert cut_agent.stats['player cut'] == 1, cut_agent.stats
qwen.VARIANT.update(proto='json')
# F54 A3: a judge thought cut before its Answer line is asked once more, plainly
cut_agent.jeff_samples = {'yes': [(1.0, o.image, 'Brief: d\n', 'the gap is ahead', 0.9)]}
replies = ['long thought, no answer', 'Answer: Yes']
server.RequestHandlerClass = Ordered
assert cut_agent.audit_jeff() == {'yes': '1 of 1'} and cut_agent.stats['judge retries'] == 1 and not replies
assert FakeServer.body['chat_template_kwargs'] == {'enable_thinking': False} and FakeServer.body['max_tokens'] == 10
server.RequestHandlerClass = FakeServer
# F54 B2 + C5: the player sees every role's numbers; the milestones are the plan, the first not reached is NEXT
view = cut_agent._view(5.0)
view.update(numbers=[(3.0, 40.0)], stages=[{'text': 'a', 't': 2.0}, {'text': 'b', 't': None}, {'text': 'c', 't': None}])
FakeServer.reply = '{"tool":"click","params":{"x":0,"y":999}}'
cut_agent.think(o, 'ready', view)
asked = ' '.join(c.get('text', '') for c in FakeServer.body['messages'][1]['content'])
assert 'by you and the checker (game time: number): 3 s: 40' in asked, asked
assert '1. a [reached at 2 s] ; 2. b [NEXT] ; 3. c' in asked and 'Plan:' not in asked, asked
print('qwen ok')

# The notebooks run setup.py, qwen.py and learn.py/play.py in one namespace: a cell must not rebind the agent's names
# (v17: learn.py's PRINCIPLES = True replaced qwen.PRINCIPLES, and every player reply failed)
# F72: the review session's checker tests (test_review.py, written as a checker of F68/F70), run here so one
# command covers both; it starts its own fake server and restores qwen.SERVER and qwen.VARIANT
import test_review  # noqa: E402,F401

import ast


def top_names(path):
    """(names a file assigns or defines at top level, names it imports)."""
    assigned, imported = set(), set()
    for node in ast.parse(open(path).read()).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imported |= {(a.asname or a.name).split('.')[0] for a in node.names}
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            assigned.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                assigned |= {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}
    return assigned, imported


agent_names = set().union(*top_names('qwen.py'), *top_names('notebook/setup.py'))
for cell in ('notebook/learn.py', 'notebook/play.py', 'notebook/submit.py'):
    clash = top_names(cell)[0] & agent_names - {'log'}   # setup.py's log() is only called while setup runs
    assert not clash, f'{cell} rebinds {clash}'
print('notebook namespace ok')

# F81 A (review, after v31's undefined name): pyflakes over the agent files and each notebook's code as it runs
# (one namespace); an undefined name anywhere, even on a path no test reaches, fails the suite
try:
    import pyflakes  # noqa: F401
except ImportError:
    print('UNDEFINED NAMES SKIPPED: pyflakes missing (pip install pyflakes); the check is off')
else:
    import subprocess, tempfile
    here = Path(__file__).parent
    agent_src = [(here / 'notebook/setup.py').read_text(), (here / 'qwen.py').read_text()]
    sources = {'autopilot.py': (here / 'autopilot.py').read_text(), 'qwen.py': (here / 'qwen.py').read_text(),
               'gga_autopilot (cells)': '\n'.join(agent_src + [(here / 'notebook/play.py').read_text(),
                                                               (here / 'notebook/submit.py').read_text()]),
               'gga_learn (cells)': '\n'.join(agent_src + ['SPLIT = {}\nTEMPLATES = []\n', (here / 'notebook/learn.py').read_text()])}
    for label, src in sources.items():
        with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as f:
            f.write(src)
        out = subprocess.run([sys.executable, '-m', 'pyflakes', f.name], capture_output=True, text=True).stdout
        Path(f.name).unlink()
        undefined = [line.split(':', 3)[-1].strip() for line in out.splitlines() if 'undefined name' in line]
        assert not undefined, f'{label}: {undefined}'
    print('undefined names ok')
