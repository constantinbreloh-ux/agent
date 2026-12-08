"""F72: tests written by the review session as a checker, not as the author of F68/F70 (the build session's tests are
in test_agent.py). They look for edge cases: real reply forms from runs v40-v42, multi-game state, the cache order of
every role, and controller code a model could write. Runs alone (python test_review.py) or from test_agent.py."""
import base64
import http.server
import io
import json
import sys
import threading
import types
from dataclasses import dataclass, field

from PIL import Image

if 'gga.protocol' not in sys.modules:   # alone; test_agent.py has set up the same stand-in already
    protocol = types.ModuleType('gga.protocol')

    @dataclass
    class Action:
        tool: str
        params: dict = field(default_factory=dict)

    protocol.Action = Action
    sys.modules['gga'] = types.ModuleType('gga')
    sys.modules['gga.protocol'] = protocol

import autopilot  # noqa: E402
import qwen  # noqa: E402

HELPERS = {'np': None, 'objects': None, 'ahead': None, 'threats': None, 'best_move': None}


def parse_line_proto(reply, width=1000, height=1000, proto='line'):
    before = dict(qwen.VARIANT)
    qwen.VARIANT['proto'] = proto
    try:
        return qwen.parse(reply, width, height)
    finally:
        qwen.VARIANT.clear()
        qwen.VARIANT.update(before)


def keys_of(decision):
    return [s['keys'] for s in decision['params']['steps'] if s.get('keys')]


# ---------------------------------------------------------------- A/B: Qwen's tool-call XML and ACTION + WRITE
# Real forms from v42 (verbatim but shortened): JSON in the function body, closed by a stray </invoke> instead of
# </function> (4 of 37 real XML bodies in v40-v42 failed on it before F72)
real_invoke = ('<tool_call>\n<function=submit>\n{"action": "keydown ArrowUp; wait 1200; keyup ArrowUp"}\n'
               '</invoke>\n\n\n')
d = parse_line_proto('Progress: 3\nState: playing\n' + real_invoke)
assert d.get('from_xml') and keys_of(d)[0] == ['ArrowUp'], d
# ... and the same body closed by a stray </parameter>
d = parse_line_proto('<tool_call>\n<function=submit>\n{"action": "press Space"}\n</parameter>\n</function>\n</tool_call>')
assert d.get('from_xml') and keys_of(d) == [['Space']], d
# real form: <function=click> with x, y and a name; the name becomes the click's target (C2 can look it up)
d = parse_line_proto('<tool_call>\n<function=click>\n<parameter=x>\n470\n</parameter>\n<parameter=y>\n250\n'
                     '</parameter>\n<parameter=name>\ndig block\n</parameter>\n</function>\n</tool_call>\n\n')
step = d['params']['steps'][0]
assert (step['x'], step['y']) == (470, 250) and d.get('targets') == [(0, 'dig block')] and d['from_xml'], d
# a write call cut by max_tokens next to an action: the action plays, the cut goal still orders a controller
d = parse_line_proto('ACTION: press Space\n<tool_call>\n<function=write>\n<parameter=goal>\nStay on the li')
assert keys_of(d) == [['Space']] and d['also_write'] == 'Stay on the li' and d['write_from'] == 'xml', d
# two calls and no ACTION line: the command call plays, the write call orders
d = parse_line_proto('<tool_call><function=write><parameter=goal>dodge</parameter></function></tool_call>\n'
                     '<tool_call><function=call><parameter=cmd>press Space</parameter></function></tool_call>')
assert keys_of(d) == [['Space']] and d['from_xml'] and d['also_write'] == 'dodge', d
# the function and parameter names in any case
d = parse_line_proto('ACTION: press Space\n<tool_call><function=Write><parameter=Goal>dodge</parameter></function></tool_call>')
assert d['also_write'] == 'dodge', d
# a goal that starts with a command word never plays as a command
assert parse_line_proto('<tool_call><function=write><parameter=goal>\nclick the red button, then press Space\n'
                        '</parameter></function></tool_call>') == {'write': 'click the red button, then press Space'}
# an ACTION line and a copy of it in XML: played once, from the line
alone = parse_line_proto('ACTION: press ArrowLeft; wait 300')
d = parse_line_proto('ACTION: press ArrowLeft; wait 300\n<tool_call>\n<function=call>\n<parameter=cmd>\n'
                     'press ArrowLeft; wait 300\n</parameter>\n</function>\n</tool_call>')
assert d['params'] == alone['params'] and 'from_xml' not in d, d
# a broken ACTION line with a good copy in XML: the copy plays
d = parse_line_proto('ACTION: clik 500 300\n<tool_call><function=call><parameter=cmd>click 500 300</parameter>'
                     '</function></tool_call>')
assert d['from_xml'] and d['params']['steps'][0]['x'] == 500, d
# a JSON value that stays broken (no closing brace, no closing quote) fails as a ValueError the player is told,
# never as another error
try:
    parse_line_proto('<tool_call><function=submit><parameter=action>{"action": "click 5 5</parameter></function></tool_call>')
    raise AssertionError('a broken JSON command must not play')
except ValueError:
    pass
# WHEN with a WRITE line: the condition is armed and the writer ordered
d = parse_line_proto('WHEN: the gap is ahead | press Space\nWRITE: dodge')
assert d['when'] == 'the gap is ahead' and d['also_write'] == 'dodge' and d['write_from'] == 'line', d
# KEEP or REUSE with a WRITE line: the write goes (as before F70), KEEP and REUSE are not actions to play
assert parse_line_proto('ACTION: KEEP\nWRITE: dodge') == {'write': 'dodge'}
assert parse_line_proto('ACTION: REUSE #2\nWRITE: dodge') == {'write': 'dodge'}
# a WRITE line before the ACTION line counts too
d = parse_line_proto('WRITE: dodge\nACTION: press Space')
assert keys_of(d) == [['Space']] and d['also_write'] == 'dodge', d
# has_action sees a command in an XML-only reply, so such a cut reply is not asked again (F64 E1)
o = types.SimpleNamespace(info={'width': 1000, 'height': 1000})
before = dict(qwen.VARIANT)
qwen.VARIANT['proto'] = 'line'
assert qwen.has_action('<tool_call><function=call><parameter=cmd>press Space</parameter></function></tool_call>', o)
qwen.VARIANT.clear()
qwen.VARIANT.update(before)
# proto json (a test variant): a JSON tool with a write call next to it orders the writer as well
d = parse_line_proto('{"tool":"press_key","params":{"key":"Space"}}\n<tool_call><function=write><parameter=goal>dodge'
                     '</parameter></function></tool_call>', proto='json')
assert d['tool'] == 'press_key' and d['also_write'] == 'dodge', d

# the conductor: an armed WHEN with a write order starts the writer and arms the action
agent = autopilot.Agent()
agent._obs = types.SimpleNamespace(elapsed_s=1.0, image=b'', info={})
agent.write = lambda *a: None
started = []
agent._job = lambda name, role, fn, *a: started.append(name)
assert agent._apply({'when': 'gap', 'tool': 'press_key', 'params': {'key': 'Space'}, 'also_write': 'dodge',
                     'write_from': 'line'}, 1.0, None) is None
assert agent.armed and agent.armed['when'] == 'gap' and agent.writing == 'dodge' and started == ['writer'], agent.armed
assert agent.stats['line writes with an action'] == 1
action = agent._apply({'tool': 'press_key', 'params': {'key': 'Space'}, 'from_xml': True}, 2.0, None)
assert action.tool == 'press_key' and agent.stats['xml commands'] == 1

# ---------------------------------------------------------------- F68 2: unshadow
def run(code, *args):
    namespace = {'objects': lambda frame, mem: ['a', 'b'], 'threats': lambda mem, horizon=1.0: ['t'],
                 'best_move': lambda mem, avoid=None: avoid, 'ahead': lambda mem: [], 'np': None}
    exec(autopilot.unshadow(code, HELPERS), namespace)
    return namespace['control'](*args)


# the v42 crash: fixed
assert run('def control(frame, mem):\n    threats = threats(mem, horizon=1.5)\n    return len(threats)\n', None, None) == 1
# a parameter named like a helper and reassigned is a plain local: valid code must stay valid (F72: it broke)
assert run('def control(frame, mem):\n    return dodge(objects(frame, mem))\n'
           'def dodge(threats):\n    threats = [t for t in threats if t]\n    return threats\n', None, None) == ['a', 'b']
# nested functions and keyword values
assert run('def control(frame, mem):\n    def inner():\n        objects = objects(frame, mem)\n        return objects\n'
           '    return inner()\n', None, None) == ['a', 'b']
assert run('def control(frame, mem):\n    threats = threats(mem)\n    return best_move(mem, avoid=threats)\n', None, None) == ['t']
# an inner function reading the renamed local of its enclosing function (a closure) reads the renamed one
assert run('def control(frame, mem):\n    objects = objects(frame, mem)\n    def first():\n        return objects[0]\n'
           '    return first()\n', None, None) == 'a'
# an inner function whose parameter has a helper's name keeps it, while the enclosing function's local is renamed
assert run('def control(frame, mem):\n    threats = threats(mem)\n    def count(threats):\n        return len(threats)\n'
           '    return count(threats) + count([1, 2])\n', None, None) == 3
# a lambda parameter with a helper's name
assert run('def control(frame, mem):\n    return sorted(objects(frame, mem), key=lambda objects: objects)\n', None, None) == ['a', 'b']
# code that does not parse is left for exec to report
assert autopilot.unshadow('def control(:\n', HELPERS) == 'def control(:\n'

# ---------------------------------------------------------------- F68 3: the checker in a death loop
def checked(over_times, readings, made, direction='higher'):
    agent, required = autopilot.Agent(), autopilot.JEFF_REQUIRED
    autopilot.JEFF_REQUIRED = False   # a controller without ASK, as in test_agent.py
    entry = agent._new_entry('def control(frame, mem): return None', made)
    autopilot.JEFF_REQUIRED = required
    agent.memory['metrics'], agent.memory['metric_i'] = [{'metric': 'Score', 'direction': direction, 'prediction': ''}], 0
    agent.over_times, agent.memory['numbers'] = over_times, [(readings[-1][0], readings[-1][1])]
    agent.gains = [(made + 1, readings[-1][0], 0.3, 'number')]   # the raw number rose since the last check
    entry['readings'], entry['check_t'] = readings, made + 1
    agent._got_checker({'entry': entry['id'], 't': 40.0}, {'verdict': 'REPLACE', 'reason': 'r', 'reading': None}, True, None, 40.0)
    return agent.verdicts


# game overs before this controller existed do not make it a death loop: the rise counts (REPLACE overruled)
v = checked([5.0, 8.0], [(12.0, 10.0), (20.0, 30.0)], 10.0)
assert v['REPLACE overruled'] == 1 and v['KEEP when rising'] == 1, v
# its own lost lives do: a rise below the earlier best is flat, so REPLACE goes through
v = checked([15.0, 25.0], [(12.0, 50.0), (20.0, 40.0), (30.0, 30.0)], 10.0)
assert v['REPLACE when flat or falling'] == 1, v
# lower is better: a new low after the deaths is progress
v = checked([15.0, 25.0], [(12.0, 50.0), (20.0, 40.0), (30.0, 30.0)], 10.0, direction='lower')
assert v['KEEP when rising'] == 1, v

# ---------------------------------------------------------------- multi-game state (one Agent plays every game)
agent = autopilot.Agent()
agent._got_jeff_effect({'cell': (1, 1), 'grid': (100, 100), 'name': 'x'}, False, True, None, 290.0)
agent.cuts_in_row = 2
agent._reset()   # the clock started again: a new game (autopilot._step)
assert not agent._view(5.0)['relook'], 'F72: the last game relook window must not carry over'
assert agent.cuts_in_row == 0

# ---------------------------------------------------------------- 2/3: prompt order, cache, last screen
class Server(http.server.BaseHTTPRequestHandler):
    reply, details = 'Yes', True

    def do_POST(self):
        Server.body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        usage = {'completion_tokens': 1, 'prompt_tokens': 900, **({'prompt_tokens_details': {'cached_tokens': 512}}
                                                                  if Server.details else {})}
        out = json.dumps({'choices': [{'message': {'content': Server.reply}, 'finish_reason': 'stop'}], 'usage': usage})
        self.send_response(200), self.end_headers(), self.wfile.write(out.encode())

    def log_message(self, *args):
        pass


server = http.server.HTTPServer(('127.0.0.1', 0), Server)
threading.Thread(target=server.serve_forever, daemon=True).start()
saved_server, qwen.SERVER = qwen.SERVER, f'http://127.0.0.1:{server.server_port}/v1/chat/completions'


def jpeg(w, h, color=(10, 120, 30)):
    out = io.BytesIO()
    Image.new('RGB', (w, h), color).save(out, 'JPEG')
    return out.getvalue()


def size(part):
    data = base64.b64decode(part['image_url']['url'].split(',', 1)[1])
    return Image.open(io.BytesIO(data)).size


screen = types.SimpleNamespace(elapsed_s=3.0, image=jpeg(1600, 900), info={'description': 'd', 'controls': 'c',
                                                                          'width': 1600, 'height': 900})
model = qwen.Agent()
kinds = lambda parts: [p['type'] for p in parts]   # noqa: E731
variant_before = dict(qwen.VARIANT)
qwen.VARIANT['ruler'] = True
# a click role (locate): no lead, both copies full size and without the ruler
model.ask(screen, 'locate', 'zoom', 'sys', 'Find: x', 12)
parts = Server.body['messages'][1]['content']
assert kinds(parts) == ['image_url', 'text', 'image_url'] and size(parts[0]) == size(parts[-1]) == (768, 432), parts
# the player: lead first (cacheable), the screen with the ruler, the move's part after the older screens, the
# question, the last copy at LAST_SCALE; no empty text parts
model.ask(screen, 'player', 'ready', 'sys', 'question', 300, images=[jpeg(1600, 900)], lead='LEAD', moves='MOVES')
parts = Server.body['messages'][1]['content']
assert kinds(parts) == ['text', 'image_url', 'image_url', 'text', 'text', 'image_url'], kinds(parts)
assert parts[0]['text'] == 'LEAD' and parts[3]['text'] == 'MOVES' and parts[4]['text'].endswith('question'), parts
first, last = size(parts[1]), size(parts[-1])
assert first == (768 + qwen.RULER_PX, 432 + qwen.RULER_PX), first   # the ruler sits outside the screen
assert last == (round(first[0] * qwen.LAST_SCALE), round(first[1] * qwen.LAST_SCALE)), (first, last)
model.ask(screen, 'player', 'ready', 'sys', 'question', 300, lead='LEAD')   # no moves: no empty text part
assert kinds(Server.body['messages'][1]['content']) == ['text', 'image_url', 'text', 'image_url']
# Jeff: no ruler, lead (brief and condition) before the screen, the last copy smaller
model.ask(screen, 'jeff', 'cond', 'sys', 'Answer:', 1, lead='Brief: d\nCondition: c\n', yes=True)
parts = Server.body['messages'][1]['content']
assert parts[0]['text'].startswith('Brief: d') and size(parts[1]) == (768, 432) and size(parts[-1]) == (545, 307), parts
qwen.VARIANT.clear()
qwen.VARIANT.update(variant_before)
# the cache report goes with each call; a server that does not send it gives None, never the last call's number
assert model.replies[-1][9] == 512, model.replies[-1]
Server.details = False
model.ask(screen, 'jeff', 'cond', 'sys', 'Answer:', 1, lead='Brief: d\n', yes=True)
assert model.replies[-1][9] is None, model.replies[-1]
Server.details = True
assert 'len(r) > 9 and r[9] is not None' in open('notebook/play.py').read()   # older 9-field rows are skipped

# the fixed part of the context does not change from move to move (else the cache could not serve it)
view = model._view(5.0)
moved = dict(view, board='row 1', world='Plan: up', clicks=['OK at 5 5: nothing changed'], numbers=[(5.0, 3.0)])
assert model.context_static(screen, view) == model.context_static(screen, moved)
assert model.context_moves(view) != model.context_moves(moved) and 'Plan: up' in model.context_moves(moved)
assert model.context(screen, moved) == model.context_static(screen, moved) + model.context_moves(moved)

# ---------------------------------------------------------------- 4: relook in refine
calls = []


def fake_pinpoint(spots):
    def pinpoint(obs, x, y, name, zoom=qwen.ZOOM):
        calls.append(zoom)
        return spots.pop(0)
    return pinpoint


steps = [{'keys': [], 'buttons': ['left'], 'x': 100, 'y': 100}, {'keys': [], 'buttons': [], 'x': 100, 'y': 100}]
model.pinpoint, moves_before = fake_pinpoint([(300, 300), None]), model.c2_moves
model.refine(screen, steps, [(0, 'OK')], fine=True)
assert calls == [qwen.ZOOM_MENU, qwen.ZOOM_FINE] and (steps[0]['x'], steps[1]['x']) == (300, 300), (calls, steps)
assert model.c2_moves == moves_before and model.c2_open[0] == 'relook'   # no A/B arm count; its own outcome arm
calls.clear()
model.pinpoint = fake_pinpoint([(300, 300), (310, 305)])
model.refine(screen, steps, [(0, 'OK')], fine=True)
assert (steps[0]['x'], steps[0]['y']) == (310, 305), steps   # the narrow look places the click
calls.clear()
steps = [{'keys': [], 'buttons': ['left'], 'x': 100, 'y': 100}]
model.pinpoint = fake_pinpoint([None])
model.refine(screen, steps, [(0, 'OK')], fine=True)
assert calls == [qwen.ZOOM_MENU] and steps[0]['x'] == 100   # nothing found wide: no narrow look, the spot kept
del model.pinpoint

# ---------------------------------------------------------------- 5b: three note lines
assert qwen.WORLD_LABELS == ('Action model', 'Open questions', 'Plan') and qwen.WORLD_TOKENS == 100
assert all(f'{label}:' in qwen.WORLD for label in qwen.WORLD_LABELS)
assert not any(f'{label}:' in qwen.WORLD for label in qwen.WORLD_OLD_LABELS)
assert qwen.world_of('World model: x\nGoal: y\nACTION: press Space') is None   # old lines alone are not kept
assert qwen.world_of('Plan: up\nAction model: Up moves me') == 'Action model: Up moves me\nPlan: up'

qwen.SERVER = saved_server
server.shutdown()
print('review tests ok')
