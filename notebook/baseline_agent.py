# The official Gemma starter's agent, unchanged except that Gemma answers from the vLLM server (setup cell).
import base64, io, json, time, urllib.request
from gga.protocol import Action
from PIL import Image

SERVER = 'http://localhost:8000/v1/chat/completions'
REPLY_SECONDS = 0      # starter: 1.25, only to make runs repeatable; 0 answers as soon as Gemma is ready
START = '{"tool":"'    # the reply's first characters, written by the agent

RULES = '''You play a real-time browser game from screenshots. The game keeps running while you decide.
Goal: the highest score described in the brief. Reply with one JSON action:

{"tool":"click","params":{"x":500,"y":500}}
    left click at x, y
{"tool":"move","params":{"x":500,"y":500}}
    move the pointer to x, y without clicking
{"tool":"press_key","params":{"key":"Space"}}
    press a key once
{"tool":"sequence","params":{"steps":[{"keys":["w","a"],"buttons":["left"],"x":500,"y":500,"duration_ms":0}]}}
    keep these keys and the left mouse button down, with the pointer at x, y, until your next action
    (keys or buttons may be empty lists)

Coordinates are on a 0-999 grid over the image: x from 0 (left edge) to 999 (right edge), y from 0 (top edge)
to 999 (bottom edge). If a menu or game-over screen shows, start the game the way the brief or the screen says.'''


def to_pixels(params, width, height):
    for target in [params, *params.get('steps', [])]:
        if 'x' in target:
            target['x'] = min(max(int(target['x']), 0), 999) * (width - 1) // 999
            target['y'] = min(max(int(target['y']), 0), 999) * (height - 1) // 999
    return params


def chat(messages):
    # continue_final_message: Gemma goes on from START, as the starter's prompt + START did
    body = json.dumps({'model': 'gemma', 'messages': messages, 'max_tokens': 64, 'temperature': 0,
                       'add_generation_prompt': False, 'continue_final_message': True}).encode()
    request = urllib.request.Request(SERVER, body, {'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=85) as response:   # one decision may take at most 90 s
        return json.load(response)['choices'][0]['message']['content']


class Agent:
    def __init__(self):
        self.last_action = 'none'
        self.last_elapsed = float('inf')
        self.thought_s = 0

    def step(self, obs, tools):
        start = time.time()
        if obs.elapsed_s < self.last_elapsed:   # the clock started again: a new game, so forget the last game's action
            self.last_action = 'none'
        self.last_elapsed = obs.elapsed_s
        frame = Image.open(io.BytesIO(obs.image)).convert('RGB')
        frame.thumbnail((768, 768))
        jpeg = io.BytesIO()
        frame.save(jpeg, 'JPEG', quality=90)
        brief = (
            f"Brief: {obs.info['description']} Controls: {obs.info['controls']}\n"
            f"Previous action: {self.last_action}. Your action:"
        )
        messages = [
            {'role': 'system', 'content': RULES},
            {'role': 'user', 'content': [
                {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(jpeg.getvalue()).decode()}},
                {'type': 'text', 'text': brief}]},
            {'role': 'assistant', 'content': START},
        ]
        try:
            reply = chat(messages)
        except OSError:   # server slow or down: change nothing this turn
            reply = ''
        # vLLM returns only the new text; tolerate a server that echoes START
        self.last_action = reply if reply.startswith(START) else START + reply
        self.thought_s = time.time() - start
        time.sleep(max(0, REPLY_SECONDS - self.thought_s))
        try:
            choice = json.JSONDecoder().raw_decode(self.last_action)[0]
            return Action(choice['tool'], to_pixels(choice['params'], obs.info['width'], obs.info['height']))
        except (ValueError, TypeError, KeyError, AttributeError):
            return Action('skip')
