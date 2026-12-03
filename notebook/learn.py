# Learning runs on the jam games (alexchilton/gga-open-jam-games-test-set): plays the agent on parts of learn/split.json
# (SPLIT, put above this cell by make_notebook.py) and keeps each game's score-reader value, read from the game's own
# code. That raw value is the only signal what is learned is judged by: the model never grades itself.
#   phase A: the agent as it is, on val and test, 2 min a game: the baseline the gate compares with
#   phase B: on train, ATTEMPTS short attempts per game; between them the developer (Qwen, thinking) rewrites the
#            controller from what each attempt scored, and the next attempt starts it once play shows. The attempt
#            with the best raw score gives the game's template (templates.json), for phase C to test.
#   phase C: the gate, on val, paired: each game ROUNDS times in each arm of ARMS, 2 min each: none (the agent as it
#            is), templates (the best phase-B attempt of a train game of the same genre, TEMPLATES from
#            learn/templates.json), principles (qwen.PRINCIPLES for strategy and puzzle notes). An arm is kept only
#            if it beats none on the raw values of most games, per game against the same game's none.
import dataclasses
import importlib.util
import json
import re
import time
from collections import Counter
from pathlib import Path

PHASE = 'C'
MINUTES = {'A': 2, 'B': 1, 'C': 2}[PHASE]   # A as the dataset measured idle and reference; B: short attempts, as SIGame
ATTEMPTS = 4
GAMES = None   # None = all 13 train games (learn/split.json)
LONGER = {'far_from_ground_control': 2, 'dodge_that_shit': 2}   # F26: their score caps out within 1 min: x2 the time
ARMS = ('none', 'templates', 'principles')   # phase C
ROUNDS = 2                                    # phase C: each game x arm this often, to see the spread
SHOT_S = 5   # one screenshot every 5 s of an attempt for the developer: 12 a minute, ~400 tokens each

tool = next(Path('/kaggle/input').rglob('tools/extra_games.py'))
loader = importlib.util.spec_from_file_location('extra_games', tool)
extra = importlib.util.module_from_spec(loader)
loader.loader.exec_module(extra)   # points gga.game at the jam games and registers their score readers
from gga.game import Game  # noqa: E402  (after the patch above)

# run 5: dodge_that_shit's reader keeps the first hit for good, so only the first life counted, over before any
# controller played; reset at every start, it reads the longest life
try:
    dodge = extra.readers.READERS['dodge_that_shit']
    hook = dodge.hooks[0]
    extra.readers.READERS['dodge_that_shit'] = dataclasses.replace(dodge, note=dodge.note.replace(
        'seconds alive', 'seconds of the longest life, each'), hooks=(dataclasses.replace(hook, replace=tuple(
            (a, b + ' globalThis.__ourDead = undefined;') if a == 'loop.start();' else (a, b) for a, b in hook.replace)),
            *dodge.hooks[1:]))
except (TypeError, AttributeError, KeyError) as e:   # Reader or Hook not a dataclass: learn with the reader as is
    print(f'dodge_that_shit reader unchanged: {e!r}', flush=True)

waited = time.time()   # run 3: the weights loaded in 614 s, not ~300, past setup's 12.5 min; learning has no start limit
while not _flash_healthy():
    if FLASH_PROC.poll() is not None or time.time() - waited > 20 * 60:
        raise RuntimeError(f'the model server is not answering; see {LOG}')
    time.sleep(5)
print(f'model server answers, after {time.time() - waited:.0f} s more', flush=True)


def rss_mb():
    return int(re.search(r'VmRSS:\s*(\d+)', open('/proc/self/status').read()).group(1)) // 1024


def save(name, data):
    json.dump(data, open(f'/kaggle/working/{name}', 'w'), indent=1)   # after every game: survives a crash


def replies_text(first):
    return ''.join(f'=== {r[0]:.1f} s, {r[1]} ({r[3]:.1f} s, {r[4]} tokens, ended: {r[8]})\n{r[2]}\n\n'
                   for r in Agent.replies[first:])


def play(name, part, seed=None, playbook=None, template=None, principles=False):
    """One game. Returns its result row, what the developer needs to know about it, and its last observation."""
    began, first = time.time(), len(Agent.replies)
    Agent.seed, Agent.playbook, Agent.template, Agent.principles = seed, playbook, template, principles
    game = Game(name)
    game.initialize({'minutes': MINUTES * LONGER.get(name, 1)})
    tools, steps, refused, timeline, obs, shots, seen = game.tools(), 0, 0, [], None, [], []
    while not game.is_terminal():
        obs = game.get_observation()
        action = agent.step(obs, tools)
        result = game.handle_tool(action.tool, action.params)
        steps += 1
        if obs.elapsed_s >= SHOT_S * len(shots):
            shots.append(obs.image)   # the developer sees the whole attempt, not only its end
        seen += [o for o in agent.moving if o['age'] >= 3]   # what moved, as objects() saw it, for the developer
        refused += not result['ok'] and not game.is_terminal()
        if steps % 25 == 0 and game.best_value is not None and (not timeline or timeline[-1][1] != game.best_value):
            timeline.append((round(obs.elapsed_s), game.best_value))   # when the best score rose, every 5 s
        if steps % 150 == 0:
            print(f'memory: {name} step {steps}, notebook RSS {rss_mb()} MB', flush=True)
    game.stop()
    Agent.seed = Agent.playbook = Agent.template = None
    Agent.principles = False
    log.write(f'##### {part} {name}\n' + replies_text(first)
              # run A: 283 failed player calls on captain_katamov left no reply; the events say why
              + '=== events\n' + '\n'.join(f'{t:.1f} s: {e}' for t, e in agent.events if e != 'ready') + '\n\n')
    log.flush()
    end = obs.elapsed_s if obs else 0
    played = max((e for e in agent.library if e.get('code') and agent.runtime(e, end) > 0),
                 key=lambda e: agent.runtime(e, end), default=None)   # the controller that played longest
    row = {'phase': PHASE, 'part': part, 'game': name, 'genre': SPLIT['genre'][name], 'trivial': name in SPLIT['trivial'],
           'raw best': game.best_value, 'normalized': game.get_score(), 'seeded': seed is not None,
           'playbook': playbook is not None, 'template': template and template['game'], 'principles': principles,
           'slow': agent.slow(), 'steps': steps,
           'refused': refused, 'reply failures': sum(e.startswith('your last reply failed') for _, e in agent.events),
           'controllers': len(agent.library), 'controller steps': agent.att_steps['controller'],
           'jeff armed / fired / sensor calls': (agent.stats['jeff armed'], agent.stats['jeff fired'],
                                                 agent.stats['jeff sensor calls']),
           'C2 check': {k: v for k, v in agent.stats.items() if k.startswith(('C2', 'clicks', 'jeff ring'))},
           'kinds learned': dict(Counter(agent.confirmed.values())),
           # O1: where the E2 chain breaks: self known in play? contacts? deaths seen, with a contact? classifier votes
           'E2 check': {k: v for k, v in agent.stats.items() if k.startswith(('E2', 'kind answers'))},
           # R1/R4: screenshot px and where things moved (grid 0-999); the analyst's game type next to the genre
           'screen px, play area': (agent.screen_size, agent.track_mem['_track'].get('area')),
           'note type': (re.findall(r'^\s*Type:\s*(.*)$', agent.memory.get('note') or '', re.M) or [None])[0],
           'self keys, own shots': (agent.track_mem['_track'].get('effects'), {str(b): n for b, n in (agent.track_mem['_track'].get('own_bins') or {}).items()}),
           'wall s': round(time.time() - began), 'notebook RSS MB': rss_mb()}
    print(json.dumps(row), flush=True)
    developer = {'raw': game.best_value, 'timeline': timeline, 'frames': shots, 'motion': motion(seen, steps),
                 'events': [f'{t:.0f} s: {e[:120]}' for t, e in agent.events
                            if e != 'ready' and not e.startswith('start helper')],
                 'code': played and played['code'], 'playbook': playbook,
                 'jeff': played and {q: f"{played['jeff_yes'][q]} of {n}" for q, n in played.get('jeff_asked', {}).items()}}
    return row, developer, obs


agent = Agent()
Agent.replies.clear()
results, templates, log = [], [], open('/kaggle/working/replies.txt', 'w')
if PHASE == 'A':
    for part in ('val', 'test'):
        for name in SPLIT[part]:
            results.append(play(name, part)[0])
            save('learn.json', results)
elif PHASE == 'C':
    def gain(t):   # code first (the val games run in real time), then how much the developer raised the score
        raws = [r or 0 for r in t['raw per attempt']]   # shortcut: raw values of different games do not compare
        return bool(t['code']), max(raws) / max(raws[0], 1)
    for k in range(ROUNDS):
        for name in GAMES or SPLIT['val']:
            same = [t for t in TEMPLATES if t['genre'] == SPLIT['genre'][name]]
            for arm in ARMS:
                template = max(same, key=gain) if arm == 'templates' and same else None
                if arm == 'templates' and not template:
                    continue   # no train game of this genre: nothing to compare
                results.append({**play(name, 'val', template=template, principles=arm == 'principles')[0],
                                'arm': arm, 'round': k + 1})
                save('learn.json', results)
else:
    for name in GAMES or SPLIT['train']:
        attempts, seed, playbook = [], None, None
        for k in range(ATTEMPTS):
            row, developer, last = play(name, 'train', seed, playbook)
            results.append({**row, 'attempt': k + 1})
            attempts.append(developer)
            save('learn.json', results)
            if k + 1 < ATTEMPTS and last is not None:
                began, first = time.time(), len(Agent.replies)
                frames = attempts[-1]['frames'] + [jpeg for _, jpeg in agent.last_frames][-3:]
                slow = agent.slow()   # D2: a game that waits for input gets a playbook for the player, not a controller
                try:
                    out = agent.develop(last, frames, attempts, getattr(extra.readers.READERS.get(name), 'note', ''))
                    if slow:
                        playbook, seed = out or playbook, None
                    else:
                        seed = out or seed
                except OSError as e:   # the server down or too slow: keep the last controller, do not lose the run
                    print(f'developer for {name} failed: {e!r}', flush=True)
                log.write(f'##### developer {name} after attempt {k + 1}\n' + replies_text(first))   # run B logged none
                log.flush()
                print(f'developer for {name} after attempt {k + 1}: {time.time() - began:.0f} s, '
                      f'{"playbook" if slow and playbook else "new controller" if seed else "no controller"}', flush=True)
        # a tie goes to the later attempt: attempt 1 has no developer code yet (v16: petty, sopwith got no template)
        best = max(range(ATTEMPTS), key=lambda i: (attempts[i]['raw'] is not None, attempts[i]['raw'] or 0, i))
        if attempts[best]['code'] or attempts[best]['playbook']:   # a template only from an attempt something played
            spec = extra.load_extra()[name]
            templates.append({'game': name, 'genre': SPLIT['genre'][name], 'description': spec.description,
                              'controls': spec.controls, 'raw': attempts[best]['raw'], 'attempt': best + 1,
                              'raw per attempt': [a['raw'] for a in attempts], 'code': attempts[best]['code'],
                              'playbook': attempts[best]['playbook']})
        save('templates.json', templates)
log.close()
for part in sorted({r['part'] for r in results}):
    rows = [r for r in results if r['part'] == part and r['normalized'] is not None]
    print(f"{part}: mean normalized {sum(r['normalized'] for r in rows) / max(len(rows), 1):.3f} over {len(rows)} games")
