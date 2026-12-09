# Learning runs on the jam games (alexchilton/gga-open-jam-games-test-set): plays the agent on parts of learn/split.json
# (SPLIT, put above this cell by make_notebook.py) and keeps each game's score-reader value, read from the game's own
# code. That raw value is the only signal what is learned is judged by: the model never grades itself.
#   phase A: the agent as it is, on val and test, 2 min a game: the baseline the gate compares with
#   phase B: on train, ATTEMPTS short attempts per game; between them the developer (Qwen, thinking) rewrites the
#            controller from what each attempt scored, and the next attempt starts it once play shows. The attempt
#            with the best raw score gives the game's template (templates.json), for phase C to test.
#   phase C: the gate, on val, paired: each game ROUNDS times in each arm of ARMS, 2 min each: none (the agent as it
#            is), templates (the agent gets all train templates, TEMPLATES from learn/templates.json, and picks the
#            one that plays most like the game, in the run), principles (qwen.PRINCIPLES for strategy and puzzle
#            notes). An arm is kept only if it beats none on the raw values of most games, each against its own none.
import dataclasses
import io
import importlib.util
import json
import re
import time
from pathlib import Path

PHASE = 'J'   # F78 (user): J checks the state judge on problem games; B learns (the overnight run v29)
MINUTES = {'A': 2, 'B': 2, 'C': 2, 'J': 0.5}[PHASE]   # A as the dataset measured idle and reference; B: 2 min (F77, user: overnight run, lives and lessons need time)
ATTEMPTS = 3
GAMES = SPLIT['train'] + SPLIT['val'][:7]   # v27 (user): 20 games x 3 attempts; val games give no template (phase C gates on val); None = all train
# F77: learn v28 died in blast_13kb's third 2-min attempt (Playwright's node driver: unhandled EPIPE, kernel dead): it
# goes last, so a repeat loses only it
GAMES = [g for g in GAMES if g != 'blast_13kb'] + [g for g in GAMES if g == 'blast_13kb']
USE_PRINCIPLES = False   # phase B: qwen.PRINCIPLES on (strategy: end each turn after 1-3 actions); not named PRINCIPLES: one notebook namespace (v17)
LONGER = {'far_from_ground_control': 2, 'dodge_that_shit': 2}   # F26: their score caps out within 1 min: x2 the time
ARMS = ('none', 'templates', 'principles')   # phase C
# phase J (F78, user: 'about 6 problem games, 2 runs each, 30 s'): games where v29 lost play to a wrong state
JUDGE_GAMES = ['falling_down', 'hyperspace', 'sopwith_back', 'goblin_tower', 'pulse', 'glitched_15']
JUDGE_RUNS = 2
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


def role_times(replies):
    """F77 8: per role, how many model calls and how much time they took."""
    out = {}
    for role in sorted({r[5] for r in replies}):
        mine = [r for r in replies if r[5] == role]
        mid = lambda xs: sorted(xs)[len(xs) // 2] if xs else None
        out[role] = (len(mine), round(sum(r[3] for r in mine)), round(mid([r[3] for r in mine]), 2),
                     mid([r[7] for r in mine if r[7]]), mid([r[9] for r in mine if len(r) > 9 and r[9] is not None]))
    return out


def save(name, data):
    json.dump(data, open(f'/kaggle/working/{name}', 'w'), indent=1, default=str)   # after every game: survives a crash


def replies_text(first):
    return ''.join(f'=== {r[0]:.1f} s, {r[1]} ({r[3]:.1f} s, {r[4]} tokens, ended: {r[8]})\n{r[2]}\n\n'
                   for r in Agent.replies[first:])


def f54_checks(agent, mine):
    """F54: per change, the numbers that tell whether it worked in this game (see check_run.py for the verdicts)."""
    s = agent.stats
    return {
        'A1 note replies / cut at max_tokens': (sum(r[1].startswith('analyst: note') for r in mine),
                                                sum(r[1].startswith('analyst: note') and r[8].startswith('length') for r in mine)),
        'A2 player cut / tail dropped / not-a-command failures': (
            s['player cut'], s['player tail dropped'],
            sum(e.startswith('your last reply failed') and 'not a command' in e for _, e in agent.events)),
        'A2 ever played': agent.ever_played,
        'A3 judge calls / retried': (sum(r[5] == 'judge' for r in mine), s['judge retries']),
        'A4 metric kept / reset': (s['metric kept'], s['metric reset']),
        'B1 verify calls / numbers given': (s['verify calls'], s['verify numbers given']),
        'B4 stages carried': bool(s['stages carried']),
        'C5 planner or plan-check calls': sum(r[5] == 'planner' or r[1] == 'checker: plan' for r in mine),
        'stage checks / reached / total': (s['stage checks'], s['stages reached'], len(agent.memory['stages'])),
        # F57: did the start work (Playwright: start clicks hit the title; the helper column missed the buttons)?
        'F57 start left at s / ever played': (agent.left_start_t, agent.ever_played),
        'F57 C2 menu moves / answered': (s['C2 menu moves'], s['C2 menu answered']),
        'F57 helper and menu-stuck clicks': sum(e.startswith(('start helper: click', 'menu screen unchanged'))
                                                and 'click' in e for _, e in agent.events),
        # F58: ASK questions that are not yes/no go back to the writer once; rejected only if still not yes/no
        'F58 reset clicks refused / let through': (s['reset clicks refused'], s['reset clicks let through']),
        'F61 player cut re-asked / C2 merged kept': (s['player cut re-asked'], s['C2 merged kept']),
        'F62 display zoom sent / cut thoughts carried': (s['display zoom sent'], s['cut thoughts carried']),
        'F62 start screen between signals / server down replies': (s['start screen between signals'], s['server down replies']),
        'F58 ASK rewrites / rejected': (s['ask rewrites'], sum('must be yes/no' in e.get('reason', '') for e in agent.library)),
    }


def play(name, part, seed=None, playbook=None, templates=(), principles=False, stages=()):
    """One game. Returns its result row, what the developer needs to know about it, and its last observation."""
    began, first = time.time(), len(Agent.replies)
    Agent.seed, Agent.playbook, Agent.templates, Agent.principles = seed, playbook, templates, principles
    Agent.stages = tuple(stages or ())   # F54 B4: the game's first milestones, so its attempts are judged alike
    game = Game(name, video_dir=f'/kaggle/working/video_{name}_{len(results) + 1}') if PHASE == 'J' else Game(name)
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
    try:   # the judge thinks over a sample of Jeff's answers (~10 calls), after the attempt, not in its time
        jeff_check = agent.audit_jeff()
    except OSError as e:
        jeff_check = {'failed': repr(e)}
    Agent.seed = Agent.playbook = None
    Agent.templates, Agent.principles, Agent.stages = (), False, ()
    log.write(f'##### {part} {name}\n' + replies_text(first)
              # run A: 283 failed player calls on captain_katamov left no reply; the events say why
              + '=== events\n' + '\n'.join(f'{t:.1f} s: {e}' for t, e in agent.events if e != 'ready') + '\n\n')
    log.flush()
    end = obs.elapsed_s if obs else 0
    played = max((e for e in agent.library if e.get('code') and agent.runtime(e, end) > 0),
                 key=lambda e: agent.runtime(e, end), default=None)   # the controller that played longest
    row = {'phase': PHASE, 'part': part, 'game': name, 'genre': SPLIT['genre'][name], 'trivial': name in SPLIT['trivial'],
           'raw best': game.best_value, 'normalized': game.get_score(), 'seeded': seed is not None,
           'playbook': playbook is not None, 'template': agent.template and agent.template['game'], 'principles': principles,
           'slow': agent.slow(), 'steps': steps,
           'refused': refused, 'reply failures': sum(e.startswith('your last reply failed') for _, e in agent.events),
           'controllers': len(agent.library), 'controller steps': agent.stats['controller steps'],
           'F52 stages reached/total, checks, points, B layer': (agent.stats['stages reached'], len(agent.memory['stages']),
                                                                agent.stats['stage checks'],
                                                                round(agent.gain_between(float('-inf'), float('inf')), 2), agent.prefer),
           # F54: one check per change of plan item 26; check_run.py reads them (what worked, what did not)
           'F54 checks': f54_checks(agent, Agent.replies[first:]),
           'jeff armed / fired / sensor calls': (agent.stats['jeff armed'], agent.stats['jeff fired'],
                                                 agent.stats['jeff sensor calls']),
           'Jeff check (judge agrees)': jeff_check,
           'C2 check': {k: v for k, v in agent.stats.items() if k.startswith(('C2', 'clicks', 'jeff ring'))},
           # R1/R4: screenshot px and where things moved (grid 0-999); the analyst's game type next to the genre
           'screen px, play area': (agent.screen_size, agent.track_mem['_track'].get('area')),
           'note type': (re.findall(r'^\s*Type:\s*(.*)$', agent.memory.get('note') or '', re.M) or [None])[0],
           'self keys, own shots': (agent.track_mem['_track'].get('effects'), {str(b): n for b, n in (agent.track_mem['_track'].get('own_bins') or {}).items()}),
           'wall s': round(time.time() - began), 'notebook RSS MB': rss_mb(),
           # F77 (user, overnight run): data for each open baustelle, and where the model time went per role
           'F77 diagnostics': agent.diagnostics(end),
           'F77 roles (calls, total s, median s, median tok in, median tok cached)': role_times(Agent.replies[first:]),
           # F78: the state judge: its counters, and where the other roles' states differed from it
           'F78 judge': {k: v for k, v in agent.stats.items() if 'judge' in k},
           'agent errors': agent.stats['agent errors'],   # F81 C
           'F78 judge verdicts (s, verdict, p, measured, state after)': [(t, v, p and round(p, 2), m, st)
                                                                        for t, v, p, m, st, _ in agent.judge_log]}
    if agent.judge_log:   # F78: each judged screen, small, named by time, verdict and the state after it
        folder = Path(f'/kaggle/working/judge/{name}_{len(results) + 1}')
        folder.mkdir(parents=True, exist_ok=True)
        for i, (t, v, p, m, st, jpeg) in enumerate(agent.judge_log):
            from PIL import Image as PILImage
            pic = PILImage.open(io.BytesIO(jpeg)).convert('RGB')
            pic.thumbnail((320, 320))
            pic.save(folder / f'{i:03d}_{t:05.1f}s_{v}_{st}.jpg', quality=70)
    print(json.dumps(row, default=str), flush=True)
    if agent.stats['agent errors']:   # F81 C: say it loud
        print(f"WARNING: {agent.stats['agent errors']} agent errors in {name}", flush=True)
    with open('/kaggle/working/events.jsonl', 'a') as out:   # F77: every event of every attempt, for the next day
        out.write(json.dumps({'game': name, 'part': part, 'events': [(round(t, 1), e) for t, e in agent.events if e != 'ready']}) + '\n')
    developer = {'raw': game.best_value, 'timeline': timeline, 'frames': shots, 'motion': motion(seen, steps),
                 'events': [f'{t:.0f} s: {e[:120]}' for t, e in agent.events
                            if e != 'ready' and not e.startswith('start helper')],
                 'code': played and played['code'], 'playbook': playbook,
                 'jeff': played and {q: f"{played['jeff_yes'][q]} of {n}" for q, n in played.get('jeff_asked', {}).items()},
                 # F54 B3: what judged play during the attempt, for the developer
                 'note': agent.memory.get('note'), 'stage texts': [st['text'] for st in agent.memory['stages']],
                 'stages': ' ; '.join(f"{st['text']} [{'reached at %.0f s' % st['t'] if st['t'] is not None else 'not reached'}]"
                                      for st in agent.memory['stages']),
                 'points': round(agent.gain_between(float('-inf'), float('inf')), 2)}
    return row, developer, obs


agent = Agent()
Agent.replies.clear()
results, templates, rejected, log = [], [], [], open('/kaggle/working/replies.txt', 'w')
if PHASE == 'A':
    for part in ('val', 'test'):
        for name in SPLIT[part]:
            results.append(play(name, part)[0])
            save('learn.json', results)
elif PHASE == 'J':
    VARIANT['judge'] = True
    for k in range(JUDGE_RUNS):
        for name in JUDGE_GAMES:
            results.append({**play(name, 'judge')[0], 'run': k + 1})
            save('learn.json', results)
elif PHASE == 'C':
    for k in range(ROUNDS):
        for name in GAMES or SPLIT['val']:
            for arm in ARMS:
                results.append({**play(name, 'val', templates=TEMPLATES if arm == 'templates' else (),
                                       principles=arm == 'principles')[0], 'arm': arm, 'round': k + 1})
                save('learn.json', results)
else:
    for name in GAMES or SPLIT['train']:
        attempts, seed, playbook = [], None, None
        for k in range(ATTEMPTS):
            carry = next((a['stage texts'] for a in attempts if a['stage texts']), ())   # F54 B4
            row, developer, last = play(name, 'train', seed, playbook, principles=USE_PRINCIPLES, stages=carry)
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
                      f'{"playbook" if slow and playbook else "new controller" if seed else "no controller"}; '
                      f'F54 B3 given: note {bool(attempts[-1]["note"])}, stages {bool(attempts[-1]["stages"])}, '
                      f'points {attempts[-1]["points"]}', flush=True)
        # a tie goes to the later attempt: attempt 1 has no developer code yet (v16: petty, sopwith got no template)
        best = max(range(ATTEMPTS), key=lambda i: (attempts[i]['raw'] is not None, attempts[i]['raw'] or 0, i))
        # a template only from an attempt something played, and only from a train game (v27 also learns on 7 val games)
        # F77 (user: keep the usable ones): a template needs code or a playbook from an attempt that scored (raw > 0);
        # the others go to templates_rejected.json with the reason, to read the next day
        if name in SPLIT['train'] and (attempts[best]['code'] or attempts[best]['playbook']):
            spec = extra.load_extra()[name]
            entry = {'game': name, 'genre': SPLIT['genre'][name], 'description': spec.description,
                     'controls': spec.controls, 'raw': attempts[best]['raw'], 'attempt': best + 1,
                     'raw per attempt': [a['raw'] for a in attempts], 'code': attempts[best]['code'],
                     'playbook': attempts[best]['playbook'],
                     'improved on attempt 1': (attempts[best]['raw'] or 0) > (attempts[0]['raw'] or 0)}
            if (attempts[best]['raw'] or 0) > 0:
                templates.append(entry)
            else:
                rejected.append({**entry, 'why': 'no attempt scored'})
        elif name in SPLIT['train']:
            rejected.append({'game': name, 'raw per attempt': [a['raw'] for a in attempts], 'why': 'no code or playbook'})
        save('templates.json', templates)
        save('templates_rejected.json', rejected)
log.close()
errors = sum(r.get('agent errors') or 0 for r in results)
if errors:   # F81 C
    print(f'WARNING: {errors} agent errors in this run: read the events before any score', flush=True)
for part in sorted({r['part'] for r in results}):
    rows = [r for r in results if r['part'] == part and r['normalized'] is not None]
    print(f"{part}: mean normalized {sum(r['normalized'] for r in rows) / max(len(rows), 1):.3f} over {len(rows)} games")
