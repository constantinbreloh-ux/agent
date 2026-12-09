# Plays the sample games here, one Agent for all as in the competition, and prints a measurement row per game.
import re
import statistics
from collections import Counter
from IPython.display import HTML, Image as Frame, display
from gga.game import Game

GAMES = ['asteroid_capitalist', 'blarglike', 'cavebots', 'off_line']
PLAY_SECONDS = 300             # per game and round: 5 minutes (user, after plan 30: one try each)
# Test rounds: one factor changed at a time against the defaults (qwen.py's VARIANT), each on every game.
# Runs 32-33 compared 8 variants, run 34 the two best. Now: the default twice, with objects() and the start-phase
# fix, to see the spread between two plays of the same agent (and their videos).
ROUNDS = [('default', {}), ('primer', {'primer': True})]   # F74: 4a (more cache slots) in both; does a primer request (4c) make the cache hit?


def lead_same(replies):
    """F74 4b: how often a player call's system prompt and lead equal the previous player call's (cacheable)."""
    marks = [r[10] for r in replies if r[5] == 'player' and len(r) > 10]
    same = sum(a == b for a, b in zip(marks, marks[1:]))
    return (round(same / max(len(marks) - 1, 1), 2), len(marks))


def rss_mb():
    # run 33: the kernel died without a message; the notebook's memory, printed into the log, should show why
    status = open('/proc/self/status').read()
    return int(re.search(r'VmRSS:\s*(\d+)', status).group(1)) // 1024, int(re.search(r'VmHWM:\s*(\d+)', status).group(1)) // 1024
DEFAULT_VARIANT = dict(VARIANT)
# Overfitting test: the same facts in other words. Note, mode and metric should come out the same; if they do
# not, the agent depends on how a brief is phrased rather than on what it says. A run of its own: REWORD = True.
REWORD = False
REWORDED = {
    'asteroid_capitalist': {
        'description': 'Shoot down the ships that compete with you and survive the journey back through a solar '
                       'system without law. Every kill pays money; the money is your score, so earn as much as you can.',
        'controls': 'Start with the Play button. Steer with the arrow keys or W, A, S, D; aim with the mouse; keep the '
                    'left button down for steady fire, or click for single shots. Losing your final life shows the '
                    'menu again: press Play to go on.'},
    'off_line': {
        'description': 'Your score counts the time you stay on the green line. Leaving it costs health; orange squares '
                       'cost a lot of health and blue squares give some back.',
        'controls': 'Space starts a run, and starts the next one after you die. Steer with the arrow keys. The game '
                    'happens inside the square in the middle of the screen.'},
}

# The competition's run skips this: the server in the last cell must be up within 15 minutes.
if not os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    specs = json.load(open(harness / 'games.json'))['games']
    agent = Agent()
    Agent.replies.clear()
    screen = display(HTML('<i>Starting...</i>'), display_id=True)
    status = display(HTML(''), display_id=True)
    sheet = []
    log = open('/kaggle/working/replies.txt', 'w')   # every model reply, to read after the run
    for n, (label, change) in enumerate(ROUNDS, 1):
        VARIANT.clear()
        VARIANT.update(DEFAULT_VARIANT, **change)
        log.write(f'##### round {label}\n')
        for name in GAMES:
            game = Game(name, video_dir=f'/kaggle/working/video_{name}_{n}')
            game.initialize({'minutes': PLAY_SECONDS / 60})
            tools = game.tools()
            first_reply = len(Agent.replies)
            turns, refused, step_s, tools_used, keys = 0, [], [], Counter(), Counter()
            while not game.is_terminal():
                obs = game.get_observation()
                if REWORD:
                    obs.info.update(REWORDED.get(name, {}))
                began = time.time()
                action = agent.step(obs, tools)
                step_s.append(time.time() - began)
                result = game.handle_tool(action.tool, action.params)
                turns += 1
                tools_used[('controller: ' if agent.controller else '') + action.tool] += 1
                keys.update(agent.keys_of(action))   # every key pressed, by anyone
                if not result['ok'] and not game.is_terminal():
                    refused.append(result.get('error'))
                if turns % 150 == 0:   # every 30 s of game time, into the log: survives a dying kernel
                    print(f'memory: {name} {obs.elapsed_s:.0f} s, notebook RSS {rss_mb()[0]} MB, peak {rss_mb()[1]} MB, '
                          f'controller {agent.entry["id"] if agent.entry else None}', flush=True)
                if turns % 5 == 0:
                    screen.update(Frame(data=obs.image, width=640))
                    status.update(HTML(f'{name}: {obs.elapsed_s:.0f} s, controller {"on" if agent.controller else "off"}, '
                                       f'last event: <code>{agent.events[-1][1][:120] if agent.events else ""}</code>'))
            game.stop()
            score = game.get_score()   # local runs only: the game's own counter, normalized 0..1 like the leaderboard
            replies = Agent.replies[first_reply:]
            log.write(f'##### {name}\n')   # written first: an error in the measurements below must not lose it
            for elapsed, event, reply, secs, tokens, role, together, prompt_tokens, *_ in replies:
                log.write(f'=== {elapsed:.1f} s, {event} ({secs:.1f} s, {tokens} tokens, {together} at once)\n{reply}\n\n')
            log.flush()
            print('Events:', [(round(t, 1), e[:100]) for t, e in agent.events])
            try:
                writes = [r for r in replies if r[5] == 'writer']
                # the main signal from now on: the best number read, scaled like the leaderboard (games.json reference;
                # for a survival metric, the longest attempt)
                sc = specs[name]['scoring']
                best = agent.best_reading()
                longest = max(agent.attempts + [obs.elapsed_s - agent.attempt_t])
                # F74 2 (v43 cavebots: the model called the metric 'Time' with direction higher, 279 / 143 read instead of
                # the longest life 283 / 298): the competition's own survival metric decides, not the model's wording
                survive = 'survival' in str(sc.get('metric', '')).lower()
                value = longest if survive or (agent.metric() or {}).get('direction') == 'survive' else best
                floor = sc.get('floor', 0)
                estimate = None if value is None else round(min(max((value - floor) / (sc['reference'] - floor), 0), 1), 3)
                def median(values):
                    values = list(values)
                    return round(statistics.median(values), 1) if values else None
                roles = {role: f"{sum(r[5] == role for r in replies)} calls, {median(r[3] for r in replies if r[5] == role)} s, "
                               f"{median(r[4] for r in replies if r[5] == role)} tok out, "
                               f"{median(r[7] for r in replies if r[5] == role and r[7])} tok in, "
                               f"{median(r[9] for r in replies if r[5] == role and len(r) > 9 and r[9] is not None)} tok cached"
                         for role in ('player', 'jeff', 'locate', 'writer', 'checker', 'analyst')}
                alone = median(r[3] for r in replies if r[5] == 'player' and r[6] == 1)
                shared = median(r[3] for r in replies if r[5] == 'player' and r[6] > 1)
                stuck = [(round(t), e[:60]) for t, e in agent.events if e.startswith('no progress')]
                row = {
                    'round': label, 'game': name, 'reworded brief': REWORD and name in REWORDED,
                'notebook RSS MB (now, peak)': rss_mb(),
                'reply failures': sum(e.startswith('your last reply failed') for _, e in agent.events),
                'controllers refused (no Jeff check)': sum('a controller needs ASK' in e for _, e in agent.events),
                # F58/F59 (plan 28): checks for this run
                'F58 board asked on a said menu': 'never (1a, in code)',
                'F58 ASK rewrites / refused not yes/no': (agent.stats['ask rewrites'],
                                                         sum('must be yes/no' in e.get('reason', '') for e in agent.library)),
                'F58 reset clicks refused / let through': (agent.stats['reset clicks refused'], agent.stats['reset clicks let through']),
                'F61 player cut re-asked / C2 merged kept': (agent.stats['player cut re-asked'], agent.stats['C2 merged kept']),
                'F61 controller plays again': sum('plays again' in e for _, e in agent.events),
                # plan 31 (F62): zoomed display, carried cut thoughts, start screen between signals, server outage
                'F62 display zoom sent / cut thoughts carried': (agent.stats['display zoom sent'], agent.stats['cut thoughts carried']),
                'F62 start screen between signals': agent.stats['start screen between signals'],
                'F62 server down replies / s': (agent.stats['server down replies'], agent.stats['server down s']),
                'F64 same input refused / note keys tried / menu stuck tries': (agent.stats['same input refused'], agent.stats['note keys tried'], agent.stats['menu stuck tries']),
                'F66 same lives rewrites / effect checks / effect none / dead spot refused / ruler images': (agent.stats['same lives rewrites'], agent.stats['effect checks'], agent.stats['effect none'], agent.stats['dead spot refused'], agent.stats['ruler images']),
                'F68 helper names unshadowed / moves without thinking after cuts': (agent.stats['helper names unshadowed'], agent.stats['moves without thinking after cuts']),
                'F57 C2 menu moves / answered': (agent.stats['C2 menu moves'], agent.stats['C2 menu answered']),
                'F70 xml writes / line writes with an action / xml commands': (agent.stats['xml writes'], agent.stats['line writes with an action'], agent.stats['xml commands']),
                'F74 controller actions repaired / readings held / confirmed / primer calls': (agent.stats['controller actions repaired'], agent.stats['readings held'], agent.stats['readings confirmed'], agent.stats['primer calls']),
                'F74 player calls with the same system and lead as the one before (share, of calls)': lead_same(replies),
                'F77 diagnostics': agent.diagnostics(obs.elapsed_s),
                'agent errors': agent.stats['agent errors'],   # F81 C
                'F70 C2 relook moves / answered / half last screens': (agent.stats['C2 relook moves'], agent.stats['C2 relook answered'], agent.stats['half last screens']),
                'ever played': agent.ever_played,
                'jeff sensor calls': agent.stats['jeff sensor calls'], 'metric': specs[name]['scoring']['metric'], 'score': score,
                    'best reading': best, 'longest attempt s': round(longest), 'estimated score': estimate,
                    'skip share': round(tools_used['skip'] / max(turns, 1), 2), 'refused': len(refused), 'refusals': refused[:3],
                    'step max ms': round(max(step_s) * 1000),
                    'replies': len(replies), 'reply s median': round(statistics.median(r[3] for r in replies), 1) if replies else None,
                    'tokens median': statistics.median(r[4] for r in replies) if replies else None,
                    'controller writes/min': round(len(writes) / (PLAY_SECONDS / 60), 1),
                    'attempts': len(agent.attempts) + 1, 'attempt s': [round(a) for a in agent.attempts],
                    'restart → playing s': agent.restart_delays, 'no-progress wakes': stuck,
                    'library (id, from, what, status, progress points/min)': [
                        (e['id'], e['parent'], e['desc'][:40], e['status'], round(agent.gain(e), 2))
                        for e in agent.library],
                    'roles': roles, 'player s alone / with others': (alone, shared),
                    'jeff armed / calls / fired / expired': (agent.stats['jeff armed'], agent.stats['jeff calls'],
                                                             agent.stats['jeff fired'], agent.stats['jeff expired']),
                    'skip share while writing': round(agent.stats['skips while writing'] / agent.stats['steps while writing'], 2)
                    if agent.stats['steps while writing'] else None,
                    'first scene change → first action s': agent.first_play_delay,
                    'start screen left after s': agent.left_start_t,
                    'A start exit, helper back-outs': (str(agent.start_exit)[:120], agent.stats['helper back-outs']),
                    'B layers (window s, progress points)': {k: v for k, v in agent.layers.items()}, 'B layer chosen': agent.prefer or 'undecided',
                    'C idle share without controller': round(agent.stats['idle steps'] / max(agent.stats['steps without controller'], 1), 2),
                    'D constraints': agent.memory['constraints'],
                    'E frozen s, unstick runs, changed after': (agent.stats['frozen s'], agent.stats['unstick runs'],
                                                                agent.stats['unstick changed the screen']),
                    'checker verdicts': dict(agent.verdicts),
                    'player replies dropped share': round(agent.stats['player replies dropped'] / agent.stats['player replies'], 2)
                    if agent.stats['player replies'] else None,
                    'idle share (skip, no controller, no sequence)': round(agent.stats['idle steps'] / max(agent.stats['steps'], 1), 2),
                    'keys used': dict(keys.most_common()),
                    'keys outside the control check': dict(agent.used_keys.most_common()),
                    'control keys used outside the check': (
                        sum(any(k in agent.used_keys for k in keys) for _, keys in agent.probe_keys if keys),
                        sum(1 for _, keys in agent.probe_keys if keys)),
                    'mode': agent.memory['mode'], 'metric (model)': agent.metric(),
                    'metric (games.json)': specs[name]['scoring'].get('metric') + ' / ' + specs[name]['scoring'].get('direction', ''),
                    'metric switches': agent.stats['metric switches'],
                    'game over by pixels / state / start screen': (agent.stats['game over by pixels'], agent.stats['game over by state'],
                                                                   agent.stats['game over by start screen']),
                    'game overs at s': [round(t) for t, e in agent.events if e.startswith('game over or next level')],
                    'state samples': agent.memory['states'][::max(1, len(agent.memory['states']) // 10)][:10],
                    'F52 stages (text, reached at s)': [(st['text'][:50], st['t'] and round(st['t'])) for st in agent.memory['stages']],
                    'F52 progress points, stage checks': (round(agent.gain_between(float('-inf'), float('inf')), 2), agent.stats['stage checks']),
                    'round ends (level_end, no death)': agent.stats['game over by round end'],
                    'game over per min': round(len(agent.attempts) / max(obs.elapsed_s / 60, 1e-9), 2),
                    'controller share': round(sum(v for k, v in tools_used.items() if k.startswith('controller')) / max(turns, 1), 2),
                    'controller stops per min': round(len(agent.stops) / max(obs.elapsed_s / 60, 1e-9), 2),
                    'stop reasons': dict(Counter(f"{status}: {re.sub(r'[#0-9.]+', '#', reason)[:40]}"
                                                 for _, status, reason in agent.stops).most_common(8)),
                    'display box': agent.memory.get('display_box'),
                    'display ticks like a clock': agent.ticking,
                    'probes': agent.memory.get('probes'), 'note': agent.memory.get('note'),
                    'lessons': agent.memory.get('lessons'), 'actions': dict(tools_used),
                }
            except Exception as e:   # one game's measurements failing must not end the run
                import traceback
                row = {'round': label, 'game': name, 'error': traceback.format_exc()}
            sheet.append(row)
            print(json.dumps(row, indent=1, ensure_ascii=False, default=str))
            # after every game: a dying kernel then loses at most the game it died in (run 33 lost all of them)
            json.dump(sheet, open('/kaggle/working/sheet.json', 'w'), indent=1, ensure_ascii=False, default=str)
    log.close()
    json.dump(sheet, open('/kaggle/working/sheet.json', 'w'), indent=1, ensure_ascii=False, default=str)
    VARIANT.clear()
    VARIANT.update(DEFAULT_VARIANT)   # the submission plays the defaults
    # One line per round: mean estimated score over the games, format failures, refused actions, the player's speed.
    summary = []
    for label, _ in ROUNDS:
        rows = [r for r in sheet if r.get('round') == label and 'error' not in r]
        scores = [r['estimated score'] for r in rows if r['estimated score'] is not None]
        player = [r['roles']['player'] for r in rows]
        summary.append({'round': label, 'games': len(rows),
                        'mean estimated score': round(sum(scores) / len(scores), 3) if scores else None,
                        'per game': {r['game']: r['estimated score'] for r in rows},
                        'reply failures': sum(r['reply failures'] for r in rows),
                        'refused actions': sum(r['refused'] for r in rows),
                        'player (calls, s, tok out, tok in)': player,
                        'jeff armed / calls / fired / expired': [r['jeff armed / calls / fired / expired'] for r in rows],
                        'jeff sensor calls': sum(r['jeff sensor calls'] for r in rows),
                        'controllers refused (no Jeff check)': sum(r['controllers refused (no Jeff check)'] for r in rows)})
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    json.dump(summary, open('/kaggle/working/variants.json', 'w'), indent=1, ensure_ascii=False, default=str)
