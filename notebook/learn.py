# Learning runs on the jam games (alexchilton/gga-open-jam-games-test-set): plays the agent on parts of learn/split.json
# (SPLIT, put above this cell by make_notebook.py) and keeps each game's score-reader value, read from the game's own
# code. That raw value is the only signal what is learned is judged by: the model never grades itself.
import importlib.util
import json
import re
import time
from pathlib import Path

PARTS = ['val', 'test']   # phase A: the agent as it is, on validation and test: the baseline the gate compares with
MINUTES = 2               # the dataset's idle and reference were measured over 2 min of game time

tool = next(Path('/kaggle/input').rglob('tools/extra_games.py'))
loader = importlib.util.spec_from_file_location('extra_games', tool)
extra = importlib.util.module_from_spec(loader)
loader.loader.exec_module(extra)   # points gga.game at the jam games and registers their score readers
from gga.game import Game  # noqa: E402  (after the patch above)


def rss_mb():
    return int(re.search(r'VmRSS:\s*(\d+)', open('/proc/self/status').read()).group(1)) // 1024


agent = Agent()
Agent.replies.clear()
results, log = [], open('/kaggle/working/replies.txt', 'w')
for part in PARTS:
    for name in SPLIT[part]:
        began, first = time.time(), len(Agent.replies)
        game = Game(name)
        game.initialize({'minutes': MINUTES})
        tools, steps, refused = game.tools(), 0, 0
        while not game.is_terminal():
            action = agent.step(game.get_observation(), tools)
            result = game.handle_tool(action.tool, action.params)
            steps += 1
            refused += not result['ok'] and not game.is_terminal()
            if steps % 150 == 0:
                print(f'memory: {name} step {steps}, notebook RSS {rss_mb()} MB', flush=True)
        game.stop()
        log.write(f'##### {part} {name}\n' + ''.join(f'=== {r[0]:.1f} s, {r[1]} ({r[3]:.1f} s, {r[4]} tokens)\n{r[2]}\n\n'
                                                     for r in Agent.replies[first:]))
        log.flush()
        row = {'part': part, 'game': name, 'genre': SPLIT['genre'][name], 'trivial': name in SPLIT['trivial'],
               'raw best': game.best_value, 'normalized': game.get_score(), 'steps': steps, 'refused': refused,
               'reply failures': sum(e.startswith('your last reply failed') for _, e in agent.events),
               'controllers': len(agent.library), 'controller steps': agent.att_steps['controller'],
               'jeff armed / fired / sensor calls': (agent.stats['jeff armed'], agent.stats['jeff fired'],
                                                     agent.stats['jeff sensor calls']),
               'wall s': round(time.time() - began), 'notebook RSS MB': rss_mb()}
        results.append(row)
        print(json.dumps(row), flush=True)
        json.dump(results, open('/kaggle/working/learn.json', 'w'), indent=1)   # after every game: survives a crash
log.close()
for part in PARTS:
    rows = [r for r in results if r['part'] == part and r['normalized'] is not None]
    print(f"{part}: mean normalized {sum(r['normalized'] for r in rows) / max(len(rows), 1):.3f} over {len(rows)} games")
