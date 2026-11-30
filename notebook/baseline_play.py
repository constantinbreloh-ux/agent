# Plays the 4 sample games, one Agent for all as in the competition, and prints the game's own score per game.
import statistics
from collections import Counter
from gga.game import Game

GAMES = ['asteroid_capitalist', 'blarglike', 'cavebots', 'off_line']
PLAY_SECONDS = 240   # per game, as in run 29; in the competition a game runs for 10 minutes

# The competition's run skips this: the server in the last cell must be up within 15 minutes.
if not os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    agent = Agent()
    sheet = []
    log = open('/kaggle/working/replies.txt', 'w')
    for name in GAMES:
        game = Game(name, video_dir=f'/kaggle/working/video_{name}')
        game.initialize({'minutes': PLAY_SECONDS / 60})
        tools = game.tools()
        replies, used, refused = [], Counter(), []
        log.write(f'##### {name}\n')
        while not game.is_terminal():
            obs = game.get_observation()
            action = agent.step(obs, tools)
            result = game.handle_tool(action.tool, action.params)
            replies.append(agent.thought_s)
            used[action.tool] += 1
            log.write(f'{obs.elapsed_s:.1f} s ({agent.thought_s:.2f} s): {agent.last_action}\n')
            if not result['ok'] and not game.is_terminal():
                refused.append(result.get('error'))
        game.stop()
        row = {'game': name, 'score': game.get_score(),   # the game's own counter, 0..1 like the leaderboard
               'turns': len(replies), 'reply s median': round(statistics.median(replies), 2) if replies else None,
               'reply s max': round(max(replies), 2) if replies else None,
               'actions': dict(used), 'refused': len(refused), 'refusals': refused[:3]}
        sheet.append(row)
        print(json.dumps(row, default=str), flush=True)
        log.flush()
    log.close()
    scores = [r['score'] for r in sheet if isinstance(r['score'], (int, float))]
    print('mean score', round(statistics.mean(scores), 3) if scores else None)
    json.dump(sheet, open('/kaggle/working/sheet.json', 'w'), indent=1, default=str)
