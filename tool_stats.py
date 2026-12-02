"""T3: how the player used its tools in a run, from its replies.txt, and how the current parser reads those replies.

python tool_stats.py gga-learn-6 gga-learn-7      (run folders under runs/)

Per run: player replies; commands and decisions used; failures as logged then, by kind; replies cut at max_tokens;
thinking replies (how many ran into the limit, tokens used); and a replay of every player reply through the current
parser, so a change to the commands or the prompt is measured offline before it costs a Kaggle run.
"""
import re
import sys
import types
from collections import Counter
from pathlib import Path

here = Path(__file__).parent
sys.modules.setdefault('gga', types.ModuleType('gga'))   # qwen imports autopilot, which needs the harness's Action
if 'gga.protocol' not in sys.modules:
    protocol = types.ModuleType('gga.protocol')
    protocol.Action = type('Action', (), {'__init__': lambda self, *a, **k: None})
    sys.modules['gga.protocol'] = protocol
import qwen  # noqa: E402

HEAD = re.compile(r'^([\d.]+) s, player: (.*) \(([\d.]+) s, (\d+) tokens, ended: ([^)]*)\)$')


def player_replies(text):
    """(event, tokens, end, body) for every player call in a replies.txt."""
    for block in re.split(r'^=== ', text, flags=re.M):
        head, _, body = block.partition('\n')
        found = HEAD.match(head.strip())
        if found:
            yield found.group(2), int(found.group(4)), found.group(5), body


def stats(run):
    text = (here / 'runs' / run / 'replies.txt').read_text()
    replies = list(player_replies(text))
    used, failed_then, failed_now, thinking = Counter(), Counter(), Counter(), []
    for event, tokens, end, body in replies:
        for line in body.splitlines():
            decision = re.match(r'\s*(?:ACTION:\s*)?(WHEN|WRITE|KEEP|REUSE)\b', line)
            if decision:
                used[decision.group(1)] += 1
            elif line.startswith('ACTION:'):
                used.update(re.findall(r'(?:^ACTION:|;)\s*([a-z]+)', line))
        failed = re.match(r'your last reply failed: ValueError\((.*)\)', event)
        if failed:
            failed_then[re.sub(r'\d+', 'N', failed.group(1))[:70]] += 1
        if 'thought' in end:
            thinking.append((tokens, end.startswith('length')))
        try:
            qwen.parse(body, 1000, 1000)
        except ValueError as e:
            failed_now['empty (thought until the limit)' if not body.strip() else re.sub(r'\d+', 'N', str(e))[:70]] += 1
    cut = sum(end.startswith('length') and 'thought' not in end for _, _, end, _ in replies)
    out = [f'## {run}: {len(replies)} player replies, {cut} cut at max_tokens',
           'used: ' + ', '.join(f'{k} {v}' for k, v in used.most_common()),
           f'failed then: {sum(failed_then.values())}'] + [f'   {v} {k}' for k, v in failed_then.most_common(6)]
    out += [f'would fail with the current parser: {sum(failed_now.values())}'] + [
        f'   {v} {k}' for k, v in failed_now.most_common(6)]
    if thinking:
        done = sorted(t for t, limit in thinking if not limit)
        out.append(f'thinking: {len(thinking)} replies, {sum(limit for _, limit in thinking)} ran into the limit; '
                   f'tokens of the rest median {done[len(done) // 2] if done else "-"}, '
                   f'90% {done[int(len(done) * 0.9)] if done else "-"}')
    return '\n'.join(out)


if __name__ == '__main__':
    qwen.VARIANT.update(proto='line')   # the form the submission plays
    for run in sys.argv[1:] or sorted(p.name for p in (here / 'runs').iterdir() if (p / 'replies.txt').exists())[-1:]:
        print(stats(run))
