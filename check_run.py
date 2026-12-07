"""F54: did each change of plan item 26 work in a learning run? Reads runs/<dir>/learn.json (row 'F54 checks') and
log.txt, prints one verdict per change and the scores next to v25 (the run before the changes).

python check_run.py runs/gga-learn-latest
"""
import json
import re
import sys
from pathlib import Path

V26 = {'rainbow_dash': (0, 0), 'boing_kat': (38, 85), 'captain_katamov': (1200, 1300), 'petty_kingdoms': (1, 0)}
V25 = {'rainbow_dash': (0, 0), 'boing_kat': (38, 38), 'captain_katamov': (3100, 3100), 'petty_kingdoms': (1, 1)}


def verdict(ok):
    return 'ok' if ok else 'NICHT ok'


def main(folder):
    rows = json.load(open(Path(folder) / 'learn.json'))
    log = (Path(folder) / 'log.txt').read_text(errors='replace') if (Path(folder) / 'log.txt').exists() else ''
    rows = [r for r in rows if 'F54 checks' in r]
    if not rows:
        sys.exit('no F54 checks in this run (made before F54?)')
    c = [r['F54 checks'] for r in rows]
    tag = [f"{r['game']}#{r.get('attempt', 1)}" for r in rows]
    out = []

    cut = [x['A1 note replies / cut at max_tokens'] for x in c]
    stages = [x['stage checks / reached / total'] for x in c]
    none = [t for t, s in zip(tag, stages) if not s[2]]   # v27: 'Stages: none' is a valid answer (pure survival games)
    out.append(('A1 note not cut', verdict(all(n == 0 for _, n in cut)),
                f'{sum(n for _, n in cut)} of {sum(r for r, _ in cut)} note replies cut; no stages (analyst wrote none or '
                f'the line is missing): {none or "none"}'))

    a2 = [x['A2 player cut / tail dropped / not-a-command failures'] for x in c]
    played = {r['game']: r['F54 checks']['A2 ever played'] for r in rows if r['game'] == 'rainbow_dash'}
    out.append(('A2 cut replies keep their commands', verdict(sum(f for *_, f in a2) == 0),
                f'cut {sum(a[0] for a in a2)}, tail dropped {sum(a[1] for a in a2)}, not-a-command failures '
                f'{sum(a[2] for a in a2)} (v25: 10); rainbow ever played: {played or "not in run"}'))

    judge = [r.get('Jeff check (judge agrees)') or {} for r in rows]
    empty = [f'{t} {band}' for t, j in zip(tag, judge) for band, v in j.items() if str(v).endswith(' of 0')]
    retried = sum(x['A3 judge calls / retried'][1] for x in c)
    out.append(('A3 judge always answers', verdict(not empty), f'retried {retried}; bands "of 0": {empty or "none"}'))

    a4 = [x['A4 metric kept / reset'] for x in c]
    out.append(('A4 same metric keeps its numbers', 'info',
                f'kept {sum(k for k, _ in a4)}, reset {sum(r for _, r in a4)} (a reset per attempt is the first note)'))

    b1 = [x['B1 verify calls / numbers given'] for x in c]
    calls, given = sum(b[0] for b in b1), sum(b[1] for b in b1)
    out.append(('B1 verify sees every role\'s numbers', verdict(calls == 0 or given > 0),
                f'{calls} verify calls, {given} numbers given ({given / max(calls, 1):.1f} a call)'))

    out.append(('B2 player sees the checker\'s numbers', 'info', 'in code and tests only; not measured in a run'))

    b3 = re.findall(r'F54 B3 given: note (\w+), stages (\w+), points (\S+)', log)
    out.append(('B3 developer gets note, milestones, points', verdict(bool(b3) and all(n == 'True' for n, _, _ in b3)),
                f'{len(b3)} developer calls; stages given in {sum(s == "True" for _, s, _ in b3)}'))

    had = {}   # v27: an attempt can only carry stages when an earlier attempt of its game had some
    later = []
    for r, t, x, s in zip(rows, tag, c, stages):
        if r.get('attempt', 1) > 1 and had.get(r['game']):
            later.append((t, x['B4 stages carried']))
        had[r['game']] = had.get(r['game']) or bool(s[2])
    out.append(('B4 later attempts keep the first milestones', verdict(all(v for _, v in later)) if later else 'info',
                f"{sum(v for _, v in later)} of {len(later)} carried; not: {[t for t, v in later if not v] or 'none'}"
                if later else 'no later attempts'))

    c5 = sum(x['C5 planner or plan-check calls'] for x in c)
    out.append(('C5 no planner / plan checks', verdict(c5 == 0), f'{c5} calls'))

    if all('F57 start left at s / ever played' in x for x in c):   # F57 (plan 27): the start
        played = [x['F57 start left at s / ever played'][1] for x in c]
        never = [t for t, p in zip(tag, played) if not p]
        late = [f'{t} {x["F57 start left at s / ever played"][0]}' for t, x in zip(tag, c)
                if (x['F57 start left at s / ever played'][0] or 0) > 30]
        out.append(('F57 every attempt starts the game', verdict(not never),
                    f'{sum(played)} of {len(played)} attempts played; never: {never or "none"} (v26: rainbow 2/2, petty 1/2 never); '
                    f'menu left after 30 s: {late or "none"}'))
        menu = [x['F57 C2 menu moves / answered'] for x in c]
        out.append(('F57 C2 on menus', 'info', f'{sum(m for m, _ in menu)} menu moves refined, the screen answered '
                    f'{sum(a for _, a in menu)}; helper/menu-stuck clicks {sum(x["F57 helper and menu-stuck clicks"] for x in c)}'))

    if all('F58 ASK rewrites / rejected' in x for x in c):   # F58 (plan 28): ASK questions must be yes/no
        f58 = [x['F58 ASK rewrites / rejected'] for x in c]
        out.append(('F58 ASK not yes/no: rewritten, rejected', 'info',
                    f'{sum(a for a, _ in f58)} sent back to the writer, {sum(b for _, b in f58)} still rejected (v27: 1 of 193 questions)'))
        rs = [x.get('F58 reset clicks refused / let through', (0, 0)) for x in c]
        out.append(('F58 Restart right after a start refused once', 'info',
                    f'{sum(a for a, _ in rs)} refused, {sum(b for _, b in rs)} let through when asked again '
                    f'(v27 terraform#2: Easy -> Restart -> menu for 60 s)'))
    if all('F61 player cut re-asked / C2 merged kept' in x for x in c):   # F61 (plan 30)
        f61 = [x['F61 player cut re-asked / C2 merged kept'] for x in c]
        out.append(('F61 cut replies re-asked, merged C2 clicks kept', 'info',
                    f'{sum(a for a, _ in f61)} re-asked (v38 blarglike: 207 lost), {sum(b for _, b in f61)} clicks kept '
                    f'(v38 cavebots: 35 moved onto one spot)'))
    if all('F62 display zoom sent / cut thoughts carried' in x for x in c):   # F62 (plan 31)
        f62 = [x['F62 display zoom sent / cut thoughts carried'] for x in c]
        out.append(('F62 display zoomed, cut thoughts carried', 'info',
                    f'{sum(a for a, _ in f62)} zoomed displays sent (v39 blarglike: Score 1 read as 0), '
                    f'{sum(b for _, b in f62)} cut thoughts carried (v39 blarglike: thinking off after 2 cuts)'))

    reached, total = sum(s[1] for s in stages), sum(s[2] for s in stages)
    out.append(('Stages (F53/F54 together)', 'info', f'reached {reached} of {total} (v25: 1 of 18), '
                f'{sum(s[0] for s in stages)} stage checks'))

    width = max(len(a) for a, _, _ in out)
    print(f"{'Check'.ljust(width)}  Verdict    Details")
    for name, v, detail in out:
        print(f'{name.ljust(width)}  {v.ljust(9)}  {detail}')
    norm = {a: [r['normalized'] for r in rows if r.get('attempt', 1) == a and r['normalized'] is not None]
            for a in sorted({r.get('attempt', 1) for r in rows})}
    print('\nMean normalized per attempt: ' + ', '.join(f'#{a} {sum(v) / len(v):.2f} ({len(v)} games)' for a, v in norm.items()))
    print('Scores (raw, per attempt) next to v26 and v25:')
    games = dict.fromkeys(r['game'] for r in rows)
    for g in games:
        now = [r['raw best'] for r in rows if r['game'] == g]
        print(f'  {g}: {now}  (v26: {list(V26.get(g, ()))}, v25: {list(V25.get(g, ()))})')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'runs/gga-learn-latest')
