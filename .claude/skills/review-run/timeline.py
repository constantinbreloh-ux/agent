"""Zeitleiste je Spiel aus einem Lauf-Ordner (runs/<v>): wo vergeht Spielzeit ohne Fortschritt?

python .claude/skills/review-run/timeline.py runs/latest [--bin 10] [--out DIR]

Liest sheet.json (Spielreihenfolge, Kennzahlen), log.txt (je Spiel eine Zeile 'Events: [...]')
und replies.txt (Modellantworten). Schreibt je Spiel <out>/<spiel>.events und <spiel>.player
(Rohdaten zum Nachschlagen) und druckt je Spiel eine Tabelle in Zeit-Fenstern:
  t     Fensteranfang in s
  state häufigster 'State:' der Spieler-Antworten im Fenster ('-' = keine Antwort)
  prog  höchster 'Progress:'-Wert im Fenster (Text, wie geschrieben)
  pl    Spieler-Antworten, fail = 'reply failed', ctl = Anteil Events eines Controllers
  flags M = 'menu screen unchanged', N = 'no progress signal', G = 'game over', X = Controller-Stopp
Am Ende: Sekunden je Zustand und 'tote Sekunden' (Fenster ohne steigenden Progress, Zustand nicht playing).
Nur Lesen, keine Annahmen über einzelne Spiele.
"""
import argparse
import ast
import collections
import json
import re
from pathlib import Path

HEAD = re.compile(r'^=== ([\d.]+) s, (\w+): (.*)$')


def key(g):
    """'game' or 'round/game' when a run plays several rounds (variants)."""
    return g['game'] if g.get('round', 'default') == 'default' and not ROUNDS[0] else f"{g.get('round')}/{g['game']}"


ROUNDS = [False]


def events(run):
    sheet = json.loads((run / 'sheet.json').read_text())
    ROUNDS[0] = len({g.get('round') for g in sheet}) > 1
    games = [key(g) for g in sheet]
    out, i = {}, 0
    for line in json.loads((run / 'log.txt').read_text()):
        d = line.get('data', '')
        if d.startswith('Events: ') and i < len(games):
            out[games[i]] = ast.literal_eval(d[len('Events: '):].strip())
            i += 1
    return games, out


def replies(run):
    """{game: [(t, role, label, text)]} from replies.txt ('##### game' starts a game)."""
    out, game, cur, rnd = collections.defaultdict(list), None, None, 'default'
    for line in (run / 'replies.txt').read_text(errors='replace').splitlines():
        if line.startswith('##### '):
            name = line[6:].strip()
            if name.startswith('round '):
                rnd = name[6:].strip()
            else:
                game = f'{rnd}/{name}' if ROUNDS[0] else name
            continue
        m = HEAD.match(line)
        if m and game:
            cur = [float(m[1]), m[2], m[3], '']
            out[game].append(cur)
        elif cur is not None:
            cur[3] += line + '\n'
    return out


def field(text, name):
    m = re.search(rf'^{name}:\s*(.*)$', text, re.M)
    return m[1].strip() if m else None


def num(s):
    m = re.search(r'-?\d+(?:\.\d+)?', s or '')
    return float(m[0]) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--bin', type=float, default=10)
    ap.add_argument('--out')
    a = ap.parse_args()
    run = Path(a.run)
    out = Path(a.out) if a.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    games, ev = events(run)
    rep = replies(run)
    for g in games:
        e = ev.get(g, [])
        pl = [r for r in rep.get(g, []) if r[1] == 'player']
        if out:
            (out / f'{g.replace("/", "__")}.events').write_text(''.join(f'{t:7.1f} {x}\n' for t, x in e))
            (out / f'{g.replace("/", "__")}.player').write_text(''.join(
                f'{t:7.1f} [{lab}] P={field(x, "Progress")} S={field(x, "State")} | {field(x, "ACTION")}\n'
                for t, _, lab, x in pl))
        end = max([t for t, _ in e] + [r[0] for r in pl] + [0])
        nb = int(end // a.bin) + 1
        print(f'\n## {g}  (bis {end:.0f} s, Fenster {a.bin:.0f} s)')
        print('    t  state       prog        pl fail ctl  flags')
        dead, per_state, best = 0.0, collections.Counter(), None
        for b in range(nb):
            lo, hi = b * a.bin, (b + 1) * a.bin
            ps = [r for r in pl if lo <= r[0] < hi]
            st = collections.Counter((field(r[3], 'State') or '?').split()[0].lower() for r in ps)
            state = st.most_common(1)[0][0] if st else '-'
            progs = [field(r[3], 'Progress') for r in ps]
            vals = [v for v in map(num, progs) if v is not None]
            top = max(vals) if vals else None
            rose = top is not None and (best is None or top > best)
            if top is not None:
                best = top if best is None else max(best, top)
            es = [x for t, x in e if lo <= t < hi]
            fail = sum('reply failed' in x for x in es)
            ctl = sum(x.startswith(('controller', 'writer', 'checker')) for x in es)
            flags = ''.join(sorted({'M' for x in es if x.startswith('menu screen unchanged')}
                                   | {'N' for x in es if x.startswith('no progress signal')}
                                   | {'G' for x in es if x.startswith('game over')}
                                   | {'X' for x in es if 'stopped' in x or x.startswith('ok:')}))
            per_state[state] += a.bin
            if not rose and state != 'playing':
                dead += a.bin
            print(f'{lo:5.0f}  {state:11s} {str(top if top is not None else "-"):11s} {len(ps):3d} {fail:4d} {ctl:3d}  {flags}')
        print(f'Sekunden je Zustand: {dict(per_state)}; tote Sekunden (kein Anstieg, nicht playing): {dead:.0f}')


if __name__ == '__main__':
    main()
