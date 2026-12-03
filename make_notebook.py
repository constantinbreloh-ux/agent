"""Builds the notebooks from the repo files: python make_notebook.py, then import them in Kaggle.

gga_autopilot.ipynb  the submission: setup, agent, sample-game measurements, the inference server
gga_learn.ipynb      learning runs on the jam games (notebook/learn.py), with learn/split.json; never submitted
"""
import json
from pathlib import Path

here = Path(__file__).parent
agent = [
    ('code', (here / 'notebook/setup.py').read_text()),
    ('code', '%%writefile /kaggle/working/autopilot.py\n' + (here / 'autopilot.py').read_text()),
    ('code', (here / 'qwen.py').read_text()),
]
notebooks = {
    'gga_autopilot.ipynb': [
        ('markdown', '# GGA AutoPILOT: Qwen3.8-Flash-Next with macros, live controllers and Jeff\n'
                     'Inputs: the competition data, dfranzen/intel-qwen3.8-flash-next-w4a16-autoround, '
                     'dfranzen/albucino-qwen3-8-flash-next-drafter and dfranzen/pennyroyal-v253. Accelerator: RTX Pro 6000. '
                     'Internet: off. Built by `make_notebook.py`, do not edit here.'),
        *agent,
        ('code', (here / 'notebook/play.py').read_text()),
        ('code', (here / 'notebook/submit.py').read_text()),
    ],
    'gga_learn.ipynb': [
        ('markdown', '# GGA learn: the agent on the jam games, judged by their score readers\n'
                     'Inputs as gga-autopilot, plus alexchilton/gga-open-jam-games-test-set. Built by `make_notebook.py`.'),
        *agent,
        ('code', 'SPLIT = ' + (here / 'learn/split.json').read_text() + '\n\nimport json\nTEMPLATES = json.loads('
                 + repr((here / 'learn/templates.json').read_text()) + ')\n\n' + (here / 'notebook/learn.py').read_text()),
    ],
}
for name, cells in notebooks.items():
    notebook = {
        'cells': [{'cell_type': kind, 'metadata': {}, 'source': src.splitlines(keepends=True),
                   **({'outputs': [], 'execution_count': None} if kind == 'code' else {})} for kind, src in cells],
        'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}},
        'nbformat': 4, 'nbformat_minor': 5,
    }
    (here / name).write_text(json.dumps(notebook, indent=1))
    print('wrote', name)
