"""Builds gga_autopilot.ipynb from the repo files: python make_notebook.py, then import it in Kaggle.
python make_notebook.py --baseline builds gga_baseline.ipynb: the official Gemma starter's agent on vLLM."""
import json
import sys
from pathlib import Path

here = Path(__file__).parent
cells = [
    ('markdown', '# GGA AutoPILOT: Gemma 4 31B with macros and live controllers\n'
                 'Inputs: the competition data and gemma-4-31b-it-qat-w4a16-ct. Accelerator: RTX Pro 6000. '
                 'Internet: off. Built by `make_notebook.py`, do not edit here.'),
    ('code', (here / 'notebook/setup.py').read_text()),
    ('code', '%%writefile /kaggle/working/autopilot.py\n' + (here / 'autopilot.py').read_text()),
    ('code', (here / 'gemma.py').read_text()),
    ('code', (here / 'notebook/play.py').read_text()),
    ('code', (here / 'notebook/submit.py').read_text()),
]
name = 'gga_autopilot.ipynb'
if '--baseline' in sys.argv:
    cells = [
        ('markdown', '# GGA baseline: the official Gemma 4 31B starter agent, served by vLLM\n'
                     'One screenshot in, one action out; no controllers. Inputs: the competition data, '
                     'gemma-4-31b-it-qat-w4a16-ct and gga-vllm-wheels. Built by `make_notebook.py --baseline`.'),
        ('code', (here / 'notebook/setup.py').read_text()),
        ('code', (here / 'notebook/baseline_agent.py').read_text()),
        ('code', (here / 'notebook/baseline_play.py').read_text()),
        ('code', (here / 'notebook/submit.py').read_text()),
    ]
    name = 'gga_baseline.ipynb'
notebook = {
    'cells': [{'cell_type': kind, 'metadata': {}, 'source': src.splitlines(keepends=True),
               **({'outputs': [], 'execution_count': None} if kind == 'code' else {})} for kind, src in cells],
    'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}},
    'nbformat': 4, 'nbformat_minor': 5,
}
(here / name).write_text(json.dumps(notebook, indent=1))
print('wrote', name)
