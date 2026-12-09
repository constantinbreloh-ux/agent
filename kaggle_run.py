"""Builds the notebook, runs it on Kaggle with the Qwen stack's inputs and GPU, and downloads its output.

python kaggle_run.py           build, push as a new version, wait, download output to runs/<version>/
python kaggle_run.py --fetch   only wait for and download the latest version
python kaggle_run.py --learn   the same for the learning notebook gga-learn (jam games attached), output to runs/gga-learn-<v>/
python kaggle_run.py --submit  as the first, then submit that version to the competition if it completed

Auth: the session proxy injects the real Kaggle token; the token below is only a placeholder.
"""
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import requests
from kagglesdk import KaggleClient
from kagglesdk.kernels.types.kernels_api_service import (
    ApiGetKernelRequest, ApiGetKernelSessionStatusRequest, ApiListKernelSessionOutputRequest, ApiSaveKernelRequest)

USER = 'constantinbreloh'
SLUG = 'gga-autopilot'
COMPETITION = 'generalist-gaming-agent'
LEARN = 'gga-learn'                                   # learning runs on the jam games; never submitted
JAM = 'alexchilton/gga-open-jam-games-test-set'       # 54 js13k games, 33 with score readers (learn/split.json)
# copy inputs (Qwen3.8-Flash-Next, its drafter, the Pennyroyal wheelhouse), GPU and image from this public notebook:
# its image has the Python 3.12 the Pennyroyal wheels need
TEMPLATE_USER, TEMPLATE = 'kozykappa', 'gga-lb-0-360'
here = Path(__file__).parent
api = KaggleClient(api_token=os.getenv('KAGGLE_API_TOKEN', 'KGAT_proxyinjected00000000000000')).kernels.kernels_api_client


def request(cls, **fields):
    r = cls()
    for k, v in fields.items():
        setattr(r, k, v)
    return r


def push(slug=SLUG):
    subprocess.run([sys.executable, str(here / 'make_notebook.py')], check=True)
    t = api.get_kernel(request(ApiGetKernelRequest, user_name=TEMPLATE_USER, kernel_slug=TEMPLATE)).metadata
    learn = slug == LEARN
    r = api.save_kernel(request(
        ApiSaveKernelRequest, slug=f'{USER}/{slug}', new_title='GGA learn' if learn else 'GGA AutoPILOT',
        text=(here / ('gga_learn.ipynb' if learn else 'gga_autopilot.ipynb')).read_text(),
        language='python', kernel_type='notebook', is_private=True, enable_gpu=True, enable_internet=False,
        machine_shape=t.machine_shape, docker_image=t.docker_image, competition_data_sources=t.competition_data_sources,
        model_data_sources=t.model_data_sources,
        dataset_data_sources=[*t.dataset_data_sources, *([JAM] if learn else [])], kernel_data_sources=[]))
    if r.error or r.invalid_model_sources or r.invalid_competition_sources or r.invalid_kernel_sources:
        sys.exit(f'push failed: {r.error} {r.invalid_model_sources} {r.invalid_competition_sources} {r.invalid_kernel_sources}')
    print(f'pushed version {r.version_number}: {r.url}', flush=True)
    return r.version_number


def wait(slug=SLUG):
    last = None
    while True:
        try:
            s = api.get_kernel_session_status(request(ApiGetKernelSessionStatusRequest, user_name=USER, kernel_slug=slug))
        except requests.HTTPError as e:
            if e.response is None or e.response.status_code not in (429, 500, 502, 503, 504):
                raise
            # Kaggle rate-limits status calls (429) and is sometimes briefly down (v44: 503): wait it out, the run
            # goes on regardless
            time.sleep(120)
            continue
        status = str(s.status).split('.')[-1]
        if status != last:
            print(time.strftime('%H:%M:%S'), status, s.failure_message or '', flush=True)
            last = status
        if status not in ('QUEUED', 'RUNNING', 'NEW_SCRIPT'):
            return status
        time.sleep(60)   # F63: a 30 s poll ran into 429 for hours


def fetch(version, slug=SLUG):
    out = here / 'runs' / (str(version) if slug == SLUG else f'{slug}-{version}')
    out.mkdir(parents=True, exist_ok=True)
    token, first = None, True
    while first or token:   # F78: the listing comes in pages (learn v30: 497 pictures hid learn.json)
        r = api.list_kernel_session_output(request(ApiListKernelSessionOutputRequest, user_name=USER, kernel_slug=slug,
                                                   page_size=500, **({'page_token': token} if token else {})))
        if first:
            (out / 'log.txt').write_text(r.log or '')
        first, token = False, getattr(r, 'next_page_token', None) or None
        for f in r.files:
            if f.file_name.endswith(('.txt', '.parquet', '.json', '.jsonl', '.py', '.webm', '.log', '.jpg')):
                (out / f.file_name).parent.mkdir(parents=True, exist_ok=True)   # videos sit in one folder per game
                urllib.request.urlretrieve(f.url, out / f.file_name)
    print(f'output in {out}: {sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())}')


def submit(version, slug=SLUG):
    """Submits a completed version of the notebook to the competition (its submission.parquet)."""
    from kagglesdk.competitions.types.competition_api_service import ApiCreateCodeSubmissionRequest
    competitions = KaggleClient(api_token=os.getenv('KAGGLE_API_TOKEN', 'KGAT_proxyinjected00000000000000')).competitions.competition_api_client
    r = competitions.create_code_submission(request(
        ApiCreateCodeSubmissionRequest, competition_name=COMPETITION, kernel_owner=USER, kernel_slug=slug,
        kernel_version=int(version), file_name='submission.parquet', submission_description=f'{slug} v{version}'))
    print(f'submitted {slug} v{version}: {r.message} (ref {r.ref})', flush=True)


if __name__ == '__main__':
    slug = LEARN if '--learn' in sys.argv else SLUG
    version = 'latest' if '--fetch' in sys.argv else push(slug)
    status = wait(slug)
    fetch(version, slug)
    if '--submit' in sys.argv and slug == SLUG and version != 'latest':
        if status == 'COMPLETE':
            submit(version, slug)
        else:
            print(f'not submitted: the run ended {status}', flush=True)
