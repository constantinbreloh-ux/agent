# Project rules

- Ask the user before every `python kaggle_run.py` push: each push starts a GPU run on Kaggle and uses their weekly quota.
- Commit and push finished work on the development branch without asking (tests green first). Test-run settings in `notebook/learn.py` (GAMES, ATTEMPTS) may be committed; reset them to `GAMES = None`, `ATTEMPTS = 4` before a full run.
- Keep the exploration state in `WORKGRAPH.md` (goal, subgoals, findings, failed attempts with reasons, plan, folded history notes; after Self-Context, arXiv 2612.01681). Update it as findings change, and read it first after a context compaction or in a new session.
