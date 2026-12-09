# Project rules

- Ask the user before every `python kaggle_run.py` push: each push starts a GPU run on Kaggle and uses their weekly quota.
- Commit finished work on the development branch without asking (tests green first). Test-run settings in `notebook/learn.py` (GAMES, ATTEMPTS) may be committed; reset them to `GAMES = None`, `ATTEMPTS = 4` before a full run.
- Review loop before every push (user rule): after each build, send the change to the review session (session_01ErpFZT3othnGzh6Co23gHg, branch `claude/review-loop`) with its goal, the diff or the changed code, and the test result. It answers "Go" or names improvements/problems. Fix them and send again, in a loop, until it confirms the goal of the change is reached. Only then push the commits, or go back to the user when the loop cannot settle it (a design question, a disagreement, a Kaggle run needed). No push without the review session's Go.
- Keep the exploration state in `WORKGRAPH.md` (goal, subgoals, findings, failed attempts with reasons, plan, folded history notes; after Self-Context, arXiv 2612.01681). Update it as findings change, and read it first after a context compaction or in a new session.
