# Instructions for Claude

- Read `SPEC.md` first: goal, pipeline, data contracts, decisions, milestones, status log.
- Code lives in `src/bjjvision/` (src layout). Constants go in `src/bjjvision/config.py` only;
  never redefine labels, keypoint names or thresholds elsewhere.
- Do not read `data/` or `models/` (large, gitignored). Never commit video, frames or weights.
- Run tests with `venv/Scripts/python -m pytest -q` (Windows venv in the repo root).
- After finishing a task: run the tests, then update the milestone checkboxes and the status log
  in `SPEC.md`.

## How the user works
- Keep explanations very brief and structured. Report what changed and test results, not file
  dumps.
- Build one module at a time. Check with the user before big design changes or before deleting
  anything non-trivial.
- Small, focused commits. Don't push without asking.
- GPU work happens in Colab (`notebooks/`); the user pastes back summaries, never frames.
