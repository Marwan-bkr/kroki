# Contributing to Latent Doodle Diffusion

## Branch strategy
- `main` – stable, only what is merged and verified.
- `dev` – integration branch for daily commits.
- Feature branches: `feature/<short-description>` (e.g. `feature/l3-latent-sampler`).

## Commit cadence
- Minimum **10 commits** spread over at least **3 different days** (assignment requirement).
- Each commit is atomic (one logical change) with a clear message, e.g. `feat(level2): hand-written DDIM sampler`.

## Pull-request workflow
1. Push your feature branch to GitHub.
2. Open a PR against `dev`.
3. Request review from a teammate.
4. After approval, merge into `dev`.
5. When the whole pipeline reproduces cleanly, merge `dev` → `main`.

## Code-style & documentation
- Follow PEP 8 for Python; keep notebook code cells short and genuinely explained.
- Any metric number that appears in `REPORT.md` must come from `eval.py`/`results.csv` — never hand-typed.
- Update `README.md` / `REPORT.md` when you change the workflow or add a run.

## Declaring AI assistance (assignment rule)
Log every use of an AI assistant (what for, where) in `docs/project_charter.md` → *AI assistance log*.

## Issue tracking
Use the GitHub issue template. Tag with `bug`, `enhancement`, or `documentation`.
