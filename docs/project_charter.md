# Latent Doodle Diffusion – Project charter

## Purpose
Prove, numbers in hand, what each of four generation mechanisms (VAE → GAN → DDPM → latent diffusion)
adds to drawing doodles from the Quick, Draw! data set, using a single shared evaluation protocol.

## Objectives
1. Train level 0 (VAE) as the reference generator.
2. Add one mechanism at a time (level 1 GAN, level 2 DDPM, level 3 latent diffusion).
3. Judge every level with the same frozen protocol (classifier, grids, FID/KID, human test, timing).
4. Record one row per run in `results.csv` and recompute everything via `eval.py`.

## Scope
- **In**: 3 classes of 28×28 grayscale doodles; four generators; evaluation/metrics; report and video.
- **Out**: conditioning, ControlNet/SD-Turbo, LoRA/DreamBooth, LLM/agent track (subject: not required).
- **Hardware**: laptop only; ≤30 min training per level (subject rule).

## Team and responsibilities
- **Marwan** – level 2 DDPM + hand-written DDIM sampler; `eval.py`.
- **Ines** – level 0 VAE + classifier; human test.
- **Fethi** – level 1 GAN; level 3 latent diffusion.
- **All** – review PRs, keep `results.csv` honest, record the video per-level as each level works.

## Timeline (subject deadlines)
| Date | Milestone |
|------|-----------|
| 06 Dec 23:59 | Fiche de thème (done) |
| 11 Dec | levels 0 & 1 working |
| 20 Dec 23:59 | git repo, report, video |

## AI assistance log (assignment: declare every use)
| Where | What the assistant did |
|-------|------------------------|
| notebooks/00-05 | *(fill in)* initial scaffolding of code and pedagogical explanations |
| eval.py | *(fill in)* drafting the metric-recompute script |
| REPORT.md | *(fill in)* drafting structure; numbers always from results.csv |
