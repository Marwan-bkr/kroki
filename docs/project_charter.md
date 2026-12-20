# Latent Doodle Diffusion – Project charter

## Purpose

Prove, numbers in hand, what each of four generation mechanisms (**VAE → GAN → DDPM → latent diffusion**)
adds to drawing doodles from the Quick, Draw! data set, using **one shared evaluation protocol**
(classifier trained once, fixed 16-seed list, 1 000 images, case-by-case and error analyses).

## Objectives

1. Train level 0 (VAE, trained on the A/B set) as the *reference* generator.
2. Add one mechanism at a time — level 1 GAN, level 2 DDPM/DDIM, level 3 latent diffusion
   (fiche de thème extension: diffusion *in the VAE latent space*).
3. Judge every level with the same frozen protocol (classifier, grids, FID/KID, timing).
4. Record one row per run in `results.csv` and recompute everything via `eval.py`.

## Scope

- **In**: 3-class benchmark (`cat/tree/apple`, 9 000 imgs) for the classifier/GAN/DDPM; 49-class A/B set
  (~147 000 imgs) for the VAE and latent diffusion; four generators; evaluation/metrics; 4-page report.
- **Out**: human test (not conducted for this run), video (not produced), ControlNet/SD-Turbo, LoRA/DreamBooth,
  LLM/agent track (not required by the chosen theme).
- **Hardware**: CUDA GPU only (CPU deliberately disabled in `src/common.py`); ≤30-min training per level.

# 

## Timeline (subject deadlines)

| Date         | Milestone             |
| ------------ | --------------------- |
| 06 Dec 23:59 | Fiche de thème (done) |
| 11 Dec       | levels 0 & 1 working  |
| 20 Dec 23:59 | git repo, report      |

## Repo & workflow

- Remote: <https://github.com/Marwan-bkr/kroki.git>
- Branch strategy, commit cadence (≥10 commits over ≥3 days), PR flow and code-style rules: see `CONTRIBUTING.md`.

## Cost log (scaffold — subject: any paid cost is measured and declared)

| Item                      | Detail                                                                                                                                                 | Cost     |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | -------- |
| Azure ML compute instance | **Standard_NC4as_T4_v3** — 4 vCPU, 28 GB RAM, 176 GB disk, NVIDIA T4 GPU (16 GB) — connected to a local VS Code runtime via the **Azure ML extension** | `11.84€` |
| LLM API usage             | Scaleway LLM provider — Deepseek V4 Flash 0731                                                                                                         | `~3€`    |
| GitHub Copilot            | ~150 credits                                                                                                                                           | `~1.50€` |
| **Total**                 |                                                                                                                                                        | `16€`    |

## AI assistance log

Drafted entries, to adjust with exact dates/scope before submission.

| Where                         | What the assistant did                                                                               |
| ----------------------------- | ---------------------------------------------------------------------------------------------------- |
| notebooks/00–06               | scaffolding the code cells and the comprehension-scaffolded markdown (structure, seeds, metric glue) |
| src/*.py                      | drafting the shared glue and the hand-written components (VAE loss, scheduler, DDIM sampler)         |
| eval.py                       | drafting the metric-recompute script                                                                 |
| REPORT.md / README.md / docs/ | drafting the report, the reproduction guide and this charter; figures referenced from `evidence/`    |
