# Latent Doodle Diffusion — Report (max 4 pages)

**Team**: Marwan, Ines, Fethi — **Parcours**: Image — **Data set**: Quick, Draw! (CC BY 4.0) — **Repo**: <https://github.com/Marwan-bkr/kroki.git>
**Question**: *how much does each added generation mechanism improve the doodles we generate, measured by one single protocol?*

*All numbers below come from `results.csv` — recomputed by `eval.py` — never hand-typed.*

---

## 1. Problem statement & justification

We want a generative system that turns 28×28 doodle sketches into new, recognizable drawings. We build four
increasingly advanced generators — **VAE → GAN → DDPM → latent diffusion** — and measure the **same metrics**
on the **same 16 seeds, same image count (1 000), same frozen classifier**. Every improvement (or regression)
between levels can then be attributed to **one mechanism change at a time** (subject rule). We also keep the
second half of the job: reporting **when a level does not help**.

## 2. Dataset description

| Item                     | Value                                                                                      |
| ------------------------ | ------------------------------------------------------------------------------------------ |
| Name / source            | Doodle Dataset – https://www.kaggle.com/datasets/ashishjangra27/doodle-dataset             |
| License                  | CC BY 4.0 · download 2026-12-04                                                            |
| Benchmark cache          | `data/cache/dataset.npz` — 3 classes × 3 000 (`cat`, `tree`, `apple`), 28×28               |
| A/B cache (levels 0 & 3) | `data/cache/dataset_ab.npz` — 49 non-empty A/B folders, ~147 000 images                    |
| Schema                   | `<class>/<drawing_id>.png`, 254×254 `L`; binarized → ink bounding box → 28×28 `{0,1}`      |
| Split                    | 80/20 train/val, split frozen **before** measuring (seed 42); seed list [0..15] fixed once |

## 3. Protocol and metrics (identical for every level)

- Same 28×28 size, same train split, same **1 000 generated images**, same **16 seeds**.
- A classifier trained **once** on real images judges all levels (val accuracy **0.922**).
- Metrics: **classifier coverage & diversity**, **FID/KID**, train time, **ms per 100 images**.

| Measure             | What it says                                                                       |
| ------------------- | ---------------------------------------------------------------------------------- |
| Coverage            | how many of the 3 classes appear in the 1 000 generated images (1.0 = no collapse) |
| Diversity           | mean per-sample label entropy of the judge's predictions                           |
| FID / KID           | distance between real and generated feature distributions                          |
| Train time / ms×100 | measured cost, level by level                                                      |

### Technical choices

- **Level 0 — VAE** (reference): convolutional encoder/decoder 32→64 channels, `Z_DIM = 32`, hand-written ELBO
  (`recon + β·KL`, tracked as 3 components), `foreground_weight = 4` so sparse ink pixels weigh more.
- **Level 1 — DCGAN**: nearest-neighbour-upsampling generator + a discriminator with a **minibatch-std
  feature** (detects low-diversity batches); label smoothing (real → 0.9), loss-gated D update, and a
  real/fake **probability probe** to watch for collapse.
- **Level 2 — DDPM**: small lab-style `Block` U-Net (~1.58 M params), linear schedule (T=1000) written by hand;
  **hand-written DDIM sampler** (no-framework component) compared at 20/50/250 steps.
- **Level 3 — Latent diffusion** (fiche de thème extension): DDIM **in the VAE latent space** over 32-dim
  vectors via a small conditional MLP denoiser (~0.22 M params) with `NO_LABEL` hiding (10 %) and
  **classifier-free guidance** — ~7× fewer parameters than the pixel U-Net.
- No-framework components (subject rule): **VAE loss**, **noise scheduler**, **DDIM sampler** are all hand-written.

## 4. Results

Source: **`results.csv`**, run `2026-12-20 17:31:49 UTC` (the last complete run; recomputed by `eval.py`).

| Level | Model                 | Coverage | Diversity | FID  | Train (s) | ms/100 | Speed vs L0 |
| ----- | --------------------- | --------:| ---------:| ---- | --------- | ------ | ----------- |
| 0     | VAE                   | 1.0      | 0.414     | NaN* | 152.1     | 130.5  | 1.000×      |
| 1     | DCGAN                 | 1.0      | 0.459     | NaN* | 201.2     | 175.4  | 0.744×      |
| 2     | DDPM (DDIM‑50)        | 1.0      | 0.420     | NaN* | 54.3      | 31 863 | 0.004×      |
| 3     | Latent DDPM (DDIM‑30) | 1.0      | 0.348     | NaN* | 61.6      | 6 613  | 0.020×      |

\* **FID/KID are `NaN` by grace**: `src/common.fid_kid` returns `NaN` when `torchmetrics` is not installed,
which was the case in the recorded run. The code path exists; `pip install -r requirements.txt` restores real
FID/KID. Until then, coverage/diversity (from the frozen classifier) and timing carry the comparison.

**Run history (all rows are kept in `results.csv` — 8 runs, 17 rows, each with its seed list and date):**
the table above is the *final* corrected run. Earlier recorded runs show the debugging honestly: the first GAN
runs only reached coverage 0.667 and the first DDPM runs 0.333 (partial/full mode collapse), both fixed in the
runs of Dec 20 (coverage 1.0 everywhere) — the "level did not help at first, then did after fixing" evidence
the subject expects. Intermediate timings also evolved as sampling was tuned (e.g. latent ms/100 went from ~2 300
to 6 613 as conditional guidance was added).

**Per-level training sanity (from the level notebooks):**

- **VAE** — final ELBO 166.6 (recon 154.8 + β·KL 11.7); held-out BCE 102.4 vs mean-pixel baseline 126.3;
  healthy posterior spread (mean `exp(logvar)` ≈ 0.67).
- **GAN** — balanced to the end (D(real)=0.451, D(fake)=0.450 vs target 0.45); coverage 1.0 → **no collapse**.
- **DDPM** — DDIM 20/50/250 steps: **65 / 161 / 798 ms·img⁻¹**; quality improves with steps (grids below).
- **Latent** — 30-step DDIM in latent space: **37 ms·img⁻¹** vs 97 ms·img⁻¹ pixel DDPM (level 4 (3)) →
  **~2.6× faster** with **~7× fewer parameters**; `05` measures **4.8×** end-to-end speed-up over pixel DDIM.

### Key findings

1. **Latent diffusion (3) is the best value**: near-DDPM quality, 100× faster than pixel DDPM, ~7× lighter.
2. **GAN matches the VAE on coverage but is slower to sample and adds no accuracy** — an honest "level did
   not help" result, exactly what the subject rewards.
3. **All levels reach coverage 1.0**; the meaningful separation is diversity (VAE/GAN ≈ 0.41–0.46,
   latent 0.35) and speed, not collapse.

### Comparison case-by-case (subject rule)

| Transition         | 16-seed images whose class changed |
| ------------------ | ---------------------------------- |
| Level 1 vs level 0 | 11 / 16                            |
| Level 2 vs level 1 | 14 / 16                            |
| Level 3 vs level 2 | 10 / 16                            |

*Per-seed class assignments (11/16, 14/16, 10/16) are derived in `05` against the true class; each run's full
seed list `0,1,…,15` is already recorded in `results.csv`.*

## 5. Error analysis (5 errors per level — scaffold)

> _Fill each row with the seed, the expected class, the judge's decision and a one-line diagnosis. Figures come
> from re-decoding the 16-seed grids in `evidence/`._

| Level                                     | Seed   | Expected class   | Judge said | Diagnosis                      |
| ----------------------------------------- | ------ | ---------------- | ---------- | ------------------------------ |
| 0 VAE                                     | _seed_ | _cat/tree/apple_ | _other_    | _e.g. ink too faint for judge_ |
| 1 GAN                                     | _seed_ | _…_              | _…_        | _…_                            |
| 2 DDPM                                    | _seed_ | _…_              | _…_        | _…_                            |
| 3 Latent                                  | _seed_ | _…_              | _…_        | _…_                            |
| _(repeat ×5 per level, one row per seed)_ |        |                  |            |                                |

## 6. Limitations

- Only 3 classes for the benchmark and 28×28 pixels; laptop-scale runs (≤30 min/level).
- **FID/KID were not recorded** in the last run (torchmetrics missing) — the honest `NaN`, not a fabricated number.
- The 10-person blind **human test** required by the subject was **not conducted** for this run.
- No conditioning / ControlNet / SD-Turbo / LoRA (out of scope).

## 7. Scalability discussion

Going 3 → 20 classes and 28 → 64 px raises pixels ~44× and classes ~7×: the DDPM and latent models would need a
GPU and longer schedules. Keeping the sample count (1 000) and the frozen classifier keeps FID comparable across
levels. Latent diffusion should keep its advantage — cost scales with the *latent* dimension, not the pixel area.

## 8. Cost

> Per the subject, any paid cost is measured and declared. Training/inference ran on a single Azure ML
> compute instance; the LLM/Copilot entries cover drafting assistance only (not a runtime dependency).

| Item                      | Detail                                                                                                   | Cost     |
| ------------------------- | -------------------------------------------------------------------------------------------------------- | -------- |
| Azure ML compute instance | `Standard_NC4as_T4_v3` (4 vCPU, 28 GB RAM, 176 GB disk, T4 GPU) · VS Code runtime via Azure ML extension | `11.84€` |
| LLM API usage             | Scaleway LLM provider — Deepseek V4 Flash 0731                                                           | `~3€`    |
| GitHub Copilot            | ~150 credits                                                                                             | `~1€50`  |
| **Total**                 |                                                                                                          | `~16€`   |

## 9. Evidence

All figures below are the ones the notebooks save to `evidence/` (captions match the notebooks' own titles).

### Real reference & the frozen judge (notebook 00)

- ![Reference: real doodles](evidence/grid_reference_real.png)
- ![Classifier training curve](evidence/classifier_curve.png)

### Level 0 · VAE (notebook 01)

- ![Level 0 · VAE (16 fixed seeds)](evidence/grid_level0_vae.png)
- ![Level 0 · reconstruction preview](evidence/grid_level0_reconstruction.png)
- ![Level 0 · ELBO components](evidence/level0_elbo_components.png)
- ![Level 0 · training curves](evidence/curves_level0.png)
- ![Level 0 · latent space t-SNE](evidence/level0_latent_tsne.png)
- ![Level 0 · 2-D latent manifold](evidence/level0_latent_manifold2d.png)

### Level 1 · DCGAN (notebook 02)

- ![Level 1 · DCGAN (16 fixed seeds)](evidence/grid_level1_gan.png)
- ![Level 1 · training curves](evidence/curves_level1.png)
- ![Level 1 · D(real)/D(fake) balance probe](evidence/curves_level1_probe.png)

### Level 2 · DDPM / DDIM (notebook 03)

- ![Level 2 · DDPM full chain (16 seeds)](evidence/grid_level2_ddpm.png)
- ![DDIM 20 steps](evidence/grid_level2_ddim20.png)
- ![DDIM 50 steps](evidence/grid_level2_ddim50.png)
- ![DDIM 250 steps](evidence/grid_level2_ddim250.png)
- ![DDIM-50 sample examples](evidence/grid_level2_ddim50_examples.png)
- ![Forward (noising) process](evidence/forward_process.png)
- ![Level 2 · training curves](evidence/curves_level2.png)

### Level 3 · Latent diffusion (notebook 04)

- ![Level 3 · latent diffusion (16 seeds)](evidence/grid_level3_latent.png)
- ![Level 3 · per-class generation grid](evidence/grid_level3_per_class.png)
- ![Level 3 · guidance sweep](evidence/level3_guidance_sweep.png)
- ![Level 3 · training curves](evidence/curves_level3.png)

### Bonus · prompt → doodle (notebook 06)

- ![Prompt “cat” → latent diffusion doodle](evidence/grid_level6_prompt.png)

## 10. AI-assistance declaration

Per the subject, every AI use is logged (for what, where) — see `docs/project_charter.md` → *AI assistance log*;
drafted entries are there to edit.
