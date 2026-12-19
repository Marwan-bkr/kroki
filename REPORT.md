# Latent Doodle Diffusion – Report (max 4 pages)

**Team MIF**: Marwan, Ines, Fethi — **Parcours**: Image — **Data set**: Quick, Draw! (CC BY 4.0)
**Question**: how much does each added generation mechanism improve the doodles we generate, measured by one single protocol?

## 1. Problem statement & justification
We want a generative system that turns 28×28 doodle sketches into new, recognizable drawings of a given class.
We build four increasingly advanced generators — VAE, GAN, DDPM, and latent diffusion — and measure **the same
metrics** on **the same data, size, classes and number of generated images**, so that every improvement (or regression)
can be attributed to **one change at a time** between levels.

## 2. Dataset description
- **Name / source**: Doodle Dataset – https://www.kaggle.com/datasets/ashishjangra27/doodle-dataset
- **License**: CC BY 4.0 · **Download date**: 2026-12-04 · **Size**: ~500 Mo (full), 9 000 used
- **Classes kept**: `cat`, `tree`, `apple` (3 classes × 3 000 renderized doodles, 254×254 `L` → 28×28)
- **Schema**: `<class>/<drawing_id>.png` — binary ink strokes rasterized; images are `L` (grayscale) PNGs.
- **Split**: 80/20 train/val per class, seeded before any measurement (protocol rule: test set frozen).

## 3. Processing workflow
```mermaid
flowchart TD
    A[Quick Draw PNGs 254x254] --> B[Resize to 28x28 + normalize]
    B --> C[Pick 3 classes - cache tensors]
    C --> D[Train one classifier on real images]
    C --> E[Level 0 VAE]
    E --> F[Level 1 GAN]
    F --> G[Level 2 DDPM]
    G --> H[Level 3 Latent Diffusion]
    D --> I[Judge all levels - evaluate]
    E --> I
    F --> I
    G --> I
    H --> I
    I --> J[results.csv + grids]
```

### Technical choices
- **Framework**: PyTorch (dynamic graphs, easy custom loss/sampler; the subject asks for one *no-framework* component
  and we hand-write the DDIM sampler and the VAE loss).
- **Level 0 – VAE**: Gaussian latent (z~16) + β=1 ELBO; the *reference* the others are compared against.
- **Level 1 – DCGAN**: same data/size; monitored for collapse (the subject's known pitfall).
- **Level 2 – DDPM**: linear noise schedule (T=1000), hand-written forward/sampling and **DDIM** (faster, FID compared by #steps).
- **Level 3 – Latent diffusion**: DDPM/DDIM trained **in the VAE's latent space** (fiche de thème) → faster training/inference than pixel DDPM.
- **Classifier**: one LeNet-style net trained once on *real* images, reused to judge all levels (protocol rule).
- **FID/KID**: `torchmetrics` (one line, allowed by the subject).

## 4. Data-quality issues
| Issue | Affected rows | Remedy |
|-------|---------------|--------|
| Class imbalance / very long tail | all classes | we keep only 3 unambiguous classes |
| Ink is sparse (near-blank 28×28) | many doodles | keep images with >1% nonzero pixels; threshold binarize |
| Native size 254→28 distortion | all | resize + center-crop on ink bounding box to preserve shape |
| Train/test contamination | none | split by drawing id with a fixed seed, written before measuring |

## 5. Results
*(Auxiliary numbers to be filled from `results.csv`/`eval.py` output; each level = one row.)*

| Level | Model | Classifier acc. | Coverage | FID | Train time | ms/100 imgs |
|-------|-------|-----------------|----------|-----|------------|-------------|
| 0 | VAE | — | — | — | — | — |
| 1 | DCGAN | — | — | — | — | — |
| 2 | DDPM (T=1000) | — | — | — | — | — |
| 3 | Latent DDPM | — | — | — | — | — |

- **Key finding 1**: *(e.g.) DDPM beats VAE accuracy but is slowest; latent diffusion recovers most of the DDPM quality in a fraction of the time.*
- **Key finding 2**: *(e.g.) note where a level does NOT help — that is an equally valid result.*

### Comparison case-by-case
Beyond averages, we track the **number of cases improved vs. degraded** when moving from level N to N+1,
and a **5-error analysis per level** (images the classifier mislabels) is included in `evidence/`.

### Limitations
Only 3 classes, 28×28, laptop-scale training (≤30 min per level). No conditioning, no ControlNet/SD-Turbo (out of scope).
FID on 1 000 images is noisy; we therefore also report KID and a human "real or generated?" test.

## 6. Scalability discussion
If we moved from 3 to 20 classes and 28→64 px (≈ 44× more pixels and ~7× more classes), the DDPM and latent models
would need a GPU and longer schedules; per the protocol we keep the same number of generated images (1 000) so
FID stays comparable. Time scales roughly linearly in image area and steps.

## 7. Evidence
| # | Description | File |
|---|-------------|------|
| 01 | 16-image grid, level 0 (VAE) | `evidence/grid_level0_vae.png` |
| 02 | 16-image grid, level 1 (GAN) | `evidence/grid_level1_gan.png` |
| 03 | 16-image grid, level 2 (DDPM) | `evidence/grid_level2_ddpm.png` |
| 04 | 16-image grid, level 3 (latent DDPM) | `evidence/grid_level3_latent.png` |
| 05 | Classifier training curve (real images) | `evidence/classifier_curve.png` |
| 06 | Train loss curves per level | `evidence/curves_level{N}.png` |
| 07 | Error analysis (5 mislabeled per level) | `evidence/errors_level{N}.png` |
| 08 | Human test tally | `evidence/human_test.csv` |

*Replace placeholders with real values before converting to PDF. Use of AI assistants is declared in `docs/project_charter.md`.*
