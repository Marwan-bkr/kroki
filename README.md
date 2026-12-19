# Latent Doodle Diffusion — Generative Quick, Draw!

A four-level generative image pipeline: **VAE → GAN → DDPM → Latent Diffusion**, all trained on the same
[Quick, Draw!](https://www.kaggle.com/datasets/ashishjangra27/doodle-dataset) renderized data set and judged by the **same protocol**.

> Course: *IA Générative · DATA&IA APP* — "Un système génératif qui se mesure"
> Team MIF: Marwan, Ines, Fethi · Parcours **Image** · Thème validé par la fiche de thème du 6 déc. 2026

## Authors
- MIF, Marwan
- MIF, Ines
- MIF, Fethi

## Prerequisites
- Python 3.10+ (no GPU required; everything fits on a laptop within ~30 min/level)
- `torch`, `torchvision`, `numpy`, `matplotlib`, `Pillow`, `torchmetrics`, `scikit-learn`, `pandas`
- Recommended: a virtual environment
  ```bash
  python3 -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt
  ```

## Dataset
| Item            | Value |
|-----------------|-------|
| Name            | Doodle Dataset (Quick, Draw! renderized PNGs) |
| URL             | https://www.kaggle.com/datasets/ashishjangra27/doodle-dataset |
| License         | CC BY 4.0 |
| Download date   | 2026-12-04 |
| Size            | ~500 Mo (full set), 3 classes × 3 000 = 9 000 images used |
| Image size      | Native 254×254 `L` (grayscale); resized to **28×28** for the protocol |

We use **3 classes** (chosen below) so every level trains in under 30 minutes on a laptop, per the subject's protocol rules.

## Levels (each = one notebook)
| Level | Notebook | What it learns |
|-------|----------|----------------|
| 0 | `notebooks/01_level0_VAE.ipynb` | Reference auto-encoder (ELBO) |
| 1 | `notebooks/02_level1_GAN.ipynb` | Adversarial generator (DCGAN) |
| 2 | `notebooks/03_level2_DDPM.ipynb` | Small DDPM + hand-written DDIM sampler |
| 3 | `notebooks/04_level3_latent_diffusion.ipynb` | Diffusion in the VAE latent space (fiche de thème extension) |

`notebooks/00_setup_data.ipynb` loads the data once and caches the 28×28 tensors.
`notebooks/05_evaluation.ipynb` runs the shared protocol (classifier, grids, FID, timing) and appends to `results.csv`.

## Protocol (identical for every level)
- Same 3 classes, same 28×28 size, same training split, same 1 000 generated images.
- A **fixed seed list**, written before measuring, is shared across levels.
- A classifier trained **once** on real images judges every level.
- Metrics: classifier accuracy, coverage/diversity, FID/KID, human test, train time & ms/100 images.

## Reproduction procedure
1. Clone the repository:
   ```bash
   git clone <your-remote>/genai-image-replate.git
   cd genai-image-replate
   ```
2. Point datasets at your extracted Quick, Draw! PNG folders. Edit `notebooks/00_setup_data.ipynb`
   (the `DATA_ROOT` cell) to your local `archive/doodle` path, or set `DRAWING_DIRS` to any
   folder of `<class-name>/<id>.png` subfolders.
3. Run the notebooks **in order**:
   ```bash
   jupyter nbconvert --to notebook --execute notebooks/00_setup_data.ipynb
   # …then 01 → 02 → 03 → 04 → 05
   ```
   Each level notebook saves its model weights, its 16-image grid and its metrics into `src/checkpoints/`
   and `evidence/`.
4. Recompute every number in the report from scratch (no saved predictions needed):
   ```bash
   python eval.py --results results.csv
   ```
5. (Optional) Export grids as a contact sheet / animation for the video:
   ```bash
   python eval.py --make-grids
   ```

## Repository layout (adapted from the `replate` template)
```
genai-image-replate/
├── README.md            ← this file
├── REPORT.md            ← 4-page evaluation report (levels 0→3)
├── CONTRIBUTING.md      ← team git workflow (branches, cadence, PRs)
├── LICENSE              ← MIT
├── requirements.txt     ← dependencies
├── eval.py              ← recomputes every reported number
├── results.csv          ← one row per training / sampling run (seed + date)
├── notebooks/           ← comprehension-scaffolded .ipynb (levels 0–3 + setup + eval)
├── src/                 ← reusable code (models, sampler, scheduler, metrics)
├── docs/                ← project charter, data dictionary, workflow diagram
└── evidence/            ← grids and screenshots referenced by REPORT.md
```

## Evidence
All generated grids, training curves and screenshots required for the evaluation live in `evidence/`
and are referenced by `REPORT.md`.

---

*For missing values, replace the relevant placeholders before committing.*
