# Latent Doodle Diffusion — a generative system that measures itself

A four-level generative image pipeline — **VAE → GAN → DDPM → Latent Diffusion** — that turns
[Quick, Draw!](https://www.kaggle.com/datasets/ashishjangra27/doodle-dataset) doodles into new drawings,
where **every level is judged by the same frozen protocol** so that what each mechanism adds (or fails to add)
is measured, not guessed.

> Course: **IA Générative · DATA&IA APP** — *"Un système génératif qui se mesure"* · Parcours **Image**
> Repository: <https://github.com/Marwan-bkr/kroki.git>
> Team: Marwan, Ines, Fethi

---

## Pitch (one sentence)

We build the reference (VAE), add one generation mechanism at a time (GAN, then pixel DDPM/DDIM, then
latent diffusion over the VAE space), and score each level with the **same classifier, same fixed seed list,
same image count** — recording one honest row per run in `results.csv` and recomputing every number with
`eval.py`.

## Prerequisites

- **Python 3.10+ and a CUDA-capable NVIDIA GPU.** CUDA is required; CPU fallback is intentionally disabled
  (`src/common.py` raises if `torch.cuda.is_available()` is false).
- Dependencies (`requirements.txt`): `torch`, `torchvision`, `numpy`, `matplotlib`, `Pillow`, `pandas`,
  `scikit-learn`, `torchmetrics`, `torch-fidelity`, `jupyter`, `ipykernel`, `kaggle`, `tqdm`.
- A **Kaggle API token** (env var `KAGGLE_API_TOKEN`) to download the dataset from within notebook `00`.
- Recommended: a virtual environment.

<video width="320" height="240" controls>
  <source src="https://pub-080718eb748f4bb1803fd800937eb232.r2.dev/obsidian-pics/20261222174840416.MP4" type="video/mp4">
  Your browser does not support the video tag.
</video>

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset

The repository keeps **two** caches, by design:

| Cache                       | Size                     | Classes                                                    | Used by                                          |
| --------------------------- | ------------------------ | ---------------------------------------------------------- | ------------------------------------------------ |
| `data/cache/dataset.npz`    | 3 × 3 000 = 9 000 images | `cat`, `tree`, `apple`                                     | frozen classifier, Level 1 (GAN), Level 2 (DDPM) |
| `data/cache/dataset_ab.npz` | ~147 000 images          | 49 non-empty A/B folders (all names starting with `a`/`b`) | Level 0 (VAE), Level 3 (latent diffusion)        |

- **Source**: Doodle Dataset, https://www.kaggle.com/datasets/ashishjangra27/doodle-dataset · **License**: CC BY 4.0
- **Processing**: raw 254×254 `L` PNGs → binarize ink → center-crop to the ink bounding box → resize to **28×28**,
  cached as `{0,1}`-valued float tensors (`common.load_class_images` / `common.build_dataset`).
- The download in notebook `00` also tolerates an **in-progress extraction** (zero-byte PNGs are reported and
  skipped) and rebuilds the A/B cache if the folder inventory changes, so you can start training while Kaggle
  keeps downloading.

## Levels (one notebook each)

| Level | Notebook                                     | What you learn / measure                                                                                                  |
| ----- | -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| –     | `notebooks/00_setup_data.ipynb`              | Download → cache both datasets → freeze train/test split + the 16-seed list → train the **one** classifier on real images |
| 0     | `notebooks/01_level0_VAE.ipynb`              | Reference VAE (hand-written ELBO), trained on A/B                                                                         |
| 1     | `notebooks/02_level1_GAN.ipynb`              | DCGAN (median/smoothing + balance probe), trained on the 3-class benchmark                                                |
| 2     | `notebooks/03_level2_DDPM.ipynb`             | Small U-Net DDPM + **hand-written DDIM sampler** (speed vs #steps), 3-class                                               |
| 3     | `notebooks/04_level3_latent_diffusion.ipynb` | Diffusion **in the VAE latent space** (conditional, classifier-free guidance), A/B                                        |
| –     | `notebooks/05_evaluation.ipynb`              | One protocol, four levels: coverage/diversity, FID/KID, timing, `results.csv`                                             |
| +     | `notebooks/06_build_prompt_to_doodle.ipynb`  | Bonus: *type a class → latent diffusion draws it* (CFG, prompt → A/B resolver)                                            |

## Protocol (identical for every level)

- Same image size (28×28), same **16-image seed list** written before any measurement
  (`common.SEED_LIST = [0..15]`), same number of generated samples (1 000) per level.
- A classifier trained **once** on real images judges all levels (accuracy, coverage, diversity).
- Shared metrics: classifier coverage/diversity, **FID/KID**, train time, and **ms per 100 images**.
- Rules from the subject: *one change at a time* between levels, *case-by-case* comparison
  (images improved vs degraded), and a *5-error analysis per level*.
- ⚠️ FID/KID need `torchmetrics` installed; if it is missing the code returns `NaN` gracefully
  (that is what we see in the recorded run — see `REPORT.md`).

## Reproduction procedure

```bash
git clone https://github.com/Marwan-bkr/kroki.git
cd kroki
pip install -r requirements.txt
export KAGGLE_API_TOKEN="<your-token>"
```

Run the notebooks **in order** (00 → 01 → 02 → 03 → 04 → 05; 06 is optional):

```bash
jupyter nbconvert --to notebook --execute notebooks/00_setup_data.ipynb
# then 01 … 05
```

Each level notebook saves its model to `src/checkpoints/level{N}_*.pt`, its 1 000 generated samples to
`src/checkpoints/level{N}_samples.pt`, and its grids/curves to `evidence/`. Recompute every reported number
from scratch (no saved predictions trusted) with:

```bash
python eval.py --results results.csv        # prints the 0→3 table from the latest checkpoints
python eval.py --make-grids -o evidence/    # optionally re-export 16-image contact sheets
```

## Repository layout

```
kroki/
├── README.md            ← this file
├── REPORT.md            ← the 4-page report (problem → protocol → results 0→3 → limits)
├── CONTRIBUTING.md      ← team git workflow (branches, ≥10 commits, PRs, AI-assistance rule)
├── LICENSE              ← MIT
├── requirements.txt
├── eval.py              ← recomputes every number in REPORT.md
├── results.csv          ← one row per run (level, seeds, date, metrics)
├── notebooks/           ← 00 setup · 01–04 levels · 05 evaluation · 06 prompt→doodle
├── src/                 ← common.py · vae.py · gan.py · diffusion.py · unet.py · latent.py · classifier.py
├── docs/                ← project_charter.md · data_dictionary.md · workflow_diagram.mmd
├── evidence/            ← grids, curves and screenshots embedded in REPORT.md
└── data/                ← doodle PNGs + the two cached tensors (gitignored)
```

## Evidence

`evidence/` holds the full figure gallery produced by the notebooks and embedded in `REPORT.md`:

- **Reference & judge**: `grid_reference_real.png`, `classifier_curve.png`
- **Level 0 (VAE)**: `grid_level0_vae.png`, `grid_level0_reconstruction.png`, `level0_elbo_components.png`, `curves_level0.png`, `level0_latent_tsne.png`, `level0_latent_manifold2d.png`
- **Level 1 (DCGAN)**: `grid_level1_gan.png`, `curves_level1.png`, `curves_level1_probe.png`
- **Level 2 (DDPM/DDIM)**: `grid_level2_ddpm.png`, `grid_level2_ddim{20,50,250}.png`, `grid_level2_ddim50_examples.png`, `forward_process.png`, `curves_level2.png`
- **Level 3 (latent)**: `grid_level3_latent.png`, `grid_level3_per_class.png`, `level3_guidance_sweep.png`, `curves_level3.png`
- **Level 6 (prompt→doodle)**: `grid_level6_prompt.png`

Each grid uses the same 16 fixed seeds, so the four levels are directly comparable.

---

## Cost

> Per the subject: *"Si vous payez une API, le coût est mesuré et déclaré."*

- **Azure ML compute instance** — `Standard_NC4as_T4_v3` (4 vCPU, 28 GB RAM, 176 GB disk, NVIDIA T4 GPU), connected to a local VS Code runtime via the **Azure ML extension**: `11.84€`

![costanalysis_charts.png](local-images/02b1085dafdade05df997ae516da0e4d4c3d0dd2.png)

- **LLM API usage** Scaleway LLM provider, Deepseek V4 Flash 0731 : `~3€`
- **GitHub Copilot credits**: `~150 credits = ~1€50`

![Metered usage.png](local-images/6d738d8d63b3147472fdbc6634e3773834708cc5.png)

- Total: `~16€`
