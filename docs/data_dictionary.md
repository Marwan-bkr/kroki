# Latent Doodle Diffusion – Data dictionary

Source: Doodle Dataset (https://www.kaggle.com/datasets/ashishjangra27/doodle-dataset) · CC BY 4.0

## Raw PNG inputs
| Column / artifact | Type | Description | Example / allowed values |
|-------------------|------|-------------|--------------------------|
| source PNG | image file, `L` | rasterized ink stroke, 254×254 | `cat/5040366845689856.png` |
| class (label) | str | the object drawn | `cat`, `tree`, `apple` |
| A/B class | str | any non-empty folder whose name starts with `a`/`b` | `airplane`, `banana`, `bat`, … |
| zero-byte PNG | file, size 0 | in-progress extraction placeholder (reported & skipped) | — |

## Cached tensors (`data/cache/`)
| Artifact | Type | Shape | Content / meaning |
|----------|------|-------|-------------------|
| `dataset.npz` | float32 dict | X `(9000,28,28)`, y `(9000,)` | 3-class benchmark in {0,1}; used by classifier, GAN, DDPM |
| `dataset_ab.npz` | float32 dict | X `(+147 000,28,28)`, y `(…)` | 49 A/B classes; classes + source_counts stored for rebuild checks; used by VAE & latent diffusion |
| `X_test.npy` | float32 | `(1800,28,28)` | held-out test images in {0,1}, FID/reference real grid |
| `dataset_ab_build.npz` | temp | same as above | atomic cache replacement while building |

## Derived artifacts (`src/checkpoints/`, `results.csv`, `evidence/`)
| Artifact | Type | Description |
|----------|------|-------------|
| `level{N}_*.pt` / `level{N}_samples.pt` | dict | model weights + `train_seconds` / 1 000 generated samples |
| label idx | int | classifier index (0,1,2) |
| seed list | int list of 16 | frozen global seeds, fixed before measuring: `[0..15]` |
| run log | row in `results.csv` | one run: level, seed, date, train_seconds, coverage, diversity, fid, kid, ms_per_100 |
| `evidence/*.png` | 16-image grids / curves | the figures embedded in `REPORT.md` |

## Protocol invariants
- Images are kept in `{0,1}` float32; ink is centered via its bounding box before resize.
- The 3-class benchmark and the A/B cache are **independent**; the frozen classifier uses the 3-class set only.
- Split and seed list are frozen before any measurement; any later change would be dated and justified.
