"""Shared building blocks for the four-level generative pipeline.

Everything here is deliberately small and explanatory: it is the "no-framework"
core you are asked to write by hand (DDIM sampler, VAE loss) plus the glue used
by every notebook (class loading, metrics, grids, results rows).
"""
from __future__ import annotations

import csv
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from matplotlib import pyplot as plt
from PIL import Image

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent.parent          # repo root
DATA_CACHE = ROOT / "data" / "cache"
CKPT_DIR = ROOT / "src" / "checkpoints"
EVIDENCE = ROOT / "evidence"
RESULTS_CSV = ROOT / "results.csv"

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is required for model training and generation.")

DEVICE = "cuda"

# --------------------------------------------------------------------------- #
# Dataset loading
# --------------------------------------------------------------------------- #
def load_class_images(
    class_dir: str | Path,
    n: int | None = None,
    *,
    skip_empty_files: bool = False,
) -> np.ndarray:
    """Load all PNGs from one class folder, return uint8 array of 28x28.

    Drawings are sparse; we keep the ink bounding box, center-pad it to a square,
    and resize to 28x28 so the shape is not shifted toward a corner. When
    ``skip_empty_files`` is enabled, zero-byte files from an in-progress archive
    extraction are reported and skipped.
    """
    d = Path(class_dir)
    files = sorted(d.glob("*.png"))
    if skip_empty_files:
        non_empty_files = []
        empty_files = []
        for fp in files:
            (non_empty_files if fp.stat().st_size else empty_files).append(fp)
        if empty_files:
            examples = ", ".join(fp.name for fp in empty_files[:3])
            print(
                f"Skipping {len(empty_files)} zero-byte PNG(s) in {d.name}; "
                f"examples: {examples}",
                flush=True,
            )
        files = non_empty_files
    if n is not None:
        files = files[:n]
    imgs = np.zeros((len(files), 28, 28), dtype=np.uint8)
    for i, fp in enumerate(files):
        arr = np.asarray(Image.open(fp).convert("L"), dtype=np.float32)  # 254x254
        # binarize ink
        ink = arr < 128
        # bounding box of ink
        ys, xs = np.where(ink)
        if len(ys) == 0:
            continue
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        h, w = y1 - y0, x1 - x0
        crop = ink[y0:y1, x0:x1]
        # pad to square
        side = max(h, w)
        pad = np.zeros((side, side), dtype=np.float32)
        top, left = (side - h) // 2, (side - w) // 2
        pad[top:top + h, left:left + w] = crop
        # Preserve the cached convention: white ink on a black background.
        pimg = Image.fromarray((pad * 255).astype(np.uint8)).resize((28, 28))
        imgs[i] = np.asarray(pimg)
    return imgs


def _load_class_images_task(
    task: tuple[str | Path, int | None, bool],
) -> np.ndarray:
    class_dir, n, skip_empty_files = task
    return load_class_images(class_dir, n, skip_empty_files=skip_empty_files)


def build_dataset(
    class_dirs: dict[str, str | Path],
    n_per_class: int | None = None,
    *,
    skip_empty_files: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return grayscale X [N,28,28] in 0..255 and integer labels 0..C-1."""
    items = list(class_dirs.items())
    if not items:
        raise ValueError("class_dirs must contain at least one class")
    workers = min(4, len(items))
    loaded: dict[int, np.ndarray] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                _load_class_images_task,
                (directory, n_per_class, skip_empty_files),
            ): i
            for i, (_, directory) in enumerate(items)
        }
        for i, future in enumerate(as_completed(futures), start=1):
            loaded[futures[future]] = future.result()
            print(f"loaded doodle class {i}/{len(items)}", flush=True)
    Xs = [loaded[i] for i in range(len(items))]
    ys = [np.full(len(images), idx, dtype=np.int64) for idx, images in enumerate(Xs)]
    X = np.concatenate(Xs).astype(np.float32)
    y = np.concatenate(ys)
    return X, y


def to_tensor(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(x).float().unsqueeze(1).to(DEVICE)  # [N,1,28,28]


# --------------------------------------------------------------------------- #
# Fixed seed list + results logging (protocol rules)
# --------------------------------------------------------------------------- #
def make_seed_list(n: int = 16, start: int = 0) -> list[int]:
    """Frozen seed list, written before any measurement. Protocol rule: fixed once recorded."""
    return list(range(start, start + n))


SEED_LIST = make_seed_list()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def smooth(x, k: int = 50) -> np.ndarray:
    """Moving average (the GAN lab's `smooth(x, k)` curve smoother).

    Convolve a per-batch training curve with a length-``k`` box filter so the
    noisy per-step losses become readable without loosing their trend.
    """
    x = np.asarray(x, dtype=float)
    return np.convolve(x, np.ones(k) / k, mode="valid")


def append_run(row: dict):
    """Append one row to results.csv (creates header on first write).

    Each row carries level, seed, date and all metrics so every reported number
    is reproducible. Provide ordered columns.
    """
    header = ["level", "seed", "date", "train_seconds", "acc", "coverage",
              "diversity", "fid", "kid", "ms_per_100"]
    internal = {}
    internal["level"] = row.get("level")
    internal["seed"] = row.get("seed", "")
    internal["date"] = row.get("date", now_iso())
    internal["train_seconds"] = row.get("train_seconds", "")
    internal["acc"] = row.get("acc", "")
    internal["coverage"] = row.get("coverage", "")
    internal["diversity"] = row.get("diversity", "")
    internal["fid"] = row.get("fid", "")
    internal["kid"] = row.get("kid", "")
    internal["ms_per_100"] = row.get("ms_per_100", "")
    write = not RESULTS_CSV.exists()
    with RESULTS_CSV.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        if write:
            w.writeheader()
        w.writerow(internal)


# --------------------------------------------------------------------------- #
# Generation + evaluation helpers
# --------------------------------------------------------------------------- #
def generate_grid(gen_fn, seeds: list[int], size: int = 28) -> np.ndarray:
    """Return [16,28,28] uint8 grid generated with the given fixed seeds.

    gen_fn(seed) -> np.array [28,28] in {0,1} or [0,1]. Wrapped so every level
    produces the same 16 images for the same seed list (comparability rule).
    """
    out = np.zeros((len(seeds), size, size), dtype=np.float32)
    for i, s in enumerate(seeds):
        rng = np.random.RandomState(s)
        out[i] = gen_fn(rng)
    return out


def save_grid(grid: np.ndarray, path: str | Path, rows: int = 4, cols: int = 4, title: str = ""):
    """Compose a 4x4 contact-sheet PNG from a [16,28,28] array."""
    grid = (grid - grid.min()) / (grid.max() - grid.min() + 1e-9)
    fig, axes = plt.subplots(rows, cols, figsize=(rows, cols))
    for ax, im in zip(axes.ravel(), grid):
        ax.imshow(im, cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def classifier_metrics(model, samples: torch.Tensor) -> tuple[float, float]:
    """accuracy + per-label entropy (diversity proxy) of a classifier on samples."""
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(samples), dim=1)
        preds = probs.argmax(dim=1).numpy() if samples.device.type == "cpu" else probs.argmax(dim=1).cpu().numpy()
        p = probs.numpy() if samples.device.type == "cpu" else probs.cpu().numpy()
    n = len(preds)
    acc_per_class = []
    # accuracy is meaningless without labels for unconditional generation;
    # we therefore report coverage (how many classes are produced) and diversity.
    coverage = len(set(int(x) for x in preds)) / p.shape[1]
    entropy = -np.mean(np.sum(p * np.log(p + 1e-9), axis=1))  # higher = more diverse
    return float(coverage), float(entropy)


def fid_kid(real: np.ndarray, fake: np.ndarray) -> tuple[float, float]:
    """FID/KID using an inception-v3 feature space via torchmetrics (subject: safe to use).

    Inputs: [N,28,28] -> upsampled to RGB [N,3,299,299]. Keep N modest (>=200).
    """
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
        from torchmetrics.image.kid import KernelInceptionDistance
    except Exception:  # pragma: no cover
        return float("nan"), float("nan")

    def _rgb(x: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(x).float().unsqueeze(1).to(DEVICE).repeat(1, 3, 1, 1)   # [N,3,28,28]
        x = torch.nn.functional.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        return (x * 255).to(torch.uint8)

    r = _rgb(real[:: max(1, len(real) // 300)])      # cap at ~300 for speed
    f = _rgb(fake[:: max(1, len(fake) // 300)])
    fid = FrechetInceptionDistance(feature=64).to(DEVICE)
    fid.update(f, real=False)
    fid.update(r, real=True)
    fv = float(fid.compute())
    kid = KernelInceptionDistance(feature=64, subsets=50, subset_size=min(50, len(f))).to(DEVICE)
    kid.update(f, real=False)
    kid.update(r, real=True)
    kv = float(kid.compute()[0])
    return fv, kv


def timing_ms_per_100(gen_fn, seeds: list[int], repeat: int = 3) -> float:
    """Time generating 100 images in ms via gen_fn(seed_list) called 3x."""
    import time
    t0 = time.perf_counter()
    for _ in range(repeat):
        n = len(seeds)
        reps = max(1, 100 // (n or 1))
        for _ in range(reps):
            gen_fn([s for s in seeds[:n]])
    dt = (time.perf_counter() - t0) / (repeat * max(1, 100)) * 1000
    return float(dt)
