# Latent Doodle Diffusion – Data dictionary

Source: Doodle Dataset (https://www.kaggle.com/datasets/ashishjangra27/doodle-dataset) · CC BY 4.0

| Column / artifact | Type | Description | Example / allowed values |
|-------------------|------|-------------|--------------------------|
| source PNG | image file, `L` | rasterized ink stroke, 254×254 | `cat/5040366845689856.png` |
| class (label) | str | the object drawn | `cat`, `tree`, `apple` |
| label idx | int | index used by the classifier | 0,1,2 |
| image (tensor) | uint8→float | 28×28 grayscale, [0,1], binarized | 0.0 / 1.0 background/ink |
| split | str | train / val, fixed seed | train, val |
| seed list | int list of 16 | frozen global seeds for generation/sampling | [0..15] (or chosen) |
| run log | row in results.csv | one run: seed, date, level, metrics | see `results.csv` header |
