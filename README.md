# vds-metric

[![PyPI version](https://img.shields.io/pypi/v/vds-metric.svg)](https://pypi.org/project/vds-metric/)
[![Python versions](https://img.shields.io/pypi/pyversions/vds-metric.svg)](https://pypi.org/project/vds-metric/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Vector Displacement Similarity (VDS)** is a direction-aware metric for comparing binary segmentation masks. Overlap metrics such as Dice and IoU only count shared pixels. VDS also checks whether the *shape geometry* of the prediction points the same way as the ground truth, using the gradient of each mask's distance transform.

The package also provides standard metrics (Dice, IoU, precision, recall, specificity, accuracy, Hausdorff distance) and a 5x2 figure that shows every step of the VDS pipeline.

---

## Table of contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [Using it in Jupyter / VS Code](#using-it-in-jupyter--vs-code)
- [Command line](#command-line)
- [API reference](#api-reference)
- [How VDS works](#how-vds-works)
- [Input requirements](#input-requirements)
- [Troubleshooting](#troubleshooting)
- [Development](#development)
- [Citation](#citation)
- [License](#license)

---

## Installation

```bash
pip install vds-metric
```

To enable the plotting function (adds `matplotlib`):

```bash
pip install "vds-metric[viz]"
```

Requires Python 3.9 or newer.

### With conda

```bash
conda create -n vds python=3.11
conda activate vds
pip install "vds-metric[viz]"
```

---

## Quick start

```python
from vds_metric import (
    load_mask_pair,
    vds_score,
    compute_all_metrics,
    plot_vds_intermediates_5x2,
)

GT_PATH = r"path/to/ground_truth.png"
PRED_PATH = r"path/to/prediction.png"

# 1. Load masks (native resolution, binarized to {0, 1})
gt, pred = load_mask_pair(GT_PATH, PRED_PATH)
print("Mask size (H x W):", gt.shape)

# 2. VDS score
print("VDS:", round(vds_score(gt, pred), 4))

# 3. Standard metrics
metrics = compute_all_metrics(gt, pred)
for name, value in metrics.items():
    print(f"{name:12s}: {value:.4f}")

# 4. 5x2 pipeline figure (requires the [viz] extra)
results, fig = plot_vds_intermediates_5x2(
    gt, pred,
    title="VDS Evaluation",
    show=True,                 # open a window / render inline in notebooks
    save_path="vds_grid.png",  # also save to disk
)
```

### Using NumPy arrays directly

No image files are needed. Any 2-D array works, and any value above 0 counts as foreground.

```python
import numpy as np
from vds_metric import vds_score

gt = np.zeros((128, 128), dtype=np.uint8)
gt[30:100, 30:100] = 1

pred = np.zeros((128, 128), dtype=np.uint8)
pred[35:105, 38:108] = 1

print(vds_score(gt, pred))
```

### Getting all intermediate maps

```python
from vds_metric import vector_displacement_similarity_detailed

r = vector_displacement_similarity_detailed(gt, pred)

r["vds"]            # final VDS score
r["c_bar"]          # mean directional coherence on the intersection
r["gt_dist"]        # GT distance transform
r["pred_dist"]      # Pred distance transform
r["gt_grad_mag"]    # GT gradient magnitude
r["gt_unit"]        # (H, W, 2) GT unit vectors
r["c_norm"]         # per-pixel directional alignment in [0, 1]
```

### Evaluating a whole folder

```python
import csv
from pathlib import Path
from vds_metric import load_mask_pair, vector_displacement_similarity_detailed, compute_all_metrics

gt_dir, pred_dir = Path("gt"), Path("pred")
rows = []

for gt_path in sorted(gt_dir.glob("*.png")):
    pred_path = pred_dir / gt_path.name
    if not pred_path.exists():
        continue
    gt, pred = load_mask_pair(gt_path, pred_path)
    r = vector_displacement_similarity_detailed(gt, pred)
    rows.append({"file": gt_path.name, "vds": r["vds"], "c_bar": r["c_bar"],
                 **compute_all_metrics(gt, pred)})

with open("results.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("Mean VDS:", sum(r["vds"] for r in rows) / len(rows))
```

---

## Using it in Jupyter / VS Code

1. Install the package into the **same Python environment your notebook kernel uses**.
2. In VS Code, click **Select Kernel** (top right of the notebook) and choose that environment.
3. If unsure which environment the kernel uses, run this in a cell:
   ```python
   import sys
   print(sys.executable)
   ```
4. To install from inside a notebook cell, use the `%pip` magic. It always targets the active kernel:
   ```python
   %pip install "vds-metric[viz]"
   ```
   Restart the kernel afterwards.

> `%pip` works only inside notebook cells. In a normal terminal (PowerShell, cmd, bash), use plain `pip install ...`.

---

## Command line

Installing the package adds a `vds-metric` command:

```bash
# print scores
vds-metric gt.png pred.png

# JSON output
vds-metric gt.png pred.png --json

# save the 5x2 figure without opening a window
vds-metric gt.png pred.png --save-plot grid.png

# show the figure
vds-metric gt.png pred.png --plot
```

---

## API reference

| Function | Description |
|---|---|
| `vds_score(gt, pred)` | Returns the VDS score as a float in [0, 1]. |
| `vector_displacement_similarity_detailed(gt, pred)` | Returns a dict with `vds`, `c_bar` and all intermediate maps. |
| `compute_all_metrics(gt, pred)` | Returns `accuracy`, `precision`, `sensitivity`, `specificity`, `dice`, `jaccard`, `hausdorff`. |
| `load_mask(path, threshold=127)` | Loads an image as grayscale and binarizes it to {0, 1}. |
| `load_mask_pair(gt_path, pred_path)` | Loads two masks and checks that their sizes match. |
| `plot_vds_intermediates_5x2(gt, pred, title, show, save_path)` | Draws the 5x2 pipeline figure and returns `(results, fig)`. Needs the `[viz]` extra. |

---

## How VDS works

1. **Distance transform.** Compute the Euclidean distance transform of the GT and prediction masks.
2. **Gradient and unit vectors.** Take the gradient of each distance map and normalize it to unit direction vectors.
3. **Directional coherence.** Take the dot product of the GT and prediction unit vectors at each pixel, then rescale to [0, 1]:

   `C_norm = (u_gt · u_pred + 1) / 2`

4. **Score.** Sum `C_norm` over the intersection and divide by the size of the union:

   `VDS = Σ_{GT ∩ Pred} C_norm / |GT ∪ Pred|`

A score of 1 means the masks are identical in both extent and orientation. A score of 0 means they do not overlap, or one of them is empty. Unlike IoU, VDS lowers the score when the masks overlap but their boundaries and interior gradients point in different directions.

`c_bar` is the mean of `C_norm` over the intersection only. It measures directional agreement independent of how large the overlap is.

---

## Input requirements

- Masks must be 2-D and have **the same shape**.
- Any value greater than 0 in an array is treated as foreground.
- Image files are loaded as grayscale and thresholded at 127. White (255) is foreground and black (0) is background.
- Prefer **PNG** for masks. JPEG compression adds gray noise near edges, which can shift the binarized boundary slightly.
- If a mask is empty, `vds` is `0.0`.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'vds_metric'` | The package is installed in a different environment than the one running your code. Check `sys.executable` and the selected kernel or interpreter. |
| `ImportError: Plotting needs matplotlib` | Run `pip install "vds-metric[viz]"`. |
| `'%pip' is not recognized` | `%pip` is a notebook magic. In a terminal, use `pip install ...`. |
| `Could not read mask` | Check the file path. In Python on Windows, use raw strings such as `r"E:\folder\mask.png"`. |
| `GT and Pred masks must have the same size` | Resize one mask so both have the same width and height. |
| Mask looks empty after loading | Your mask may use values 0/1 instead of 0/255. Load it with NumPy or Pillow and pass the array directly. |

---

## Development

```bash
git clone https://github.com/YOUR_USER/vds-metric.git
cd vds-metric
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

Project layout:

```
src/vds_metric/
├── core.py       # VDS computation (numpy + scipy)
├── metrics.py    # Dice, IoU, Hausdorff, ...
├── io.py         # mask loading
├── viz.py        # 5x2 figure (matplotlib)
└── cli.py        # vds-metric command
tests/
examples/
```

Build and publish:

```bash
python -m build
twine check dist/*
twine upload dist/*
```

---

## Citation

If you use VDS in your research, please cite:

```bibtex
@misc{vds_metric,
  author = {Your Name},
  title  = {vds-metric: Vector Displacement Similarity for segmentation evaluation},
  year   = {2026},
  url    = {https://github.com/YOUR_USER/vds-metric}
}
```

Replace this with your paper's reference when it is available.

---

## License

Released under the [MIT License](LICENSE).
