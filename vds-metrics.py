from vds_metric import (
    load_mask_pair,
    vds_score,
    compute_all_metrics,
    plot_vds_intermediates_5x2,
)

GT_PATH = r"gt path"
PRED_PATH = r"pred path"

# 1. Load masks
gt, pred = load_mask_pair(GT_PATH, PRED_PATH)
print("Mask size (H x W):", gt.shape)

# 2. VDS score
print("VDS:", round(vds_score(gt, pred), 4))

# 3. Other metrics
metrics = compute_all_metrics(gt, pred)
for name, value in metrics.items():
    print(f"{name:12s}: {value:.4f}")

# 4. 5x2 figure (shows a window and saves a PNG next to this script)
results, fig = plot_vds_intermediates_5x2(
    gt, pred,
    title="VDS Evaluation",
    show=True,
    save_path="vds_grid.png",
)