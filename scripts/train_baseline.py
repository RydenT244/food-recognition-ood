"""Run Notebook 1's baseline once for eight epochs and save auditable metrics.

Run from the repository root: python scripts/train_baseline.py
Requires network access for Food-101 and ImageNet weights on the first run.
"""
import csv
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT / "notebooks")  # Preserve Notebook 1's relative checkpoint paths.
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.backends.mps.is_available():
    torch.mps.manual_seed(SEED)

notebook = json.loads((ROOT / "notebooks/01_data_prep.ipynb").read_text())
namespace = {"__name__": "__main__"}
# Skip preview images, stale result copies, plots, and hard-coded epoch saves.
# These indices refer to the original checked-in Notebook 1 structure.
indices = [0, 1, 2, 5, 6, 7, 8, 9, 10, 13, 14, 15]
for index in indices:
    cell = notebook["cells"][index]
    if cell["cell_type"] != "code":
        raise ValueError(f"Notebook structure changed at cell {index}; review runner.")
    source = "".join(cell["source"])
    if index == 15:
        if "num_epochs = 5" not in source:
            raise ValueError("Training cell changed; review runner before running.")
        source = source.replace("num_epochs = 5", "num_epochs = 8", 1)
    print(f"Running Notebook 1 cell {index + 1}", flush=True)
    exec(compile(source, f"01_data_prep.ipynb:cell{index + 1}", "exec"), namespace)

model_dir = ROOT / "models"
model_dir.mkdir(exist_ok=True)
torch.save({
    "model_state_dict": namespace["model"].cpu().state_dict(),
    "optimizer_state_dict": namespace["optimizer"].state_dict(),
    "known_classes": namespace["known_classes"],
    "epoch": namespace["num_epochs"],
    "seed": SEED,
}, model_dir / "food_cnn_8epochs.pth")
results = ROOT / "results" / "baseline_training"
results.mkdir(parents=True, exist_ok=True)
with (results / "history.csv").open("w", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["epoch", "train_loss", "validation_loss", "validation_accuracy"])
    for epoch, values in enumerate(zip(namespace["train_losses"], namespace["val_losses"],
                                       namespace["val_accuracies"]), start=1):
        writer.writerow([epoch, *values])
metadata = {
    "seed": SEED, "epochs": namespace["num_epochs"],
    "known_classes": namespace["known_classes"],
    "training_images": len(namespace["train_dataset"]),
    "validation_images": len(namespace["val_dataset"]),
    "device": str(namespace["device"]), "torch_version": torch.__version__,
    "split": "100 images per known class from Food-101 train; stratified 80/20, random_state=42",
    "note": "Fresh ImageNet initialization; eight consecutive epochs. Validation is not final test accuracy.",
}
(results / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
print("Saved checkpoint and training history.", flush=True)
