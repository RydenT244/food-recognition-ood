# food-recognition-ood

Food recognition with MobileNetV2 and experiments in unknown-food detection.

## Fresh baseline training

After installing `requirements.txt`, run `python scripts/train_baseline.py` from
the repository root. This reuses Notebook 1's training cells with seed 42 and
eight consecutive epochs, avoiding the notebook's stale epoch labels and result
copies. It saves `models/food_cnn_8epochs.pth` and the epoch history and run
metadata in `results/baseline_training/`. The checkpoint is a newly trained model,
not a copy of the teammate's original weights. Running again replaces these files.

This runner depends on Notebook 1's current cell layout. Review its selected cell
indices if that notebook changes. The first run downloads pretrained weights and
streams Food-101 training images.

## Known-food evaluation

Open `notebooks/02_model_evaluation.ipynb` and run its cells in order.

1. Obtain the trusted trained checkpoint from your teammate and put it at
   `models/food_cnn_8epochs.pth` (model files are excluded from Git).
2. Install the notebook dependencies from the repository root in your Python
   environment: `python -m pip install -r requirements.txt`. Select that environment
   as your notebook's Python kernel. Versions are not pinned; the evaluation
   notebook records the installed library versions with each run.
3. Run from the repository root or the `notebooks` directory. Dataset access
   requires internet on the first run.

The notebook evaluates the checkpoint's known categories using the official
Food-101 validation split, separate from Notebook 1's training-split images.
By default this includes 250 images per known class (1,250 for the current five
classes). It does not retrain the model or tune unknown-food rejection thresholds.
Confirm the official validation split has not been used for training or model
selection before treating it as a held-out test set.

The current `unknown-detection` branch uses the first 20 official validation
images per known class for rejection development. Exclude those images from
final rejection evaluation, or move development to the internal training-split
validation subset before selecting thresholds.

Results go to `results/known_food_evaluation/`: overall metrics, per-class
precision/recall/F1, predictions, confusion matrices, common confused pairs, and
misclassified image examples when errors occur. Each run overwrites the numeric
outputs; an earlier example image may remain if a later run has no errors.
Use a separate output directory in the notebook to preserve multiple runs.

The existing training notebook records 87% internal validation accuracy, but its
epoch labels and training history need reconciliation. Evaluation reports the
checkpoint's epoch metadata without asserting that it is correct.
