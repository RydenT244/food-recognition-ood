# food-recognition-ood

Food recognition with MobileNetV2 and experiments in unknown-food detection.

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

Results go to `results/known_food_evaluation/`: overall metrics, per-class
precision/recall/F1, predictions, confusion matrices, common confused pairs, and
misclassified image examples when errors occur. Each run overwrites the numeric
outputs; an earlier example image may remain if a later run has no errors.
Use a separate output directory in the notebook to preserve multiple runs.

The existing training notebook records 87% internal validation accuracy, but its
epoch labels and training history need reconciliation. Evaluation reports the
checkpoint's epoch metadata without asserting that it is correct.
