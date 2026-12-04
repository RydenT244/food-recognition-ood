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
By default this includes 230 images per known class (1,150 for the current five
classes), excluding the first 20 per class reserved for detector development. It does not retrain the model or tune unknown-food rejection thresholds.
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

## Completed evaluation and additional classifiers

Read [the results summary](results/PROJECT_RESULTS.md). Notebook 2 and
`notebooks/04_additional_detectors.ipynb` contain executed outputs. Notebook 4
trains independent sigmoid and explicit-other heads and reruns all five detectors
on the same backbone and reserved final-test images.

Use the repository environment rather than a global Python kernel:

```sh
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m ipykernel install --prefix .venv --name ds340 --display-name "DS340 project (.venv)"
.venv/bin/python scripts/execute_notebook.py notebooks/02_model_evaluation.ipynb
.venv/bin/python scripts/execute_notebook.py notebooks/04_additional_detectors.ipynb
```

To run the additional experiments directly, use
`.venv/bin/python -u scripts/complete_experiments.py`. Feature caches live under
ignored `data/`; model files remain under ignored `models/`. Head files need the
matching baseline checkpoint, whose hash is saved with the results.

## Image upload pipeline

Open `notebooks/05_food_recognition_pipeline.ipynb`, select the **DS340 project
(.venv)** kernel, and run all cells. Upload a JPEG/PNG, choose a method (or compare
all five), and click **Predict**. A file-path alternative is included for viewers
without widget support. Predictions use the saved development thresholds.

The reusable interface is `FoodPipeline.predict_image(image, method='softmax')`
in `scripts/food_pipeline.py`. It returns the final label, candidate class,
rejection decision, unknown score and threshold. Images stay local and are not
saved by the upload handler. This is an experimental demo; it can accept unknown
foods or reject known ones.

The pipeline needs the evaluated baseline, sigmoid and other checkpoints plus
`models/food_prototypes.npz`. The latter is exported automatically from Notebook
4's cached training embeddings on first use. All four model files are ignored by
Git and must be shared separately. Keep `results/additional_detectors/run.json`
and `thresholds.json` with those artifacts; checkpoint/class mismatches are rejected.

Verify locally with `.venv/bin/python -m unittest discover -s tests -v` (requires
the model files and Notebook 4's cached validation features). The parity check
compares all 7,000 saved test decisions and their scores against the pipeline.
