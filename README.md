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

Notebook 3 uses the first 20 official validation images per known class for rejection development. These images are excluded from the final evaluation to prevent overlap between development and test data.

Results go to `results/known_food_evaluation/`: overall metrics, per-class
precision/recall/F1, predictions, confusion matrices, common confused pairs, and
misclassified image examples when errors occur. Each run overwrites the numeric
outputs; an earlier example image may remain if a later run has no errors.
Use a separate output directory in the notebook to preserve multiple runs.

Training and evaluation checkpoints may differ between experiments. Refer to the saved run metadata and corresponding results for the accuracy of each checkpoint. Evaluation reports the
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

## Final Ensemble and Evaluation

The final system combines five unknown food detection methods:

1. Softmax confidence thresholding
2. Euclidean embedding distance
3. Cosine embedding distance
4. Independent sigmoid classifier
5. Explicit other-class classifier

Each method independently evaluates whether an image belongs to a known or unknown food category using a development-selected threshold. The majority-vote ensemble classifies an image as unknown if at least 3 of the 5 methods vote unknown. Otherwise, the image is accepted and assigned the CNN's predicted known-food category.
The ensemble is implemented in `notebooks/05_final_ensemble.ipynb`, with saved results in `results/final_ensemble/`.

### Final Evaluation Results

The system was evaluated on 1,150 held-out known-food images and 250 bibimbap images. An additional evaluation used 750 images from paella, spring rolls, and waffles.


| Metric | Result |
|---|---|
| Known-food CNN accuracy | 93.13% |
| Ensemble known-food false rejection | 3.13% |
| Ensemble bibimbap detection | 10.00% |
| Ensemble overall system accuracy (initial test) | 76.93% |
| Ensemble unknown detection (4 categories) | 32.8% |
| Softmax unknown detection (4 categories) | 46.9% |
| Cosine unknown detection (4 categories) | 48.3% |

The results show that unknown-food detection varies substantially depending on the unfamiliar food category. Majority voting reduced false rejection of known foods but did not outperform the strongest individual detectors in unknown-food detection.

### Model Checkpoints and Reproducibility

Trained model checkpoints are excluded from GitHub through `.gitignore`.

Reproducing the final evaluation requires:

- The matching MobileNetV2 CNN checkpoint
- `sigmoid_head.pth`
- `other_head.pth`
- `food_prototypes.npz`
- The saved development-selected detection thresholds

The original exploratory experiments and final five-detector evaluation used different CNN checkpoints. Their results should be interpreted separately. The expanded evaluation reused the same trained models, prototypes, thresholds, and majority-voting rule without additional training or threshold tuning. The saved results and figures can be reviewed without retraining.

## AI Usage Acknowledgment

ChatGPT was used as an assistant for coding guidance, debugging, and help organizing project documentation.

The project authors reviewed and executed the code, evaluated the models, and interpreted the experimental results.
