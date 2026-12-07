# food-recognition-ood

Food recognition with MobileNetV2 and experiments in unknown-food detection.

## Setup on your own laptop (macOS, Linux, or Windows)

You create your own environment inside your clone. No personal username or folder
path is required. Install Git, Python 3, and VS Code with its Python and Jupyter
extensions first. The recorded experiment ran on macOS with Python 3.14.2; package
availability and installation time can differ on other systems. A GPU is optional;
the inference pipeline can use the CPU.

### 1. Clone the branch containing the demo

Run these commands in a **terminal**, from a folder where you keep projects:

```sh
git clone --branch food-recognition-pipeline https://github.com/RydenT244/food-recognition-ood.git
cd food-recognition-ood
```

Already cloned? Open a terminal in that existing repository, then run
`git fetch origin` and `git switch food-recognition-pipeline`. Preserve any local
changes before switching. All setup commands below must run from the folder
containing `requirements.txt`, `notebooks/`, and `scripts/`.

### 2. Create a local environment and install packages

**macOS / Linux terminal:**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m ipykernel install --prefix .venv --name ds340 --display-name "DS340 project (.venv)"
```

**Windows PowerShell:**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --prefix .venv --name ds340 --display-name "DS340 project (.venv)"
```

If the Windows `py` launcher is unavailable but Python is installed, use
`python -m venv .venv` for the first command. If a working project `.venv` already
exists, skip creating it and install dependencies using its Python executable.
These commands do not require activating the environment or changing PowerShell's
execution policy. Each explicitly uses the project's Python.

### 3. Obtain the trained model files

**Cloning installs neither dependencies nor trained weights.** Request the evaluated
model bundle from the project authors and place these four files in a `models/`
folder directly inside the repository:

```text
food-recognition-ood/
  models/
    food_cnn_8epochs.pth
    sigmoid_head.pth
    other_head.pth
    food_prototypes.npz
  notebooks/
    05_food_recognition_pipeline.ipynb
  requirements.txt
```

These files are excluded from Git; no model-download link is currently published.
Without them you can read the code and saved results, but cannot run image inference.
Use the matching `results/additional_detectors/run.json` and `thresholds.json`
provided in the repository. Do not substitute unrelated weights or rename another
model to bypass a missing-file error. Notebook 5 checks baseline provenance and
class order. Retraining can produce different weights and requires recalibrating
the associated detectors; it is not necessary to use the shared evaluated bundle.

### 4. Select the notebook kernel

Open the cloned folder in VS Code, then open
`notebooks/05_food_recognition_pipeline.ipynb`.

1. Click the notebook's **kernel selector** in the upper-right corner.
2. Choose **Select Another Kernel → Python Environments** and select this clone's
   `.venv`. You may also select **DS340 project (.venv)** if listed.
3. The interpreter should be `<your-clone>/.venv/bin/python` on macOS/Linux or
   `<your-clone>\.venv\Scripts\python.exe` on Windows. Do not select a parent folder's
   `.venv`, a global Python, or Conda base merely because its name looks familiar.
4. Restart the kernel and run the environment-check cell below (in Notebook 5).
   It calculates the expected path from your own clone and should print
   **Environment ready**. Then run the remaining cells.

If the environment is not listed, select its exact interpreter path using VS Code's
Python interpreter selector, then select that environment in the notebook picker.
The terminal's environment and notebook kernel are separate selections.

### 5. Try an image

Upload a JPEG or PNG, select a method, and click **Predict**. You can compare all
five methods, or use the notebook's file-path alternative if upload widgets do not
render. Rerun the widget cell after restarting the kernel: saved widget output alone
is not a running demo. Uploaded images are processed locally.

### Troubleshooting

- **`requirements.txt` not found:** change into the cloned repository folder first.
- **`No module named 'torch'`:** run the environment check. Choose the correct
  notebook interpreter, install requirements with that interpreter, then restart.
- **`command not found: import`:** Python code belongs in a notebook **Code** cell,
  run with **Shift + Enter**, not in the terminal shell.
- **Missing checkpoint/prototype file:** obtain the four matching files in step 3.
- **Package installation fails:** check the installer error for Python/platform
  compatibility; this project does not pin a universally tested environment.

For optional command-line execution, after the setup above use
`.venv/bin/python scripts/execute_notebook.py notebooks/05_food_recognition_pipeline.ipynb`
on macOS/Linux, or
`.\.venv\Scripts\python.exe scripts/execute_notebook.py notebooks/05_food_recognition_pipeline.ipynb`
on Windows. This saves outputs; use a live notebook kernel to click the upload demo.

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

## Majority-vote ensemble and manual examples

Notebook 5 now defaults to a binary majority-vote ensemble: at least three of
five methods must reject for the final response to be `Unknown food`. An accepted
image gets the baseline softmax food label. All five individual scores and
thresholds remain visible. There is no tie with five methods, and missing methods
cause an error rather than a partial vote. No model retraining is required.

`scripts/manual_ensemble_experiment.py` runs a predeclared ten-image exploratory
sample: one new example of each known class and five previously unused unknown
categories. Results and source identifiers are in `results/manual_ensemble/`;
original downloaded images are kept in ignored `data/manual_ensemble/`. This tiny
sample illustrates behavior and does not establish population accuracy.

## AI use

We used ai for the more complex parts parts of the code
