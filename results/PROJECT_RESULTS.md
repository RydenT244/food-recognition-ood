# Michael's evaluation and additional detectors

Completed December 2, 2026 on the local eight-epoch MobileNetV2 baseline.
Latest teammate work inspected: `origin/unknown-detection` at `1567b85`.
This is a same-checkpoint rerun of all five methods, not a mixture of checkpoints.

## Known-food evaluation

The baseline classified **1,071 of 1,150 test images correctly (93.13%)**, with
macro F1 **0.9314** and cross-entropy **0.3293**. Each class has 230 test images.
The first 20 official validation images per class are excluded because Notebook 3
uses them for detector development. No final-test image was used for fitting or
threshold selection in this run.

| Food | Correct / total | Recall |
|---|---:|---:|
| Pizza | 220 / 230 | 95.65% |
| Sushi | 200 / 230 | 86.96% |
| Hamburger | 219 / 230 | 95.22% |
| Ramen | 225 / 230 | 97.83% |
| Tacos | 207 / 230 | 90.00% |

The largest confusion was sushi predicted as tacos (18 images), followed by tacos
predicted as hamburger (10). The selected error examples include cluttered plates,
unusual presentations, and a pizza-labeled image that visually resembles a burger.
That last example may merit a label audit; no labels were changed. Visual similarity
is a possible explanation, not evidence about the model's causal reasoning.

The 93.13% test result and previous 88% internal validation result describe different
image sets and sample sizes. They do not show that the model improved between runs.

## Unknown detection

Development: 100 known images and 100 unknown images (pho/pad thai).
Final test: 1,150 known images plus 250 bibimbap images. Unknown is the positive class
for AUROC. Thresholds maximize development unknown recall subject to at most 10%
known false rejection, with deterministic tie breaking. Thresholds were frozen
before scoring the final test set.

| Method | Test AUROC | Unknown recall | Known false rejection |
|---|---:|---:|---:|
| Softmax confidence | 0.7474 | 29.6% | 8.52% |
| Euclidean distance | 0.6548 | 12.0% | 10.00% |
| Cosine distance | 0.7486 | 29.2% | 9.74% |
| Independent sigmoid | 0.7272 | 12.0% | 4.35% |
| Explicit other probability | 0.6630 | 13.2% | 9.04% |

Sigmoid known-class accuracy before rejection was 93.22%. For the other model,
accuracy when forced to choose among the five known outputs was 92.87%; this is
NOT its unrestricted six-way accuracy. Its direct six-way argmax achieved **82.26%**
known accuracy, rejected **13.65%** of known images, and detected **26.4%** of bibimbap
images. The table instead uses a development-calibrated other-probability threshold.

The new heads used the same frozen CNN embeddings, dropout 0.2, Adam at 0.001,
batch size 16, seed 42, and eight fixed epochs. Sigmoid used binary cross-entropy
with logits on 400 known examples. The six-way head used cross-entropy on those
400 plus 300 other-class examples: apple pie, french fries, and Caesar salad.
These extra training categories are disjoint from unknown development and testing.

## Conclusions and limitations

Known-food classification is strong for this five-class sample, but all detectors
miss most final unknown images at the chosen operating points. The additional
methods did not outperform softmax in test AUROC on this run. Cosine and softmax
AUROC are very close; no significance test or multi-seed experiment supports a
claim that one is superior. High AUROC does not imply high recall at a fixed threshold.

Only one unknown test category was evaluated. Results can change with unfamiliar
category choice, as suggested by the different development and test AUROCs. The
other model receives extra labeled examples and its results are therefore not a
matched-data comparison. New heads use deterministic cached features without
horizontal flips, unlike the original baseline training. No claim is made about
non-food images, production reliability, or general unknown recognition.

## Deliverables and handoff

- `notebooks/02_model_evaluation.ipynb`: executed known-food metrics and error plots.
- `notebooks/04_additional_detectors.ipynb`: executed additional models and comparison.
- `scripts/complete_experiments.py`: complete training/calibration/evaluation implementation.
- `results/additional_detectors/`: splits, thresholds, predictions, metrics and ROC plot.
- `models/food_cnn_8epochs.pth`, `sigmoid_head.pth`, `other_head.pth`: local model files,
  intentionally excluded from Git. The head checkpoints require the matching frozen
  backbone; its SHA-256 is recorded in each checkpoint and `run.json`.

The computational part of Michael's assigned work is complete. Agree with Ryden on
this evaluation protocol and checkpoint, incorporate findings into the joint report,
and build/verify the shared upload demo and presentation together. Do not retune on
these final-test results; further model development needs a new untouched test set.
