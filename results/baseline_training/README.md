# Fresh eight-epoch baseline

Trained on November 17, 2026 using `scripts/train_baseline.py`, seed 42, and
Notebook 1's MobileNetV2 architecture and frozen feature extractor. This run
started from ImageNet weights rather than continuing the original checkpoint.

- Classes: pizza, sushi, hamburger, ramen, tacos.
- Data: 400 training images and 100 internal validation images (20 per class),
  all drawn from the official Food-101 training split.
- Final internal validation accuracy: **88% (88/100)**.
- Training loss: 1.3226 at epoch 1 to 0.2705 at epoch 8.
- Validation loss: 1.0556 at epoch 1 to 0.3756 at epoch 8.

See `history.csv` for every epoch and `run.json` for run settings. These results
do not measure final test accuracy or unknown-food detection. A one-image
difference from the original notebook's 87% result is not evidence of a
meaningful improvement.

The local checkpoint is `models/food_cnn_8epochs.pth`, excluded from Git. Share
this exact checkpoint with the teammate before comparing detection methods.

On this Mac, Python's default certificate configuration prevented the pretrained
weight download. The successful command used the system's trusted certificate
bundle, without disabling certificate verification:

```sh
SSL_CERT_FILE=/etc/ssl/cert.pem .venv/bin/python -u scripts/train_baseline.py
```
