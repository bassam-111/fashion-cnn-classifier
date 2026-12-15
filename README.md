# Fashion CNN Classifier

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/bassam-111/fashion-cnn-classifier)

A small PyTorch convolutional neural network trained from scratch on
[FashionMNIST](https://github.com/zalandoresearch/fashion-mnist) (Zalando Research),
with a Flask demo, a CLI predictor, and measured evaluation reports.

## Measured results

Trained on CPU for 10 epochs (seed 42, 928s),
checkpoint selected by validation accuracy. Official test set, no test data used in training.

| Metric | Value |
|---|---|
| Test accuracy | **0.8796** |
| Macro F1 | 0.8795 |
| Best validation accuracy | 0.8904 |
| Train / val / test | 55,000 / 5,000 / 10,000 |
| Parameters | 35,834 |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| T-shirt/top | 0.814 | 0.844 | 0.829 | 1000 |
| Trouser | 0.990 | 0.966 | 0.978 | 1000 |
| Pullover | 0.881 | 0.799 | 0.838 | 1000 |
| Dress | 0.854 | 0.888 | 0.871 | 1000 |
| Coat | 0.780 | 0.853 | 0.815 | 1000 |
| Sandal | 0.979 | 0.931 | 0.954 | 1000 |
| Shirt | 0.656 | 0.625 | 0.640 | 1000 |
| Sneaker | 0.903 | 0.974 | 0.937 | 1000 |
| Bag | 0.984 | 0.972 | 0.978 | 1000 |
| Ankle boot | 0.968 | 0.944 | 0.956 | 1000 |

Shirt is the hardest class (F1 0.640), confused mainly with
T-shirt/top, Pullover and Coat — see the confusion matrix. Trouser is easiest
(F1 0.978).

![Training curves](reports/training_curves.png)
![Confusion matrix](reports/confusion_matrix.png)
![Sample predictions](reports/sample_predictions.png)
![Saliency](reports/saliency.png)

Full numbers: [reports/metrics.json](reports/metrics.json)

## Architecture

28x28 grayscale input -> Conv(16) -> Conv(16) -> MaxPool -> Conv(32) -> Conv(32)
-> MaxPool -> Conv(64) -> global average pool -> dropout -> linear(10).
BatchNorm + ReLU throughout, AdamW, cosine LR schedule, label smoothing,
light augmentation (horizontal flip, small translations). Data is downloaded
from the official FashionMNIST repository by `src/data.py`; no torchvision needed.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train.py            # downloads data, trains, writes reports/ + models/
python -m pytest -q
python app.py              # Flask demo at http://127.0.0.1:5000
python predict_cli.py path/to/image.png
```

A trained checkpoint (154 KB) is included at `models/fashion_cnn.pt`, so the
demo and CLI work without retraining.

## Limitations

- FashionMNIST is a clean benchmark: single centred item, plain background.
  Real photos with clutter, colour, or multiple items will perform worse.
- The demo inverts bright backgrounds and resizes to 28x28; it does not crop
  or segment the garment.
- 10 epochs on CPU with a deliberately small model; accuracy was still rising,
  so longer training / a larger model would likely improve it. This is a
  learning project, not a production classifier.
