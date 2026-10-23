# Deep Learning Models — University of York

Six investigations completed for the University of York Deep Learning module (2025–26). The three core implementations are custom neural networks trained for scientific regression, visual reasoning and sequence compression. **This repository is intended to remain private until publication permission is confirmed.**

## Core neural network implementations

| Task | Approach | Reported local evaluation | Notebook |
|---|---|---|---|
| Satellite orbital-decay prediction | PyTorch MLP with engineered orbital features | MAE: **31.79 days** | [`04_satellite_decay.ipynb`](notebooks/04_satellite_decay.ipynb) |
| 3D dice visible-face product prediction | Residual CNN trained from scratch | Accuracy: **99.53%** | [`05_dice_prediction.ipynb`](notebooks/05_dice_prediction.ipynb) |
| Font outline compression | Bidirectional GRU encoder–decoder, 32D latent code | Chamfer loss: **0.00273** | [`06_font_compression.ipynb`](notebooks/06_font_compression.ipynb) |

*These are local results recorded in the coursework, not independently reproduced here or results from the university's hidden test sets.*

## Supporting machine learning investigations

- **01 — Linear regression:** OLS, Ridge and Lasso; five-fold cross-validation and operational model selection. Selected Ridge model: test RMSE 1.497; R² 0.677.
- **02 — Decision trees and PCA:** Test accuracy 85% at depth 4 on raw features; PCA did not improve the result.
- **03 — Word embeddings:** Pretrained GloVe embeddings and semantic similarity in literary text.

## Repository layout

- `notebooks/` — six topic-specific coursework notebooks. Notebook execution outputs have been cleared to reduce repository size; the original submitted notebook and PDF are retained privately.
- `inference/` — model definitions and inference functions for tasks 4–6.
- `models/` — saved trained checkpoints.
- `figures/` — optional selected visualisations.

## Setup and inference

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

From the repository root, for example:

```python
import torch
from inference.predict_decay import predict
# Input columns: altitude, mass, area, eccentricity, solar activity, drag coefficient
example = torch.tensor([[400., 100., 2., 0.01, 120., 2.2]])
print(predict(example))
```

The dice predictor expects `B x 3 x 128 x 128` image tensors; the outline compressor expects padded `B x 200 x 2` coordinates and sequence lengths. See each inference script for details. The checkpoints are loaded from `models/`.

## Data and limitations

University-supplied assessment datasets are **not included**. Consequently, the training notebooks cannot be rerun end-to-end without obtaining the original data through an authorised source. The word-embedding notebook downloads a pretrained GloVe model and a public-domain literary text. Package versions and environment compatibility may require adjustment. Inference scripts and checkpoints have been reorganised but have **not yet been end-to-end tested** in a clean environment.

## Attribution

Individual coursework completed for the University of York DEEP: Deep Learning module, 2025–26. This repository contains the student's implementations and checkpoints, not the assessment paper or redistributed university datasets.
