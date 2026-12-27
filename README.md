# Forest Fire and Smoke Image Classification

An exploratory computer-vision project that classifies still images into three categories: fire, smoke and neutral. It uses handcrafted color, texture and shape descriptors with a scikit-learn decision tree, rather than a pretrained neural network.

## Quick start

Requires Python 3.10+.

```sh
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python classify.py
```

The command trains on the images under `data/`, prints the held-out classification report and confusion matrix, and optionally predicts a local image:

```sh
python classify.py --image path/to/image.jpg
```

No camera, external service or downloaded model is required. This script uses the feature extraction and tree configuration from the demonstration notebook, including WebP images in the dataset.

## Method

The feature vector contains 17 measurements: saturation/value and Cr/Cb statistics, edge density, gray-level co-occurrence matrix contrast and homogeneity, and seven log-transformed Hu moments. The classifier is a decision tree with maximum depth 4.

| File | Purpose |
| --- | --- |
| [Pruebas.ipynb](Pruebas.ipynb) | Iterative feature exploration and model experiments |
| [Demo.ipynb](Demo.ipynb) | Original training and prediction demonstration |
| [classify.py](classify.py) | Command-line training and optional image prediction |
| [data/](data/) | 90 labeled images across the three classes |
| [ReporteDeProyecto.pdf](ReporteDeProyecto.pdf) | Original project report |

For the notebooks, run `jupyter notebook` from the repository root. The final demonstration cells refer to additional test images that are not included; the command-line script accepts a path to your own image instead.

[Original video demonstration](https://youtu.be/m17KTSiz0fk?si=7PmYQeQMnxRfg-i8).

## Evaluation and limitations

The checked-in demo records 77.78% accuracy on an 80/20 random split of its 89 loaded images. This is an archived notebook result, not a newly reproduced benchmark. The command-line script stratifies the split and includes the WebP image, so its metrics may differ. The dataset is small and image provenance and independence are not documented; the result does not establish real-world generalization.

This is an academic image classification experiment, not a wildfire forecasting system, emergency alert service or operational detection system.
