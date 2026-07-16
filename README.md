# Weather Image Classifier

A weather image classifier built with Keras 3 and MobileNetV2 (transfer learning), served via a FastAPI web app.

Classifies images into 11 weather categories: dew, fog/smog, frost, glaze, hail, lightning, rain, rainbow, rime, sandstorm, snow.

## Project Structure

```
.
├── app/
│   ├── main.py              # FastAPI routes
│   ├── classifier.py         # WeatherClassifier service
│   └── templates/            # Jinja2 HTML templates
├── model/
│   └── weather_classifier.keras  # trained model
├── dataset/                  # training images (one subfolder per class)
├── train.py                  # model training script (two-phase transfer learning)
├── evaluate.py               # evaluation script (classification report + confusion matrix)
├── dataset_utils.py          # stratified train/val/test splitting
└── pyproject.toml
```

## Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/getting-started/installation/)

  ```sh
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

## Setup

1. Clone the repository and install dependencies:

```sh
uv sync
```

2. If you want to re-train the model (`model/weather_classifier.keras`), download the [Weather Dataset](https://www.kaggle.com/datasets/jehanbhathena/weather-dataset/data) from Kaggle and extract it so the `dataset/` directory contains one subfolder per class:

```
dataset/
├── dew/
├── fogsmog/
├── frost/
...
```
Note: You can train the model in Google Colab if you don't have a GPU locally: [Related Notebook](https://colab.research.google.com/drive/1E1qgb4i0Juwm8odGbeDAcvu0XXhPB81U?usp=sharing).

## Training

```sh
uv run python train.py
```

This runs two-phase transfer learning on MobileNetV2:

1. **Phase 1** — trains only the classification head (base model frozen)
2. **Phase 2** — fine-tunes the top 20 layers of MobileNetV2 with a low learning rate

Outputs:
- `model/weather_classifier.keras` — saved model
- `training_history.png` — loss/accuracy plots

## Evaluation

```sh
uv run python evaluate.py
```

Runs the model against a held-out test set (15% of the dataset, stratified per class) and prints a classification report with per-class precision, recall, and F1-score. Saves a confusion matrix plot to `confusion_matrix.png`.

## Web App

```sh
uv run fastapi dev app/main.py
```

Open http://localhost:8000, upload a weather image, and get a prediction.

<p align="center">
  <img src="img/01.jpg" alt="Choose image" width="600">
</p>

<p align="center">
  <img src="img/02.jpg" alt="Classify image" width="600">
</p>

<p align="center">
  <img src="img/03.jpg" alt="Result" width="600">
</p>
