import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import io
from pathlib import Path

import keras
import numpy as np

MODEL_PATH = Path(__file__).parent.parent / "model" / "weather_classifier.keras"
IMAGE_SIZE = (224, 224)
CLASS_NAMES = [
    "dew", "fogsmog", "frost", "glaze", "hail",
    "lightning", "rain", "rainbow", "rime", "sandstorm", "snow",
]


class WeatherClassifier:
    def __init__(self):
        self._model = keras.saving.load_model(MODEL_PATH)

    def predict(self, image_bytes: bytes) -> tuple[str, float]:
        img = keras.utils.load_img(
            io.BytesIO(image_bytes), target_size=IMAGE_SIZE,
        )
        arr = keras.utils.img_to_array(img)
        arr = np.expand_dims(arr, axis=0)

        probs = self._model.predict(arr, verbose=0)[0]
        idx = int(np.argmax(probs))
        return CLASS_NAMES[idx], float(probs[idx])
