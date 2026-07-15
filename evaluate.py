import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import keras
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from dataset_utils import load_splits

MODEL_PATH = "weather_classifier.keras"

model = keras.saving.load_model(MODEL_PATH)

_, _, test_ds, class_names = load_splits()
num_classes = len(class_names)

loss, accuracy = model.evaluate(test_ds)
print(f"\nTest loss: {loss:.4f}")
print(f"Test accuracy: {accuracy:.4f}\n")

y_true = np.concatenate([labels.numpy().argmax(axis=1) for _, labels in test_ds])
y_pred = np.concatenate([model.predict(images, verbose=0).argmax(axis=1) for images, _ in test_ds])

all_labels = list(range(num_classes))
print(classification_report(y_true, y_pred, labels=all_labels, target_names=class_names, zero_division=0))

cm = confusion_matrix(y_true, y_pred, labels=all_labels)
fig, ax = plt.subplots(figsize=(10, 10))
ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, cmap="Blues", xticks_rotation=45)
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
print("Confusion matrix saved to confusion_matrix.png")
