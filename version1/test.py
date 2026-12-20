import matplotlib.pyplot as plt
from train import forward
import numpy as np

def evaluate(X_test, y_test, w, b):
    p = forward(X_test, w, b)
    prediction = np.argmax(p, axis=1)
    confidence = np.max(p, axis=1)
    confusion_matrix(y_test, prediction)
    accuracy = np.mean(prediction == y_test)
    avg_confidence = np.mean(confidence)
    gap = abs(avg_confidence - accuracy)
    return accuracy, avg_confidence, gap


def confusion_matrix(y_test, prediction):
    cm = np.zeros((10, 10), dtype=int)
    for true, pred in zip(y_test, prediction):
        cm[true, pred] += 1
    plt.imshow(cm, cmap="Blues")
    plt.xlabel("predicted digit")
    plt.ylabel("true digit")
    plt.colorbar(label="number of images")
    plt.show()
    return 0
