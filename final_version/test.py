import matplotlib.pyplot as plt
import train
import numpy as np
def predict(X, w1, b1, w2, b2):
    h, p = train.complete_fpass(X, w1, b1, w2, b2)  #h is for the hidden layer and p is for final layer
    return np.argmax(p, axis=1), np.max(p, axis=1)    # prediction, confidence

def evaluate(X_val, y_val, w1,b1,w2, b2):
    if y_val.ndim == 2:
        y_val = np.argmax(y_val, axis=1)
    prediction, confidence = predict(X_val, w1, b1, w2, b2)
    print(prediction.shape," ",y_val.shape)
    accuracy = np.mean(prediction == y_val)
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

def right_vs_wrong(X, y, w1, b1, w2, b2):
    if y.ndim==2:
     y=np.argmax(y,axis=1)
    pred, conf = predict(X, w1, b1, w2, b2)
    correct = pred == y
    cr, cw = conf[correct], conf[~correct]            # confidence when right / when wrong
    mean_r = cr.mean() if len(cr) else np.nan
    mean_w = cw.mean() if len(cw) else np.nan         # nan if it never got one wrong
    p_rank = np.mean(cr[:, None] > cw[None, :]) if len(cr) and len(cw) else np.nan
    return mean_r, mean_w, p_rank, len(cw)
