import numpy as np
from noise import add_noise
import test
import plot

data = np.load("model.npz")
w1, b1, w2, b2 = data["w1"], data["b1"], data["w2"], data["b2"]
X_val, y_val = data["X_val"], data["y_val"]     # exploring set, not the locked test set
n = len(y_val)
sigmas = [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]

# measure accuracy and confidence at every sigma
results = []
for s in sigmas:
    Xn = add_noise(X_val, s, seed=0)
    acc, conf, gap = test.evaluate(Xn, y_val, w1, b1, w2, b2)
    results.append((s, acc, conf, gap))

plot.plot_with_error_bars(results, n)                      # 1. binomial error bars
plot.plot_noise_bells()                                    # 2. normal bell curves
plot.plot_softmax_bars(X_val[0], w1, b1, w2, b2)           # 3. softmax bars, one image

# 4 and 5 use one noise level, here sigma = 0.5
Xn = add_noise(X_val, 0.5, seed=0)
y_val=np.argmax(y_val,axis=1)
prediction, confidence = test.predict(Xn, w1, b1, w2, b2)
correct = prediction == y_val
plot.plot_reliability(confidence, correct)                 # 4. reliability diagram
plot.plot_binomial_likelihood(int(correct.sum()), n)       # 5. likelihood of p
