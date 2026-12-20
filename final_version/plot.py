import numpy as np
import matplotlib.pyplot as plt
import train
from noise import add_noise

#Plots the likelihood graph-> Iterations vs LL
def plot_log_likelihood(history):
    x_list=list(history.keys())
    y_list=list(history.values())
    x_label="Iteration"
    y_label="Log Likelihood"
    plt.plot(x_list, y_list)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title("Gradient ascent on the training set")
    plt.tight_layout()
    plt.show()


#For
def plot_noise_results(results):
    sigmas = [r[0] for r in results]
    acc = [r[1] for r in results]
    conf = [r[2] for r in results]

    plt.plot(sigmas, acc, marker="o", label="accuracy")
    plt.plot(sigmas, conf, marker="o", label="average confidence")
    plt.xlabel("noise level (sigma)")
    plt.ylabel("value")
    plt.title("Does confidence fall as fast as accuracy?")
    plt.legend()
    plt.show()

def plot_gap_surface(sigmas, rounds, acc, conf):
    gap = np.abs(conf - acc)
    S, R = np.meshgrid(sigmas, np.arange(len(rounds)))
    ax = plt.figure().add_subplot(projection="3d")
    ax.plot_surface(S, R, gap, cmap="viridis")
    ax.set_xlabel("noise level (sigma)")
    ax.set_ylabel("training round")
    ax.set_zlabel("gap")
    ax.set_yticks(np.arange(len(rounds)))
    ax.set_yticklabels(rounds)
    plt.show()



# 1. Binomial: error bars on accuracy (n = number of images tested)
def plot_with_error_bars(results, n):
    s    = np.array([r[0] for r in results])
    acc  = np.array([r[1] for r in results])
    conf = np.array([r[2] for r in results])
    se = np.sqrt(acc * (1 - acc) / n)
    plt.errorbar(s, acc, yerr=1.96 * se, marker="o", capsize=3, label="accuracy (95% range)")
    plt.plot(s, conf, marker="o", label="average confidence")
    plt.xlabel("noise level (sigma)"); plt.ylabel("value"); plt.legend(); plt.show()

# 2. Normal: the bell curve each pixel's noise is drawn from
def plot_noise_bells(sigmas=(0.1, 0.3, 0.5, 1.0)):
    x = np.linspace(-3, 3, 400)
    for s in sigmas:
        plt.plot(x, np.exp(-x**2 / (2 * s**2)) / (s * np.sqrt(2 * np.pi)), label=f"sigma={s}")
    plt.xlabel("noise added to one pixel"); plt.ylabel("density"); plt.legend(); plt.show()

# 3. Softmax: the 10 probabilities for ONE image as noise grows
def plot_softmax_bars(x, w1, b1, w2, b2, sigmas=(0, 0.3, 0.6, 1.0)):
    fig, axes = plt.subplots(1, len(sigmas), figsize=(3 * len(sigmas), 3), sharey=True)
    for ax, s in zip(axes, sigmas):
        xn = add_noise(x.reshape(1, -1), s, seed=0)
        _, p = train.complete_fpass(xn, w1, b1, w2, b2)
        ax.bar(range(10), p[0]); ax.set_xticks(range(10)); ax.set_title(f"sigma={s}")
    axes[0].set_ylabel("probability"); plt.show()

# 4. Reliability diagram: when it says X% sure, how often is it right?
def plot_reliability(confidence, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    centers, accs = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (confidence >= lo) & (confidence < hi)
        if m.sum() > 0:
            centers.append((lo + hi) / 2); accs.append(correct[m].mean())
    plt.plot([0, 1], [0, 1], "--", label="perfect calibration")
    plt.plot(centers, accs, marker="o", label="model")
    plt.xlabel("stated confidence"); plt.ylabel("actual accuracy"); plt.legend(); plt.show()

# 5. MLE: likelihood of p given k correct out of n (peaks at k/n)
def plot_binomial_likelihood(k, n):
    p = np.linspace(0.001, 0.999, 500)
    plt.plot(p, k * np.log(p) + (n - k) * np.log(1 - p))
    plt.axvline(k / n, linestyle="--", label=f"MLE = {k/n:.3f}")
    plt.xlabel("p (chance of being right)"); plt.ylabel("log-likelihood"); plt.legend(); plt.show()

#plots the accuracy and confidence for each noise type


def wilson(k, n, z=1.96):
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return center - half, center + half

def plot_by_type(results, n=100):
    # results: {type_name: (accuracy, confidence, gap)}
    types = list(results.keys())
    acc  = np.array([results[t][0] for t in types])
    conf = np.array([results[t][1] for t in types])
   # se = np.sqrt(acc * (1 - acc) / n)             # binomial standard error
    x = np.arange(len(types)); w = 0.4
    k = acc * n                       # number correct
    low, high = wilson(k, n)
    yerr = np.maximum(np.array([acc - low, high - acc]),0)    # distance down, distance up

    plt.figure(figsize=(11, 5))
    #plt.bar(x - w/2, acc,  w, yerr=1.96 * se, capsize=3, label="accuracy (95% range)")
    plt.bar(x - w/2, acc, w, yerr=yerr, capsize=3, label="accuracy (95% Wilson range)")
    plt.bar(x + w/2, conf, w, label="average confidence")
    plt.xticks(x, [t[3:].replace("_", " ") for t in types], rotation=45, ha="right")
    plt.ylabel("value"); plt.ylim(0, 1.05)
    plt.title("Accuracy vs confidence by corruption type")
    plt.legend(); plt.tight_layout(); plt.show()

def plot_with_error_bars_dict(results,sample_counts):
    keys=list(results.keys())
    
    acc  = np.array([results[k][0] for k in results])
    conf = np.array([results[k][1] for k in results])
    gap=np.array([results[k][2] for k in results])
    errors=[]
    for i, k in enumerate(keys):
        ni = sample_counts[k]
        correct = round(acc[i] * ni)
        low, high = wilson(correct, ni)
        errors.append([acc[i] - low, high - acc[i]])

    errors = np.array(errors).T

    plt.errorbar(
        keys, acc, yerr=errors,
        marker="o", capsize=3,
        label="Accuracy (95% Wilson CI)"
    )

    plt.plot(keys, conf, marker="o",
             label="Average confidence")

    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Value")
    plt.legend()
    plt.tight_layout()
    plt.show()
