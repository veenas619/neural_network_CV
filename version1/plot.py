import matplotlib.pyplot as plt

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
