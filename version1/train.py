import numpy as np
import layer2
def log_likelihood(y,p):
    score=np.sum(y*np.log(p),axis=1)
    return np.mean(score,axis=0)

def softmax(z):
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

def forward(X,w,b):
    return softmax(X@w+b)


def train_neuron(h, Y, alpha=0.25, rounds=50000):  #Y: n rows and 10 columns, Y[1]=1 if label is 1
    n, d = h.shape          #d is the number of features per image,
    w2 = np.zeros((784,10))        # 784 weights, all starting at 0- creates one weight per pixel, but my network has 10 neurons, one for each digit
    b2= np.zeros(10)                # one bias
    history={}
    for r in range(rounds):
        p = forward(h, w2, b2)                    # probability for every image
        #axis=1--> one answer per image
        w2 += alpha * (h.T @ (Y - p)) / n        # weight nudge
        b2 +=np.mean(alpha*(Y-p),axis=0)              # bias nudge-> bias for one digit for one neuron
        if r % 100== 0:
            history[r] = log_likelihood(Y, p)
            #print(f"Round {r}: Log Likelihood = {history[r]}")
    return w2, b2, history
