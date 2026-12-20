import numpy as np

def sigmoid(z):
    score=np.exp(-1*z)
    return (1/(1+score))

def forward1(X,w,b):
    return sigmoid(X@w+b)

def log_likelihood(y,p):
    score=np.sum(y*np.log(p),axis=1)
    return np.mean(score,axis=0)

def softmax(z):
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

def forward(X,w,b):
    return softmax(X@w+b)

def complete_fpass(X,w1,b1,w2,b2):
    h=sigmoid(X@w1+b1)
    p=softmax(h@w2+b2)
    return h,p

def train_neuron(X, Y, alpha=0.25, rounds=50000):  #Y: n rows and 10 columns, Y[1]=1 if label is 1
    
    w1=np.random.normal(0,0.01,(784,64))
    b1=np.zeros(64)
    n, d = X.shape          #d is the number of features per image,
    w2 = np.random.normal(0,0.01,(64,10))      # 784 weights, all starting at 0- creates one weight per pixel, but my network has 10 neurons, one for each digit
    b2= np.zeros(10)                # one bias
   
    history={}
    for r in range(rounds):
        h,p=complete_fpass(X,w1,b1,w2,b2)              # probability for every image
        #axis=1--> one answer per image
        error_out=Y-p
        error_h=((Y-p)@ w2.T)*h*(1-h)       
        """ Y-p --> how wrong was the answer
            W2-> each neurons contribution in the error is propotional to its weight
            Yes, very little. So a neuron whose output is near 0 or 1 should get only a small share of the blame, because nudging its weights barely changes anything. A neuron near 0.5 is in the steep part of the sigmoid, so it takes the full share.

The number that measures this is h * (1 - h):

h = 0.5 gives 0.25, the biggest
h = 0.99 gives about 0.01, almost nothing
        """
        w2 += alpha * (h.T @ error_out) / n        # weight nudge
        b2 +=np.mean(alpha*error_out,axis=0)              # bias nudge-> bias for one digit for one neuron
        w1+=alpha*(X.T@error_h)/n
        b1+=np.mean(alpha*error_h,axis=0)
        if r % 1000== 0:
            history[r] = log_likelihood(Y, p)
            print(f"Round {r}: Log Likelihood = {history[r]}")
    return w1,b1,w2, b2, history
