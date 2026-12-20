
import numpy as np
def sigmoid(z):
    score=np.exp(-1*z)
    return (1/(1+score))

def forward1(X,w,b):
    return sigmoid(X@w+b)


def complete_fpass(X,w1,b1,w2,b2):
    h=sigmoid(X@w1+b1)
    p=train.softmax(h@w2+b2)
    return h,p