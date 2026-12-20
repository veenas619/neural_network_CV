import numpy as np
from noise import add_noise
import test

def call_tests(sigmas):
    data = np.load("model.npz")
    w1, b1 = data["w1"], data["b1"]
    w2, b2 = data["w2"], data["b2"]
    X_val, y_val = data["X_val"], data["y_val"]

    results = []
    results2={}
    for s in sigmas:
        X_noisy = add_noise(X_val, s, seed=0)
        acc, conf, gap = test.evaluate(X_noisy, y_val, w1, b1, w2, b2)

        results.append((s, acc, conf, gap))
        if(s==0): 
            results2["00_Clean_noise"]=(acc,conf,gap)
        print(f"sigma={s}: accuracy={acc:.3f}, confidence={conf:.3f}, gap={gap:.3f}")
   
    test_set= np.load("noisy_data.npz", allow_pickle=True)
    print(test_set.files)
    X_noise=test_set["X"]
    y_noise=test_set["y"]
    type_noise=test_set["typen"]
    for t in np.unique(type_noise):
        m = type_noise == t                           # True for this type's images
        acc, conf, gap = test.evaluate(X_noise[m], y_noise[m], w1, b1, w2, b2)
        results2[t]=(acc,conf,gap)
    return results,results2
if __name__ == "__main__":
    from plot import plot_noise_results,plot_by_type
    results,results2= call_tests([0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0])
    test_set= np.load("noisy_data.npz", allow_pickle=True)
    print(test_set.files)
    X_noise=test_set["X"]
    y_noise=test_set["y"]
    type_noise=test_set["typen"]
    data = np.load("model.npz")
    w1, b1 = data["w1"], data["b1"]
    w2, b2 = data["w2"], data["b2"]
    X_val, y_val = data["X_val"], data["y_val"]
    mean_r, mean_w, p_rank, cw=test.right_vs_wrong(X_val,y_val,w1,b1,w2,b2)
    print("For the validation set: avg confidence on right answers:",mean_r)
    print("For the validation set: avg confidence on wrong answers:",mean_w)
    print("For the validation set: avg confidence on right answers:",mean_r)
    print("chance that a random correct answer has higher confidence than a random wrong one:",p_rank)
    print("Number of wrong answers:",cw)
    mean_r1, mean_w1, p_rank1, cw1=test.right_vs_wrong(X_noise,y_noise,w1,b1,w2,b2)
    print("for noise set: avg confidence on right answers:",mean_r1)
    print("for noise set: avg confidence on wrong answers:",mean_w1)
    
    print("chance that a random correct answer has higher confidence than a random wrong one:",p_rank1)
    print("Number of wrong answers:",cw1)
    plot_noise_results(results)
    plot_by_type(results2)


