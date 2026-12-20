import test
import numpy as np
import pandas as pd
from noise import add_noise
import plot


#now my dataset is ready, what do i need to do:
def test_set_eval(sigmas,w1,w2,b1,b2,x_test,y_test,df,noise_type,df2):
   
    results = []
    results2={}
    for s in sigmas:
        X_noisy = add_noise(x_test, s, seed=0)
        acc, conf, gap = test.evaluate(X_noisy, y_test, w1, b1, w2, b2)
        results.append((s, acc, conf, gap))
        
        print(f"sigma={s}: accuracy={acc:.3f}, confidence={conf:.3f}, gap={gap:.3f}")
   
    X_noise=df
    y_noise=df2
    results2["00_Clean"]=test.evaluate(x_test,y_test,w1,b1,w2,b2)
    for t in np.unique(noise_type):
        m = noise_type== t                           # True for this type's images
        acc, conf, gap = test.evaluate(X_noise[m], y_noise[m], w1, b1, w2, b2)
        results2[t]=(acc,conf,gap)
    return results,results2

if __name__ == "__main__":
    #from plot import plot_noise_results,plot_by_type
    model=np.load("model.npz")
    w1=model["w1"]
    w2=model["w2"]
    b1=model["b1"]
    b2=model["b2"]

    clean_test=np.load("locked_test_set.npz")
    noise_set=np.load("noisy_data.npz")
    """
    np.savez("noisy_data.npz",X=X_noisy,y=y_noisy,typen=type_noise)
    np.savez("corrupted_data_locked.npz",X=final[pixel_cols].values / 255,
            y=final["label"].values, t=final["noise_type"].values.astype(str))
    np.savez("model.npz", w1=w1, b1=b1, w2=w2, b2=b2, X_val=X_val,y_val=y_val)
    np.savez("locked_test_set.npz",X_test=X_test, y_test=y_test)
    """
    x_test=clean_test["X_test"]
    y_test=clean_test["y_test"]

    cdata=np.load("corrupted_data_locked.npz",allow_pickle=True)
    x1=cdata["X"]
    y1=cdata["y"]
    noise_type=cdata["t"]
    noise_type = np.concatenate([
        np.full(len(x_test), "00_Clean_data"),
        noise_type
    ])
    df = np.concatenate([x_test, x1], axis=0)
    #df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df2=np.concatenate([y_test,y1],axis=0)
    #df2=df2.sample(frac=1,random_state=42).reset_index(drop=True)
    n=len(df)
    sample_counts = {
    "00_Clean": len(y_test),
        **{t: np.sum(noise_type == t) for t in np.unique(noise_type)}
    }

    
    sigmas=[0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]
    results,results2= test_set_eval(sigmas,w1,w2,b1,b2,x_test,y_test,df,noise_type,df2)
    mean_r, mean_w, p_rank, cw=test.right_vs_wrong(df,df2,w1,b1,w2,b2)
    print("For the test set: avg confidence on right answers:",mean_r)
    print("For the test set: avg confidence on wrong answers:",mean_w)
    print("chance that a random correct answer has higher confidence than a random wrong one:",p_rank) 
    print("Number of wrong answers:",cw)
    print()
    print("=======ACCURACY AND CONFIDENCE FOR EACH TYPE===")
    for i in list(results2.keys()):
        print("Type:",i,"Accuracy:",results2[i][0],",Confidence:",results2[i][1],",GAP:",results2[i][2])
    
    plot.plot_noise_results(results)
    plot.plot_by_type(results2)
    plot.plot_with_error_bars(results, len(x_test))                      # 1. binomial error bars
    plot.plot_with_error_bars_dict(results2,sample_counts)
    plot.plot_noise_bells()                                    # 2. normal bell curves
    #plot.plot_softmax_bars(df[0], w1, b1, w2, b2)           # 3. softmax bars, one image
